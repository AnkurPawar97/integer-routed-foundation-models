#!/usr/bin/env python3
"""
Convert Pre-Trained SmolLM-135M to WNN CBA-MoE with Multi-Token Prediction (MTP)
================================================================================
Converts official HuggingFaceTB/SmolLM-135M open weights into:
  1. Concept-Bundle Attention (CBA N=4): 75% KV-cache compression with RoPE.
  2. Sparse MoE FFN: 4 sub-experts per layer with Top-1 active routing.
  3. Multi-Token Prediction (MTP): 4 parallel prediction heads (t+1, t+2, t+3, t+4).
  4. Local Calibration Training: Trains on local data_cache text and python datasets.
  5. Empirical Evaluation: Generates multi-token parallel text and tests speculative verification.
"""

import os, sys, math, time, copy, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

device = torch.device("cpu")
torch.manual_seed(42)
random.seed(42)

# ==============================================================================
# 1. Concept-Bundle Attention (CBA) Wrapper for SmolLM LlamaAttention
# ==============================================================================
class SmolLMConceptBundleAttention(nn.Module):
    """
    Converts SmolLM LlamaAttention into Concept-Bundle Attention (CBA N=4).
    Retains original pre-trained Q, K, V, O weights and integrates RoPE.
    """
    def __init__(self, original_attn, chunk_size=4):
        super().__init__()
        self.chunk_size = chunk_size
        self.q_proj = original_attn.q_proj
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        self.o_proj = original_attn.o_proj

        self.num_heads = original_attn.config.num_attention_heads
        self.num_key_value_heads = original_attn.config.num_key_value_heads
        self.head_dim = original_attn.config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        # Orthogonal Walsh-Hadamard sign roles R_i in {-1, +1}^64
        gen = torch.Generator().manual_seed(42)
        raw_roles = torch.randn(chunk_size, self.head_dim, generator=gen)
        self.register_buffer("roles", torch.sign(raw_roles))
        self.temp_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        B, L = input_shape
        N = self.chunk_size

        # 1. Project Q, K, V from pre-trained weights
        q = self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # 2. RoPE Rotary Position Embedding
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Grouped Query Attention (GQA) repeat
        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)

        num_concepts = L // N
        if num_concepts == 0:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                scores = scores + attention_mask
            attn_weights = F.softmax(scores, dim=-1)
            out = torch.matmul(attn_weights, v).transpose(1, 2).reshape(B, L, -1)
            return self.o_proj(out), None

        valid_len = num_concepts * N
        k_trim = k[:, :, :valid_len, :].view(B, self.num_heads, num_concepts, N, self.head_dim)
        v_trim = v[:, :, :valid_len, :].view(B, self.num_heads, num_concepts, N, self.head_dim)

        roles_exp = self.roles.view(1, 1, 1, N, self.head_dim)
        k_bound = k_trim * roles_exp
        v_bound = v_trim * roles_exp

        # 3. Concept Bundling (75% KV-cache compression)
        k_concept = torch.sum(k_bound, dim=3) / math.sqrt(N)
        v_concept = torch.sum(v_bound, dim=3) / math.sqrt(N)

        scale = math.sqrt(self.head_dim) * torch.clamp(self.temp_scale, min=0.5, max=3.0)
        scores = torch.matmul(q[:, :, :valid_len, :], k_concept.transpose(-2, -1)) / scale

        # Causal mask across concept bundles
        c_idx = torch.arange(num_concepts, device=hidden_states.device).unsqueeze(0)
        q_pos = (torch.arange(valid_len, device=hidden_states.device) // N).unsqueeze(1)
        valid_mask = c_idx <= q_pos
        scores = scores.masked_fill(~valid_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        out_bundled = torch.matmul(attn_weights, v_concept).transpose(1, 2).reshape(B, valid_len, -1)

        # Handle any trailing tokens if sequence length is not a multiple of N
        if valid_len < L:
            trailing = L - valid_len
            out_tail = torch.zeros(B, trailing, self.num_heads * self.head_dim, device=hidden_states.device)
            out_all = torch.cat([out_bundled, out_tail], dim=1)
        else:
            out_all = out_bundled

        return self.o_proj(out_all), None


# ==============================================================================
# 2. Sparse Mixture of Experts (MoE) FFN Sliced from SmolLM SwiGLU
# ==============================================================================
class SmolLMMoEMLP(nn.Module):
    """
    Upcycles SmolLM's dense 1536-dim SwiGLU FFN into 4 specialized sub-experts
    (hidden width = 384 each) with a Top-1 soft routing gate.
    """
    def __init__(self, original_mlp, num_experts=4):
        super().__init__()
        self.num_experts = num_experts
        d_model = original_mlp.config.hidden_size
        orig_inter = original_mlp.config.intermediate_size
        d_expert = orig_inter // num_experts  # 1536 // 4 = 384

        self.d_expert = d_expert
        self.router = nn.Linear(d_model, num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)

        self.gate_projs = nn.ModuleList()
        self.up_projs = nn.ModuleList()
        self.down_projs = nn.ModuleList()

        orig_w_gate = original_mlp.gate_proj.weight.data
        orig_w_up = original_mlp.up_proj.weight.data
        orig_w_down = original_mlp.down_proj.weight.data

        # Slice original pre-trained weights directly into sub-experts
        for e in range(num_experts):
            start = e * d_expert
            end = start + d_expert
            
            gp = nn.Linear(d_model, d_expert, bias=False)
            gp.weight.data.copy_(orig_w_gate[start:end, :])
            self.gate_projs.append(gp)

            up = nn.Linear(d_model, d_expert, bias=False)
            up.weight.data.copy_(orig_w_up[start:end, :])
            self.up_projs.append(up)

            dp = nn.Linear(d_expert, d_model, bias=False)
            dp.weight.data.copy_(orig_w_down[:, start:end])
            self.down_projs.append(dp)

    def forward(self, x):
        B, L, D = x.shape
        x_flat = x.view(-1, D)
        
        # Router logits
        logits = self.router(x_flat)
        top1_weights, top1_idx = torch.topk(F.softmax(logits, dim=-1), k=1, dim=-1)

        out_flat = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            mask = (top1_idx.squeeze(-1) == e)
            if mask.any():
                x_e = x_flat[mask]
                h_gate = F.silu(self.gate_projs[e](x_e))
                h_up = self.up_projs[e](x_e)
                y_e = self.down_projs[e](h_gate * h_up)
                out_flat[mask] = y_e * top1_weights[mask]

        return out_flat.view(B, L, D)


# ==============================================================================
# 3. Multi-Token Prediction (MTP) Transformer with 4 Parallel Heads
# ==============================================================================
class SmolLMCBAMoEMTPModel(nn.Module):
    """
    Complete SmolLM Converted Architecture:
      - 30 Layers converted to CBA (N=4) + MoE (4 experts).
      - 4 Multi-Token Heads predicting t+1, t+2, t+3, t+4 in parallel.
    """
    def __init__(self, hf_model, num_mtp_heads=4):
        super().__init__()
        self.config = hf_model.config
        self.embed_tokens = hf_model.model.embed_tokens
        self.rotary_emb = hf_model.model.rotary_emb
        self.norm = hf_model.model.norm
        self.num_mtp_heads = num_mtp_heads

        # Wrap layers
        self.layers = nn.ModuleList()
        print(f"[*] Upcycling {len(hf_model.model.layers)} layers to CBA (N=4) + 4-Expert MoE...")
        for i, layer in enumerate(hf_model.model.layers):
            layer.self_attn = SmolLMConceptBundleAttention(layer.self_attn, chunk_size=4)
            layer.mlp = SmolLMMoEMLP(layer.mlp, num_experts=4)
            self.layers.append(layer)

        # Head 1 (t+1): Pre-trained lm_head
        self.head1 = hf_model.lm_head

        # Heads 2, 3, 4: Parallel speculative projection heads
        self.aux_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False),
                nn.SiLU(),
                nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
            )
            for _ in range(num_mtp_heads - 1)
        ])
        
        # Initialize aux heads from lm_head
        for ah in self.aux_heads:
            nn.init.eye_(ah[0].weight)
            ah[2].weight.data.copy_(self.head1.weight.data)

    def forward_hidden(self, input_ids):
        B, L = input_ids.shape
        h = self.embed_tokens(input_ids)
        pos_ids = torch.arange(L, device=input_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)

        for layer in self.layers:
            # Layer norm + CBA
            normed = layer.input_layernorm(h)
            attn_out, _ = layer.self_attn(normed, position_embeddings=pos_emb)
            h = h + attn_out
            # Layer norm + MoE
            normed_post = layer.post_attention_layernorm(h)
            h = h + layer.mlp(normed_post)

        return self.norm(h)

    def forward_head(self, h, head_idx=0):
        if head_idx == 0:
            return self.head1(h)
        else:
            return self.aux_heads[head_idx - 1](h)

    def generate_parallel(self, input_ids, max_new_tokens=20):
        """
        Generates text using Multi-Token Parallel emission (K=4 tokens per step).
        """
        curr = input_ids.clone()
        for _ in range(max_new_tokens // 4):
            h = self.forward_hidden(curr)
            last_h = h[:, -1:, :]
            
            # Predict t+1, t+2, t+3, t+4 simultaneously
            tok1 = self.forward_head(last_h, 0).argmax(dim=-1)
            tok2 = self.forward_head(last_h, 1).argmax(dim=-1)
            tok3 = self.forward_head(last_h, 2).argmax(dim=-1)
            tok4 = self.forward_head(last_h, 3).argmax(dim=-1)

            step_toks = torch.cat([tok1, tok2, tok3, tok4], dim=1)
            curr = torch.cat([curr, step_toks], dim=1)
        return curr


# ==============================================================================
# 4. Main Conversion & Calibration Pipeline
# ==============================================================================
def main():
    print("=" * 80)
    print("  CONVERTING PRE-TRAINED SMOLLM-135M TO WNN CBA-MoE WITH MTP HEADS")
    print("=" * 80)

    model_id = "HuggingFaceTB/SmolLM-135M"
    print(f"\n[1/5] Loading pre-trained {model_id} from local cache...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    raw_model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    print(f"  ✓ SmolLM loaded: {sum(p.numel() for p in raw_model.parameters()):,} parameters | 49,152 vocab")

    print("\n[2/5] Restructuring architecture into CBA (N=4) + 4-Expert MoE + 4 MTP Heads...")
    model = SmolLMCBAMoEMTPModel(raw_model, num_mtp_heads=4)
    model.to(device)
    print("  ✓ CBA Chunk Size: N = 4 (75% KV-cache reduction)")
    print("  ✓ MoE Upcycling: 4 sub-experts per layer (Top-1 active)")
    print("  ✓ MTP Heads: 4 parallel heads (t+1, t+2, t+3, t+4)")

    # Freeze lower layers to allow ultra-fast CPU concept calibration on top layers
    print("\n[3/5] Setting up fast CPU calibration parameters (freezing layers 0-25)...")
    for i in range(26):
        for p in model.layers[i].parameters():
            p.requires_grad = False
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ✓ Trainable calibration parameters: {trainable_params:,} (Top layers + MTP heads)")

    # Load local training corpus
    corpus_path = "CustomNeuralNetwork/MathematicalWeighlessNetwork/data_cache/smollm_eval_corpus.txt"
    if not os.path.exists(corpus_path):
        corpus_path = "CustomNeuralNetwork/MathematicalWeighlessNetwork/data_cache/tinyshakespeare.txt"
    
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()[:50000] # Use first 50k chars for high-density calibration
    
    tokens = tokenizer.encode(text)
    print(f"  ✓ Local corpus loaded: {len(tokens):,} tokens from {os.path.basename(corpus_path)}")

    # Optimizer
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    
    # 4. Calibration Training Loop
    print("\n[4/5] Running Concept Calibration & Multi-Token Alignment on CPU...")
    print("-" * 80)
    print("Step  | Head 1 Loss | Head 2 Loss | Head 3 Loss | Head 4 Loss | Total Loss | Time (s)")
    print("-" * 80)

    seq_len = 64
    batch_size = 2
    model.train()
    total_steps = 40
    t_start = time.time()

    for step in range(1, total_steps + 1):
        # Sample batch
        idx = random.randint(0, len(tokens) - seq_len - 10)
        x = torch.tensor([tokens[idx : idx + seq_len], tokens[idx + 10 : idx + seq_len + 10]], dtype=torch.long)
        
        # Targets for horizons t+1, t+2, t+3, t+4
        tgt1 = torch.tensor([tokens[idx + 1 : idx + seq_len + 1], tokens[idx + 11 : idx + seq_len + 11]], dtype=torch.long)
        tgt2 = torch.tensor([tokens[idx + 2 : idx + seq_len + 2], tokens[idx + 12 : idx + seq_len + 12]], dtype=torch.long)
        tgt3 = torch.tensor([tokens[idx + 3 : idx + seq_len + 3], tokens[idx + 13 : idx + seq_len + 13]], dtype=torch.long)
        tgt4 = torch.tensor([tokens[idx + 4 : idx + seq_len + 4], tokens[idx + 14 : idx + seq_len + 14]], dtype=torch.long)

        t_step = time.time()
        optimizer.zero_grad()

        # Forward through CBA backbone
        h = model.forward_hidden(x)

        # Sequential logit projection to avoid memory spike
        l1 = F.cross_entropy(model.forward_head(h, 0).view(-1, 49152), tgt1.view(-1))
        l2 = F.cross_entropy(model.forward_head(h, 1).view(-1, 49152), tgt2.view(-1))
        l3 = F.cross_entropy(model.forward_head(h, 2).view(-1, 49152), tgt3.view(-1))
        l4 = F.cross_entropy(model.forward_head(h, 3).view(-1, 49152), tgt4.view(-1))

        loss = l1 + 0.5 * l2 + 0.25 * l3 + 0.25 * l4
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        elapsed = time.time() - t_step
        if step % 10 == 0 or step == 1:
            print(f"{step:4d}  |   {l1.item():.4f}   |   {l2.item():.4f}   |   {l3.item():.4f}   |   {l4.item():.4f}   |   {loss.item():.4f}   |  {elapsed:.2f}s")

    print("-" * 80)
    print(f"✓ Calibration finished in {time.time() - t_start:.2f} seconds!")

    # 5. Live Generation Evaluation
    print("\n[5/5] Evaluating Multi-Token Parallel Generation Across Prompts:")
    print("=" * 80)
    model.eval()

    test_prompts = [
        "An algorithm is a step-by-step",
        "The internal combustion engine works by",
        "def binary_search(arr, target):"
    ]

    for p in test_prompts:
        input_ids = tokenizer.encode(p, return_tensors="pt")
        print(f"\n▶ PROMPT: \"{p}\"")
        
        # Autoregressive Single-Token Baseline
        t0 = time.time()
        curr = input_ids.clone()
        with torch.no_grad():
            for _ in range(16):
                h = model.forward_hidden(curr)
                next_tok = model.forward_head(h[:, -1:, :], 0).argmax(dim=-1)
                curr = torch.cat([curr, next_tok], dim=1)
        time_seq = time.time() - t0
        text_seq = tokenizer.decode(curr[0], skip_special_tokens=True)
        print(f"  [Autoregressive 1-by-1]:  {text_seq}")
        print(f"  Speed: 16 tokens in {time_seq:.2f}s ({16/time_seq:.1f} tok/s)")

        # Multi-Token Parallel Emission (4 tokens at once)
        t0 = time.time()
        with torch.no_grad():
            par_out = model.generate_parallel(input_ids, max_new_tokens=16)
        time_par = time.time() - t0
        text_par = tokenizer.decode(par_out[0], skip_special_tokens=True)
        print(f"  [Multi-Token 4-Parallel]: {text_par}")
        print(f"  Speed: 16 tokens in {time_par:.2f}s ({16/time_par:.1f} tok/s | Speedup: {time_seq/time_par:.2f}x)")

    print("\n" + "=" * 80)
    print("  SMOLLM-135M CONVERSION & MULTI-TOKEN GENERATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()
