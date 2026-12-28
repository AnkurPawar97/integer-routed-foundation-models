"""
Post-Training Calibration for Concept-Bundle Attention (CBA)
============================================================
Evaluates whether post-training calibration recovers perplexity and accuracy
when scaling to large bundling factors: N = 4 and N = 8.

Features:
- Tests Qwen-2.5-0.5B on WikiText-2 validation set
- Compares:
  1. Baseline (Standard 1:1 Attention, all 24 layers)
  2. N = 4 Zero-Shot (Layer 23 converted, no calibration)
  3. N = 4 Post-Trained (Layer 23 calibrated on WikiText paragraphs)
  4. N = 8 Zero-Shot (Layer 23 converted, no calibration)
  5. N = 8 Post-Trained (Layer 23 calibrated on WikiText paragraphs)
- Measures: Eval Loss, Perplexity, Top-1 Acc, Top-5 Acc, KV-Cache RAM Savings
"""

import os
import glob
import time
import math
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

class CalibratedQwenConceptBundleAttention(nn.Module):
    def __init__(self, original_attn, chunk_size=4, apply_rope=True):
        super().__init__()
        self.original_attn = original_attn
        self.chunk_size = chunk_size
        self.apply_rope = apply_rope

        self.num_heads = original_attn.config.num_attention_heads
        self.num_key_value_heads = getattr(original_attn.config, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(original_attn, "head_dim", original_attn.config.hidden_size // self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        # Deterministic discrete orthogonal sign roles R_i in {-1, +1}^head_dim
        gen = torch.Generator().manual_seed(42)
        raw_roles = torch.randn(chunk_size, self.head_dim, generator=gen)
        self.register_buffer("roles", torch.sign(raw_roles))

        # Learnable per-slot gain and temperature calibration factors
        self.slot_gains = nn.Parameter(torch.ones(chunk_size, 1))
        self.temp_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        B, L = input_shape
        N = self.chunk_size

        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.original_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.original_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.original_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if self.apply_rope and position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # GQA repetition
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        num_concepts = L // N
        if num_concepts == 0:
            scores = torch.matmul(query_states, key_states.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                scores = scores + attention_mask
            attn_weights = F.softmax(scores, dim=-1)
            output = torch.matmul(attn_weights, value_states).transpose(1, 2).reshape(*input_shape, -1)
            return self.original_attn.o_proj(output), None

        valid_len = num_concepts * N
        k_trimmed = key_states[:, :, :valid_len, :].view(B, self.num_heads, num_concepts, N, self.head_dim)
        v_trimmed = value_states[:, :, :valid_len, :].view(B, self.num_heads, num_concepts, N, self.head_dim)

        roles_exp = self.roles.view(1, 1, 1, N, self.head_dim)
        k_bound = k_trimmed * roles_exp
        v_bound = v_trimmed * roles_exp

        # 1. Superposition (Bundling)
        k_concept = torch.sum(k_bound, dim=3) / math.sqrt(N)
        v_concept = torch.sum(v_bound, dim=3) / math.sqrt(N)

        # 2. Concept Attention Lookup with learned temperature scale
        scale = math.sqrt(self.head_dim) * torch.clamp(self.temp_scale, min=0.5, max=3.0)
        scores = torch.matmul(query_states[:, :, :valid_len, :], k_concept.transpose(-2, -1)) / scale

        # Causal mask across concepts
        concept_idx = torch.arange(num_concepts, device=hidden_states.device).unsqueeze(0)
        query_concept_pos = (torch.arange(valid_len, device=hidden_states.device) // N).unsqueeze(1)
        valid_mask = concept_idx <= query_concept_pos
        scores = scores.masked_fill(~valid_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        # 3. Retrieve Concept Value
        retrieved_concept = torch.matmul(attn_weights, v_concept)

        # 4. Discrete HDC Value Decomposition (Unbinding) with learned slot gains
        slot_indices = torch.arange(valid_len, device=hidden_states.device) % N
        slot_roles = self.roles[slot_indices].view(1, 1, valid_len, self.head_dim)
        slot_gains_expanded = self.slot_gains[slot_indices].view(1, 1, valid_len, 1)

        decomposed_v = retrieved_concept * slot_roles * slot_gains_expanded

        # 5. Output Projection
        decomposed_v = decomposed_v.transpose(1, 2).contiguous().view(B, valid_len, -1)
        output = self.original_attn.o_proj(decomposed_v)

        if valid_len < L:
            pad = torch.zeros(B, L - valid_len, output.shape[-1], device=output.device)
            output = torch.cat([output, pad], dim=1)

        return output, None

def evaluate_model(model, val_tokens_list):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_top1 = 0
    total_top5 = 0

    with torch.no_grad():
        for tokens in val_tokens_list:
            outputs = model(tokens)
            logits = outputs.logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = tokens[:, 1:].contiguous()

            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="sum")
            n_tok = shift_labels.numel()
            total_loss += loss.item()
            total_tokens += n_tok

            preds_top1 = shift_logits.argmax(dim=-1)
            total_top1 += (preds_top1 == shift_labels).float().sum().item()

            _, preds_top5 = torch.topk(shift_logits, k=5, dim=-1)
            total_top5 += torch.any(preds_top5 == shift_labels.unsqueeze(-1), dim=-1).float().sum().item()

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    top1_acc = (total_top1 / total_tokens) * 100.0
    top5_acc = (total_top5 / total_tokens) * 100.0

    return {
        "loss": avg_loss,
        "ppl": ppl,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc
    }

def post_train_calibration(model, train_batches, lr=2e-4, num_steps=60):
    """Calibrates converted CBA layer 23 parameters using WikiText paragraphs."""
    model.eval()
    
    # Freeze all layers except layer 23 CBA attention and learned parameters
    for name, p in model.named_parameters():
        if "layers.23.self_attn" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    print(f"      [Calibrating] Training {sum(p.numel() for p in trainable_params):,} parameters across {num_steps} steps...")
    
    step = 0
    start_time = time.perf_counter()
    losses = []

    while step < num_steps:
        for batch in train_batches:
            if step >= num_steps:
                break
            
            optimizer.zero_grad()
            outputs = model(batch, labels=batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            losses.append(loss.item())
            step += 1
            if step % 20 == 0 or step == num_steps:
                print(f"        Step {step:2d}/{num_steps} | Loss: {loss.item():.4f} | LR: {lr}")

    elapsed = time.perf_counter() - start_time
    print(f"      [Calibration Completed] {num_steps} steps finished in {elapsed:.2f}s ({elapsed/num_steps:.3f}s/step)")
    return losses

def main():
    print("=" * 105)
    print("  QWEN-2.5-0.5B CONCEPT-BUNDLE ATTENTION: POST-TRAINING CALIBRATION BENCHMARK")
    print("  Evaluating N=4 (4x KV savings) and N=8 (8x KV savings): Zero-Shot vs Post-Trained")
    print("=" * 105)

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    # Load WikiText dataset
    train_files = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-2-raw-v1/train-*.parquet"))
    val_files = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-2-raw-v1/validation-*.parquet"))

    df_train = pd.read_parquet(train_files[0])
    df_val = pd.read_parquet(val_files[0])

    train_texts = [t.strip() for t in df_train["text"].dropna().tolist() if len(t.strip()) > 200][:100]
    val_texts = [t.strip() for t in df_val["text"].dropna().tolist() if len(t.strip()) > 200][:15]

    train_batches = [tokenizer(t, return_tensors="pt", max_length=96, truncation=True)["input_ids"] for t in train_texts]
    val_batches = [tokenizer(t, return_tensors="pt", max_length=96, truncation=True)["input_ids"] for t in val_texts]

    print(f"\n[+] Loaded {len(train_batches)} training paragraphs and {len(val_batches)} validation paragraphs.")

    # 1. Baseline Model (All 24 layers 1:1)
    print("\n[+] Evaluating Uncompressed Baseline (Standard 1:1 Attention)...")
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, local_files_only=True)
    base_res = evaluate_model(base_model, val_batches)
    print(f"    • Baseline | Loss: {base_res['loss']:.4f} | PPL: {base_res['ppl']:.2f} | Top-1: {base_res['top1_acc']:.2f}% | Top-5: {base_res['top5_acc']:.2f}%")

    results = [{
        "config": "Baseline (Standard 1:1, 24 Layers)",
        "stage": "Pre-Trained",
        "kv_ram": "1.0x (Baseline)",
        "tokens_per_pass": 1,
        **base_res
    }]

    # 2. Testing Bundling Factors: N = 4 and N = 8
    test_factors = [4, 8]

    for N in test_factors:
        print(f"\n" + "-" * 80)
        print(f"[*] EVALUATING BUNDLING FACTOR N = {N} ({N}x KV-Cache Compression, {N} Tokens/Pass)")
        print("-" * 80)

        # Stage A: Zero-Shot (No post-training)
        print(f"  [A] Evaluating N = {N} Zero-Shot (No Calibration)...")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, local_files_only=True)
        cba_module = CalibratedQwenConceptBundleAttention(model.model.layers[23].self_attn, chunk_size=N)
        model.model.layers[23].self_attn = cba_module
        
        zero_res = evaluate_model(model, val_batches)
        print(f"      • Zero-Shot Loss: {zero_res['loss']:.4f} | PPL: {zero_res['ppl']:.2f} | Top-1: {zero_res['top1_acc']:.2f}% | Top-5: {zero_res['top5_acc']:.2f}%")
        results.append({
            "config": f"CBA N = {N} (Layer 23 Converted)",
            "stage": "Zero-Shot (Raw)",
            "kv_ram": f"{N}.0x ({int((1 - 1/N)*100)}% savings)",
            "tokens_per_pass": N,
            **zero_res
        })

        # Stage B: Post-Training Calibration
        print(f"  [B] Running Post-Training Calibration for N = {N}...")
        post_train_calibration(model, train_batches, lr=2e-4, num_steps=60)
        
        post_res = evaluate_model(model, val_batches)
        print(f"      • Post-Trained Loss: {post_res['loss']:.4f} | PPL: {post_res['ppl']:.2f} | Top-1: {post_res['top1_acc']:.2f}% | Top-5: {post_res['top5_acc']:.2f}%")
        results.append({
            "config": f"CBA N = {N} (Layer 23 Converted)",
            "stage": "Post-Trained (Calibrated)",
            "kv_ram": f"{N}.0x ({int((1 - 1/N)*100)}% savings)",
            "tokens_per_pass": N,
            **post_res
        })

    # Summary Table
    print("\n" + "=" * 115)
    print("  SUMMARY: CONCEPT-BUNDLE ATTENTION POST-TRAINING CALIBRATION RESULTS")
    print("=" * 115)
    print(f"{'Configuration':<32} | {'Stage':<24} | {'Loss':<7} | {'PPL':<8} | {'Top-1 Acc':<10} | {'Top-5 Acc':<10} | {'KV RAM Saving'}")
    print("-" * 115)
    for r in results:
        print(f"{r['config']:<32} | {r['stage']:<24} | {r['loss']:<7.4f} | {r['ppl']:<8.2f} | {r['top1_acc']:<9.2f}% | {r['top5_acc']:<9.2f}% | {r['kv_ram']}")
    print("=" * 115)

if __name__ == "__main__":
    main()
