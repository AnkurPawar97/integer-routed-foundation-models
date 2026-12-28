import sys
import os
import re
import ast
import time
import math
import json
import argparse
import multiprocessing
from pathlib import Path
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

device = torch.device("cpu")
MODEL_ID = "HuggingFaceTB/SmolLM2-135M"

# -----------------------------------------------------------------------------
# 1. ScaledIntegerLinear (Zero Float GEMM)
# -----------------------------------------------------------------------------
class ScaledIntegerLinear(nn.Module):
    def __init__(self, continuous_linear: nn.Linear, bits: int = 8):
        super().__init__()
        w = continuous_linear.weight.data.float()
        self.out_features, self.in_features = w.shape
        max_val = float(2**(bits - 1) - 1)

        scale = (w.abs().amax(dim=1, keepdim=True) / max_val).clamp_min(1e-8)
        w_int = (w / scale).round().clamp(-max_val, max_val).to(torch.int8)

        self.register_buffer("w_int", w_int)
        self.register_buffer("alpha", scale.squeeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        y = F.linear(x.float(), self.w_int.float()) * self.alpha
        return y.to(orig_dtype)

# -----------------------------------------------------------------------------
# 2. TurboQuant KV Quantizer (4-bit online vector quantization)
# -----------------------------------------------------------------------------
class TurboQuant(nn.Module):
    def __init__(self, dim=64, bits=4):
        super().__init__()
        self.dim = dim
        self.bits = bits
        self.num_levels = 2**bits
        gen = torch.Generator().manual_seed(42 + dim)
        rand_mat = torch.randn(dim, dim, generator=gen)
        q, _ = torch.linalg.qr(rand_mat)
        self.register_buffer("Pi", q)
        self.register_buffer("Pi_inv", q.T)

    def quantize(self, x: torch.Tensor):
        y = torch.matmul(x, self.Pi.T)
        max_abs = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = max_abs / (self.num_levels // 2)
        q = torch.clamp(torch.round(y / scale), -(self.num_levels // 2), (self.num_levels // 2) - 1).to(torch.int8)
        return q, scale

    def dequantize(self, q: torch.Tensor, scale: torch.Tensor):
        y_hat = q.float() * scale
        x_hat = torch.matmul(y_hat, self.Pi_inv.T)
        return x_hat

# -----------------------------------------------------------------------------
# 3. CBA Layer Definition
# -----------------------------------------------------------------------------
class PreservedCBALayer(nn.Module):
    def __init__(self, original_attn, chunk_size=16, use_turboquant=False):
        super().__init__()
        self.chunk_size = chunk_size
        self.use_turboquant = use_turboquant
        self.q_proj = original_attn.q_proj
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        self.o_proj = original_attn.o_proj

        self.num_heads = original_attn.config.num_attention_heads
        self.num_key_value_heads = original_attn.config.num_key_value_heads
        self.head_dim = original_attn.config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        # Pure Sylvester-Hadamard orthogonal matrix construction (guarantees 100% unique orthogonal roles for all N up to head_dim)
        H = torch.tensor([[1.0]])
        target_dim = max(chunk_size, self.head_dim)
        while H.shape[0] < target_dim:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        roles = H[:chunk_size, :self.head_dim].clone()
        self.register_buffer("roles", roles)

        self.temp_scale = nn.Parameter(torch.tensor(1.0))
        if use_turboquant:
            self.tq = TurboQuant(dim=self.head_dim, bits=4)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        B, L = hidden_states.shape[:-1]
        N = self.chunk_size

        q = self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)

        if self.use_turboquant:
            k_q, k_s = self.tq.quantize(k)
            v_q, v_s = self.tq.quantize(v)
            k = self.tq.dequantize(k_q, k_s)
            v = self.tq.dequantize(v_q, v_s)

        C = L // N
        scale = math.sqrt(self.head_dim) * torch.clamp(self.temp_scale, min=0.8, max=2.0)

        # 1. Local intra-chunk causal attention scores
        scores_local = torch.matmul(q, k.transpose(-2, -1)) / scale
        q_idx = torch.arange(L, device=hidden_states.device).unsqueeze(1)
        j_idx = torch.arange(L, device=hidden_states.device).unsqueeze(0)
        same_chunk = (q_idx // N) == (j_idx // N)
        causal_mask = (j_idx <= q_idx)
        mask_local = same_chunk & causal_mask
        scores_local = scores_local.masked_fill(~mask_local.unsqueeze(0).unsqueeze(0), float("-inf"))

        if C == 0:
            attn_weights = F.softmax(scores_local, dim=-1)
            out = torch.matmul(attn_weights, v).transpose(1, 2).reshape(B, L, -1)
            return self.o_proj(out), None

        # 2. Strictly past completed concept bundles (c < q_idx // N)
        valid_len = C * N
        k_trim = k[:, :, :valid_len, :].view(B, self.num_heads, C, N, self.head_dim)
        v_trim = v[:, :, :valid_len, :].view(B, self.num_heads, C, N, self.head_dim)

        # Adaptive Centroid Divisor:
        # Preserves exact sqrt(N) for N <= 16 (N=4, 8, 16).
        # Scales as N / 4.0 for N > 16 (e.g. N=32 -> 8, N=64 -> 16) to prevent centroid logits from drowning out local tokens.
        divisor = max(math.sqrt(N), N / 4.0)

        k_concept = torch.sum(k_trim, dim=3) / divisor
        v_concept = torch.sum(v_trim, dim=3) / divisor

        scores_concept = torch.matmul(q, k_concept.transpose(-2, -1)) / scale
        c_idx = torch.arange(C, device=hidden_states.device).unsqueeze(0)
        mask_concept = (c_idx < (q_idx // N))
        scores_concept = scores_concept.masked_fill(~mask_concept.unsqueeze(0).unsqueeze(0), float("-inf"))

        # 3. Unified softmax
        all_scores = torch.cat([scores_concept, scores_local], dim=-1)
        attn_weights = F.softmax(all_scores, dim=-1)

        attn_c = attn_weights[:, :, :, :C]
        attn_l = attn_weights[:, :, :, C:]
        out = torch.matmul(attn_c, v_concept) + torch.matmul(attn_l, v)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out), None

# -----------------------------------------------------------------------------
# 4. MoE FFN Definition
# -----------------------------------------------------------------------------
class PreservedMoEFFN(nn.Module):
    def __init__(self, original_mlp):
        super().__init__()
        self.expert0 = original_mlp
        d_model = original_mlp.config.hidden_size
        d_ff = original_mlp.config.intermediate_size

        self.expert1_gate = nn.Linear(d_model, d_ff, bias=False)
        self.expert1_up = nn.Linear(d_model, d_ff, bias=False)
        self.expert1_down = nn.Linear(d_ff, d_model, bias=False)

        self.expert1_gate.weight.data.copy_(original_mlp.gate_proj.weight.data)
        self.expert1_up.weight.data.copy_(original_mlp.up_proj.weight.data)
        self.expert1_down.weight.data.copy_(original_mlp.down_proj.weight.data)

        self.router = nn.Linear(d_model, 2, bias=True)
        nn.init.zeros_(self.router.weight)
        self.router.bias.data = torch.tensor([5.0, 0.0])

    def forward(self, x):
        B, L, D = x.shape
        x_flat = x.view(-1, D)
        gates = F.softmax(self.router(x_flat), dim=-1)

        out0 = self.expert0(x_flat)
        h_gate1 = F.silu(self.expert1_gate(x_flat))
        h_up1 = self.expert1_up(x_flat)
        out1 = self.expert1_down(h_gate1 * h_up1)

        out_flat = gates[:, 0:1] * out0 + gates[:, 1:2] * out1
        return out_flat.view(B, L, D)

# -----------------------------------------------------------------------------
# 5. Full CBA MoE Model
# -----------------------------------------------------------------------------
class SmolLMCBAMoEMTPModel(nn.Module):
    def __init__(self, hf_model, cba_start_layer=20, cba_end_layer=None, chunk_size=16, use_turboquant=False):
        super().__init__()
        self.config = hf_model.config
        self.embed_tokens = hf_model.model.embed_tokens
        self.rotary_emb = hf_model.model.rotary_emb
        self.norm = hf_model.model.norm
        self.cba_start_layer = int(cba_start_layer)
        self.cba_end_layer = int(cba_end_layer) if cba_end_layer is not None else len(hf_model.model.layers) - 1
        self.chunk_size = chunk_size
        self.use_turboquant = use_turboquant

        self.layers = hf_model.model.layers
        for i in range(self.cba_start_layer, self.cba_end_layer + 1):
            self.layers[i].self_attn = PreservedCBALayer(self.layers[i].self_attn, chunk_size=chunk_size, use_turboquant=use_turboquant)
            self.layers[i].mlp = PreservedMoEFFN(self.layers[i].mlp)

        self.lm_head = hf_model.lm_head

    def forward_hidden(self, input_ids):
        B, L = input_ids.shape
        h = self.embed_tokens(input_ids)
        pos_ids = torch.arange(L, device=input_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)

        for layer in self.layers:
            normed = layer.input_layernorm(h)
            attn_out, _ = layer.self_attn(normed, position_embeddings=pos_emb)
            h = h + attn_out
            normed_post = layer.post_attention_layernorm(h)
            h = h + layer.mlp(normed_post)

        return self.norm(h)

# -----------------------------------------------------------------------------
# 6. Model Loading Helpers
# -----------------------------------------------------------------------------
def load_base_wnn_model(tokenizer):
    ckpt_path = "/home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/smollm2_135m_base_wnn.pt"
    raw_hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    # Convert all layers to ScaledIntegerLinear
    for layer in raw_hf.model.layers:
        layer.mlp.gate_proj = ScaledIntegerLinear(layer.mlp.gate_proj, bits=8)
        layer.mlp.up_proj = ScaledIntegerLinear(layer.mlp.up_proj, bits=8)
        layer.mlp.down_proj = ScaledIntegerLinear(layer.mlp.down_proj, bits=8)
        layer.self_attn.q_proj = ScaledIntegerLinear(layer.self_attn.q_proj, bits=8)
        layer.self_attn.k_proj = ScaledIntegerLinear(layer.self_attn.k_proj, bits=8)
        layer.self_attn.v_proj = ScaledIntegerLinear(layer.self_attn.v_proj, bits=8)
        layer.self_attn.o_proj = ScaledIntegerLinear(layer.self_attn.o_proj, bits=8)
    raw_hf.lm_head = ScaledIntegerLinear(raw_hf.lm_head, bits=8)
    
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_hf.load_state_dict(ckpt["state_dict"])
    raw_hf.eval()
    return raw_hf

def load_cba_wnn_model(tokenizer, use_turboquant=False):
    # Load CBA architecture
    cba_start_layer = 20
    chunk_size = 16
    raw_hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = SmolLMCBAMoEMTPModel(raw_hf, cba_start_layer=cba_start_layer, chunk_size=chunk_size, use_turboquant=use_turboquant)

    num_layers = len(model.layers)
    for i in range(cba_start_layer):
        l = model.layers[i]
        l.mlp.gate_proj = ScaledIntegerLinear(l.mlp.gate_proj, bits=8)
        l.mlp.up_proj = ScaledIntegerLinear(l.mlp.up_proj, bits=8)
        l.mlp.down_proj = ScaledIntegerLinear(l.mlp.down_proj, bits=8)
        l.self_attn.q_proj = ScaledIntegerLinear(l.self_attn.q_proj, bits=8)
        l.self_attn.k_proj = ScaledIntegerLinear(l.self_attn.k_proj, bits=8)
        l.self_attn.v_proj = ScaledIntegerLinear(l.self_attn.v_proj, bits=8)
        l.self_attn.o_proj = ScaledIntegerLinear(l.self_attn.o_proj, bits=8)

    for i in range(cba_start_layer, num_layers):
        l = model.layers[i]
        l.self_attn.q_proj = ScaledIntegerLinear(l.self_attn.q_proj, bits=8)
        l.self_attn.k_proj = ScaledIntegerLinear(l.self_attn.k_proj, bits=8)
        l.self_attn.v_proj = ScaledIntegerLinear(l.self_attn.v_proj, bits=8)
        l.self_attn.o_proj = ScaledIntegerLinear(l.self_attn.o_proj, bits=8)
        l.mlp.expert0.gate_proj = ScaledIntegerLinear(l.mlp.expert0.gate_proj, bits=8)
        l.mlp.expert0.up_proj = ScaledIntegerLinear(l.mlp.expert0.up_proj, bits=8)
        l.mlp.expert0.down_proj = ScaledIntegerLinear(l.mlp.expert0.down_proj, bits=8)
        l.mlp.expert1_gate = ScaledIntegerLinear(l.mlp.expert1_gate, bits=8)
        l.mlp.expert1_up = ScaledIntegerLinear(l.mlp.expert1_up, bits=8)
        l.mlp.expert1_down = ScaledIntegerLinear(l.mlp.expert1_down, bits=8)

    model.lm_head = ScaledIntegerLinear(model.lm_head, bits=8)

    wnn_ckpt_path = "/home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/smollm2-135m_cba_model_N16_depth_20_to_29_wnn.pt"
    ckpt = torch.load(wnn_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    return model

# -----------------------------------------------------------------------------
# 7. Code Generation & Execution
# -----------------------------------------------------------------------------
STOP_WORDS = ["\ndef ", "\nclass ", "\nif __name__", "<|endoftext|>"]

def generate_code_base(model, tokenizer, prompt, max_new_tokens=48):
    prompt_cued = prompt if prompt.endswith("    ") else (prompt + "    ")
    inputs = tokenizer(prompt_cued, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    raw_gen = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    full_body = "    " + raw_gen
    return clean_completion(full_body)

def generate_code_cba(model, tokenizer, prompt, max_new_tokens=48):
    prompt_cued = prompt if prompt.endswith("    ") else (prompt + "    ")
    inputs = tokenizer(prompt_cued, return_tensors="pt")
    input_ids = inputs["input_ids"]
    curr = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            h = model.forward_hidden(curr)
            logits = model.lm_head(h[:, -1:, :])
            next_tok = logits.argmax(dim=-1)
            curr = torch.cat([curr, next_tok], dim=1)
            if next_tok.item() == tokenizer.eos_token_id:
                break
            gen_partial = tokenizer.decode(curr[0][input_ids.shape[1]:], skip_special_tokens=True)
            if any(sw in gen_partial for sw in STOP_WORDS):
                break

    raw_gen = tokenizer.decode(curr[0][input_ids.shape[1]:], skip_special_tokens=True)
    full_body = "    " + raw_gen
    return clean_completion(full_body)

def clean_completion(completion: str) -> str:
    # Truncate at stop words
    for sw in STOP_WORDS:
        if sw in completion:
            completion = completion[:completion.index(sw)]
    
    # Strip any trailing docstrings or unindented statements
    lines = completion.split("\n")
    cleaned = []
    for line in lines:
        if line.strip() and not line.startswith(" ") and not line.startswith("\t"):
            break
        cleaned.append(line)
    return "\n".join(cleaned)

def _eval_worker(q, full_code, test, entry_point):
    try:
        scope = {}
        exec(full_code, scope)
        exec(test, scope)
        scope['check'](scope[entry_point])
        q.put(('PASSED', 'Success'))
    except AssertionError as e:
        q.put(('ASSERTION_ERROR', str(e)[:120]))
    except SyntaxError as e:
        q.put(('SYNTAX_ERROR', f"{type(e).__name__}: {str(e)[:100]}"))
    except Exception as e:
        q.put(('RUNTIME_ERROR', f"{type(e).__name__}: {str(e)[:100]}"))

def evaluate_completion(prompt, completion, test, entry_point, timeout=3.0) -> Tuple[bool, str, str]:
    full_code = prompt + "\n" + completion
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_eval_worker, args=(q, full_code, test, entry_point))
    p.start()
    p.join(timeout=timeout)
    if p.is_alive():
        p.kill()
        p.join()
        return False, 'TIMEOUT', 'Execution exceeded timeout'
    if not q.empty():
        status, details = q.get()
        return (status == 'PASSED'), status, details
    return False, 'NO_RESULT', 'Process terminated without result'

# -----------------------------------------------------------------------------
# 8. Main Benchmark Runner
# -----------------------------------------------------------------------------
def run_benchmark(num_samples=None, test_turboquant=False, output_json=None):
    print("=" * 80)
    print("HUMANEVAL BENCHMARK: BASE WNN vs CBA-MoE WNN (SmolLM2-135M)")
    print("=" * 80)
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    ds = load_dataset('openai/openai_humaneval', split='test')
    total_tasks = len(ds) if num_samples is None else min(num_samples, len(ds))
    tasks = [ds[i] for i in range(total_tasks)]
    print(f"Total problems to evaluate: {total_tasks} / {len(ds)}")

    print("\n[Phase 1] Loading Models...")
    print("  • Loading Base Model (WNN INT8)...")
    base_model = load_base_wnn_model(tokenizer)
    print("  ✓ Base WNN Model loaded!")

    print("  • Loading Newly Trained CBA-MoE Model (WNN INT8, N=16, Layers 20-29)...")
    cba_model = load_cba_wnn_model(tokenizer, use_turboquant=False)
    print("  ✓ CBA WNN Model loaded!")

    cba_tq_model = None
    if test_turboquant:
        print("  • Loading CBA-MoE Model with TurboQuant (4-bit Polar KV Quantization)...")
        cba_tq_model = load_cba_wnn_model(tokenizer, use_turboquant=True)
        print("  ✓ CBA + TurboQuant Model loaded!")

    results = {
        "base_wnn": {"passed": 0, "syntax_err": 0, "assert_err": 0, "runtime_err": 0, "timeout": 0, "details": []},
        "cba_wnn": {"passed": 0, "syntax_err": 0, "assert_err": 0, "runtime_err": 0, "timeout": 0, "details": []},
    }
    if test_turboquant:
        results["cba_tq_wnn"] = {"passed": 0, "syntax_err": 0, "assert_err": 0, "runtime_err": 0, "timeout": 0, "details": []}

    print("\n[Phase 2] Evaluating HumanEval Tasks...")
    t_start = time.perf_counter()

    for idx, item in enumerate(tasks):
        task_id = item["task_id"]
        entry_point = item["entry_point"]
        prompt = item["prompt"]
        test = item["test"]

        # 1. Base Model
        t0 = time.perf_counter()
        comp_base = generate_code_base(base_model, tokenizer, prompt)
        time_base = time.perf_counter() - t0
        passed_base, status_base, detail_base = evaluate_completion(prompt, comp_base, test, entry_point)
        results["base_wnn"]["details"].append({
            "task_id": task_id, "entry_point": entry_point, "passed": passed_base,
            "status": status_base, "time": time_base, "completion": comp_base[:200]
        })
        if passed_base:
            results["base_wnn"]["passed"] += 1
        elif status_base == "SYNTAX_ERROR":
            results["base_wnn"]["syntax_err"] += 1
        elif status_base == "ASSERTION_ERROR":
            results["base_wnn"]["assert_err"] += 1
        elif status_base == "TIMEOUT":
            results["base_wnn"]["timeout"] += 1
        else:
            results["base_wnn"]["runtime_err"] += 1

        # 2. CBA Model
        t0 = time.perf_counter()
        comp_cba = generate_code_cba(cba_model, tokenizer, prompt)
        time_cba = time.perf_counter() - t0
        passed_cba, status_cba, detail_cba = evaluate_completion(prompt, comp_cba, test, entry_point)
        results["cba_wnn"]["details"].append({
            "task_id": task_id, "entry_point": entry_point, "passed": passed_cba,
            "status": status_cba, "time": time_cba, "completion": comp_cba[:200]
        })
        if passed_cba:
            results["cba_wnn"]["passed"] += 1
        elif status_cba == "SYNTAX_ERROR":
            results["cba_wnn"]["syntax_err"] += 1
        elif status_cba == "ASSERTION_ERROR":
            results["cba_wnn"]["assert_err"] += 1
        elif status_cba == "TIMEOUT":
            results["cba_wnn"]["timeout"] += 1
        else:
            results["cba_wnn"]["runtime_err"] += 1

        # 3. CBA + TurboQuant (if enabled)
        if test_turboquant:
            t0 = time.perf_counter()
            comp_tq = generate_code_cba(cba_tq_model, tokenizer, prompt)
            time_tq = time.perf_counter() - t0
            passed_tq, status_tq, detail_tq = evaluate_completion(prompt, comp_tq, test, entry_point)
            results["cba_tq_wnn"]["details"].append({
                "task_id": task_id, "entry_point": entry_point, "passed": passed_tq,
                "status": status_tq, "time": time_tq, "completion": comp_tq[:200]
            })
            if passed_tq:
                results["cba_tq_wnn"]["passed"] += 1
            elif status_tq == "SYNTAX_ERROR":
                results["cba_tq_wnn"]["syntax_err"] += 1
            elif status_tq == "ASSERTION_ERROR":
                results["cba_tq_wnn"]["assert_err"] += 1
            elif status_tq == "TIMEOUT":
                results["cba_tq_wnn"]["timeout"] += 1
            else:
                results["cba_tq_wnn"]["runtime_err"] += 1

        tq_str = f" | TQ: {'PASS' if results.get('cba_tq_wnn', {}).get('details', [{}])[-1].get('passed', False) else 'FAIL'}" if test_turboquant else ""
        print(f"[{idx+1:03d}/{total_tasks:03d}] {task_id:<12} ({entry_point:<20}) -> Base: {'✓ PASS' if passed_base else '✗ ' + status_base:<16} | CBA: {'✓ PASS' if passed_cba else '✗ ' + status_cba:<16}{tq_str}", flush=True)

    elapsed_total = time.perf_counter() - t_start
    print("\n" + "=" * 80)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"Total Problems: {total_tasks}")
    print(f"Total Time:     {elapsed_total:.1f}s ({elapsed_total/total_tasks:.2f}s per task)")
    print("-" * 80)
    for model_key, label in [("base_wnn", "SmolLM2-135M Base WNN (INT8)"),
                             ("cba_wnn", "SmolLM2-135M CBA-MoE WNN (INT8)"),
                             ("cba_tq_wnn", "SmolLM2-135M CBA-MoE + TurboQuant WNN")]:
        if model_key not in results:
            continue
        p = results[model_key]["passed"]
        rate = (p / total_tasks) * 100.0
        syn = results[model_key]["syntax_err"]
        ast_err = results[model_key]["assert_err"]
        rt_err = results[model_key]["runtime_err"]
        to_err = results[model_key]["timeout"]
        print(f"{label:<42}: Pass@1 = {p}/{total_tasks} ({rate:.2f}%) [SyntaxErr: {syn}, AssertErr: {ast_err}, RuntimeErr: {rt_err}, Timeout: {to_err}]")
    print("=" * 80)

    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        summary_payload = {
            "total_tasks": total_tasks,
            "elapsed_seconds": elapsed_total,
            "results": {
                k: {
                    "passed": v["passed"],
                    "pass_rate": v["passed"] / total_tasks,
                    "syntax_err": v["syntax_err"],
                    "assert_err": v["assert_err"],
                    "runtime_err": v["runtime_err"],
                    "timeout": v["timeout"]
                } for k, v in results.items()
            },
            "detailed_samples": {
                k: v["details"][:10] for k, v in results.items()
            }
        }
        with open(output_json, "w") as f:
            json.dump(summary_payload, f, indent=2)
        print(f"✓ Summary written to {output_json}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples to evaluate (default: all 164)")
    parser.add_argument("--turboquant", action="store_true", help="Also evaluate CBA with TurboQuant 4-bit KV")
    parser.add_argument("--output", type=str, default="/home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/metadata/humaneval_wnn_results.json")
    args = parser.parse_args()

    run_benchmark(num_samples=args.num_samples, test_turboquant=args.turboquant, output_json=args.output)
