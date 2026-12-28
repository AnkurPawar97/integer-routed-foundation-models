"""
Comprehensive Benchmark: Full Weightless SmolLM and Hybrid Samba WNN
=====================================================================
Evaluates:
  1. Continuous SmolLM-135M Baseline (Dense float GEMM)
  2. Partial WNN SmolLM-135M (5 layers fully converted: Attn + FFN)
  3. Intermediate WNN SmolLM-135M (15 layers fully converted: Attn + FFN)
  4. Full WNN SmolLM-135M (All 30 layers + LM Head fully converted, strictly 0 GEMMs)
  5. Full Hybrid Samba WNN LM (Alternating Mamba SSM + Attention, strictly 0 GEMMs)

Metrics Computed:
  - Perplexity (PPL) on SmolLM training dataset slice (Cosmopedia v2)
  - Cross-Entropy Loss
  - Next-Token Top-1 Accuracy (%)
  - Next-Token Top-5 Accuracy (%)
  - Generation Throughput (tokens/second) and Latency (ms/token)
  - Parameter Reduction & Stored Float Memory Elimination
  - Generated Text Qualitative Samples
"""

import sys  # gitleaks:allow
import os
import time
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in [_ROOT, _ROOT / "core", _ROOT / "legacy_wnn", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.weightless_smollm_samba import (
    transform_smollm_to_full_wnn,
    FullWeightlessSambaLM,
    FullWeightlessDecoderLayer,
    FullWeightlessLinear
)


def load_dataset_slice(corpus_path: Path, tokenizer, max_sequences: int = 60, seq_len: int = 128) -> torch.Tensor:
    """Loads and tokenizes a slice of Cosmopedia v2 text into uniform batches."""
    print(f"Loading evaluation corpus from {corpus_path.name}...")
    text = corpus_path.read_text(encoding="utf-8")
    
    # Tokenize full text
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    total_tokens = len(encoded)
    print(f"Total tokens in slice: {total_tokens:,}")

    # Chunk into non-overlapping sequences of length seq_len
    num_chunks = min(max_sequences, total_tokens // seq_len)
    usable_tokens = num_chunks * seq_len
    tensor_batches = encoded[:usable_tokens].view(num_chunks, seq_len)
    print(f"Prepared {num_chunks} evaluation chunks of length {seq_len} ({usable_tokens:,} tokens total).")
    return tensor_batches


@torch.no_grad()
def evaluate_perplexity_and_accuracy(
    model: nn.Module,
    batches: torch.Tensor,
    device: str = "cpu"
) -> Dict[str, float]:
    """Computes Perplexity, Cross-Entropy Loss, and Top-1/Top-5 next-token accuracy."""
    model.eval()
    total_loss = 0.0
    total_correct_top1 = 0
    total_correct_top5 = 0
    total_tokens = 0

    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    for i in range(batches.size(0)):
        seq = batches[i:i+1].to(device)
        inputs = seq[:, :-1]
        targets = seq[:, 1:].contiguous().view(-1)

        # Forward pass
        if hasattr(model, "model") and hasattr(model, "lm_head"):
            # Hugging Face style model
            outputs = model(inputs)
            logits = outputs.logits
        else:
            # Custom Samba model
            logits = model(inputs)

        flat_logits = logits.view(-1, logits.size(-1)).float()

        loss = loss_fn(flat_logits, targets)
        total_loss += loss.item()

        # Top-1 accuracy
        preds_top1 = flat_logits.argmax(dim=-1)
        total_correct_top1 += (preds_top1 == targets).sum().item()

        # Top-5 accuracy
        top5 = flat_logits.topk(5, dim=-1).indices
        total_correct_top5 += (top5 == targets.unsqueeze(-1)).any(dim=-1).sum().item()

        total_tokens += targets.size(0)

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(min(avg_loss, 20.0))  # cap to prevent overflow
    top1_acc = (total_correct_top1 / total_tokens) * 100.0
    top5_acc = (total_correct_top5 / total_tokens) * 100.0

    return {
        "loss": avg_loss,
        "perplexity": perplexity,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "tokens_evaluated": total_tokens
    }


@torch.no_grad()
def benchmark_generation(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    gen_tokens: int = 30,
    device: str = "cpu"
) -> Dict[str, Any]:
    """Measures generation speed (tokens/sec) and generates sample completions."""
    model.eval()
    completions = []
    total_generated = 0
    total_time = 0.0

    for prompt in prompts:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        curr_ids = input_ids.clone()

        t0 = time.perf_counter()
        for _ in range(gen_tokens):
            if hasattr(model, "model") and hasattr(model, "lm_head"):
                logits = model(curr_ids).logits[:, -1, :]
            else:
                logits = model(curr_ids)[:, -1, :]
            next_token = logits.argmax(dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, next_token], dim=-1)

        dt = time.perf_counter() - t0
        total_generated += gen_tokens
        total_time += dt

        decoded = tokenizer.decode(curr_ids[0], skip_special_tokens=True)
        completions.append({"prompt": prompt, "completion": decoded})

    tok_per_sec = total_generated / total_time if total_time > 0 else 0.0
    latency_ms = (total_time / total_generated) * 1000.0 if total_generated > 0 else 0.0

    return {
        "tok_per_sec": tok_per_sec,
        "latency_ms_per_token": latency_ms,
        "samples": completions
    }


def count_parameters_and_floats(model: nn.Module) -> Dict[str, Any]:
    """Analyzes stored floating-point parameters vs discrete integer routing parameters."""
    total_params = 0
    dense_float_weights = 0
    alpha_scalars = 0
    discrete_int_elements = 0

    for name, module in model.named_modules():
        if isinstance(module, FullWeightlessLinear):
            alpha_scalars += module.alpha.numel()
            discrete_int_elements += module.w_int.numel()
        elif isinstance(module, nn.Linear):
            dense_float_weights += module.weight.numel()
            if module.bias is not None:
                dense_float_weights += module.bias.numel()
        elif isinstance(module, (nn.Embedding, nn.RMSNorm, nn.LayerNorm, nn.Conv1d)):
            if hasattr(module, "weight") and module.weight is not None:
                dense_float_weights += module.weight.numel()

    total_params = dense_float_weights + alpha_scalars + discrete_int_elements
    return {
        "dense_float_weights": dense_float_weights,
        "alpha_scalars": alpha_scalars,
        "discrete_int_elements": discrete_int_elements,
        "total_elements": total_params,
        "float_memory_bytes": (dense_float_weights + alpha_scalars) * 4
    }


def main():
    print("=" * 80)
    print("WEIGHTLESS SMOLLM AND SAMBA BENCHMARK SUITE")
    print("Layer-by-Layer WNN Discretization & Hybrid State-Space Evaluation")
    print("=" * 80)

    corpus_path = _ROOT / "data_cache" / "smollm_eval_corpus.txt"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found at {corpus_path}")

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
    eval_batches = load_dataset_slice(corpus_path, tokenizer, max_sequences=40, seq_len=128)

    test_prompts = [
        "In mathematics, the fundamental theorem of calculus states that",
        "def binary_search(arr, target):",
        "The human digestive system is responsible for"
    ]

    results = {}

    # ---------------------------------------------------------------------
    # 1. Configuration A: Continuous SmolLM-135M Baseline
    # ---------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("CONFIGURATION 1: Continuous SmolLM-135M Baseline (Dense Float GEMM)")
    print("#" * 80)
    base_model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M")
    base_model.eval()

    base_params = count_parameters_and_floats(base_model)
    print(f"Base Model Dense Floats: {base_params['dense_float_weights']:,} ({base_params['float_memory_bytes'] / 1e6:.1f} MB)")

    print("Evaluating Perplexity and Accuracy on Cosmopedia v2 slice...")
    base_acc = evaluate_perplexity_and_accuracy(base_model, eval_batches)
    print(f"  • PPL: {base_acc['perplexity']:.2f} | Loss: {base_acc['loss']:.4f}")
    print(f"  • Top-1 Acc: {base_acc['top1_acc']:.2f}% | Top-5 Acc: {base_acc['top5_acc']:.2f}%")

    print("Benchmarking Generation Throughput...")
    base_gen = benchmark_generation(base_model, tokenizer, test_prompts, gen_tokens=25)
    print(f"  • Throughput: {base_gen['tok_per_sec']:.2f} tok/s | Latency: {base_gen['latency_ms_per_token']:.2f} ms/token")

    results["continuous_smollm_135m"] = {
        "params": base_params,
        "metrics": base_acc,
        "speed": {"tok_per_sec": base_gen["tok_per_sec"], "latency_ms": base_gen["latency_ms_per_token"]},
        "samples": base_gen["samples"]
    }

    # ---------------------------------------------------------------------
    # 2. Configuration B: Partial WNN SmolLM-135M (First 5 Layers Converted)
    # ---------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("CONFIGURATION 2: Partial WNN SmolLM-135M (Layers 0-4 Converted: Attn + FFN)")
    print("#" * 80)
    part5_model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M")
    part5_model.eval()
    transform_smollm_to_full_wnn(part5_model, num_layers_to_transform=5, transform_lm_head=False)

    part5_params = count_parameters_and_floats(part5_model)
    part5_acc = evaluate_perplexity_and_accuracy(part5_model, eval_batches)
    print(f"  • PPL: {part5_acc['perplexity']:.2f} | Loss: {part5_acc['loss']:.4f}")
    print(f"  • Top-1 Acc: {part5_acc['top1_acc']:.2f}% | Top-5 Acc: {part5_acc['top5_acc']:.2f}%")

    part5_gen = benchmark_generation(part5_model, tokenizer, test_prompts, gen_tokens=25)
    print(f"  • Throughput: {part5_gen['tok_per_sec']:.2f} tok/s | Latency: {part5_gen['latency_ms_per_token']:.2f} ms/token")

    results["partial_5layer_wnn_smollm"] = {
        "params": part5_params,
        "metrics": part5_acc,
        "speed": {"tok_per_sec": part5_gen["tok_per_sec"], "latency_ms": part5_gen["latency_ms_per_token"]},
        "samples": part5_gen["samples"]
    }

    # ---------------------------------------------------------------------
    # 3. Configuration C: Intermediate WNN SmolLM-135M (15 Layers Converted)
    # ---------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("CONFIGURATION 3: Intermediate WNN SmolLM-135M (Layers 0-14 Converted: Attn + FFN)")
    print("#" * 80)
    part15_model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M")
    part15_model.eval()
    transform_smollm_to_full_wnn(part15_model, num_layers_to_transform=15, transform_lm_head=False)

    part15_params = count_parameters_and_floats(part15_model)
    part15_acc = evaluate_perplexity_and_accuracy(part15_model, eval_batches)
    print(f"  • PPL: {part15_acc['perplexity']:.2f} | Loss: {part15_acc['loss']:.4f}")
    print(f"  • Top-1 Acc: {part15_acc['top1_acc']:.2f}% | Top-5 Acc: {part15_acc['top5_acc']:.2f}%")

    part15_gen = benchmark_generation(part15_model, tokenizer, test_prompts, gen_tokens=25)
    print(f"  • Throughput: {part15_gen['tok_per_sec']:.2f} tok/s | Latency: {part15_gen['latency_ms_per_token']:.2f} ms/token")

    results["intermediate_15layer_wnn_smollm"] = {
        "params": part15_params,
        "metrics": part15_acc,
        "speed": {"tok_per_sec": part15_gen["tok_per_sec"], "latency_ms": part15_gen["latency_ms_per_token"]},
        "samples": part15_gen["samples"]
    }

    # ---------------------------------------------------------------------
    # 4. Configuration D: Full WNN SmolLM-135M (All 30 Layers + LM Head Converted)
    # ---------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("CONFIGURATION 4: Full WNN SmolLM-135M (ALL 30 Layers + LM Head, 0 Float GEMMs)")
    print("#" * 80)
    full_wnn_model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M")
    full_wnn_model.eval()
    transform_smollm_to_full_wnn(full_wnn_model, num_layers_to_transform=30, transform_lm_head=True)

    full_wnn_params = count_parameters_and_floats(full_wnn_model)
    print(f"Dense Float Weights Remaining: {full_wnn_params['dense_float_weights']:,}")
    print(f"Alpha Scales (1D per neuron): {full_wnn_params['alpha_scalars']:,}")
    print(f"Discrete Integer Edges: {full_wnn_params['discrete_int_elements']:,}")

    full_wnn_acc = evaluate_perplexity_and_accuracy(full_wnn_model, eval_batches)
    print(f"  • PPL: {full_wnn_acc['perplexity']:.2f} | Loss: {full_wnn_acc['loss']:.4f}")
    print(f"  • Top-1 Acc: {full_wnn_acc['top1_acc']:.2f}% | Top-5 Acc: {full_wnn_acc['top5_acc']:.2f}%")

    full_wnn_gen = benchmark_generation(full_wnn_model, tokenizer, test_prompts, gen_tokens=25)
    print(f"  • Throughput: {full_wnn_gen['tok_per_sec']:.2f} tok/s | Latency: {full_wnn_gen['latency_ms_per_token']:.2f} ms/token")

    results["full_30layer_wnn_smollm"] = {
        "params": full_wnn_params,
        "metrics": full_wnn_acc,
        "speed": {"tok_per_sec": full_wnn_gen["tok_per_sec"], "latency_ms": full_wnn_gen["latency_ms_per_token"]},
        "samples": full_wnn_gen["samples"]
    }

    # ---------------------------------------------------------------------
    # 5. Configuration E: Hybrid Samba WNN LM (Mamba SSM + Attention, 0 GEMMs)
    # ---------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("CONFIGURATION 5: Full Hybrid Samba WNN LM (Mamba SSM + Attention, 0 Float GEMMs)")
    print("#" * 80)
    samba_base = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M")
    samba_base.eval()
    samba_model = FullWeightlessSambaLM.from_pretrained_smollm(samba_base)
    samba_model.eval()

    samba_params = count_parameters_and_floats(samba_model)
    print(f"Samba Dense Float Weights Remaining: {samba_params['dense_float_weights']:,}")
    print(f"Samba Alpha Scales: {samba_params['alpha_scalars']:,}")
    print(f"Samba Discrete Integer Edges: {samba_params['discrete_int_elements']:,}")

    samba_acc = evaluate_perplexity_and_accuracy(samba_model, eval_batches)
    print(f"  • PPL: {samba_acc['perplexity']:.2f} | Loss: {samba_acc['loss']:.4f}")
    print(f"  • Top-1 Acc: {samba_acc['top1_acc']:.2f}% | Top-5 Acc: {samba_acc['top5_acc']:.2f}%")

    samba_gen = benchmark_generation(samba_model, tokenizer, test_prompts, gen_tokens=25)
    print(f"  • Throughput: {samba_gen['tok_per_sec']:.2f} tok/s | Latency: {samba_gen['latency_ms_per_token']:.2f} ms/token")

    results["hybrid_samba_wnn_lm"] = {
        "params": samba_params,
        "metrics": samba_acc,
        "speed": {"tok_per_sec": samba_gen["tok_per_sec"], "latency_ms": samba_gen["latency_ms_per_token"]},
        "samples": samba_gen["samples"]
    }

    # ---------------------------------------------------------------------
    # Summary Table
    # ---------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("FINAL BENCHMARK COMPARISON TABLE")
    print("=" * 90)
    headers = f"{'Model Architecture':<32} | {'Dense Floats':<12} | {'PPL':<7} | {'Top-1 %':<8} | {'Top-5 %':<8} | {'tok/s':<8} | {'ms/tok':<8}"
    print(headers)
    print("-" * len(headers))

    for key, data in results.items():
        name = key.replace("_", " ").title()
        dense_fl = f"{data['params']['dense_float_weights']:,}"
        ppl = f"{data['metrics']['perplexity']:.2f}"
        top1 = f"{data['metrics']['top1_acc']:.2f}%"
        top5 = f"{data['metrics']['top5_acc']:.2f}%"
        tps = f"{data['speed']['tok_per_sec']:.1f}"
        lat = f"{data['speed']['latency_ms']:.1f}"
        print(f"{name:<32} | {dense_fl:<12} | {ppl:<7} | {top1:<8} | {top5:<8} | {tps:<8} | {lat:<8}")

    # Save results to JSON
    out_path = _ROOT / "data_cache" / "smollm_samba_wnn_benchmark_results.json"
    try:
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved empirical benchmark results to {out_path}")
    except Exception as e:
        alt_path = Path("/tmp/smollm_samba_wnn_benchmark_results.json")
        alt_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved empirical benchmark results to {alt_path} (fallback)")


if __name__ == "__main__":
    main()
