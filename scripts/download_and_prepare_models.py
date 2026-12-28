"""
Download HuggingFace Models & Export WNN1 Binaries for Local Testing
===================================================================
Allows external users to download the base HuggingFace models
(SmolLM-135M, SmolLM2-135M, SmolLM3-3B, Qwen2.5-Coder-7B-Instruct)
and export WNN1 int8 weights + tokenizer.bin for C/Vulkan inference.
"""

import argparse
import struct
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REGISTRY = {
    "smollm-135m": "HuggingFaceTB/SmolLM-135M",
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "smollm3-3b": "HuggingFaceTB/SmolLM3-3B",
    "qwen2.5-coder-7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
}


def quantize_row_int8(w: torch.Tensor):
    w_f = w.detach().float()
    scale = (w_f.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
    w_int = (w_f / scale).round().clamp(-127, 127).to(torch.int8)
    return w_int.cpu().numpy(), scale.squeeze(1).cpu().numpy()


def export_tokenizer(tok, out_path: Path):
    vocab_size = tok.vocab_size
    pieces = [tok.decode([i]).encode("utf-8") for i in range(vocab_size)]
    max_len = max((len(p) for p in pieces), default=0)
    with open(out_path, "wb") as f:
        f.write(struct.pack("iiii", max_len, vocab_size, tok.eos_token_id or 0, tok.bos_token_id or 0))
        for p in pieces:
            f.write(struct.pack("i", len(p)))
            f.write(p)
    print(f"  ✓ Exported tokenizer: {out_path} ({vocab_size} tokens)")


def export_wnn1_binary(model, out_path: Path, max_seq_len: int = 2048):
    cfg = model.config
    dim = cfg.hidden_size
    hidden_dim = cfg.intermediate_size
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv_heads = getattr(cfg, "num_key_value_heads", n_heads)
    vocab_size = cfg.vocab_size

    with open(out_path, "wb") as f:
        f.write(b"WNN1")
        f.write(struct.pack("iiiiiii", dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len))
        f.write(model.model.embed_tokens.weight.data.float().cpu().numpy().tobytes())

        for layer in model.model.layers:
            f.write(layer.input_layernorm.weight.data.float().cpu().numpy().tobytes())
            for proj in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj]:
                w_int, alpha = quantize_row_int8(proj.weight)
                f.write(w_int.tobytes())
                f.write(alpha.tobytes())
            f.write(layer.post_attention_layernorm.weight.data.float().cpu().numpy().tobytes())
            for proj in [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]:
                w_int, alpha = quantize_row_int8(proj.weight)
                f.write(w_int.tobytes())
                f.write(alpha.tobytes())

        f.write(model.model.norm.weight.data.float().cpu().numpy().tobytes())
        w_int, alpha = quantize_row_int8(model.lm_head.weight)
        f.write(w_int.tobytes())
        f.write(alpha.tobytes())

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  ✓ Exported WNN1 binary: {out_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Download base HF models and export WNN1 binaries.")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()) + ["all"], default="smollm2-135m")
    parser.add_argument("--out-dir", type=Path, default=Path("weights"))
    parser.add_argument("--download-only", action="store_true", help="Only cache HF weights without exporting .bin")
    args = parser.parse_args()

    targets = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for key in targets:
        hf_id = MODEL_REGISTRY[key]
        print(f"\n==> Downloading {hf_id}...")
        tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).eval()
        if not args.download_only:
            export_tokenizer(tok, args.out_dir / f"{key}_tokenizer.bin")
            export_wnn1_binary(model, args.out_dir / f"{key}_wnn.bin")


if __name__ == "__main__":
    main()
