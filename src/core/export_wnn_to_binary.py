"""
Export Preserved SmolLM-135M WNN Checkpoint & Tokenizer to Raw Binary Files for C Execution
==========================================================================================
Generates:
  1. weights/smollm_135m_wnn.bin  (Fast mmap-able binary weights with int8 integer routing)
  2. weights/tokenizer.bin        (Compact vocabulary for standalone C token decoding & encoding)
"""

import sys
import struct
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

_HERE = Path(__file__).resolve().parent
_WNN_ROOT = _HERE.parent
_WEIGHTS_DIR = _WNN_ROOT / "weights"


def export_tokenizer(out_path: Path):
    print(f"\n[1/2] Exporting Tokenizer to {out_path.name}...")
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
    vocab_size = tokenizer.vocab_size

    # Build pieces list
    pieces = []
    max_len = 0
    for i in range(vocab_size):
        # decode single token
        text = tokenizer.decode([i])
        b = text.encode("utf-8")
        if len(b) > max_len:
            max_len = len(b)
        pieces.append(b)

    with open(out_path, "wb") as f:
        # Header: max_len (int32), vocab_size (int32), eos_token_id (int32), bos_token_id (int32)
        f.write(struct.pack("iiii", max_len, vocab_size, tokenizer.eos_token_id or 0, tokenizer.bos_token_id or 0))

        # For each token: len (int32), bytes
        for p in pieces:
            f.write(struct.pack("i", len(p)))
            f.write(p)

    print(f"  ✓ Saved {vocab_size} tokens to {out_path.name} ({out_path.stat().st_size / (1024*1024):.2f} MB)")


def export_weights(ckpt_path: Path, out_path: Path):
    print(f"\n[2/2] Exporting WNN Weights to {out_path.name}...")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]

    base_model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
    cfg = base_model.config

    dim = cfg.hidden_size          # 576
    hidden_dim = cfg.intermediate_size  # 1536
    n_layers = cfg.num_hidden_layers    # 30
    n_heads = cfg.num_attention_heads   # 9
    n_kv_heads = cfg.num_key_value_heads # 3
    vocab_size = cfg.vocab_size         # 49152
    max_seq_len = 2048

    with open(out_path, "wb") as f:
        # Header
        # magic: "WNN1" (4 bytes)
        f.write(b"WNN1")
        # int32: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len
        f.write(struct.pack("iiiiiii", dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len))

        # 1. Embedding table: [vocab_size, dim] float32
        embed_weight = base_model.model.embed_tokens.weight.data.float().numpy()
        f.write(embed_weight.tobytes())

        # 2. Layers (30 layers)
        for i in range(n_layers):
            # input_layernorm
            ln1 = base_model.model.layers[i].input_layernorm.weight.data.float().numpy()
            f.write(ln1.tobytes())

            # Attention: Q, K, V, O
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                w_int = state[f"model.layers.{i}.self_attn.{proj}.w_int"].numpy().astype("int8")
                alpha = state[f"model.layers.{i}.self_attn.{proj}.alpha"].float().numpy()
                f.write(w_int.tobytes())
                f.write(alpha.tobytes())

            # post_attention_layernorm
            ln2 = base_model.model.layers[i].post_attention_layernorm.weight.data.float().numpy()
            f.write(ln2.tobytes())

            # MLP: gate, up, down
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                w_int = state[f"model.layers.{i}.mlp.{proj}.w_int"].numpy().astype("int8")
                alpha = state[f"model.layers.{i}.mlp.{proj}.alpha"].float().numpy()
                f.write(w_int.tobytes())
                f.write(alpha.tobytes())

        # 3. Final norm
        final_ln = base_model.model.norm.weight.data.float().numpy()
        f.write(final_ln.tobytes())

        # 4. LM Head
        head_w_int = state["lm_head.w_int"].numpy().astype("int8")
        head_alpha = state["lm_head.alpha"].float().numpy()
        f.write(head_w_int.tobytes())
        f.write(head_alpha.tobytes())

    print(f"  ✓ Saved raw binary weights to {out_path.name} ({out_path.stat().st_size / (1024*1024):.1f} MB)")


def main():
    _WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    export_tokenizer(_WEIGHTS_DIR / "tokenizer.bin")
    ckpt_file = _WEIGHTS_DIR / "smollm_135m_full_8bit_wnn.pt"
    if not ckpt_file.exists():
        print(f"Error: {ckpt_file} not found!")
        sys.exit(1)
    export_weights(ckpt_file, _WEIGHTS_DIR / "smollm_135m_wnn.bin")
    print("\n✓ Both tokenizer.bin and smollm_135m_wnn.bin exported successfully!")


if __name__ == "__main__":
    main()
