import os
import struct
import tempfile
import torch
from transformers import AutoModelForCausalLM

out_path = os.path.join(tempfile.gettempdir(), "smollm2_135m_fp16.bin")
print(f"Exporting HuggingFaceTB/SmolLM2-135M FP16 weights to {out_path}...")
m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.float32).eval()
cfg = m.config

with open(out_path, "wb") as f:
    f.write(struct.pack(
        "iiiiiii",
        cfg.hidden_size,          # 576
        cfg.intermediate_size,    # 1536
        cfg.num_hidden_layers,    # 30
        cfg.num_attention_heads,  # 9
        cfg.num_key_value_heads,  # 3
        cfg.vocab_size,           # 49152
        2048
    ))
    # Embeddings in float32 for fast lookup
    f.write(m.model.embed_tokens.weight.data.float().numpy().tobytes())
    for layer in m.model.layers:
        f.write(layer.input_layernorm.weight.data.float().numpy().tobytes())
        for proj in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj]:
            f.write(proj.weight.data.half().numpy().tobytes())
        f.write(layer.post_attention_layernorm.weight.data.float().numpy().tobytes())
        for proj in [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]:
            f.write(proj.weight.data.half().numpy().tobytes())
    f.write(m.model.norm.weight.data.float().numpy().tobytes())
    # Tied lm_head in fp16
    f.write(m.lm_head.weight.data.half().numpy().tobytes())

print(f"Done! Size: {os.path.getsize(out_path) / (1024*1024):.2f} MB")
