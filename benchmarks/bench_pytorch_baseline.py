import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import warnings
warnings.filterwarnings("ignore")

import time
import traceback
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "HuggingFaceTB/SmolLM2-135M"
print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None", flush=True)

tok = AutoTokenizer.from_pretrained(model_id)
prompts = ["def binary_search(arr, target):", "The capital of France is"]

def bench_model(label, m, dev):
    inp_warm = tok("Hello", return_tensors="pt").to(dev)
    with torch.no_grad():
        _ = m.generate(**inp_warm, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id)
    for p in prompts:
        inp = tok(p, return_tensors="pt").to(dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = m.generate(**inp, max_new_tokens=100, do_sample=False, pad_token_id=tok.eos_token_id)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_toks = out.shape[1] - inp["input_ids"].shape[1]
        text = tok.decode(out[0], skip_special_tokens=True)
        print(f"\n=== {label} | {gen_toks} tok in {dt:.3f}s ({gen_toks/dt:.2f} tok/s) ===", flush=True)
        print(text[:300], flush=True)

try:
    print("Loading CPU FP32...", flush=True)
    m_cpu = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to("cpu").eval()
    bench_model("PyTorch CPU FP32", m_cpu, "cpu")
except Exception:
    traceback.print_exc()

try:
    print("\nQuantizing CPU Dynamic INT8...", flush=True)
    m_int8 = torch.ao.quantization.quantize_dynamic(m_cpu, {torch.nn.Linear}, dtype=torch.qint8)
    bench_model("PyTorch CPU Dynamic INT8", m_int8, "cpu")
    del m_int8
except Exception:
    traceback.print_exc()

if "m_cpu" in locals():
    del m_cpu

if torch.cuda.is_available():
    try:
        print("\nLoading CUDA FP16...", flush=True)
        m_gpu = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
        bench_model("PyTorch GPU FP16 (CUDA)", m_gpu, "cuda")
        del m_gpu
    except Exception:
        traceback.print_exc()
