# From Continuous Foundation Models to Integer-Routed Architectures

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25717382.svg)](https://doi.org/10.5281/zenodo.25717382)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, benchmarks, and paper for:
> **From Continuous Foundation Models to Integer-Routed Architectures: Multiplication-Free Quantization, Concept-Bundle Attention, and Fused C/Vulkan Execution**  
> *Ankur Pawar — Independent Researcher, Indore, India (`ankur.pawar97@gmail.com`)*

- **Read the Paper:** [`paper/paper.pdf`](paper/paper.pdf) | [`paper/paper.md`](paper/paper.md) | [`paper/paper.tex`](paper/paper.tex)
- **License:** [MIT License](LICENSE)

---

## Repository Structure

```text
├── paper/
│   ├── paper.pdf             # Compiled 6-page paper
│   ├── paper.md              # Full paper (Markdown + Mermaid diagrams + LaTeX math)
│   ├── paper.tex             # Publication-ready LaTeX source
│   └── figures/              # Empirical charts and dashboards
├── scripts/
│   └── download_and_prepare_models.py  # Download HF models & export WNN1 binaries
├── src/
│   ├── core/                 # Hamilton quota wiring, ScaledIntegerLinear, CBA, Diffusion, SSM, exporters
│   └── c_vulkan/             # Standalone C AVX2 & Vulkan SPIR-V inference engines
├── training/                 # CBA + MTP post-training scripts & Colab notebook
├── benchmarks/
│   ├── *.py, *.c             # PyTorch, C FP16, Diffusion, Sensitivity, & Small-Model benchmarks
│   └── results/              # Verified JSON benchmark outputs
└── docs/                     # Detailed engineering & empirical reports
```

---

## 1. Environment Setup

```bash
git clone https://github.com/AnkurPawar97/integer-routed-foundation-models.git
cd integer-routed-foundation-models

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Optional: self-contained C/C++ compiler (no sudo/Visual Studio required)
pip install ziglang
```

---

## 2. Download Models & Export `WNN1` Binaries

Use the helper script to download base Hugging Face models (`smollm2-135m`, `smollm-135m`, `smollm3-3b`, `qwen2.5-coder-7b`) and export `int8` + 1D `alpha` `WNN1` binaries + `tokenizer.bin`:

```bash
python scripts/download_and_prepare_models.py --model smollm2-135m --out-dir weights
# Also supports: --model smollm-135m | smollm3-3b | qwen2.5-coder-7b | all
```

For mixed-precision 4-bit/8-bit SmolLM-135M export (`5.7x` compression, `94.9 MB`):

```bash
python src/core/export_and_preserve_wnn_weights.py
python src/core/export_wnn_to_binary.py
```

---

## 3. Reproducing the Experiments

### Experiment A: PyTorch (FP32 / Dynamic INT8) vs. Compiled C (FP16) vs. WNN (C AVX2 & Vulkan)

1. **PyTorch Baseline (`SmolLM2-135M` CPU FP32, CPU Dynamic INT8, CUDA FP16):**
   ```bash
   python benchmarks/bench_pytorch_baseline.py
   ```

2. **Compiled C `FP16` Continuous Baseline (AVX2 + F16C + FMA):**
   ```bash
   python benchmarks/export_smollm2_fp16_for_c.py
   # Compile using gcc or ziglang:
   python -m ziglang cc -O3 -mavx2 -mfma -mf16c -ffast-math benchmarks/bench_c_fp16_vs_int8.c -o bench_c_fp16.exe
   ./bench_c_fp16.exe "%TEMP%/smollm2_135m_fp16.bin" weights/smollm2-135m_tokenizer.bin
   ```

3. **Pure C AVX2 WNN Inference (`N=1`):**
   ```bash
   gcc -O3 -march=native -ffast-math -fopenmp src/c_vulkan/smollm_turboquant_wnn_cli.c -lm -o smollm2_wnn_cli
   ./smollm2_wnn_cli -m weights/smollm2-135m_wnn.bin -t weights/smollm2-135m_tokenizer.bin -n 100 -p "The capital of France is"
   ```
   *(For `SmolLM3-3B`, compile `src/c_vulkan/smollm3_turboquant_wnn_cli.c` and pass `-r 1.15` repetition penalty.)*

4. **Vulkan GPU WNN Inference:**
   Compile `src/c_vulkan/smollm2_wnn_gpu.c` (or `smollm3_wnn_gpu.c` / `qwen_wnn_windows_gpu.c`) linking Vulkan (`-lvulkan` on Linux or dynamic `vulkan-1.dll` on Windows) and run:
   ```bash
   ./smollm2_wnn_gpu --gpu 0 -m weights/smollm2-135m_wnn.bin -t weights/smollm2-135m_tokenizer.bin --no-cba -n 100 -p "The capital of France is"
   ```

---

### Experiment B: Concept-Bundle Attention (CBA) & Post-Training

1. **CBA KV-Cache Compression & Multi-Token Unbinding Microbenchmark:**
   ```bash
   python src/core/concept_bundle_attention_wnn.py
   ```
   Evaluates chunk sizes `N = 1, 2, 4, 8` and reports KV-cache compression (`1x` to `8x`) and throughput.

2. **CBA Post-Training / Calibration (Required for `N > 1`):**
   ```bash
   # SmolLM2 CBA + MTP post-training
   python training/convert_and_train_smollm_cba_mtp.py

   # SmolLM3-3B CBA + MTP training & WNN1 export (recommended on T4/H100 GPU or Colab)
   python training/train_smollm3_cba_mtp.py
   ```
   Interactive Colab notebook: [`training/Train_SmolLM3_3B_CBA_MTP_with_Concept.ipynb`](training/Train_SmolLM3_3B_CBA_MTP_with_Concept.ipynb).

---

### Experiment C: Diffusion Model Conversion (DiT & U-Net)

```bash
python benchmarks/benchmark_diffusion_wnn_conversion.py
```
Compares Base FP32 DiT (`28.19 MB`) vs. 8-bit WNN-DiT (`7.27 MB`, `47.68 dB` PSNR), 2-bit TurboQuant-DiT (`2.11 MB`), CBA-WNN-DiT (`N=4`), and WNN U-Net (`62.03 dB` PSNR).

---

### Experiment D: Small Custom-Trained Model & 1D $\alpha_j$ Calibration

1. **Local MNIST Training + Hamilton Quota Discretization + KL Calibration:**
   ```bash
   python benchmarks/train_small_wnn_demo.py
   ```
   Trains a `784 -> 128 -> 10` teacher, evaluates zero-shot 8-bit/4-bit `ScaledIntLinear`, converts to pure discrete `wiring`/`assign` (`fan_in=64`), and runs 3-epoch 1D $\alpha_j$ KL calibration (`61.67%` $\to$ `89.87%`).

2. **Layer-wise 4-bit vs. 8-bit Sensitivity Profiler:**
   ```bash
   python benchmarks/layerwise_4bit_8bit_sensitivity_profiler.py
   ```

---

## Citation

```bibtex
@article{pawar2026integer,
  title={From Continuous Foundation Models to Integer-Routed Architectures: Multiplication-Free Quantization, Concept-Bundle Attention, and Fused C/Vulkan Execution},
  author={Pawar, Ankur},
  institution={Independent Researcher, Indore, India},
  year={2026}
}
```
