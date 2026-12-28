# CustomNetwork Research Papers

This repository hosts a series of research papers, reproducible benchmarks, and zero-dependency C/Vulkan implementations derived from the **CustomNetwork / Mathematical Weightless Network (WNN)** study.

---

## Published / Active Papers

| # | Paper | Directory | Status |
| :-: | :--- | :--- | :--- |
| **01** | **Weightless Neural Networks for Efficient Foundation Model Inference: Integer Routing, Concept-Bundle Attention, and Fused C/Vulkan Execution** | [`papers/01_wnn_foundation_inference/`](papers/01_wnn_foundation_inference/) | Draft Complete (`paper.md`, `paper.tex`) |

---

## Repository Structure

```text
├── papers/
│   └── 01_wnn_foundation_inference/
│       ├── paper.md          # Full paper (Markdown + LaTeX math)
│       ├── paper.tex         # Publication-ready LaTeX source
│       └── figures/          # Paper figures and benchmark dashboards
├── shared/
│   ├── core/                 # PyTorch WNN conversion, CBA, Diffusion, Conv2D, SSM, binary exporters
│   ├── c_vulkan/             # Standalone C AVX2 & Vulkan SPIR-V inference engines
│   ├── benchmarks/           # Evaluation scripts & raw JSON results (shared/benchmarks/results/)
│   └── docs/                 # Detailed engineering & empirical technical reports
├── requirements.txt
└── README.md
```

---

## Quickstart (Paper 01)

```bash
# 0. Download base HuggingFace models & export WNN1 binaries (e.g., smollm2-135m, smollm-135m, smollm3-3b)
python scripts/download_and_prepare_models.py --model smollm2-135m --out-dir weights

# 1. Or convert & export SmolLM-135M (full 8-bit & mixed 4/8-bit)
python src/core/export_and_preserve_wnn_weights.py
python src/core/export_wnn_to_binary.py

# 2. Run PyTorch FP32 / Dynamic INT8 baseline comparison
python benchmarks/bench_pytorch_baseline.py

# 3. Run Concept-Bundle Attention (CBA) benchmark
python src/core/concept_bundle_attention_wnn.py

# 4. Run Diffusion WNN conversion benchmark
python benchmarks/benchmark_diffusion_wnn_conversion.py

# 5. Compile standalone C AVX2 inference binary
gcc -O3 -march=native -ffast-math -fopenmp src/c_vulkan/smollm_turboquant_wnn_cli.c -lm -o smollm_wnn_cli

# 6. Post-train / calibrate CBA models (recommended on GPU / Colab)
python training/convert_and_train_smollm_cba_mtp.py
python training/train_smollm3_cba_mtp.py
# Or open training/Train_SmolLM3_3B_CBA_MTP_with_Concept.ipynb in Google Colab
```
