# WNN Full-GPU & CPU Prefill Optimization, Windows EXE Suite & Training Recommendations

**Document ID**: 262  
**Date**: December 6, 2026  
**Status**: Implemented & Benchmarked Across Native Linux + Cross-Compiled Windows PE32+ EXEs  
**Associated Files**:
- Vulkan SPIR-V 1.0 Assembler: [`emit_wnn_smollm3_full_gpu_spv.py`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/emit_wnn_smollm3_full_gpu_spv.py) & [`wnn_smollm3_full_gpu_spv.h`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/wnn_smollm3_full_gpu_spv.h)
- Shared Vulkan VRAM Core (`16,640` ctx, `hd=64/128`): [`wnn_smollm3_gpu_core.h`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/wnn_smollm3_gpu_core.h)
- SmolLM3 & SmolLM2 Full-GPU Consoles: [`smollm3_wnn_gpu.c`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/smollm3_wnn_gpu.c), [`smollm2_wnn_gpu.c`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/smollm2_wnn_gpu.c), [`smollm3_smollm2_spec_gpu.c`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/smollm3_smollm2_spec_gpu.c)
- Pure C AVX2 CPU Consoles: [`smollm3_turboquant_wnn_cli.c`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/smollm3_turboquant_wnn_cli.c), [`smollm_turboquant_wnn_cli.c`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/smollm_turboquant_wnn_cli.c)
- Training & Export Pipeline: [`train_smollm3_cba_mtp.py`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/benchmarks/train_smollm3_cba_mtp.py)

---

## 1. Zero-Retraining Prefill Optimizations (Implemented)

Evaluating existing bottlenecks showed that both GPU and CPU engines were streaming multi-gigabyte INT8 weight matrices across VRAM/RAM in small batches (or 1 token at a time) and serializing GPU barriers inside CBA accumulation. The following zero-retraining fixes were implemented:

| Optimization | Target Component | Mechanism | Impact / Benefit |
| :--- | :--- | :--- | :--- |
| **Shared-Memory `16x4` Tiled Prefill GEMM (`S3_MAX_PREFILL_BATCH=64`)** | `wnn_full_matmul_prefill_spv` in `emit_wnn_smollm3_full_gpu_spv.py`, `wnn_smollm3_gpu_core.h` | Stages `64` `u32` weight words in shared `sw[64]` (`256 B`) + `sred[256]` (`1,024 B`), accumulates 4x16 token lanes in 4 pure scalar `OpVariable` registers (`v_accs`, zero dynamic array spills), 1 final reduction barrier. | `8x` fewer `2.9 GB` VRAM weight sweeps vs `S3_MAX_BATCH=8`; `+56%`–`+70%` faster than naive `acc[32]` (`26.17` -> `40.81–44.42 tok/s` on SmolLM2 Intel UHD). Only `~11 MB` extra scratch VRAM (`f32_logits`/`buf_io` stay sized at `8`). |
| **Register-Resident Batch CBA Kernel** | `wnn_full_cba_accum_batch_spv` (`hd=128`) & `wnn_hd64_cba_accum_batch_spv` (`hd=64`) | Replaces the host `for (b=0..batch_k)` loop + per-token `s3_barrier_cs` with 1 single dispatch + 1 barrier per CBA layer; accumulates in registers across chunks and optionally saves spec snapshots (`save_snap`). | Eliminates up to `batch_k` barriers per CBA layer (`64 -> 1`) and enables GPU CBA on `head_dim=64` SmolLM2 models (`L20–29`, `--cba` / `/cba`). |
| **Hybrid Full-KV Prefill -> CBA Decode** | `s3_gpu_forward_batch_ex`, `--hybrid` / `/hybrid` in `smollm3_wnn_gpu.c` & `smollm3_smollm2_spec_gpu.c` | Runs `accum_cba=true, use_cba_attn=false` during prompt prefill (exact Full FlashAttention + simultaneous Hadamard concept bundle construction), then flips `use_cba_attn=true` for decode. | Zero-retraining exact recall during prompt ingestion on unadapted base weights (`smollm3_3b_wnn.bin`), while keeping `16x`-compressed decode. |
| **SmolLM3 CPU `_mm256_madd_epi16` Batched Prefill** | `batch_wnn_proj` & `forward_block_ex` in `smollm3_turboquant_wnn_cli.c` | Replaced FP32 FMA + YMM-spilling `acc[24]` in `batch_wnn_proj` with register-safe `<=12`-token `_mm256_madd_epi16` tiling (`quantize_act_i16`); batched prefill up to 12 tokens skipping intermediate `lm_head`. | Measured **`2.17x`** faster SmolLM3 CPU prefill (`3.30 tok/s` `58.784s` -> **`7.17 tok/s`** `27.054s` on `194` tokens). |
| **SmolLM2 CPU & Speculative Drafter Batched Prefill** | `transformer_forward_block` (`B<=16`) in `smollm_turboquant_wnn_cli.c`; `s2_prefill_sequence` in `smollm3_smollm2_spec_gpu.c` | Added `_mm256_madd_epi16` batched GEMV (`CPU_PREFILL_BATCH=16` / `S2_PREFILL_BATCH=16`) across prompt tokens while skipping logits until the last block. | Measured **`125.2 tok/s`** (`401` tok) and **`144.4 tok/s`** (`9` tok) on SmolLM2 CPU; `0.474s` total CPU drafter time in `smollm3_smollm2_spec_gpu`. |

---

## 2. Measured Hardware Benchmarks & Output Binaries

All runtime measurements below were executed on local CPU AVX2 and Vulkan `Intel(R) UHD Graphics (CML GT2)` (`Vendor: 0x8086`):

### Measured Prefill & Decode Numbers
- **SmolLM2 GPU Full (`smollm_simple_wnn.bin`, `401` tokens, `0.34 GiB` VRAM)**: `Prefill: 401 tok in 9.826s (40.81 tok/s)` (up from `15.323s / 26.17 tok/s` with non-tiled `acc[32]`). Decode: `15.21 tok/s` (under thermal sharing on laptop iGPU). `9`-token parity check (`def binary_search(arr, target):`) matched expected tokens (`0.330s`).
- **SmolLM2 GPU `hd=64` CBA (`smollm_cba_n16_wnn.bin --cba`, `401` tokens)**: `Prefill: 401 tok in 9.028s (44.42 tok/s) | Decode: 17.70 tok/s`.
- **SmolLM2 CPU Batched (`smollm_turboquant_wnn_cli`, `401` tokens)**: `Prefill: 401 tokens in 3.204s (125.2 tok/s) | Decode: 45.4 tok/s`. (`9` tokens: `0.062s / 144.4 tok/s`).
- **SmolLM3 GPU CBA (`smollm3_ep5_745_cba_wnn.bin --cba`, `194` tokens, `3.52 GiB` VRAM)**: `Prefill: 194 tok in 60.004s (3.23 tok/s) | Decode: 8 tok in 3.777s (2.12 tok/s)`.
- **SmolLM3 GPU Hybrid (`--hybrid`, `194` tokens)**: `Prefill: 194 tok in 61.255s (3.17 tok/s) | Decode: 8 tok in 4.071s (1.97 tok/s)`.
- **SmolLM3 + SmolLM2 Speculative GPU (`smollm3_smollm2_spec_gpu --cba -k 4 -n 12`, `74` tokens)**: `Prefill: 74 tok in 23.551s (3.14 tok/s | batched <=64) | Decode: 1.74 tok/s | Draft: 7/13 accepted (53.8%) | Drafter CPU: 0.474s`.
- **SmolLM3 CPU Batched (`smollm3_cli -cba`, `194` tokens)**: Before `_mm256_madd_epi16` `batch_wnn_proj` fix: `58.784s (3.30 tok/s)` -> After fix: **`27.054s (7.17 tok/s)`** (`2.17x` faster).

### Built Windows PE32+ & Linux Executables
All 5 Windows `.exe` binaries were cross-compiled via `zig cc -target x86_64-windows-gnu` and verified as `PE32+ executable (console) x86-64` importing only `KERNEL32.dll` and `api-ms-win-crt-*.dll` (`vulkan-1.dll` loads dynamically at runtime):
- GPU Windows EXEs: `smollm3_wnn_gpu.exe` (`260K`), `smollm2_wnn_gpu.exe` (`259K`), `smollm3_smollm2_spec_gpu.exe` (`294K`)
- CPU Windows EXEs: `smollm3_cli.exe` (`191K`), `smollm2_wnn_cli.exe` (`186K`)
- Matching Linux ELF builds: `smollm3_wnn_gpu`, `smollm2_wnn_gpu`, `smollm3_smollm2_spec_gpu`, `smollm3_cli`, `smollm_turboquant_wnn_cli`

---

## 3. Next Recommendations: Prefill & Training Roadmap

### A. Remaining Prefill Optimization (GPU Long-Context Attention)
- **Query-Tiled Prefill Attention (`B_q = 16` Blocking):** Currently `wnn_full_flash_attn_split_spv` still dispatches `(n_heads, 4, batch_k)` per query token independently. On very long `4k–16k` prompts, adding a dedicated query-tiled prefill shader that loads a tile of `16` queries sharing chunk `q_idx // 16` against shared `cba_k_con[0..C-1]` concepts in workgroup memory will make long-prompt CBA prefill substantially faster than Full FlashAttention.

### B. Calibration & Export Recommendations (`temp_scale`)
- **SmolLM3 WNN1 Export (Already Solved in Pipeline):** [`export_smollm3_cba_to_wnn_binary`](file:///home/ulap318/Documents/CustomNetwork/CustomNeuralNetwork/MathematicalWeighlessNetwork/benchmarks/train_smollm3_cba_mtp.py#L646-L710) already extracts `_get_cba_q_scale(layer.self_attn)` (`clamp(temp_scale, 0.5, 3.0)`) and folds `1 / q_scale` directly into the exported INT8 `q_proj` weights and `alpha` scales — requiring no binary header format change.
- **SmolLM2 CBA Export Recommendation:** When exporting SmolLM2 CBA checkpoints (`smollm2-135m_cba_model_N16_depth_20_to_29.pt`), fold `clamp(temp_scale, 0.8, 2.0)` identically into `q_proj` during INT8 export so `smollm2_wnn_gpu.exe --cba` matches PyTorch attention entropy cleanly.

### C. Training Recommendations for High-Quality Multi-Head ($N$-Head) Decoding
1. **Always Verify Drafted/Multi-Head Tokens Against Target (`verify=True`):** Empirical distillation tests on `HuggingFaceTB/SmolLM2-135M` confirmed that unverified parallel or decoder-loop multi-head emission (`K=4, 6`) degrades generation perplexity sharply (`Self-PPL` `2.30` baseline -> `193–644` at `K=4`). Lossless batched GPU verification locks distribution quality strictly to `K=1`.
2. **Add 1 Lightweight Attention Block Inside Trained MTP Heads (EAGLE-style):** Pure FFN decoder loops (`[h_{k-1}, emb(tok_{k-1})]`) improve `t+2` over parallel heads (`5.3%` vs `3.4%` Top-1, `13.7%` Top-5 even in tiny 1-minute distillations), but drift by `t+3..t+6` without attention over the prefix KV cache. Pairing a single causal attention block inside the auxiliary MTP head with large-scale distillation (`50M–500M+` tokens, `DETACH_MTP_BACKBONE=True` in `train_smollm3_cba_mtp.py`) is recommended before exporting trained MTP head adapters into `.bin` for native C/Vulkan speculative verification.
