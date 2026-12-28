---
tags:
  - C-Export
  - Lookup-Tables
  - CPU-Inference
  - Weightless-Network
status: Complete
date: 2026-10-03
type: technical_docs
---

# Fast CPU Inference (`export_c.py`)

Compiles a trained weightless network to plain C. PyTorch is not needed at inference time.

```bash
$PY export_c.py runs/mnist_large_fast --mlp runs/mnist_mlp_512                                  # int16 + float_batch builds
$PY export_c.py runs/mnist_large_fast --mlp runs/mnist_mlp_512 --variants int16,unrolled        # + latency build
```

---

## 1. Why PyTorch is slow for this model

* Every PyTorch call has fixed overhead. For one image, that overhead is most of the latency.
* PyTorch computes every bank function on every input, including (function, input) pairs that no edge uses.
* Formulas, gather and sum each run as a separate pass over memory.

---

## 2. What the exporter does

1. **Formulas become lookup tables.** Each used function gets a 256-entry `float` table per layer:
   - **Layer 0**: MNIST pixels are already 8-bit, so `T[k][pixel]` is exact. The pixel standardization is folded into the table.
   - **Hidden layers**: normalized activations are limited to `[-4, 4]` by the formula guard anyway, so they are quantized to 256 levels. The inference normalization (a fixed shift and scale per neuron) is folded into the quantize step: `q = round(pre · a_j + b_j)`.
   - Functions that no edge uses get no table.
2. **Straight-line C.** Each neuron becomes one line with compile-time constant indices:
   ```c
   p = T0_2[x0[402]] + T0_0[x0[77]] + T0_1[x0[300]] + ...;
   x1[17] = quant(p * 4.25e+00f + 1.49e+02f);
   ```
   The edge sums are lookups and additions only, with **no multiplications**. Each neuron has one multiply-add for the quantize step.
   **Loop variant (`--loop`)**: the same tables, but edges stored as arrays (`uint16` table offset + `uint16` input index) and walked in a loop. It compiles in < 1 s instead of ~260 s, but runs 2–4× slower: each lookup now depends on two prior loads.
3. **Batch-major builds** (`int16`, default, and `float_batch`): 16 images per block, activations stored feature-major. Each used (function, input) pair is looked up once per image into a buffer `F[pair][image]`. Then each edge is **one contiguous SIMD add** of a buffer row: for int16, one AVX2 add covers 16 images. int16 scales are set per layer from the worst-case sum, so sums never overflow. Work buffers are allocated once per thread.
4. **Batch API with OpenMP**: `void predict(const uint8_t* xs, int n, int* out, int threads)`. Text models work too: their inputs are one-hot bytes, used as-is.
5. **Fair baselines**: the MLP is exported as dense C loops with the same flags (`-O3 -march=native -ffast-math -fopenmp`), and also measured fresh in PyTorch (MKL BLAS) on 1 and on all threads.
6. **Benchmark**: accuracy on the test set, batch time on 1 thread and on all threads, single-sample latency (5000 calls through `ctypes`, call overhead included).

**Variants** (`--variants`, comma list):

| Variant | Best for | Compile | MNIST large: per image (batch, 1 thread) / single image |
| :--- | :--- | :--- | :--- |
| `int16` (default) | throughput | < 1 s | **8.0 µs** / 131 µs |
| `float_batch` (default) | reference | < 1 s | 28.9 µs / 468 µs |
| `unrolled` | single-image latency | ~210–260 s | 25.8 µs / **37 µs** |
| `loop` | tiny code size | < 1 s | 137 µs / 137 µs |

**Outputs** in `runs/<name>/c_export/`: `weightless_<variant>.c/.so`, `mlp.c/.so`, `inference_benchmark.json`, `inference_speed.png`.

---

## 3. Function reference

* **`generate_weightless_c_int16(model, mean, std, vecs=1)`**: Batch-major int16 build (block = 16 × `vecs` images).
* **`generate_weightless_c_batch(model, mean, std, block=32)`**: Batch-major float build.
* **`generate_weightless_c(model, mean, std)`**: Unrolled straight-line build (one line per neuron).
* **`generate_weightless_c_loop(model, mean, std)`**: Compact array-and-loop build.
* **`generate_mlp_c(mlp, mean, std)`**: Dense C version of the baseline.
* **`benchmark_torch_mlp(mlp_run, task, threads)`**: Fresh PyTorch MLP timings with the same protocol.
* **`compile_c(source, path)`**: Writes the `.c` file, runs gcc and loads it with `ctypes`.
* **`benchmark(lib, x, y, threads_all)`**: Measures accuracy and timings.
* **`plot(results, out_dir)`**: Writes the comparison bar chart.

---

> [!NOTE]
> **Measured on `mnist_large_fast`** (idle CPU). The int16 build does 10k images in 17.0 ms on 8 threads, vs 34.5 ms for the MLP with MKL BLAS, and 8.0 vs 11.9 µs per image on 1 thread. The unrolled build gives the best single-image latency: 37 µs vs 97 µs. Accuracy is unchanged (95.35–95.38% vs 95.36%). Full table: [[results#3. Inference speed (`mnist_large_fast` vs `mnist_mlp_512`, idle CPU)|Results → Inference speed]].

---
* **Go back to** [[index|Mathematical Weightless Network Index]]
* **Explore next**: [[results|Experiment Results]]
