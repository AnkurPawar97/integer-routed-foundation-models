#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len;
} Config;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void rmsnorm(float* o, const float* x, const float* w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

static void matmul_fp16(float* out, const float* x, const uint16_t* w, int n_out, int n_in) {
    for (int j = 0; j < n_out; j++) {
        const uint16_t* row = &w[(size_t)j * n_in];
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i <= n_in - 8; i += 8) {
            __m128i h8 = _mm_loadu_si128((const __m128i*)&row[i]);
            __m256 wf = _mm256_cvtph_ps(h8);
            __m256 xf = _mm256_loadu_ps(&x[i]);
            acc = _mm256_fmadd_ps(wf, xf, acc);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        float sum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (; i < n_in; i++) {
            uint16_t h = row[i];
            __m128i hv = _mm_cvtsi32_si128(h);
            float wf = _mm_cvtss_f32(_mm_cvtph_ps(hv));
            sum += wf * x[i];
        }
        out[j] = sum;
    }
}

static void softmax(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    float inv = 1.0f / s;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("Usage: %s <fp16.bin> <tokenizer.bin>\n", argv[0]); return 1; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open bin"); return 1; }

    Config c;
    if (fread(&c, sizeof(Config), 1, f) != 1) return 1;
    int hd = c.dim / c.n_heads; // 64
    int kv_dim = c.n_kv_heads * hd; // 192
    int kv_mul = c.n_heads / c.n_kv_heads; // 3

    float* embed = malloc((size_t)c.vocab_size * c.dim * sizeof(float));
    fread(embed, sizeof(float), (size_t)c.vocab_size * c.dim, f);

    float** ln1 = malloc(c.n_layers * sizeof(float*));
    float** ln2 = malloc(c.n_layers * sizeof(float*));
    uint16_t** wq = malloc(c.n_layers * sizeof(uint16_t*));
    uint16_t** wk = malloc(c.n_layers * sizeof(uint16_t*));
    uint16_t** wv = malloc(c.n_layers * sizeof(uint16_t*));
    uint16_t** wo = malloc(c.n_layers * sizeof(uint16_t*));
    uint16_t** w1 = malloc(c.n_layers * sizeof(uint16_t*));
    uint16_t** w3 = malloc(c.n_layers * sizeof(uint16_t*));
    uint16_t** w2 = malloc(c.n_layers * sizeof(uint16_t*));

    for (int l = 0; l < c.n_layers; l++) {
        ln1[l] = malloc(c.dim * sizeof(float)); fread(ln1[l], sizeof(float), c.dim, f);
        wq[l] = malloc((size_t)c.dim * c.dim * 2); fread(wq[l], 2, (size_t)c.dim * c.dim, f);
        wk[l] = malloc((size_t)kv_dim * c.dim * 2); fread(wk[l], 2, (size_t)kv_dim * c.dim, f);
        wv[l] = malloc((size_t)kv_dim * c.dim * 2); fread(wv[l], 2, (size_t)kv_dim * c.dim, f);
        wo[l] = malloc((size_t)c.dim * c.dim * 2); fread(wo[l], 2, (size_t)c.dim * c.dim, f);
        ln2[l] = malloc(c.dim * sizeof(float)); fread(ln2[l], sizeof(float), c.dim, f);
        w1[l] = malloc((size_t)c.hidden_dim * c.dim * 2); fread(w1[l], 2, (size_t)c.hidden_dim * c.dim, f);
        w3[l] = malloc((size_t)c.hidden_dim * c.dim * 2); fread(w3[l], 2, (size_t)c.hidden_dim * c.dim, f);
        w2[l] = malloc((size_t)c.dim * c.hidden_dim * 2); fread(w2[l], 2, (size_t)c.dim * c.hidden_dim, f);
    }
    float* norm_f = malloc(c.dim * sizeof(float)); fread(norm_f, sizeof(float), c.dim, f);
    uint16_t* lm_head = malloc((size_t)c.vocab_size * c.dim * 2); fread(lm_head, 2, (size_t)c.vocab_size * c.dim, f);
    fclose(f);

    // Load tokenizer
    FILE* tf = fopen(argv[2], "rb");
    int max_len, vocab_sz, eos_id, bos_id;
    fread(&max_len, 4, 1, tf); fread(&vocab_sz, 4, 1, tf);
    fread(&eos_id, 4, 1, tf); fread(&bos_id, 4, 1, tf);
    char** vocab = malloc(vocab_sz * sizeof(char*));
    for (int i = 0; i < vocab_sz; i++) {
        int len; fread(&len, 4, 1, tf);
        vocab[i] = malloc(len + 1);
        fread(vocab[i], 1, len, tf);
        vocab[i][len] = 0;
    }
    fclose(tf);

    float* x = malloc(c.dim * sizeof(float));
    float* xb = malloc(c.dim * sizeof(float));
    float* xb2 = malloc(c.dim * sizeof(float));
    float* q = malloc(c.dim * sizeof(float));
    float* hb = malloc(c.hidden_dim * sizeof(float));
    float* hb2 = malloc(c.hidden_dim * sizeof(float));
    float* logits = malloc(c.vocab_size * sizeof(float));
    float* att = malloc(c.max_seq_len * sizeof(float));
    float* k_cache = calloc((size_t)c.n_layers * c.max_seq_len * kv_dim, sizeof(float));
    float* v_cache = calloc((size_t)c.n_layers * c.max_seq_len * kv_dim, sizeof(float));

    // Prompt tokens for "The capital of France is": [504, 3575, 282, 4649, 314] (SmolLM2 BPE)
    // Use greedy token matching from vocab for exact prompt
    const int prompt[] = {504, 3575, 282, 4649, 314};
    int n_prompt = 5;
    int n_gen = 50;
    int tok = prompt[0];

    double t_prefill_start = now_sec(), t_decode_start = 0.0;
    printf("Compiled C FP16 Output:\nThe capital of France is");
    for (int pos = 0; pos < n_prompt + n_gen - 1; pos++) {
        if (pos == n_prompt) t_decode_start = now_sec();
        memcpy(x, &embed[(size_t)tok * c.dim], c.dim * sizeof(float));
        for (int l = 0; l < c.n_layers; l++) {
            rmsnorm(xb, x, ln1[l], c.dim);
            float* kc = &k_cache[((size_t)l * c.max_seq_len + pos) * kv_dim];
            float* vc = &v_cache[((size_t)l * c.max_seq_len + pos) * kv_dim];
            matmul_fp16(q, xb, wq[l], c.dim, c.dim);
            matmul_fp16(kc, xb, wk[l], kv_dim, c.dim);
            matmul_fp16(vc, xb, wv[l], kv_dim, c.dim);
            // RoPE (theta=100000 for SmolLM2)
            for (int h = 0; h < c.n_heads; h++) {
                for (int i = 0; i < hd / 2; i++) {
                    float freq = 1.0f / powf(100000.0f, (float)(2 * i) / hd);
                    float val = pos * freq, fcr = cosf(val), fci = sinf(val);
                    float q0 = q[h*hd + i], q1 = q[h*hd + i + hd/2];
                    q[h*hd + i] = q0*fcr - q1*fci;
                    q[h*hd + i + hd/2] = q0*fci + q1*fcr;
                    if (h < c.n_kv_heads) {
                        float k0 = kc[h*hd + i], k1 = kc[h*hd + i + hd/2];
                        kc[h*hd + i] = k0*fcr - k1*fci;
                        kc[h*hd + i + hd/2] = k0*fci + k1*fcr;
                    }
                }
            }
            for (int h = 0; h < c.n_heads; h++) {
                float* qh = &q[h * hd];
                int kvh = h / kv_mul;
                for (int t = 0; t <= pos; t++) {
                    float* kh = &k_cache[((size_t)l * c.max_seq_len + t) * kv_dim + kvh * hd];
                    float sc = 0.0f;
                    for (int i = 0; i < hd; i++) sc += qh[i] * kh[i];
                    att[t] = sc / sqrtf((float)hd);
                }
                softmax(att, pos + 1);
                float* xbh = &xb[h * hd];
                memset(xbh, 0, hd * sizeof(float));
                for (int t = 0; t <= pos; t++) {
                    float* vh = &v_cache[((size_t)l * c.max_seq_len + t) * kv_dim + kvh * hd];
                    float a = att[t];
                    for (int i = 0; i < hd; i++) xbh[i] += a * vh[i];
                }
            }
            matmul_fp16(xb2, xb, wo[l], c.dim, c.dim);
            for (int i = 0; i < c.dim; i++) x[i] += xb2[i];
            rmsnorm(xb, x, ln2[l], c.dim);
            matmul_fp16(hb, xb, w1[l], c.hidden_dim, c.dim);
            matmul_fp16(hb2, xb, w3[l], c.hidden_dim, c.dim);
            for (int i = 0; i < c.hidden_dim; i++) {
                float v = hb[i];
                hb[i] = (v / (1.0f + expf(-v))) * hb2[i];
            }
            matmul_fp16(xb2, hb, w2[l], c.dim, c.hidden_dim);
            for (int i = 0; i < c.dim; i++) x[i] += xb2[i];
        }
        if (pos < n_prompt - 1) {
            tok = prompt[pos + 1];
        } else {
            rmsnorm(x, x, norm_f, c.dim);
            matmul_fp16(logits, x, lm_head, c.vocab_size, c.dim);
            int best = 0;
            for (int i = 1; i < c.vocab_size; i++) if (logits[i] > logits[best]) best = i;
            tok = best;
            printf("%s", vocab[tok]);
            fflush(stdout);
        }
    }
    double t_end = now_sec();
    double prefill_s = t_decode_start - t_prefill_start;
    double decode_s = t_end - t_decode_start;
    printf("\n\n[Compiled C FP16 Stats] Prefill: %d tok in %.3fs (%.2f tok/s) | Decode: %d tok in %.3fs (%.2f tok/s | %.2f ms/tok)\n",
           n_prompt, prefill_s, n_prompt / prefill_s, n_gen - 1, decode_s, (n_gen - 1) / decode_s, (decode_s * 1000.0) / (n_gen - 1));
    return 0;
}
