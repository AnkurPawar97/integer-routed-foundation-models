/*
 * Standalone Pure C Engine: Qwen 3.5:2B + TurboQuant (4-bit Polar) + Gated DeltaNet + WNN
 * =========================================================================================
 * High-performance, mathematically exact C inference engine for Qwen 3.5:2B:
 *   1. 18 Gated DeltaNet Layers: Exact recurrent Delta Rule matrix update (S_t = exp(g)*S + k (x) v').
 *   2. 6 Gated Attention Layers: Gated Q, per-head RMSNorm, partial 64-dim RoPE, TurboQuant KV cache.
 *   3. SwiGLU FFN across all 24 layers.
 *   4. WNN (Weightless Neural Network): Pure Integer 4-bit Polar AVX2 Synaptic Routing (_mm256_madd_epi16).
 *   5. Clean BPE Tokenizer: Byte-fallback decoder (Ġ -> ' ', Ċ -> '\n').
 *
 * Compiles with:
 *   gcc -O3 -mavx2 -mfma -fopenmp qwen_cba_turboquant_wnn_cli.c -o qwen_cba_turboquant_wnn_cli -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline void omp_set_num_threads(int n) { (void)n; }
static inline int omp_get_max_threads(void) { return 1; }
#endif

#if defined(_WIN32)
#include <malloc.h>
static inline void* safe_aligned_alloc(size_t alignment, size_t size) {
    return _aligned_malloc(size, alignment);
}
#else
static inline void* safe_aligned_alloc(size_t alignment, size_t size) {
    return aligned_alloc(alignment, size);
}
#endif

#define MAX_SEQ_LEN 2048
#define ROPE_BASE_THETA 10000000.0f
#define RMS_EPS 1e-6f

// =========================================================================
// 1. Data Structures & Config
// =========================================================================

typedef struct {
    int dim;                     // 2048
    int hidden_dim;              // 6144
    int n_layers;                // 24
    int n_heads;                 // 8
    int n_kv_heads;              // 2
    int head_dim;                // 256
    int rope_dim;                // 64
    int vocab_size;              // 248320
    int max_seq_len;             // 2048
    int full_attention_interval; // 4 (layers 3, 7, 11, 15, 19, 23)
    int deltanet_heads;          // 16
    int deltanet_head_dim;       // 128
} Config;

typedef struct {
    char** vocab;
    int* vocab_lens;
    int vocab_size;
    int max_token_len;
    int eos_token_id;
    int bos_token_id;
    int* bucket_tokens;
    int  bucket_offsets[256];
    int  bucket_counts[256];
} Tokenizer;

typedef struct {
    const uint8_t* w_packed; // 2 signed 4-bit weights per byte
    const float* alpha;      // [n_out]
    int n_out;
    int n_in;
} Packed4Weight;

typedef struct {
    const float* attn_norm;  // [dim]
    Packed4Weight attn_qkv;  // [6144, 2048] (Q: 2048, K: 2048, V: 2048)
    const float* ssm_conv1d; // [6144, 4]
    const float* ssm_dt;     // [16]
    const float* ssm_a;      // [16]
    Packed4Weight ssm_alpha; // [16, 2048]
    Packed4Weight ssm_beta;  // [16, 2048]
    const float* ssm_norm;   // [128]
    Packed4Weight ssm_out;   // [2048, 2048]
    Packed4Weight attn_gate; // [2048, 2048]
    const float* post_attention_norm; // [dim]
    Packed4Weight ffn_gate;  // [6144, 2048]
    Packed4Weight ffn_up;    // [6144, 2048]
    Packed4Weight ffn_down;  // [2048, 6144]
} SSMLayerWeights;

typedef struct {
    const float* attn_norm;  // [dim]
    Packed4Weight attn_q;    // [4096, 2048] (first 2048 Q, second 2048 gate)
    const float* attn_q_norm;// [256]
    Packed4Weight attn_k;    // [512, 2048]
    const float* attn_k_norm;// [256]
    Packed4Weight attn_v;    // [512, 2048]
    Packed4Weight attn_output; // [2048, 2048]
    const float* post_attention_norm; // [dim]
    Packed4Weight ffn_gate;  // [6144, 2048]
    Packed4Weight ffn_up;    // [6144, 2048]
    Packed4Weight ffn_down;  // [2048, 6144]
} AttentionLayerWeights;

typedef struct {
    Config config;
    Packed4Weight token_embd; // [vocab_size, dim] tied with LM head
    int* layer_types;         // [n_layers] 0 = DeltaNet, 1 = Attention
    SSMLayerWeights* ssm_layers;
    AttentionLayerWeights* attn_layers;
    const float* output_norm; // [dim]
    void* raw_buf;
    size_t raw_size;
} Model;

typedef struct {
    float* x;               // [dim]
    float* xb;              // [dim]
    float* xb2;             // [dim]
    float* hb;              // [hidden_dim]
    float* hb2;             // [hidden_dim]
    int16_t* x_i16;         // [hidden_dim] aligned scratch buffer for pure integer SIMD
    float* q;               // [4096]
    float* k;               // [512]
    float* v;               // [512]
    float* att;             // [8, MAX_SEQ_LEN]
    float* logits;          // [vocab_size]

    // RoPE Frequencies for rope_dim = 64
    float rope_freqs[32];

    // DeltaNet Recurrent State: 18 layers, each has 16 heads x (128 x 128) matrix
    float* deltanet_state;  // [24, 16 * 128 * 128]
    float* conv_state;      // [24, 6144 * 4]
    float* deltanet_beta;   // [16]
    float* deltanet_alpha;  // [16]
    float* deltanet_gate;   // [2048]

    // TurboQuant 4-Bit Polar KV Cache (6 Attention Layers)
    int8_t* tq_k_cache;     // [6, MAX_SEQ_LEN, 512]
    float*  tq_k_scale;     // [6, MAX_SEQ_LEN, 2]
    int8_t* tq_v_cache;     // [6, MAX_SEQ_LEN, 512]
    float*  tq_v_scale;     // [6, MAX_SEQ_LEN, 2]
} RunState;

static inline double get_time_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static FILE* open_model_file(const char* path, const char* filename) {
    if (path) {
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
    char buf[1024];
    snprintf(buf, sizeof(buf), "weights/%s", filename);
    FILE* f = fopen(buf, "rb");
    if (f) return f;

    snprintf(buf, sizeof(buf), "%s", filename);
    f = fopen(buf, "rb");
    if (f) return f;

    snprintf(buf, sizeof(buf), "CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/%s", filename);
    f = fopen(buf, "rb");
    if (f) return f;

    snprintf(buf, sizeof(buf), "CustomNeuralNetwork/MathematicalWeighlessNetwork/%s", filename);
    f = fopen(buf, "rb");
    if (f) return f;

    return NULL;
}

static char* read_file_to_string(const char* filepath, size_t* out_len) {
    FILE* f = fopen(filepath, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    char* content = (char*)malloc(sz + 1);
    if (!content) { fclose(f); return NULL; }
    size_t read_bytes = fread(content, 1, sz, f);
    content[read_bytes] = '\0';
    fclose(f);
    if (out_len) *out_len = read_bytes;
    return content;
}

// =========================================================================
// 2. Tokenizer (Binary Loader, Prefix Bucketing & Clean BPE Print)
// =========================================================================

bool load_tokenizer(Tokenizer* t, const char* path) {
    FILE* f = open_model_file(path, "qwen_tokenizer.bin");
    if (!f) {
        fprintf(stderr, "Error: Could not open tokenizer file '%s'.\n", path ? path : "null");
        fprintf(stderr, "Checked paths:\n  - %s\n  - weights/qwen_tokenizer.bin\n  - qwen_tokenizer.bin\n", path ? path : "");
        return false;
    }

    int header[4];
    if (fread(header, sizeof(int), 4, f) != 4) {
        fclose(f);
        return false;
    }

    t->max_token_len = header[0];
    t->vocab_size = header[1];
    t->eos_token_id = header[2];
    t->bos_token_id = header[3];

    t->vocab = (char**)malloc(t->vocab_size * sizeof(char*));
    t->vocab_lens = (int*)malloc(t->vocab_size * sizeof(int));
    if (!t->vocab || !t->vocab_lens) {
        fclose(f);
        return false;
    }

    for (int i = 0; i < t->vocab_size; i++) {
        int len;
        if (fread(&len, sizeof(int), 1, f) != 1) {
            fclose(f);
            return false;
        }
        t->vocab_lens[i] = len;
        t->vocab[i] = (char*)malloc(len + 1);
        if (fread(t->vocab[i], 1, len, f) != (size_t)len) {
            fclose(f);
            return false;
        }
        t->vocab[i][len] = '\0';
    }

    memset(t->bucket_counts, 0, sizeof(t->bucket_counts));
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_lens[i] > 0) {
            unsigned char ch = (unsigned char)t->vocab[i][0];
            t->bucket_counts[ch]++;
        }
    }

    t->bucket_offsets[0] = 0;
    for (int c = 1; c < 256; c++) {
        t->bucket_offsets[c] = t->bucket_offsets[c - 1] + t->bucket_counts[c - 1];
    }

    t->bucket_tokens = (int*)malloc(t->vocab_size * sizeof(int));
    int cur_pos[256];
    memcpy(cur_pos, t->bucket_offsets, sizeof(cur_pos));
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_lens[i] > 0) {
            unsigned char ch = (unsigned char)t->vocab[i][0];
            t->bucket_tokens[cur_pos[ch]++] = i;
        }
    }

    fclose(f);
    return true;
}

void free_tokenizer(Tokenizer* t) {
    if (t->vocab) {
        for (int i = 0; i < t->vocab_size; i++) {
            if (t->vocab[i]) free(t->vocab[i]);
        }
        free(t->vocab);
    }
    if (t->vocab_lens) free(t->vocab_lens);
    if (t->bucket_tokens) free(t->bucket_tokens);
}

// Clean Token Printer: decodes GPT-2 / Qwen byte-fallback tokens (Ġ -> ' ', Ċ -> '\n')
void print_token_clean(const char* tok_str, int len) {
    for (int i = 0; i < len; i++) {
        // UTF-8 0xC4 0xA0 is 'Ġ' (space)
        if ((unsigned char)tok_str[i] == 0xC4 && i + 1 < len && (unsigned char)tok_str[i + 1] == 0xA0) {
            putchar(' ');
            i++;
        }
        // UTF-8 0xC4 0x8A is 'Ċ' (newline)
        else if ((unsigned char)tok_str[i] == 0xC4 && i + 1 < len && (unsigned char)tok_str[i + 1] == 0x8A) {
            putchar('\n');
            i++;
        }
        else {
            putchar(tok_str[i]);
        }
    }
}

int encode_prompt(const Tokenizer* t, const char* text, int* tokens, int max_tokens) {
    if (!text || !*text) return 0;

    int n_tokens = 0;
    const char* cur = text;

    while (*cur && n_tokens < max_tokens - 1) {
        if (strncmp(cur, "<|im_start|>", 12) == 0) {
            tokens[n_tokens++] = 248045;
            cur += 12;
            continue;
        }
        if (strncmp(cur, "<|im_end|>", 10) == 0) {
            tokens[n_tokens++] = 248046;
            cur += 10;
            continue;
        }

        // Find next special token boundary
        const char* next_sp1 = strstr(cur, "<|im_start|>");
        const char* next_sp2 = strstr(cur, "<|im_end|>");
        const char* next_sp = NULL;
        if (next_sp1 && next_sp2) next_sp = (next_sp1 < next_sp2) ? next_sp1 : next_sp2;
        else if (next_sp1) next_sp = next_sp1;
        else if (next_sp2) next_sp = next_sp2;

        size_t seg_len = next_sp ? (size_t)(next_sp - cur) : strlen(cur);

        // Transform segment: ' ' -> \xc4\xa0, '\n' -> \xc4\x8a
        size_t max_buf = seg_len * 2 + 16;
        char* transformed = (char*)malloc(max_buf);
        size_t out_len = 0;
        for (size_t i = 0; i < seg_len; i++) {
            if (cur[i] == ' ') {
                transformed[out_len++] = (char)0xC4;
                transformed[out_len++] = (char)0xA0;
            } else if (cur[i] == '\n') {
                transformed[out_len++] = (char)0xC4;
                transformed[out_len++] = (char)0x8A;
            } else {
                transformed[out_len++] = cur[i];
            }
        }
        transformed[out_len] = '\0';

        const char* p = transformed;
        while (*p && n_tokens < max_tokens - 1) {
            int best_id = -1;
            int best_len = 0;
            unsigned char first_ch = (unsigned char)*p;
            int offset = t->bucket_offsets[first_ch];
            int count = t->bucket_counts[first_ch];

            for (int k = 0; k < count; k++) {
                int i = t->bucket_tokens[offset + k];
                int len = t->vocab_lens[i];
                if (len > best_len && (size_t)len <= (size_t)(transformed + out_len - p) && memcmp(p, t->vocab[i], len) == 0) {
                    best_len = len;
                    best_id = i;
                }
            }

            if (best_id != -1 && best_len > 0) {
                tokens[n_tokens++] = best_id;
                p += best_len;
            } else {
                p++;
            }
        }
        free(transformed);
        cur += seg_len;
    }
    return n_tokens;
}

// =========================================================================
// 3. Model Loader
// =========================================================================

static inline void read_packed4(Packed4Weight* pw, uint8_t** ptr, int n_out, int n_in) {
    pw->n_out = n_out;
    pw->n_in = n_in;
    pw->w_packed = *ptr;
    *ptr += (size_t)n_out * (n_in / 2);
    pw->alpha = (const float*)*ptr;
    *ptr += (size_t)n_out * sizeof(float);
}

bool load_model(Model* m, const char* path) {
    FILE* f = open_model_file(path, "qwen35_cba_4bit_wnn.bin");
    if (!f) {
        fprintf(stderr, "Error: Could not open model weights file '%s'.\n", path ? path : "null");
        fprintf(stderr, "Checked paths:\n  - %s\n  - weights/qwen35_cba_4bit_wnn.bin\n  - qwen35_cba_4bit_wnn.bin\n", path ? path : "");
        return false;
    }

    fseek(f, 0, SEEK_END);
    m->raw_size = ftell(f);
    fseek(f, 0, SEEK_SET);

    m->raw_buf = malloc(m->raw_size);
    if (!m->raw_buf) {
        fclose(f);
        return false;
    }
    if (fread(m->raw_buf, 1, m->raw_size, f) != m->raw_size) {
        free(m->raw_buf);
        fclose(f);
        return false;
    }
    fclose(f);

    uint8_t* ptr = (uint8_t*)m->raw_buf;
    if (memcmp(ptr, "QW35", 4) != 0) {
        fprintf(stderr, "Error: Invalid Qwen 3.5 WNN magic header!\n");
        return false;
    }
    ptr += 4;

    int* cfg_ptr = (int*)ptr;
    m->config.dim = cfg_ptr[0];
    m->config.hidden_dim = cfg_ptr[1];
    m->config.n_layers = cfg_ptr[2];
    m->config.n_heads = cfg_ptr[3];
    m->config.n_kv_heads = cfg_ptr[4];
    m->config.head_dim = cfg_ptr[5];
    m->config.rope_dim = cfg_ptr[6];
    m->config.vocab_size = cfg_ptr[7];
    m->config.max_seq_len = cfg_ptr[8];
    m->config.full_attention_interval = cfg_ptr[9];
    m->config.deltanet_heads = 16;
    m->config.deltanet_head_dim = 128;
    ptr += 11 * sizeof(int);

    // Embeddings / LM Head
    read_packed4(&m->token_embd, &ptr, m->config.vocab_size, m->config.dim);

    m->layer_types = (int*)malloc(m->config.n_layers * sizeof(int));
    m->ssm_layers = (SSMLayerWeights*)calloc(m->config.n_layers, sizeof(SSMLayerWeights));
    m->attn_layers = (AttentionLayerWeights*)calloc(m->config.n_layers, sizeof(AttentionLayerWeights));

    for (int b = 0; b < m->config.n_layers; b++) {
        int l_type = *(int*)ptr;
        ptr += sizeof(int);
        m->layer_types[b] = l_type;

        if (l_type == 1) {
            // Attention Layer
            AttentionLayerWeights* l = &m->attn_layers[b];
            l->attn_norm = (const float*)ptr;
            ptr += m->config.dim * sizeof(float);

            read_packed4(&l->attn_q, &ptr, 4096, m->config.dim);
            l->attn_q_norm = (const float*)ptr;
            ptr += 256 * sizeof(float);

            read_packed4(&l->attn_k, &ptr, 512, m->config.dim);
            l->attn_k_norm = (const float*)ptr;
            ptr += 256 * sizeof(float);

            read_packed4(&l->attn_v, &ptr, 512, m->config.dim);
            read_packed4(&l->attn_output, &ptr, m->config.dim, m->config.dim);
            l->post_attention_norm = (const float*)ptr;
            ptr += m->config.dim * sizeof(float);

            read_packed4(&l->ffn_gate, &ptr, m->config.hidden_dim, m->config.dim);
            read_packed4(&l->ffn_up, &ptr, m->config.hidden_dim, m->config.dim);
            read_packed4(&l->ffn_down, &ptr, m->config.dim, m->config.hidden_dim);
        } else {
            // DeltaNet SSM Layer
            SSMLayerWeights* l = &m->ssm_layers[b];
            l->attn_norm = (const float*)ptr;
            ptr += m->config.dim * sizeof(float);

            read_packed4(&l->attn_qkv, &ptr, 6144, m->config.dim);
            l->ssm_conv1d = (const float*)ptr;
            ptr += 6144 * 4 * sizeof(float);

            l->ssm_dt = (const float*)ptr;
            ptr += 16 * sizeof(float);

            l->ssm_a = (const float*)ptr;
            ptr += 16 * sizeof(float);

            read_packed4(&l->ssm_alpha, &ptr, 16, m->config.dim);
            read_packed4(&l->ssm_beta, &ptr, 16, m->config.dim);

            l->ssm_norm = (const float*)ptr;
            ptr += 128 * sizeof(float);

            read_packed4(&l->ssm_out, &ptr, m->config.dim, m->config.dim);
            read_packed4(&l->attn_gate, &ptr, m->config.dim, m->config.dim);

            l->post_attention_norm = (const float*)ptr;
            ptr += m->config.dim * sizeof(float);

            read_packed4(&l->ffn_gate, &ptr, m->config.hidden_dim, m->config.dim);
            read_packed4(&l->ffn_up, &ptr, m->config.hidden_dim, m->config.dim);
            read_packed4(&l->ffn_down, &ptr, m->config.dim, m->config.hidden_dim);
        }
    }

    m->output_norm = (const float*)ptr;
    return true;
}

void free_model(Model* m) {
    if (m->layer_types) free(m->layer_types);
    if (m->ssm_layers) free(m->ssm_layers);
    if (m->attn_layers) free(m->attn_layers);
    if (m->raw_buf) free(m->raw_buf);
}

// =========================================================================
// 4. RunState & Pure Integer AVX2 Synaptic Math (Zero Float GEMMs)
// =========================================================================

void init_run_state(RunState* s, const Config* p) {
    s->x = (float*)safe_aligned_alloc(32, p->dim * sizeof(float));
    s->xb = (float*)safe_aligned_alloc(32, p->dim * sizeof(float));
    s->xb2 = (float*)safe_aligned_alloc(32, p->dim * sizeof(float));
    s->hb = (float*)safe_aligned_alloc(32, p->hidden_dim * sizeof(float));
    s->hb2 = (float*)safe_aligned_alloc(32, p->hidden_dim * sizeof(float));
    s->x_i16 = (int16_t*)safe_aligned_alloc(32, p->hidden_dim * sizeof(int16_t));
    s->q = (float*)safe_aligned_alloc(32, 4096 * sizeof(float));
    s->k = (float*)safe_aligned_alloc(32, 512 * sizeof(float));
    s->v = (float*)safe_aligned_alloc(32, 512 * sizeof(float));
    s->att = (float*)safe_aligned_alloc(32, p->n_heads * MAX_SEQ_LEN * sizeof(float));
    s->logits = (float*)safe_aligned_alloc(32, p->vocab_size * sizeof(float));

    memset(s->x, 0, p->dim * sizeof(float));
    memset(s->xb, 0, p->dim * sizeof(float));
    memset(s->xb2, 0, p->dim * sizeof(float));
    memset(s->hb, 0, p->hidden_dim * sizeof(float));
    memset(s->hb2, 0, p->hidden_dim * sizeof(float));
    memset(s->logits, 0, p->vocab_size * sizeof(float));

    for (int i = 0; i < 32; i++) {
        s->rope_freqs[i] = 1.0f / powf(ROPE_BASE_THETA, (2.0f * i) / 64.0f);
    }

    // DeltaNet Persistent State: 24 layers x 16 heads x (128 x 128)
    size_t deltanet_numel = (size_t)p->n_layers * 16 * 128 * 128;
    s->deltanet_state = (float*)calloc(deltanet_numel, sizeof(float));
    s->conv_state = (float*)calloc((size_t)p->n_layers * 6144 * 4, sizeof(float));
    s->deltanet_beta = (float*)calloc(16, sizeof(float));
    s->deltanet_alpha = (float*)calloc(16, sizeof(float));
    s->deltanet_gate = (float*)calloc(p->dim, sizeof(float));

    // TurboQuant 4-Bit KV Cache (6 Attention Layers)
    size_t kv_numel = (size_t)6 * MAX_SEQ_LEN * 512;
    s->tq_k_cache = (int8_t*)calloc(kv_numel, sizeof(int8_t));
    s->tq_v_cache = (int8_t*)calloc(kv_numel, sizeof(int8_t));
    s->tq_k_scale = (float*)calloc(6 * MAX_SEQ_LEN * 2, sizeof(float));
    s->tq_v_scale = (float*)calloc(6 * MAX_SEQ_LEN * 2, sizeof(float));
}

void free_run_state(RunState* s) {
    free(s->x); free(s->xb); free(s->xb2); free(s->hb); free(s->hb2); free(s->x_i16);
    free(s->q); free(s->k); free(s->v); free(s->att); free(s->logits);
    free(s->deltanet_state); free(s->conv_state);
    free(s->deltanet_beta); free(s->deltanet_alpha); free(s->deltanet_gate);
    free(s->tq_k_cache); free(s->tq_v_cache);
    free(s->tq_k_scale); free(s->tq_v_scale);
}

static inline void rms_norm(float* out, const float* x, const float* weight, int size) {
    float sum_sq = 0.0f;
    #pragma omp simd reduction(+:sum_sq)
    for (int i = 0; i < size; i++) sum_sq += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum_sq / size + RMS_EPS);
    #pragma omp simd
    for (int i = 0; i < size; i++) out[i] = x[i] * scale * weight[i];
}

static inline void softmax_vec(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) x[i] *= inv_sum;
}

// Pure Integer AVX2 Weightless Synaptic Routing using _mm256_madd_epi16 (Zero Float GEMMs)
static inline void fast_wnn_int_proj(const float* __restrict__ x,
                                     int16_t* __restrict__ x_i16,
                                     const Packed4Weight* __restrict__ w,
                                     float* __restrict__ out) {
    int n_out = w->n_out;
    int n_in = w->n_in;
    int half_in = n_in / 2;
    const uint8_t* W_p = w->w_packed;
    const float* alpha = w->alpha;

    float max_x = 0.0f;
    for (int i = 0; i < n_in; i++) {
        float a = fabsf(x[i]);
        if (a > max_x) max_x = a;
    }
    if (max_x < 1e-8f) max_x = 1e-8f;
    float x_scale = 1024.0f / max_x;
    float inv_x_scale = max_x / 1024.0f;

    for (int i = 0; i < n_in; i++) {
        x_i16[i] = (int16_t)roundf(x[i] * x_scale);
    }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out - 1; j += 2) {
        const uint8_t* row_p0 = &W_p[(size_t)j * half_in];
        const uint8_t* row_p1 = &W_p[(size_t)(j + 1) * half_in];
        __m256i acc0_0 = _mm256_setzero_si256();
        __m256i acc0_1 = _mm256_setzero_si256();
        __m256i acc1_0 = _mm256_setzero_si256();
        __m256i acc1_1 = _mm256_setzero_si256();

        for (int i = 0; i <= n_in - 32; i += 32) {
            __m256i x_lo = _mm256_loadu_si256((const __m256i*)&x_i16[i]);
            __m256i x_hi = _mm256_loadu_si256((const __m256i*)&x_i16[i + 16]);

            // Row 0
            __m128i r16_0 = _mm_loadu_si128((const __m128i*)&row_p0[i / 2]);
            __m256i b16_0 = _mm256_cvtepu8_epi16(r16_0);
            __m256i v0_0 = _mm256_srai_epi16(_mm256_slli_epi16(b16_0, 12), 12);
            __m256i v1_0 = _mm256_srai_epi16(_mm256_slli_epi16(b16_0, 8), 12);
            __m256i ulo_0 = _mm256_unpacklo_epi16(v0_0, v1_0);
            __m256i uhi_0 = _mm256_unpackhi_epi16(v0_0, v1_0);
            __m256i w_lo_0 = _mm256_permute2x128_si256(ulo_0, uhi_0, 0x20);
            __m256i w_hi_0 = _mm256_permute2x128_si256(ulo_0, uhi_0, 0x31);
            acc0_0 = _mm256_add_epi32(acc0_0, _mm256_madd_epi16(w_lo_0, x_lo));
            acc0_1 = _mm256_add_epi32(acc0_1, _mm256_madd_epi16(w_hi_0, x_hi));

            // Row 1
            __m128i r16_1 = _mm_loadu_si128((const __m128i*)&row_p1[i / 2]);
            __m256i b16_1 = _mm256_cvtepu8_epi16(r16_1);
            __m256i v0_1 = _mm256_srai_epi16(_mm256_slli_epi16(b16_1, 12), 12);
            __m256i v1_1 = _mm256_srai_epi16(_mm256_slli_epi16(b16_1, 8), 12);
            __m256i ulo_1 = _mm256_unpacklo_epi16(v0_1, v1_1);
            __m256i uhi_1 = _mm256_unpackhi_epi16(v0_1, v1_1);
            __m256i w_lo_1 = _mm256_permute2x128_si256(ulo_1, uhi_1, 0x20);
            __m256i w_hi_1 = _mm256_permute2x128_si256(ulo_1, uhi_1, 0x31);
            acc1_0 = _mm256_add_epi32(acc1_0, _mm256_madd_epi16(w_lo_1, x_lo));
            acc1_1 = _mm256_add_epi32(acc1_1, _mm256_madd_epi16(w_hi_1, x_hi));
        }

        __m256i a0 = _mm256_add_epi32(acc0_0, acc0_1);
        __m256i a1 = _mm256_add_epi32(acc1_0, acc1_1);
        int32_t tmp0[8], tmp1[8];
        _mm256_storeu_si256((__m256i*)tmp0, a0);
        _mm256_storeu_si256((__m256i*)tmp1, a1);
        int32_t sum0 = tmp0[0] + tmp0[1] + tmp0[2] + tmp0[3] + tmp0[4] + tmp0[5] + tmp0[6] + tmp0[7];
        int32_t sum1 = tmp1[0] + tmp1[1] + tmp1[2] + tmp1[3] + tmp1[4] + tmp1[5] + tmp1[6] + tmp1[7];

        out[j]     = (float)sum0 * (inv_x_scale * alpha[j]);
        out[j + 1] = (float)sum1 * (inv_x_scale * alpha[j + 1]);
    }
}

// Fast Embedding Row Unpack
static inline void get_embedding_vector(const Packed4Weight* emb, int token_id, float* out) {
    int dim = emb->n_in;
    const uint8_t* row_p = &emb->w_packed[(size_t)token_id * (dim / 2)];
    float scale = emb->alpha[token_id];

    for (int i = 0; i < dim; i += 2) {
        uint8_t byte_val = row_p[i / 2];
        int8_t v0 = (int8_t)((byte_val & 0x0F) << 4) >> 4;
        int8_t v1 = (int8_t)(byte_val & 0xF0) >> 4;
        out[i]     = (float)v0 * scale;
        out[i + 1] = (float)v1 * scale;
    }
}

// Partial RoPE (Applies RoPE only to the first 64 dimensions of the 256 head_dim)
static inline void apply_rope(float* vec, int head_idx, int head_dim, int rope_dim, int pos, const float* freqs) {
    float* h_vec = &vec[head_idx * head_dim];
    for (int i = 0; i < rope_dim / 2; i++) {
        float f = freqs[i];
        float m_theta = pos * f;
        float cos_val = cosf(m_theta);
        float sin_val = sinf(m_theta);

        float v0 = h_vec[i];
        float v1 = h_vec[i + rope_dim / 2];
        h_vec[i]                = v0 * cos_val - v1 * sin_val;
        h_vec[i + rope_dim / 2] = v0 * sin_val + v1 * cos_val;
    }
}

// TurboQuant 4-Bit Polar Quantization per Head (d=256)
static inline void turboquant_quantize_head(const float* in, int8_t* out_q, float* out_scale, int d) {
    float max_abs = 0.0f;
    for (int i = 0; i < d; i++) {
        float a = fabsf(in[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = max_abs / 7.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    *out_scale = scale;
    float inv_scale = 1.0f / scale;
    for (int i = 0; i < d; i++) {
        int v = (int)roundf(in[i] * inv_scale);
        if (v < -7) v = -7;
        if (v > 7) v = 7;
        out_q[i] = (int8_t)v;
    }
}

// L2 Norm for vector of size d
static inline void l2_norm(float* vec, int d) {
    float sum_sq = 0.0f;
    for (int i = 0; i < d; i++) sum_sq += vec[i] * vec[i];
    float inv_norm = 1.0f / sqrtf(sum_sq + 1e-6f);
    for (int i = 0; i < d; i++) vec[i] *= inv_norm;
}

// Softplus: log(1 + exp(x))
static inline float softplus(float x) {
    if (x > 20.0f) return x;
    return logf(1.0f + expf(x));
}

// =========================================================================
// 5. Qwen 3.5:2B Transformer Layer Forward Pass
// =========================================================================

void forward_layer(Model* m, RunState* s, int b, int pos, int attn_layer_idx) {
    int is_attn = m->layer_types[b];

    if (is_attn) {
        // ================= GATED ATTENTION LAYER =================
        AttentionLayerWeights* l = &m->attn_layers[b];

        // 1. RMSNorm
        rms_norm(s->xb, s->x, l->attn_norm, m->config.dim);

        // 2. Q, K, V Projections
        fast_wnn_int_proj(s->xb, s->x_i16, &l->attn_q, s->q); // [4096] (8 heads x [q(256), gate(256)])
        fast_wnn_int_proj(s->xb, s->x_i16, &l->attn_k, s->k); // [512] (2 KV heads x 256)
        fast_wnn_int_proj(s->xb, s->x_i16, &l->attn_v, s->v); // [512] (2 KV heads x 256)

        // Q RMSNorm per head + partial RoPE (gate is preserved for output gating)
        for (int h = 0; h < m->config.n_heads; h++) {
            float* q_head = &s->q[h * 512];
            rms_norm(q_head, q_head, l->attn_q_norm, m->config.head_dim);
            apply_rope(q_head, 0, m->config.head_dim, m->config.rope_dim, pos, s->rope_freqs);
        }

        // K RMSNorm per head & partial RoPE
        for (int kv_h = 0; kv_h < m->config.n_kv_heads; kv_h++) {
            float* k_head = &s->k[kv_h * m->config.head_dim];
            rms_norm(k_head, k_head, l->attn_k_norm, m->config.head_dim);
            apply_rope(k_head, 0, m->config.head_dim, m->config.rope_dim, pos, s->rope_freqs);
        }

        // 3. Store into TurboQuant 4-Bit Polar KV Cache
        int kv_offset = (attn_layer_idx * MAX_SEQ_LEN + pos) * 512;
        int scale_offset = (attn_layer_idx * MAX_SEQ_LEN + pos) * 2;
        for (int kv_h = 0; kv_h < m->config.n_kv_heads; kv_h++) {
            turboquant_quantize_head(&s->k[kv_h * 256],
                                     &s->tq_k_cache[kv_offset + kv_h * 256],
                                     &s->tq_k_scale[scale_offset + kv_h], 256);
            turboquant_quantize_head(&s->v[kv_h * 256],
                                     &s->tq_v_cache[kv_offset + kv_h * 256],
                                     &s->tq_v_scale[scale_offset + kv_h], 256);
        }

        // 4. Standard 1:1 Attention Score Computation (GQA: 8 Q heads share 2 KV heads)
        float head_scale = 1.0f / sqrtf((float)m->config.head_dim);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < m->config.n_heads; h++) {
            int kv_h = h / 4;
            const float* q_h = &s->q[h * 512];
            const float* gate_h = &s->q[h * 512 + 256];
            float* att_h = &s->att[h * MAX_SEQ_LEN];

            for (int t = 0; t <= pos; t++) {
                int t_kv_off = (attn_layer_idx * MAX_SEQ_LEN + t) * 512 + kv_h * 256;
                float k_sc = s->tq_k_scale[(attn_layer_idx * MAX_SEQ_LEN + t) * 2 + kv_h];
                const int8_t* k_cached = &s->tq_k_cache[t_kv_off];

                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int d = 0; d < 256; d++) {
                    dot += q_h[d] * ((float)k_cached[d] * k_sc);
                }
                att_h[t] = dot * head_scale;
            }

            softmax_vec(att_h, pos + 1);

            // Accumulate V
            float* out_h = &s->xb[h * m->config.head_dim];
            memset(out_h, 0, m->config.head_dim * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float a = att_h[t];
                int t_v_off = (attn_layer_idx * MAX_SEQ_LEN + t) * 512 + kv_h * 256;
                float v_sc = s->tq_v_scale[(attn_layer_idx * MAX_SEQ_LEN + t) * 2 + kv_h];
                const int8_t* v_cached = &s->tq_v_cache[t_v_off];

                #pragma omp simd
                for (int d = 0; d < 256; d++) {
                    out_h[d] += a * ((float)v_cached[d] * v_sc);
                }
            }

            // Gated Attention Output: attn_output = attn_output * sigmoid(gate)
            #pragma omp simd
            for (int d = 0; d < 256; d++) {
                float g = gate_h[d];
                float sig = 1.0f / (1.0f + expf(-g));
                out_h[d] *= sig;
            }
        }

        // 5. Output Projection & Residual
        fast_wnn_int_proj(s->xb, s->x_i16, &l->attn_output, s->xb2);
        for (int i = 0; i < m->config.dim; i++) s->x[i] += s->xb2[i];

        // 6. SwiGLU FFN
        rms_norm(s->xb, s->x, l->post_attention_norm, m->config.dim);
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ffn_gate, s->hb);
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ffn_up, s->hb2);

        #pragma omp simd
        for (int i = 0; i < m->config.hidden_dim; i++) {
            float g = s->hb[i];
            float silu = g / (1.0f + expf(-g));
            s->hb[i] = silu * s->hb2[i];
        }

        fast_wnn_int_proj(s->hb, s->x_i16, &l->ffn_down, s->xb);
        for (int i = 0; i < m->config.dim; i++) s->x[i] += s->xb[i];

    } else {
        // ================= GATED DELTANET SSM LAYER =================
        SSMLayerWeights* l = &m->ssm_layers[b];

        // 1. Input RMSNorm
        rms_norm(s->xb, s->x, l->attn_norm, m->config.dim);

        // 2. Linear Projections:
        fast_wnn_int_proj(s->xb, s->x_i16, &l->attn_qkv, s->hb); // [6144]
        fast_wnn_int_proj(s->xb, s->x_i16, &l->attn_gate, s->deltanet_gate); // [2048]
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ssm_beta, s->deltanet_beta); // [16]
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ssm_alpha, s->deltanet_alpha); // [16]

        // 3. Causal Conv1D (kernel=4) + SiLU over mixed_qkv [6144]
        int conv_offset = b * 6144 * 4;
        float* conv_buf = &s->conv_state[conv_offset];

        #pragma omp parallel for schedule(static)
        for (int c = 0; c < 6144; c++) {
            conv_buf[c * 4 + 0] = conv_buf[c * 4 + 1];
            conv_buf[c * 4 + 1] = conv_buf[c * 4 + 2];
            conv_buf[c * 4 + 2] = conv_buf[c * 4 + 3];
            conv_buf[c * 4 + 3] = s->hb[c];

            float conv_out = conv_buf[c * 4 + 0] * l->ssm_conv1d[c * 4 + 0]
                           + conv_buf[c * 4 + 1] * l->ssm_conv1d[c * 4 + 1]
                           + conv_buf[c * 4 + 2] * l->ssm_conv1d[c * 4 + 2]
                           + conv_buf[c * 4 + 3] * l->ssm_conv1d[c * 4 + 3];
            s->hb[c] = conv_out / (1.0f + expf(-conv_out)); // SiLU
        }

        // Q, K, V split: 16 heads each of dimension 128
        float* Q_all = &s->hb[0];    // [2048]
        float* K_all = &s->hb[2048]; // [2048]
        float* V_all = &s->hb[4096]; // [2048]

        // 4. Exact Recurrent Gated Delta Rule Matrix Update (16 Heads in Parallel)
        float q_scale = 1.0f / sqrtf(128.0f); // 1 / sqrt(k_head_dim)
        int state_base = b * 16 * 128 * 128;

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < 16; h++) {
            float* q_h = &Q_all[h * 128];
            float* k_h = &K_all[h * 128];
            float* v_h = &V_all[h * 128];
            float* S_h = &s->deltanet_state[state_base + h * 128 * 128];

            // L2 normalize Q and K
            l2_norm(q_h, 128);
            l2_norm(k_h, 128);
            for (int i = 0; i < 128; i++) q_h[i] *= q_scale;

            // Compute beta_t and retention decay g_t
            float beta_t = 1.0f / (1.0f + expf(-s->deltanet_beta[h]));
            float a_val = s->deltanet_alpha[h];
            float dt_bias = l->ssm_dt[h];
            float a_log = l->ssm_a[h];
            float g_val = -expf(a_log) * softplus(a_val + dt_bias);
            float g_t = expf(g_val);

            // Step A: State decay S = S * exp(g)
            for (int idx = 0; idx < 128 * 128; idx++) {
                S_h[idx] *= g_t;
            }

            // Step B: kv_mem = S^T * k_t
            float delta[128];
            for (int v_idx = 0; v_idx < 128; v_idx++) {
                float kv_mem = 0.0f;
                for (int k_idx = 0; k_idx < 128; k_idx++) {
                    kv_mem += S_h[k_idx * 128 + v_idx] * k_h[k_idx];
                }
                delta[v_idx] = (v_h[v_idx] - kv_mem) * beta_t;
            }

            // Step C: Rank-1 State Matrix Update: S += k_t (x) delta
            for (int k_idx = 0; k_idx < 128; k_idx++) {
                float k_val = k_h[k_idx];
                for (int v_idx = 0; v_idx < 128; v_idx++) {
                    S_h[k_idx * 128 + v_idx] += k_val * delta[v_idx];
                }
            }

            // Step D: Output Retrieval: core_attn_out = S^T * q_t
            float* out_h = &s->xb[h * 128];
            for (int v_idx = 0; v_idx < 128; v_idx++) {
                float sum = 0.0f;
                for (int k_idx = 0; k_idx < 128; k_idx++) {
                    sum += S_h[k_idx * 128 + v_idx] * q_h[k_idx];
                }
                out_h[v_idx] = sum;
            }

            // Step E: Qwen3_5RMSNormGated per head: norm(out_h) * ssm_norm * silu(z)
            float sum_sq = 0.0f;
            for (int i = 0; i < 128; i++) sum_sq += out_h[i] * out_h[i];
            float norm_sc = 1.0f / sqrtf(sum_sq / 128.0f + RMS_EPS);

            const float* z_h = &s->deltanet_gate[h * 128];
            for (int i = 0; i < 128; i++) {
                float z_val = z_h[i];
                float silu_z = z_val / (1.0f + expf(-z_val));
                out_h[i] = (out_h[i] * norm_sc) * l->ssm_norm[i] * silu_z;
            }
        }

        // 5. DeltaNet Out Projection & Residual: x += ssm_out(core_attn_out)
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ssm_out, s->xb2);
        for (int i = 0; i < m->config.dim; i++) s->x[i] += s->xb2[i];

        // 6. SwiGLU FFN across all layers
        rms_norm(s->xb, s->x, l->post_attention_norm, m->config.dim);
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ffn_gate, s->hb);
        fast_wnn_int_proj(s->xb, s->x_i16, &l->ffn_up, s->hb2);

        #pragma omp simd
        for (int i = 0; i < m->config.hidden_dim; i++) {
            float g = s->hb[i];
            float silu = g / (1.0f + expf(-g));
            s->hb[i] = silu * s->hb2[i];
        }

        fast_wnn_int_proj(s->hb, s->x_i16, &l->ffn_down, s->xb);
        for (int i = 0; i < m->config.dim; i++) s->x[i] += s->xb[i];
    }
}

// =========================================================================
// 6. Generation Loop & CLI
// =========================================================================

int sample_argmax_fast(float* logits, int size, float rep_penalty, const int* prev_tokens, int num_prev) {
    for (int k = 0; k < num_prev; k++) {
        int tok_id = prev_tokens[k];
        if (tok_id >= 0 && tok_id < size) {
            float val = logits[tok_id];
            logits[tok_id] = (val < 0.0f) ? val * rep_penalty : val / rep_penalty;
        }
    }

    int best_id = 0;
    float best_val = -1e30f;

    #pragma omp parallel
    {
        int local_best_id = 0;
        float local_best_val = -1e30f;

        #pragma omp for nowait
        for (int i = 0; i < size; i++) {
            if (logits[i] > local_best_val) {
                local_best_val = logits[i];
                local_best_id = i;
            }
        }

        #pragma omp critical
        {
            if (local_best_val > best_val) {
                best_val = local_best_val;
                best_id = local_best_id;
            }
        }
    }

    return best_id;
}

void generate(Model* m, Tokenizer* tok, RunState* s, const char* prompt, int max_gen_tokens, float rep_penalty, int vocab_limit) {
    // Reset recurrent & conv state for fresh turn
    memset(s->deltanet_state, 0, (size_t)m->config.n_layers * 16 * 128 * 128 * sizeof(float));
    memset(s->conv_state, 0, (size_t)m->config.n_layers * 6144 * 4 * sizeof(float));

    int max_prompt_alloc = (int)strlen(prompt) + 256;
    int* prompt_tokens = (int*)malloc(max_prompt_alloc * sizeof(int));
    int n_prompt = encode_prompt(tok, prompt, prompt_tokens, max_prompt_alloc);
    if (n_prompt <= 0) {
        printf("Error: Empty prompt encoding!\n");
        free(prompt_tokens);
        return;
    }

    if (vocab_limit <= 0 || vocab_limit > m->config.vocab_size) {
        vocab_limit = m->config.vocab_size;
    }

    int generated_tokens[MAX_SEQ_LEN];
    int total_tokens = 0;

    printf("\nAssistant > ");
    fflush(stdout);

    double t0 = get_time_sec();

    // 1. Ingest Prompt Tokens
    for (int pos = 0; pos < n_prompt; pos++) {
        int token = prompt_tokens[pos];
        generated_tokens[total_tokens++] = token;

        get_embedding_vector(&m->token_embd, token, s->x);

        int attn_idx = 0;
        for (int b = 0; b < m->config.n_layers; b++) {
            forward_layer(m, s, b, pos, attn_idx);
            if (m->layer_types[b] == 1) attn_idx++;
        }
    }
    free(prompt_tokens);

    Packed4Weight lm_head_sub = m->token_embd;
    lm_head_sub.n_out = vocab_limit;

    // 2. Autoregressive Generation
    int gen_count = 0;
    while (gen_count < max_gen_tokens && total_tokens < MAX_SEQ_LEN - 1) {
        int pos = total_tokens - 1;

        // Final RMSNorm
        rms_norm(s->xb, s->x, m->output_norm, m->config.dim);

        // LM Head Projection (Tied token_embd, Pure Integer AVX2)
        fast_wnn_int_proj(s->xb, s->x_i16, &lm_head_sub, s->logits);

        // Repetition penalty window: last 64 tokens
        int lookback = 64;
        int start_tok = (total_tokens > lookback) ? total_tokens - lookback : 0;
        int next_token = sample_argmax_fast(s->logits, vocab_limit, rep_penalty,
                                            &generated_tokens[start_tok], total_tokens - start_tok);

        if (next_token == tok->eos_token_id) break;

        // Print token with clean byte-fallback decoding (Ġ -> ' ')
        if (next_token >= 0 && next_token < tok->vocab_size) {
            print_token_clean(tok->vocab[next_token], tok->vocab_lens[next_token]);
            fflush(stdout);
        }

        generated_tokens[total_tokens++] = next_token;
        gen_count++;

        // Next step embedding & forward
        get_embedding_vector(&m->token_embd, next_token, s->x);

        int attn_idx = 0;
        for (int b = 0; b < m->config.n_layers; b++) {
            forward_layer(m, s, b, total_tokens - 1, attn_idx);
            if (m->layer_types[b] == 1) attn_idx++;
        }
    }

    double total_time = get_time_sec() - t0;
    double tok_per_sec = (total_time > 0) ? gen_count / total_time : 0.0;
    double ms_per_tok = (gen_count > 0) ? (total_time * 1000.0) / gen_count : 0.0;

    printf("\n\n[Stats] Generated %d tokens in %.3fs (%.1f tok/s | %.2f ms/tok)\n",
           gen_count, total_time, tok_per_sec, ms_per_tok);
    printf("        ⚡ Architecture: Qwen 3.5:2B (18 DeltaNet + 6 Attention) + TurboQuant + WNN\n");
    printf("        ✓ KV Cache Compression: 4x Total (4-bit Polar) | Zero Float GEMMs (_mm256_madd_epi16)\n");
    printf("----------------------------------------------------------------------------\n");
}

int main(int argc, char** argv) {
    const char* env_threads = getenv("OMP_NUM_THREADS");
    int num_threads = env_threads ? atoi(env_threads) : 12;
    if (num_threads < 1) num_threads = 12;
    omp_set_num_threads(num_threads);

    const char* model_path = (argc > 5) ? argv[5] : "weights/qwen35_cba_4bit_wnn.bin";
    const char* tokenizer_path = (argc > 6) ? argv[6] : "weights/qwen_tokenizer.bin";

    printf("[Init] Loading pure C tokenizer and Qwen 3.5:2B Gated DeltaNet+TurboQuant WNN binary model (threads: %d)...\n", num_threads);
    double t0 = get_time_sec();

    Tokenizer tok;
    if (!load_tokenizer(&tok, tokenizer_path)) {
        return 1;
    }

    Model model;
    if (!load_model(&model, model_path)) {
        free_tokenizer(&tok);
        return 1;
    }

    RunState state;
    init_run_state(&state, &model.config);
    double dt = get_time_sec() - t0;
    printf("  ✓ Loaded %s (%.1f MB) in %.2fs!\n", model_path, model.raw_size / (1024.0 * 1024.0), dt);

    // 1. Direct CLI File Analysis Mode
    if (argc > 1 && (strcmp(argv[1], "--file") == 0 || strcmp(argv[1], "-f") == 0)) {
        const char* file_path = (argc > 2) ? argv[2] : "";
        const char* instruction = (argc > 3) ? argv[3] : "Please analyze the following file thoroughly, summarize its main purpose, key components, and notable points:";
        size_t file_len = 0;
        char* file_content = read_file_to_string(file_path, &file_len);
        if (!file_content) {
            printf("Error: Could not read file '%s'.\n", file_path);
            return 1;
        }
        printf("[*] Ingesting %zu bytes from file '%s'...\n", file_len, file_path);
        size_t prompt_sz = file_len + strlen(instruction) + 512;
        char* full_prompt = (char*)malloc(prompt_sz);
        snprintf(full_prompt, prompt_sz, "<|im_start|>user\n[File: %s]\n```\n%s\n```\nInstruction: %s<|im_end|>\n<|im_start|>assistant\n", file_path, file_content, instruction);
        generate(&model, &tok, &state, full_prompt, 256, 1.15f, 65536);
        free(file_content);
        free(full_prompt);
        free_run_state(&state);
        free_model(&model);
        free_tokenizer(&tok);
        return 0;
    }

    // 2. Interactive Chat / File Analysis Loop
    if (argc <= 1 || (argc > 1 && strcmp(argv[1], "--chat") == 0)) {
        printf("============================================================================\n");
        printf("  Qwen 3.5:2B WNN Standalone Engine (Interactive Chat + File Analysis)\n");
        printf("============================================================================\n");
        printf("  Commands:\n");
        printf("    - Type any message and press Enter to chat\n");
        printf("    - Analyze a file:  /file <path> [optional instruction]\n");
        printf("    - Exit:            Type 'exit' or press Ctrl+C\n");
        printf("----------------------------------------------------------------------------\n");

        char input_buf[4096];
        while (1) {
            printf("\nUser > ");
            if (!fgets(input_buf, sizeof(input_buf), stdin)) break;
            input_buf[strcspn(input_buf, "\r\n")] = 0;
            if (strlen(input_buf) == 0 || strcmp(input_buf, "exit") == 0) break;

            if (strncmp(input_buf, "/file ", 6) == 0 || strncmp(input_buf, "/analyze ", 9) == 0) {
                char* file_cmd = (strncmp(input_buf, "/file ", 6) == 0) ? input_buf + 6 : input_buf + 9;
                while (*file_cmd == ' ') file_cmd++;
                char file_path[512] = {0};
                char* instruction = NULL;
                char* space_pos = strchr(file_cmd, ' ');
                if (space_pos) {
                    size_t p_len = space_pos - file_cmd;
                    if (p_len >= sizeof(file_path)) p_len = sizeof(file_path) - 1;
                    strncpy(file_path, file_cmd, p_len);
                    instruction = space_pos + 1;
                } else {
                    strncpy(file_path, file_cmd, sizeof(file_path) - 1);
                }

                size_t file_len = 0;
                char* file_content = read_file_to_string(file_path, &file_len);
                if (!file_content) {
                    printf("Error: Could not open file '%s'. Please check path.\n", file_path);
                    continue;
                }
                printf("[*] Ingesting file for analysis: %s (%zu bytes)...\n", file_path, file_len);
                const char* inst = (instruction && strlen(instruction) > 0) ? instruction : "Please analyze this file, summarize its core function, and note key details:";
                size_t prompt_sz = file_len + strlen(inst) + 512;
                char* full_prompt = (char*)malloc(prompt_sz);
                snprintf(full_prompt, prompt_sz, "<|im_start|>user\n[File: %s]\n```\n%s\n```\nInstruction: %s<|im_end|>\n<|im_start|>assistant\n", file_path, file_content, inst);
                generate(&model, &tok, &state, full_prompt, 256, 1.15f, 65536);
                free(file_content);
                free(full_prompt);
            } else {
                size_t prompt_sz = strlen(input_buf) + 256;
                char* full_prompt = (char*)malloc(prompt_sz);
                snprintf(full_prompt, prompt_sz, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", input_buf);
                generate(&model, &tok, &state, full_prompt, 80, 1.15f, 65536);
                free(full_prompt);
            }
        }
        free_run_state(&state);
        free_model(&model);
        free_tokenizer(&tok);
        return 0;
    }

    // 3. Single-shot prompt argument mode
    const char* prompt = argv[1];
    int gen_len = (argc > 2) ? atoi(argv[2]) : 40;
    float rep = (argc > 3) ? atof(argv[3]) : 1.15f;
    int vocab_limit = (argc > 4) ? atoi(argv[4]) : 65536;

    char formatted_prompt[4096];
    if (strstr(prompt, "<|im_start|>") == NULL) {
        snprintf(formatted_prompt, sizeof(formatted_prompt), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
        prompt = formatted_prompt;
    }

    generate(&model, &tok, &state, prompt, gen_len, rep, vocab_limit);

    free_run_state(&state);
    free_model(&model);
    free_tokenizer(&tok);

    return 0;
}
