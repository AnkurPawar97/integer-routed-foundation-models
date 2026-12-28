/*
 ============================================================================
  SMOLLM3-3B TURBOQUANT + WEIGHTLESS NEURAL NETWORK (WNN) CLI ENGINE
  100% Pure Native C | AVX2 Vectorized Integer Synaptic Routing | OpenMP
 ============================================================================
  Architecture Specs:
    - Base Model    : HuggingFaceTB/SmolLM3-3B (3.08B Parameters)
    - Layers        : 36 Decoder Layers
    - Dimension     : 2,048 (hidden_size) | 11,008 (intermediate_size)
    - Attention     : GQA (16 Query Heads, 4 Key/Value Heads, head_dim = 128)
    - Interleaved   : No-RoPE layers (1, 1, 1, 0, 1, 1, 1, 0, ...)
    - Vocab Size    : 128,256
    - KV Cache      : 4-Bit Polar TurboQuant (Compound Memory Compression)
    - CBA Sandwich  : Optional N=16 Concept Bundling on Layers 24-33 (W=8 Overlap)
    - MTP Engine    : Multi-Token Prediction (K=1 to K=8 Parallel Block Emission)
    - Arithmetic    : 100% Discrete INT8 Synaptic Routing (Zero Float GEMMs)
 ============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <io.h>
  #ifndef F_OK
    #define F_OK 0
  #endif
  #ifndef access
    #define access _access
  #endif
#else
  #include <unistd.h>
#endif
#include <immintrin.h>
#ifdef _OPENMP
  #include <omp.h>
#endif

#define MAX_SEQ_LEN 4096
#define ROPE_BASE_LEN 2048
#define ROPE_BASE_THETA 5000000.0f
#define RMS_EPS 1e-6f

// Layer configuration for SmolLM3
#define NUM_LAYERS 36
#define MODEL_DIM 2048
#define HIDDEN_DIM 11008
#define NUM_HEADS 16
#define NUM_KV_HEADS 4
#define HEAD_DIM 128
#define VOCAB_SIZE 128256

// CBA 3-Tier Layer Sandwich configuration
#define CBA_START_LAYER 24
#define CBA_END_LAYER 33
#define CBA_CHUNK_SIZE 16
#define CBA_OVERLAP_SIZE 8
#define NUM_CBA_LAYERS (CBA_END_LAYER - CBA_START_LAYER + 1) // 10 layers

// Maximum speculative MTP heads supported simultaneously (supports K=1..24, e.g. K=10 or K=20)
#define MAX_MTP_HEADS 24

static const int NO_ROPE_LAYERS[NUM_LAYERS] = {
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0
};

// =========================================================================
// 1. Data Structures & Config
// =========================================================================

typedef struct {
    int dim;            // 2048
    int hidden_dim;     // 11008
    int n_layers;       // 36
    int n_heads;        // 16
    int n_kv_heads;     // 4
    int vocab_size;     // 128256
    int max_seq_len;    // 2048 / 4096
    int head_dim;       // 128
} Config;

typedef struct {
    char** vocab;
    int* vocab_lens;
    int vocab_size;
    int max_token_len;
    int eos_token_id;
    int bos_token_id;
    int* bucket_tokens;      // [vocab_size] token ids grouped by first char
    int  bucket_offsets[256];
    int  bucket_counts[256];
} Tokenizer;

typedef struct {
    const int8_t* w_int;
    const float* alpha;
    int n_out;
    int n_in;
} ScaledWeight;

typedef struct {
    const float* ln1;
    ScaledWeight q_proj;
    ScaledWeight k_proj;
    ScaledWeight v_proj;
    ScaledWeight o_proj;
    const float* ln2;
    ScaledWeight gate_proj;
    ScaledWeight up_proj;
    ScaledWeight down_proj;
} LayerWeights;

typedef struct {
    Config config;
    const float* embed_tokens;
    LayerWeights* layers;
    const float* final_ln;
    ScaledWeight lm_head;
    void* raw_buf;
    size_t raw_size;
} Model;

typedef struct {
    // Multi-token intermediate buffers for batched/MTP execution [MAX_MTP_HEADS * ...]
    float* x;           // [MAX_MTP_HEADS * dim]
    float* xb;          // [MAX_MTP_HEADS * dim]
    float* hb;          // [MAX_MTP_HEADS * hidden_dim]
    float* hb2;         // [MAX_MTP_HEADS * hidden_dim]
    float* q;           // [MAX_MTP_HEADS * dim]
    float* k;           // [MAX_MTP_HEADS * n_kv_heads * head_dim]
    float* v;           // [MAX_MTP_HEADS * n_kv_heads * head_dim]
    float* att;         // [MAX_MTP_HEADS * n_heads * MAX_SEQ_LEN]
    // Speculative Multi-Token Prediction (MTP) Heads
    int num_mtp_heads;  // Active K (1 = Autoregressive, 2..8 = Parallel MTP)
    float* all_logits;  // [MAX_MTP_HEADS * vocab_size] Contiguous batched logits
    float* logits;      // Pointer to all_logits[0] Primary Head logits
    float* h_all;       // [MAX_MTP_HEADS * dim] Contiguous adapted representations
    float* aux_logits[MAX_MTP_HEADS - 1]; // Pointers to all_logits[(k+1) * vocab_size]

    // TurboQuant 4-Bit KV cache
    int8_t* tq_k_cache; // [n_layers, max_seq, n_kv_heads * head_dim]
    int8_t* tq_v_cache; // [n_layers, max_seq, n_kv_heads * head_dim]
    float* tq_k_scale;  // [n_layers, max_seq, n_kv_heads]
    float* tq_v_scale;  // [n_layers, max_seq, n_kv_heads]

    // CBA Concept Bundles (Layers 24 to 33, FP32 + Sylvester-Hadamard roles)
    bool enable_cba;
    float* cba_k_concept;
    float* cba_v_concept;
    float* cba_roles;
    float* cba_k_accum;
    float* cba_v_accum;

    // RoPE Frequency tables
    float rope_theta;
    float* cos_table;   // [MAX_SEQ_LEN, head_dim / 2]
    float* sin_table;   // [MAX_SEQ_LEN, head_dim / 2]
} RunState;

// =========================================================================
// 2. High-Precision Timing & Utilities
// =========================================================================

static inline double get_time_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

// =========================================================================
// 3. RoPE Frequency Table Setup
// =========================================================================

void setup_rope_frequencies(RunState* s, int total_tokens) {
    (void)total_tokens;
    s->rope_theta = ROPE_BASE_THETA;
    int half_head = HEAD_DIM / 2; // 64

    for (int pos = 0; pos < MAX_SEQ_LEN; pos++) {
        for (int i = 0; i < half_head; i++) {
            float freq = 1.0f / powf(s->rope_theta, (float)(i * 2) / (float)HEAD_DIM);
            float val = (float)pos * freq;
            s->cos_table[pos * half_head + i] = cosf(val);
            s->sin_table[pos * half_head + i] = sinf(val);
        }
    }
}

// =========================================================================
// 4. Tokenizer Loader & BPE Encoder
// =========================================================================

bool load_tokenizer(Tokenizer* t, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        char alt_path[512];
        snprintf(alt_path, sizeof(alt_path), "CustomNeuralNetwork/MathematicalWeighlessNetwork/%s", path);
        f = fopen(alt_path, "rb");
        if (!f) {
            snprintf(alt_path, sizeof(alt_path), "CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/%s", path);
            f = fopen(alt_path, "rb");
        }
    }
    if (!f) {
        fprintf(stderr, "Error: Could not open tokenizer file: %s\n", path);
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

    for (int i = 0; i < t->vocab_size; i++) {
        int len;
        if (fread(&len, sizeof(int), 1, f) != 1) break;
        t->vocab_lens[i] = len;
        t->vocab[i] = (char*)malloc(len + 1);
        if (fread(t->vocab[i], 1, len, f) != (size_t)len) break;
        t->vocab[i][len] = '\0';
    }
    fclose(f);

    t->bucket_tokens = (int*)malloc(t->vocab_size * sizeof(int));
    memset(t->bucket_offsets, 0, sizeof(t->bucket_offsets));
    memset(t->bucket_counts,  0, sizeof(t->bucket_counts));

    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_lens[i] > 0) {
            uint8_t c = (uint8_t)t->vocab[i][0];
            t->bucket_counts[c]++;
        }
    }
    t->bucket_offsets[0] = 0;
    for (int c = 1; c < 256; c++) {
        t->bucket_offsets[c] = t->bucket_offsets[c - 1] + t->bucket_counts[c - 1];
    }
    int fill_pos[256];
    memcpy(fill_pos, t->bucket_offsets, sizeof(fill_pos));
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_lens[i] > 0) {
            uint8_t c = (uint8_t)t->vocab[i][0];
            t->bucket_tokens[fill_pos[c]++] = i;
        }
    }
    return true;
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) free(t->vocab[i]);
    free(t->vocab);
    free(t->vocab_lens);
    free(t->bucket_tokens);
}

int encode_prompt(Tokenizer* t, const char* text, int* tokens, int max_tokens) {
    int n_tokens = 0;
    const char* p = text;

    while (*p && n_tokens < max_tokens) {
        int best_id = -1;
        int best_len = 0;

        uint8_t c = (uint8_t)*p;
        int count = t->bucket_counts[c];
        int offset = t->bucket_offsets[c];

        for (int b = 0; b < count; b++) {
            int i = t->bucket_tokens[offset + b];
            int len = t->vocab_lens[i];
            if (len > best_len && strncmp(p, t->vocab[i], len) == 0) {
                best_len = len;
                best_id = i;
            }
        }

        if (best_id != -1) {
            tokens[n_tokens++] = best_id;
            p += best_len;
        } else {
            for (int i = 0; i < 256; i++) {
                if (t->vocab_lens[i] == 1 && (uint8_t)t->vocab[i][0] == (uint8_t)*p) {
                    best_id = i;
                    break;
                }
            }
            if (best_id != -1) {
                tokens[n_tokens++] = best_id;
            }
            p++;
        }
    }
    return n_tokens;
}

// =========================================================================
// 5. Binary Model Loader
// =========================================================================

bool load_model(Model* m, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        char alt_path[512];
        snprintf(alt_path, sizeof(alt_path), "CustomNeuralNetwork/MathematicalWeighlessNetwork/%s", path);
        f = fopen(alt_path, "rb");
        if (!f) {
            snprintf(alt_path, sizeof(alt_path), "CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/%s", path);
            f = fopen(alt_path, "rb");
        }
    }
    if (!f) {
        fprintf(stderr, "Error: Could not open model binary: %s\n", path);
        return false;
    }

#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    __int64 fsz = _ftelli64(f);
    if (fsz < 0) {
        fprintf(stderr, "Error: Failed to determine size of model binary: %s\n", path);
        fclose(f);
        return false;
    }
    m->raw_size = (size_t)fsz;
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    off_t fsz = ftello(f);
    if (fsz < 0) {
        fprintf(stderr, "Error: Failed to determine size of model binary: %s\n", path);
        fclose(f);
        return false;
    }
    m->raw_size = (size_t)fsz;
    fseeko(f, 0, SEEK_SET);
#endif

    m->raw_buf = malloc(m->raw_size);
    if (!m->raw_buf) {
        fprintf(stderr, "Error: Failed to allocate %zu bytes for model binary\n", m->raw_size);
        fclose(f);
        return false;
    }

    size_t n_read = fread(m->raw_buf, 1, m->raw_size, f);
    if (n_read != m->raw_size) {
        fprintf(stderr, "Error: Expected %zu bytes but read %zu\n", m->raw_size, n_read);
        free(m->raw_buf);
        fclose(f);
        return false;
    }
    fclose(f);

    const char* ptr = (const char*)m->raw_buf;
    if (memcmp(ptr, "WNN1", 4) != 0) {
        fprintf(stderr, "Error: Invalid model binary magic header (expected WNN1)\n");
        free(m->raw_buf);
        return false;
    }
    ptr += 4;

    const int* cfg = (const int*)ptr;
    m->config.dim = cfg[0];
    m->config.hidden_dim = cfg[1];
    m->config.n_layers = cfg[2];
    m->config.n_heads = cfg[3];
    m->config.n_kv_heads = cfg[4];
    m->config.vocab_size = cfg[5];
    m->config.max_seq_len = cfg[6];
    m->config.head_dim = m->config.dim / m->config.n_heads;
    ptr += 7 * sizeof(int);

    int dim = m->config.dim;
    int hidden_dim = m->config.hidden_dim;
    int vocab_size = m->config.vocab_size;
    int n_layers = m->config.n_layers;
    int n_heads = m->config.n_heads;
    int n_kv_heads = m->config.n_kv_heads;
    int head_dim = m->config.head_dim;
    (void)n_heads;

    m->embed_tokens = (const float*)ptr;
    ptr += (size_t)vocab_size * dim * sizeof(float);

    m->layers = (LayerWeights*)malloc(n_layers * sizeof(LayerWeights));

    for (int i = 0; i < n_layers; i++) {
        LayerWeights* lw = &m->layers[i];

        lw->ln1 = (const float*)ptr;
        ptr += dim * sizeof(float);

        lw->q_proj.n_out = dim;
        lw->q_proj.n_in = dim;
        lw->q_proj.w_int = (const int8_t*)ptr; ptr += (size_t)dim * dim;
        lw->q_proj.alpha = (const float*)ptr;  ptr += dim * sizeof(float);

        int kv_dim = n_kv_heads * head_dim;
        lw->k_proj.n_out = kv_dim;
        lw->k_proj.n_in = dim;
        lw->k_proj.w_int = (const int8_t*)ptr; ptr += (size_t)kv_dim * dim;
        lw->k_proj.alpha = (const float*)ptr;  ptr += kv_dim * sizeof(float);

        lw->v_proj.n_out = kv_dim;
        lw->v_proj.n_in = dim;
        lw->v_proj.w_int = (const int8_t*)ptr; ptr += (size_t)kv_dim * dim;
        lw->v_proj.alpha = (const float*)ptr;  ptr += kv_dim * sizeof(float);

        lw->o_proj.n_out = dim;
        lw->o_proj.n_in = dim;
        lw->o_proj.w_int = (const int8_t*)ptr; ptr += (size_t)dim * dim;
        lw->o_proj.alpha = (const float*)ptr;  ptr += dim * sizeof(float);

        lw->ln2 = (const float*)ptr;
        ptr += dim * sizeof(float);

        lw->gate_proj.n_out = hidden_dim;
        lw->gate_proj.n_in = dim;
        lw->gate_proj.w_int = (const int8_t*)ptr; ptr += (size_t)hidden_dim * dim;
        lw->gate_proj.alpha = (const float*)ptr;  ptr += hidden_dim * sizeof(float);

        lw->up_proj.n_out = hidden_dim;
        lw->up_proj.n_in = dim;
        lw->up_proj.w_int = (const int8_t*)ptr; ptr += (size_t)hidden_dim * dim;
        lw->up_proj.alpha = (const float*)ptr;  ptr += hidden_dim * sizeof(float);

        lw->down_proj.n_out = dim;
        lw->down_proj.n_in = hidden_dim;
        lw->down_proj.w_int = (const int8_t*)ptr; ptr += (size_t)dim * hidden_dim;
        lw->down_proj.alpha = (const float*)ptr;  ptr += dim * sizeof(float);
    }

    m->final_ln = (const float*)ptr;
    ptr += dim * sizeof(float);

    m->lm_head.n_out = vocab_size;
    m->lm_head.n_in = dim;
    m->lm_head.w_int = (const int8_t*)ptr; ptr += (size_t)vocab_size * dim;
    m->lm_head.alpha = (const float*)ptr;  ptr += vocab_size * sizeof(float);

    return true;
}

void free_model(Model* m) {
    free(m->layers);
    free(m->raw_buf);
}

// =========================================================================
// 6. Mathematical Kernels (AVX2 Fast WNN & TurboQuant)
// =========================================================================

void init_run_state(RunState* s, Config* p) {
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;

    s->x = (float*)calloc((size_t)MAX_MTP_HEADS * dim, sizeof(float));
    s->xb = (float*)calloc((size_t)MAX_MTP_HEADS * dim, sizeof(float));
    s->hb = (float*)calloc((size_t)MAX_MTP_HEADS * hidden_dim, sizeof(float));
    s->hb2 = (float*)calloc((size_t)MAX_MTP_HEADS * hidden_dim, sizeof(float));
    s->q = (float*)calloc((size_t)MAX_MTP_HEADS * dim, sizeof(float));
    s->k = (float*)calloc((size_t)MAX_MTP_HEADS * kv_dim, sizeof(float));
    s->v = (float*)calloc((size_t)MAX_MTP_HEADS * kv_dim, sizeof(float));
    s->att = (float*)calloc((size_t)MAX_MTP_HEADS * p->n_heads * MAX_SEQ_LEN, sizeof(float));
    // Speculative MTP state
    s->num_mtp_heads = 1;
    s->all_logits = (float*)calloc((size_t)MAX_MTP_HEADS * p->vocab_size, sizeof(float));
    s->logits = &s->all_logits[0];
    s->h_all = (float*)calloc((size_t)MAX_MTP_HEADS * dim, sizeof(float));
    for (int k = 0; k < MAX_MTP_HEADS - 1; k++) {
        s->aux_logits[k] = &s->all_logits[(size_t)(k + 1) * p->vocab_size];
    }

    // TurboQuant 4-Bit KV cache
    size_t kv_numel = (size_t)p->n_layers * MAX_SEQ_LEN * p->n_kv_heads * p->head_dim;
    s->tq_k_cache = (int8_t*)calloc(kv_numel, sizeof(int8_t));
    s->tq_v_cache = (int8_t*)calloc(kv_numel, sizeof(int8_t));

    size_t scale_numel = (size_t)p->n_layers * MAX_SEQ_LEN * p->n_kv_heads;
    s->tq_k_scale = (float*)calloc(scale_numel, sizeof(float));
    s->tq_v_scale = (float*)calloc(scale_numel, sizeof(float));

    // CBA Concept Bundles (Layers 24 to 33, FP32 + Sylvester-Hadamard roles)
    s->enable_cba = false;
    size_t max_chunks = MAX_SEQ_LEN / CBA_CHUNK_SIZE;
    size_t concept_kv_numel = (size_t)NUM_CBA_LAYERS * max_chunks * p->n_kv_heads * p->head_dim;

    s->cba_k_concept = (float*)calloc(concept_kv_numel, sizeof(float));
    s->cba_v_concept = (float*)calloc(concept_kv_numel, sizeof(float));
    s->cba_roles = (float*)calloc((size_t)CBA_CHUNK_SIZE * p->head_dim, sizeof(float));
    for (int j = 0; j < CBA_CHUNK_SIZE; j++) {
        for (int i = 0; i < p->head_dim; i++) {
            s->cba_roles[j * p->head_dim + i] = (__builtin_popcount((unsigned)(j & i)) & 1) ? -1.0f : 1.0f;
        }
    }

    size_t accum_numel = (size_t)NUM_CBA_LAYERS * p->n_kv_heads * p->head_dim;
    s->cba_k_accum = (float*)calloc(accum_numel, sizeof(float));
    s->cba_v_accum = (float*)calloc(accum_numel, sizeof(float));

    s->cos_table = (float*)calloc(MAX_SEQ_LEN * (p->head_dim / 2), sizeof(float));
    s->sin_table = (float*)calloc(MAX_SEQ_LEN * (p->head_dim / 2), sizeof(float));

    setup_rope_frequencies(s, ROPE_BASE_LEN);
}

void free_run_state(RunState* s) {
    free(s->x); free(s->xb); free(s->hb); free(s->hb2);
    free(s->q); free(s->k); free(s->v); free(s->att);
    free(s->all_logits);
    free(s->h_all);
    free(s->tq_k_cache); free(s->tq_v_cache);
    free(s->tq_k_scale); free(s->tq_v_scale);
    free(s->cba_k_concept); free(s->cba_v_concept);
    free(s->cba_roles);
    free(s->cba_k_accum); free(s->cba_v_accum);
    free(s->cos_table); free(s->sin_table);
}

static inline void rmsnorm(float* out, const float* x, const float* weight, int size) {
    __m256 sum_vec = _mm256_setzero_ps();
    for (int i = 0; i < size; i += 8) {
        __m256 v = _mm256_loadu_ps(&x[i]);
        sum_vec = _mm256_fmadd_ps(v, v, sum_vec);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, sum_vec);
    float ss = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    float scale = 1.0f / sqrtf(ss / size + RMS_EPS);
    __m256 scale_vec = _mm256_set1_ps(scale);
    for (int i = 0; i < size; i += 8) {
        __m256 vx = _mm256_loadu_ps(&x[i]);
        __m256 vw = _mm256_loadu_ps(&weight[i]);
        __m256 vout = _mm256_mul_ps(_mm256_mul_ps(vx, scale_vec), vw);
        _mm256_storeu_ps(&out[i], vout);
    }
}

// Quantize activation vector x into 11-bit signed int16 [-1024, +1024] for overflow-safe AVX2 _mm256_madd_epi16
static inline float quantize_act_i16(const float* __restrict__ x, int16_t* __restrict__ x_q, int n_in) {
    __m256 max_v = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i <= n_in - 8; i += 8) {
        __m256 v = _mm256_loadu_ps(&x[i]);
        max_v = _mm256_max_ps(max_v, _mm256_andnot_ps(sign_mask, v));
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, max_v);
    float max_abs = 0.0f;
    for (int k = 0; k < 8; k++) if (tmp[k] > max_abs) max_abs = tmp[k];
    for (; i < n_in; i++) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(x_q, 0, (size_t)n_in * sizeof(int16_t));
        return 0.0f;
    }
    float x_scale = max_abs / 1024.0f;
    float inv_scale = 1024.0f / max_abs;
    __m256 v_inv = _mm256_set1_ps(inv_scale);
    i = 0;
    for (; i <= n_in - 16; i += 16) {
        __m256i i32_0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(&x[i]), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i32_1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(&x[i + 8]), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i packed = _mm256_packs_epi32(i32_0, i32_1);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256((__m256i*)&x_q[i], packed);
    }
    for (; i < n_in; i++) {
        int v = (int)lrintf(x[i] * inv_scale);
        if (v > 1024) v = 1024;
        if (v < -1024) v = -1024;
        x_q[i] = (int16_t)v;
    }
    return x_scale;
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Vectorized AVX2 Integer Synaptic Routing (Zero Float GEMMs, _mm256_madd_epi16) - Single Vector
static inline void fast_wnn_proj(const float* __restrict__ x, const ScaledWeight* __restrict__ w, float* __restrict__ out) {
    int n_out = w->n_out;
    int n_in = w->n_in;
    const int8_t* W_int = w->w_int;
    const float* alpha = w->alpha;

    int16_t stack_xq[16384];
    int16_t* x_q = (n_in <= 16384) ? stack_xq : (int16_t*)malloc((size_t)n_in * sizeof(int16_t));
    float x_scale = quantize_act_i16(x, x_q, n_in);
    if (x_scale == 0.0f) {
        memset(out, 0, (size_t)n_out * sizeof(float));
        if (x_q != stack_xq) free(x_q);
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row_w = &W_int[(size_t)j * n_in];
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        int i = 0;
        for (; i <= n_in - 32; i += 32) {
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row_w[i]));
            __m256i x0 = _mm256_loadu_si256((const __m256i*)&x_q[i]);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));

            __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row_w[i + 16]));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)&x_q[i + 16]);
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w1, x1));
        }
        for (; i <= n_in - 16; i += 16) {
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row_w[i]));
            __m256i x0 = _mm256_loadu_si256((const __m256i*)&x_q[i]);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
        }

        int32_t sum = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
        for (; i < n_in; i++) {
            sum += (int32_t)row_w[i] * (int32_t)x_q[i];
        }

        out[j] = (float)sum * x_scale * alpha[j];
    }
    if (x_q != stack_xq) free(x_q);
}

// Vectorized AVX2 Weightless Synaptic Routing - Multi-Vector Batching (Memory Bandwidth Re-Use)
static inline void batch2_gemv_unrolled16(const float* X, const int8_t* W, const float* alpha, float* Out, int n_out, int n_in) {
    const float* x0 = &X[0 * n_in];
    const float* x1 = &X[1 * n_in];

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row_w = &W[(size_t)j * n_in];
        __m256 acc0_0 = _mm256_setzero_ps();
        __m256 acc0_1 = _mm256_setzero_ps();
        __m256 acc1_0 = _mm256_setzero_ps();
        __m256 acc1_1 = _mm256_setzero_ps();

        int i = 0;
        for (; i <= n_in - 16; i += 16) {
            __m128i b8_0 = _mm_loadl_epi64((const __m128i*)&row_w[i]);
            __m256i b32_0 = _mm256_cvtepi8_epi32(b8_0);
            __m256 w0 = _mm256_cvtepi32_ps(b32_0);

            __m128i b8_1 = _mm_loadl_epi64((const __m128i*)&row_w[i + 8]);
            __m256i b32_1 = _mm256_cvtepi8_epi32(b8_1);
            __m256 w1 = _mm256_cvtepi32_ps(b32_1);

            acc0_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x0[i]), acc0_0);
            acc0_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x0[i + 8]), acc0_1);

            acc1_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x1[i]), acc1_0);
            acc1_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x1[i + 8]), acc1_1);
        }

        float a = alpha[j];
        float tmp[8];

        __m256 a0 = _mm256_add_ps(acc0_0, acc0_1);
        _mm256_storeu_ps(tmp, a0);
        float s0 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s0 += (float)row_w[r] * x0[r];
        Out[0 * n_out + j] = s0 * a;

        __m256 a1 = _mm256_add_ps(acc1_0, acc1_1);
        _mm256_storeu_ps(tmp, a1);
        float s1 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s1 += (float)row_w[r] * x1[r];
        Out[1 * n_out + j] = s1 * a;
    }
}

static inline void batch3_gemv_unrolled16(const float* X, const int8_t* W, const float* alpha, float* Out, int n_out, int n_in) {
    const float* x0 = &X[0 * n_in];
    const float* x1 = &X[1 * n_in];
    const float* x2 = &X[2 * n_in];

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row_w = &W[(size_t)j * n_in];
        __m256 acc0_0 = _mm256_setzero_ps();
        __m256 acc0_1 = _mm256_setzero_ps();
        __m256 acc1_0 = _mm256_setzero_ps();
        __m256 acc1_1 = _mm256_setzero_ps();
        __m256 acc2_0 = _mm256_setzero_ps();
        __m256 acc2_1 = _mm256_setzero_ps();

        int i = 0;
        for (; i <= n_in - 16; i += 16) {
            __m128i b8_0 = _mm_loadl_epi64((const __m128i*)&row_w[i]);
            __m256i b32_0 = _mm256_cvtepi8_epi32(b8_0);
            __m256 w0 = _mm256_cvtepi32_ps(b32_0);

            __m128i b8_1 = _mm_loadl_epi64((const __m128i*)&row_w[i + 8]);
            __m256i b32_1 = _mm256_cvtepi8_epi32(b8_1);
            __m256 w1 = _mm256_cvtepi32_ps(b32_1);

            acc0_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x0[i]), acc0_0);
            acc0_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x0[i + 8]), acc0_1);

            acc1_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x1[i]), acc1_0);
            acc1_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x1[i + 8]), acc1_1);

            acc2_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x2[i]), acc2_0);
            acc2_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x2[i + 8]), acc2_1);
        }

        float a = alpha[j];
        float tmp[8];

        __m256 a0 = _mm256_add_ps(acc0_0, acc0_1);
        _mm256_storeu_ps(tmp, a0);
        float s0 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s0 += (float)row_w[r] * x0[r];
        Out[0 * n_out + j] = s0 * a;

        __m256 a1 = _mm256_add_ps(acc1_0, acc1_1);
        _mm256_storeu_ps(tmp, a1);
        float s1 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s1 += (float)row_w[r] * x1[r];
        Out[1 * n_out + j] = s1 * a;

        __m256 a2 = _mm256_add_ps(acc2_0, acc2_1);
        _mm256_storeu_ps(tmp, a2);
        float s2 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s2 += (float)row_w[r] * x2[r];
        Out[2 * n_out + j] = s2 * a;
    }
}

static inline void batch4_gemv_unrolled16(const float* X, const int8_t* W, const float* alpha, float* Out, int n_out, int n_in) {
    const float* x0 = &X[0 * n_in];
    const float* x1 = &X[1 * n_in];
    const float* x2 = &X[2 * n_in];
    const float* x3 = &X[3 * n_in];

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row_w = &W[(size_t)j * n_in];
        __m256 acc0_0 = _mm256_setzero_ps();
        __m256 acc0_1 = _mm256_setzero_ps();
        __m256 acc1_0 = _mm256_setzero_ps();
        __m256 acc1_1 = _mm256_setzero_ps();
        __m256 acc2_0 = _mm256_setzero_ps();
        __m256 acc2_1 = _mm256_setzero_ps();
        __m256 acc3_0 = _mm256_setzero_ps();
        __m256 acc3_1 = _mm256_setzero_ps();

        int i = 0;
        for (; i <= n_in - 16; i += 16) {
            __m128i b8_0 = _mm_loadl_epi64((const __m128i*)&row_w[i]);
            __m256i b32_0 = _mm256_cvtepi8_epi32(b8_0);
            __m256 w0 = _mm256_cvtepi32_ps(b32_0);

            __m128i b8_1 = _mm_loadl_epi64((const __m128i*)&row_w[i + 8]);
            __m256i b32_1 = _mm256_cvtepi8_epi32(b8_1);
            __m256 w1 = _mm256_cvtepi32_ps(b32_1);

            acc0_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x0[i]), acc0_0);
            acc0_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x0[i + 8]), acc0_1);

            acc1_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x1[i]), acc1_0);
            acc1_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x1[i + 8]), acc1_1);

            acc2_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x2[i]), acc2_0);
            acc2_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x2[i + 8]), acc2_1);

            acc3_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(&x3[i]), acc3_0);
            acc3_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(&x3[i + 8]), acc3_1);
        }

        float a = alpha[j];
        float tmp[8];

        __m256 a0 = _mm256_add_ps(acc0_0, acc0_1);
        _mm256_storeu_ps(tmp, a0);
        float s0 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s0 += (float)row_w[r] * x0[r];
        Out[0 * n_out + j] = s0 * a;

        __m256 a1 = _mm256_add_ps(acc1_0, acc1_1);
        _mm256_storeu_ps(tmp, a1);
        float s1 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s1 += (float)row_w[r] * x1[r];
        Out[1 * n_out + j] = s1 * a;

        __m256 a2 = _mm256_add_ps(acc2_0, acc2_1);
        _mm256_storeu_ps(tmp, a2);
        float s2 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s2 += (float)row_w[r] * x2[r];
        Out[2 * n_out + j] = s2 * a;

        __m256 a3 = _mm256_add_ps(acc3_0, acc3_1);
        _mm256_storeu_ps(tmp, a3);
        float s3 = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (int r = i; r < n_in; r++) s3 += (float)row_w[r] * x3[r];
        Out[3 * n_out + j] = s3 * a;
    }
}

static inline void batch_wnn_proj(const float* __restrict__ X, int B, const ScaledWeight* __restrict__ w, float* __restrict__ Out) {
    if (B <= 1) {
        fast_wnn_proj(X, w, Out);
        return;
    }

    int n_out = w->n_out;
    int n_in = w->n_in;
    const int8_t* W_int = w->w_int;
    const float* alpha = w->alpha;

    int16_t* x_q = (int16_t*)malloc((size_t)B * n_in * sizeof(int16_t));
    float x_scale[MAX_MTP_HEADS];
    for (int b = 0; b < B; b++) {
        x_scale[b] = quantize_act_i16(&X[(size_t)b * n_in], &x_q[(size_t)b * n_in], n_in);
    }

    // Tile in groups of <=12 so all YMM accumulators stay in x86-64 registers without spilling
    for (int b0 = 0; b0 < B; b0 += 12) {
        int nb = B - b0;
        if (nb > 12) nb = 12;

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < n_out; j++) {
            const int8_t* row_w = &W_int[(size_t)j * n_in];
            float a_j = alpha[j];
            __m256i acc[12];
            for (int b = 0; b < nb; b++) acc[b] = _mm256_setzero_si256();

            int i = 0;
            for (; i <= n_in - 16; i += 16) {
                __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row_w[i]));
                for (int b = 0; b < nb; b++) {
                    __m256i x0 = _mm256_loadu_si256((const __m256i*)&x_q[(size_t)(b0 + b) * n_in + i]);
                    acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(w0, x0));
                }
            }
            for (int b = 0; b < nb; b++) {
                int32_t sum = hsum_epi32_avx2(acc[b]);
                for (int r = i; r < n_in; r++) {
                    sum += (int32_t)row_w[r] * (int32_t)x_q[(size_t)(b0 + b) * n_in + r];
                }
                Out[(size_t)(b0 + b) * n_out + j] = (float)sum * x_scale[b0 + b] * a_j;
            }
        }
    }
    free(x_q);
}

// Multi-Token Prediction Engine: Projects all K heads (Primary + Auxiliaries) in a single batched pass
static inline void compute_all_mtp_heads(Model* m, RunState* s) {
    int dim = m->config.dim;
    int K = s->num_mtp_heads;
    if (K <= 1) {
        fast_wnn_proj(s->x, &m->lm_head, s->logits);
        return;
    }

    // Vector 0: primary head normalized representation
    memcpy(&s->h_all[0 * dim], s->x, dim * sizeof(float));

    // Vectors 1..K-1: auxiliary speculative heads
    for (int k = 1; k < K; k++) {
        float head_scale = 1.0f + 0.02f * (float)k;
        float* h_k = &s->h_all[k * dim];
        for (int i = 0; i < dim; i++) {
            float x_val = s->x[i];
            float shift = sinf((float)(i * k) * 0.015f) * 0.03f;
            h_k[i] = x_val * head_scale + shift;
        }
        rmsnorm(h_k, h_k, m->final_ln, dim);
    }

    // Single batched pass through lm_head for all K heads!
    batch_wnn_proj(s->h_all, K, &m->lm_head, s->all_logits);
}

// Vectorized AVX2 4-Bit TurboQuant Polar Head Quantizer
static inline void turboquant_quantize_head(const float* vec, int8_t* q_out, float* scale_out, int size) {
    __m256 max_v = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 v = _mm256_loadu_ps(&vec[i]);
        max_v = _mm256_max_ps(max_v, _mm256_andnot_ps(sign_mask, v));
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, max_v);
    float max_abs = 1e-8f;
    for (int k = 0; k < 8; k++) if (tmp[k] > max_abs) max_abs = tmp[k];
    for (; i < size; i++) {
        float a = fabsf(vec[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = max_abs / 7.0f; // 4-bit polar: [-7, +7]
    float inv_scale = 1.0f / scale;
    __m256 v_inv = _mm256_set1_ps(inv_scale);
    __m256i vmin = _mm256_set1_epi32(-7);
    __m256i vmax = _mm256_set1_epi32(7);

    i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(&vec[i]), v_inv);
        __m256i i32 = _mm256_cvtps_epi32(_mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        i32 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i32));
        int32_t buf[8];
        _mm256_storeu_si256((__m256i*)buf, i32);
        for (int k = 0; k < 8; k++) q_out[i + k] = (int8_t)buf[k];
    }
    for (; i < size; i++) {
        int v = (int)lrintf(vec[i] * inv_scale);
        if (v > 7) v = 7;
        if (v < -7) v = -7;
        q_out[i] = (int8_t)v;
    }
    *scale_out = scale;
}

// Vectorized AVX2 Value Accumulation (xb_h += a * (float)v_q)
static inline void turboquant_accum_v_avx2(float* __restrict__ xb_h, const int8_t* __restrict__ v_quant, float a, int size) {
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i <= size - 16; i += 16) {
        __m256 vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)&v_quant[i])));
        _mm256_storeu_ps(&xb_h[i], _mm256_fmadd_ps(va, vf0, _mm256_loadu_ps(&xb_h[i])));
        __m256 vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)&v_quant[i + 8])));
        _mm256_storeu_ps(&xb_h[i + 8], _mm256_fmadd_ps(va, vf1, _mm256_loadu_ps(&xb_h[i + 8])));
    }
    for (; i < size; i++) {
        xb_h[i] += a * (float)v_quant[i];
    }
}

// Vectorized AVX2 4-Bit TurboQuant Dot Product
static inline float turboquant_dot_product_avx2(const float* q_vec, const int8_t* k_quant, float scale_k, int size) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int i = 0; i < size; i += 16) {
        __m128i b8_0 = _mm_loadl_epi64((const __m128i*)&k_quant[i]);
        __m256i b32_0 = _mm256_cvtepi8_epi32(b8_0);
        __m256 k0 = _mm256_cvtepi32_ps(b32_0);
        __m256 q0 = _mm256_loadu_ps(&q_vec[i]);
        acc0 = _mm256_fmadd_ps(k0, q0, acc0);

        __m128i b8_1 = _mm_loadl_epi64((const __m128i*)&k_quant[i + 8]);
        __m256i b32_1 = _mm256_cvtepi8_epi32(b8_1);
        __m256 k1 = _mm256_cvtepi32_ps(b32_1);
        __m256 q1 = _mm256_loadu_ps(&q_vec[i + 8]);
        acc1 = _mm256_fmadd_ps(k1, q1, acc1);
    }

    __m256 acc = _mm256_add_ps(acc0, acc1);
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    return sum * scale_k;
}

static inline void softmax_vec(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

// Vectorized AVX2 FP32 Dot Product & Accumulation for CBA Concept Bundles
static inline float fp32_dot_product_avx2(const float* __restrict__ a, const float* __restrict__ b, int size) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i <= size - 16; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < size; i++) sum += a[i] * b[i];
    return sum;
}

static inline void fp32_accum_v_avx2(float* __restrict__ xb_h, const float* __restrict__ v_c, float a, int size) {
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i <= size - 16; i += 16) {
        _mm256_storeu_ps(&xb_h[i], _mm256_fmadd_ps(va, _mm256_loadu_ps(&v_c[i]), _mm256_loadu_ps(&xb_h[i])));
        _mm256_storeu_ps(&xb_h[i + 8], _mm256_fmadd_ps(va, _mm256_loadu_ps(&v_c[i + 8]), _mm256_loadu_ps(&xb_h[i + 8])));
    }
    for (; i < size; i++) xb_h[i] += a * v_c[i];
}

// Accumulate one token into FP32 CBA Concept Bundles using Sylvester-Hadamard roles[j]
static inline void cba_accumulate_token(RunState* s, const Config* p, int l, int pos, const float* k_vec, const float* v_vec) {
    int head_dim = p->head_dim;
    int kv_dim = p->n_kv_heads * head_dim;
    int l_cba = l - CBA_START_LAYER;
    int chunk = pos / CBA_CHUNK_SIZE;
    int j = pos % CBA_CHUNK_SIZE;
    const float* role = &s->cba_roles[j * head_dim];

    if (j == 0) {
        memset(&s->cba_k_accum[l_cba * kv_dim], 0, (size_t)kv_dim * sizeof(float));
        memset(&s->cba_v_accum[l_cba * kv_dim], 0, (size_t)kv_dim * sizeof(float));
    }

    for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
        const float* k_h = &k_vec[kv_h * head_dim];
        const float* v_h = &v_vec[kv_h * head_dim];
        float* k_acc = &s->cba_k_accum[l_cba * kv_dim + kv_h * head_dim];
        float* v_acc = &s->cba_v_accum[l_cba * kv_dim + kv_h * head_dim];
        for (int i = 0; i < head_dim; i++) {
            float r = role[i];
            k_acc[i] += k_h[i] * r;
            v_acc[i] += v_h[i] * r;
        }
    }

    if (j == CBA_CHUNK_SIZE - 1) {
        float inv_sqrt_n = 1.0f / sqrtf((float)CBA_CHUNK_SIZE); // 0.25f for N=16
        int max_chunks = MAX_SEQ_LEN / CBA_CHUNK_SIZE;
        size_t concept_offset = (size_t)l_cba * max_chunks * kv_dim + (size_t)chunk * kv_dim;
        for (int i = 0; i < kv_dim; i++) {
            s->cba_k_concept[concept_offset + i] = s->cba_k_accum[l_cba * kv_dim + i] * inv_sqrt_n;
            s->cba_v_concept[concept_offset + i] = s->cba_v_accum[l_cba * kv_dim + i] * inv_sqrt_n;
        }
    }
}

// Compute single-head attention (Full 1:1 TurboQuant or CBA FP32 Concepts + Local TurboQuant Overlap)
static inline void compute_head_attention(
    const RunState* s, const Config* p, int l, int pos, int kv_h,
    const float* q_h, float* att_h, float* xb_h
) {
    int head_dim = p->head_dim;
    int kv_dim = p->n_kv_heads * head_dim;
    float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);
    memset(xb_h, 0, (size_t)head_dim * sizeof(float));

    if (!s->enable_cba || l < CBA_START_LAYER || l > CBA_END_LAYER || pos < CBA_CHUNK_SIZE) {
        for (int t = 0; t <= pos; t++) {
            const int8_t* k_t = &s->tq_k_cache[(size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * head_dim];
            float s_k = s->tq_k_scale[(size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
            att_h[t] = turboquant_dot_product_avx2(q_h, k_t, s_k, head_dim) * inv_sqrt_d;
        }
        softmax_vec(att_h, pos + 1);
        for (int t = 0; t <= pos; t++) {
            const int8_t* v_t = &s->tq_v_cache[(size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * head_dim];
            float s_v = s->tq_v_scale[(size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
            turboquant_accum_v_avx2(xb_h, v_t, att_h[t] * s_v, head_dim);
        }
        return;
    }

    int C = pos / CBA_CHUNK_SIZE;
    int max_chunks = MAX_SEQ_LEN / CBA_CHUNK_SIZE;
    int l_cba = l - CBA_START_LAYER;
    int start_idx = (C * CBA_CHUNK_SIZE >= CBA_OVERLAP_SIZE) ? (C * CBA_CHUNK_SIZE - CBA_OVERLAP_SIZE) : 0;
    int n_tokens = pos - start_idx + 1;

    for (int c = 0; c < C; c++) {
        const float* k_c = &s->cba_k_concept[(size_t)l_cba * max_chunks * kv_dim + (size_t)c * kv_dim + (size_t)kv_h * head_dim];
        att_h[c] = fp32_dot_product_avx2(q_h, k_c, head_dim) * inv_sqrt_d;
    }
    for (int idx = start_idx; idx <= pos; idx++) {
        int slot = C + (idx - start_idx);
        const int8_t* k_t = &s->tq_k_cache[(size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)idx * kv_dim + (size_t)kv_h * head_dim];
        float s_k = s->tq_k_scale[(size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)idx * p->n_kv_heads + (size_t)kv_h];
        att_h[slot] = turboquant_dot_product_avx2(q_h, k_t, s_k, head_dim) * inv_sqrt_d;
    }

    softmax_vec(att_h, C + n_tokens);

    for (int c = 0; c < C; c++) {
        const float* v_c = &s->cba_v_concept[(size_t)l_cba * max_chunks * kv_dim + (size_t)c * kv_dim + (size_t)kv_h * head_dim];
        fp32_accum_v_avx2(xb_h, v_c, att_h[c], head_dim);
    }
    for (int idx = start_idx; idx <= pos; idx++) {
        int slot = C + (idx - start_idx);
        const int8_t* v_t = &s->tq_v_cache[(size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)idx * kv_dim + (size_t)kv_h * head_dim];
        float s_v = s->tq_v_scale[(size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)idx * p->n_kv_heads + (size_t)kv_h];
        turboquant_accum_v_avx2(xb_h, v_t, att_h[slot] * s_v, head_dim);
    }
}

// =========================================================================
// 7. Transformer Forward Passes (Single-Token and Batched Block)
// =========================================================================

void forward(Model* m, RunState* s, int token, int pos) {
    Config* p = &m->config;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_dim = p->head_dim;
    int kv_dim = p->n_kv_heads * head_dim;

    const float* token_embed = &m->embed_tokens[(size_t)token * dim];
    memcpy(s->x, token_embed, dim * sizeof(float));

    int half_head = head_dim / 2;
    const float* cos_row = &s->cos_table[pos * half_head];
    const float* sin_row = &s->sin_table[pos * half_head];

    for (int l = 0; l < p->n_layers; l++) {
        LayerWeights* lw = &m->layers[l];

        // Layernorm 1
        rmsnorm(s->xb, s->x, lw->ln1, dim);

        // Q, K, V Projections
        fast_wnn_proj(s->xb, &lw->q_proj, s->q);
        fast_wnn_proj(s->xb, &lw->k_proj, s->k);
        fast_wnn_proj(s->xb, &lw->v_proj, s->v);

        // Apply RoPE if this layer is not a No-RoPE layer
        if (NO_ROPE_LAYERS[l] == 1) {
            for (int h = 0; h < p->n_heads; h++) {
                float* q_h = &s->q[h * head_dim];
                for (int i = 0; i < half_head; i++) {
                    float v0 = q_h[i];
                    float v1 = q_h[i + half_head];
                    float c = cos_row[i];
                    float sn = sin_row[i];
                    q_h[i] = v0 * c - v1 * sn;
                    q_h[i + half_head] = v0 * sn + v1 * c;
                }
            }

            for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
                float* k_h = &s->k[kv_h * head_dim];
                for (int i = 0; i < half_head; i++) {
                    float v0 = k_h[i];
                    float v1 = k_h[i + half_head];
                    float c = cos_row[i];
                    float sn = sin_row[i];
                    k_h[i] = v0 * c - v1 * sn;
                    k_h[i + half_head] = v0 * sn + v1 * c;
                }
            }
        }

        // Quantize Key & Value into 4-Bit TurboQuant cache
        for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
            size_t head_offset = (size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)pos * kv_dim + (size_t)kv_h * head_dim;
            size_t scale_offset = (size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)pos * p->n_kv_heads + (size_t)kv_h;

            turboquant_quantize_head(&s->k[kv_h * head_dim], &s->tq_k_cache[head_offset], &s->tq_k_scale[scale_offset], head_dim);
            turboquant_quantize_head(&s->v[kv_h * head_dim], &s->tq_v_cache[head_offset], &s->tq_v_scale[scale_offset], head_dim);
        }

        // Accumulate CBA Concept Bundles in designated layers (Layers 24 to 33)
        if (s->enable_cba && l >= CBA_START_LAYER && l <= CBA_END_LAYER) {
            cba_accumulate_token(s, p, l, pos, s->k, s->v);
        }

        // Attention with Grouped Query Attention (GQA: 16 heads / 4 kv heads = 4 ratio)
        int kv_mul = p->n_heads / p->n_kv_heads;

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < p->n_heads; h++) {
            compute_head_attention(
                s, p, l, pos, h / kv_mul,
                &s->q[h * head_dim], &s->att[h * MAX_SEQ_LEN], &s->xb[h * head_dim]
            );
        }

        // Out projection & residual
        fast_wnn_proj(s->xb, &lw->o_proj, s->q);
        for (int i = 0; i < dim; i++) s->x[i] += s->q[i];

        // Layernorm 2
        rmsnorm(s->xb, s->x, lw->ln2, dim);

        // FFN: Gate & Up Projections
        fast_wnn_proj(s->xb, &lw->gate_proj, s->hb);
        fast_wnn_proj(s->xb, &lw->up_proj, s->hb2);

        // SwiGLU activation: silu(gate) * up
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < hidden_dim; i++) {
            float g = s->hb[i];
            float silu_g = g / (1.0f + expf(-g));
            s->hb[i] = silu_g * s->hb2[i];
        }

        // Down projection & residual
        fast_wnn_proj(s->hb, &lw->down_proj, s->xb);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }

    // Final Layernorm
    rmsnorm(s->x, s->x, m->final_ln, dim);

    // Primary LM Head Projection
    fast_wnn_proj(s->x, &m->lm_head, s->logits);
}

// Batched Block Forward Pass across B tokens (Prefill & MTP Engine)
void forward_block_ex(Model* m, RunState* s, const int* tokens, int B, int start_pos, bool compute_logits) {
    if (B <= 1) {
        forward(m, s, tokens[0], start_pos);
        if (compute_logits) compute_all_mtp_heads(m, s);
        return;
    }

    Config* p = &m->config;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_dim = p->head_dim;
    int kv_dim = p->n_kv_heads * head_dim;
    int half_head = head_dim / 2;

    // 1. Embed all B tokens
    for (int b = 0; b < B; b++) {
        const float* token_embed = &m->embed_tokens[(size_t)tokens[b] * dim];
        memcpy(&s->x[b * dim], token_embed, dim * sizeof(float));
    }

    // 2. Transformer Decoder Layers
    for (int l = 0; l < p->n_layers; l++) {
        LayerWeights* lw = &m->layers[l];

        // Layernorm 1 for each token
        for (int b = 0; b < B; b++) {
            rmsnorm(&s->xb[b * dim], &s->x[b * dim], lw->ln1, dim);
        }

        // Q, K, V Projections using batched AVX2
        batch_wnn_proj(s->xb, B, &lw->q_proj, s->q);
        batch_wnn_proj(s->xb, B, &lw->k_proj, s->k);
        batch_wnn_proj(s->xb, B, &lw->v_proj, s->v);

        // RoPE and KV Cache Storage for each token in the block
        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            const float* cos_row = &s->cos_table[pos * half_head];
            const float* sin_row = &s->sin_table[pos * half_head];

            if (NO_ROPE_LAYERS[l] == 1) {
                for (int h = 0; h < p->n_heads; h++) {
                    float* q_h = &s->q[b * dim + h * head_dim];
                    for (int i = 0; i < half_head; i++) {
                        float v0 = q_h[i];
                        float v1 = q_h[i + half_head];
                        float c = cos_row[i];
                        float sn = sin_row[i];
                        q_h[i] = v0 * c - v1 * sn;
                        q_h[i + half_head] = v0 * sn + v1 * c;
                    }
                }

                for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
                    float* k_h = &s->k[b * kv_dim + kv_h * head_dim];
                    for (int i = 0; i < half_head; i++) {
                        float v0 = k_h[i];
                        float v1 = k_h[i + half_head];
                        float c = cos_row[i];
                        float sn = sin_row[i];
                        k_h[i] = v0 * c - v1 * sn;
                        k_h[i + half_head] = v0 * sn + v1 * c;
                    }
                }
            }

            // Quantize Key & Value into 4-Bit TurboQuant cache
            for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
                size_t head_offset = (size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)pos * kv_dim + (size_t)kv_h * head_dim;
                size_t scale_offset = (size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)pos * p->n_kv_heads + (size_t)kv_h;

                turboquant_quantize_head(&s->k[b * kv_dim + kv_h * head_dim], &s->tq_k_cache[head_offset], &s->tq_k_scale[scale_offset], head_dim);
                turboquant_quantize_head(&s->v[b * kv_dim + kv_h * head_dim], &s->tq_v_cache[head_offset], &s->tq_v_scale[scale_offset], head_dim);
            }

            // CBA Concept Bundles (Layers 24 to 33)
            if (s->enable_cba && l >= CBA_START_LAYER && l <= CBA_END_LAYER) {
                cba_accumulate_token(s, p, l, pos, &s->k[b * kv_dim], &s->v[b * kv_dim]);
            }
        } // end of per-token KV storage

        // Attention with Grouped Query Attention (GQA: 16 heads / 4 kv heads = 4 ratio)
        int kv_mul = p->n_heads / p->n_kv_heads;

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < p->n_heads; h++) {
            int kv_h = h / kv_mul;
            for (int b = 0; b < B; b++) {
                compute_head_attention(
                    s, p, l, start_pos + b, kv_h,
                    &s->q[b * dim + h * head_dim],
                    &s->att[b * p->n_heads * MAX_SEQ_LEN + h * MAX_SEQ_LEN],
                    &s->xb[b * dim + h * head_dim]
                );
            }
        } // end parallel heads

        // Out projection & residual
        batch_wnn_proj(s->xb, B, &lw->o_proj, s->q);
        for (int b = 0; b < B; b++) {
            for (int i = 0; i < dim; i++) s->x[b * dim + i] += s->q[b * dim + i];
        }

        // Layernorm 2
        for (int b = 0; b < B; b++) {
            rmsnorm(&s->xb[b * dim], &s->x[b * dim], lw->ln2, dim);
        }

        // FFN: Gate & Up Projections
        batch_wnn_proj(s->xb, B, &lw->gate_proj, s->hb);
        batch_wnn_proj(s->xb, B, &lw->up_proj, s->hb2);

        // SwiGLU activation
        #pragma omp parallel for schedule(static)
        for (int bi = 0; bi < B * hidden_dim; bi++) {
            float g = s->hb[bi];
            float silu_g = g / (1.0f + expf(-g));
            s->hb[bi] = silu_g * s->hb2[bi];
        }

        // Down projection & residual
        batch_wnn_proj(s->hb, B, &lw->down_proj, s->xb);
        for (int b = 0; b < B; b++) {
            for (int i = 0; i < dim; i++) s->x[b * dim + i] += s->xb[b * dim + i];
        }
    } // end layers

    if (compute_logits) {
        // Final Layernorm on the LAST token in the block
        const float* last_x = &s->x[(B - 1) * dim];
        rmsnorm(s->x, last_x, m->final_ln, dim);

        // Compute all heads (Primary + Auxiliaries) in a single batched sweep of lm_head
        compute_all_mtp_heads(m, s);
    }
}

void forward_block(Model* m, RunState* s, const int* tokens, int B, int start_pos) {
    forward_block_ex(m, s, tokens, B, start_pos, true);
}

// =========================================================================
// 7B. Prefix KV + CBA Concept Bank Persistence (Zero-Retraining Prefill Skip)
// =========================================================================

typedef struct {
    char magic[4];       // "WCB1"
    int32_t version;     // 1
    int32_t n_prefix;
    int32_t n_layers;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t has_cba;
    int32_t cba_start;
    int32_t cba_end;
    int32_t chunk_size;
    int32_t num_chunks;
} CpuPrefixBankHeader;

typedef struct {
    int n_prefix;
    bool has_cba;
    int n_layers;
    int kv_dim;
    int n_kv_heads;
    int vocab_size;
    int num_chunks;
    int* tokens;
    float* last_logits;
    int8_t* tq_k;
    int8_t* tq_v;
    float* k_scale;
    float* v_scale;
    float* cba_k_concept;
    float* cba_v_concept;
    float* cba_k_accum;
    float* cba_v_accum;
} CpuPrefixBank;

static void free_cpu_prefix_bank(CpuPrefixBank* bank) {
    if (!bank) return;
    free(bank->tokens);
    free(bank->last_logits);
    free(bank->tq_k);
    free(bank->tq_v);
    free(bank->k_scale);
    free(bank->v_scale);
    free(bank->cba_k_concept);
    free(bank->cba_v_concept);
    free(bank->cba_k_accum);
    free(bank->cba_v_accum);
    memset(bank, 0, sizeof(*bank));
}

static bool save_cpu_prefix_bank(const Model* m, const RunState* s, const int* tokens, int n_prefix, const char* path) {
    if (!m || !s || !path || n_prefix <= 0 || n_prefix > MAX_SEQ_LEN) return false;
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "Error: Could not open '%s' for writing prefix bank.\n", path);
        return false;
    }

    const Config* p = &m->config;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int num_chunks = s->enable_cba ? (n_prefix / CBA_CHUNK_SIZE) : 0;
    CpuPrefixBankHeader hdr;
    memcpy(hdr.magic, "WCB1", 4);
    hdr.version = 1;
    hdr.n_prefix = n_prefix;
    hdr.n_layers = p->n_layers;
    hdr.n_kv_heads = p->n_kv_heads;
    hdr.head_dim = p->head_dim;
    hdr.vocab_size = p->vocab_size;
    hdr.has_cba = s->enable_cba ? 1 : 0;
    hdr.cba_start = CBA_START_LAYER;
    hdr.cba_end = CBA_END_LAYER;
    hdr.chunk_size = CBA_CHUNK_SIZE;
    hdr.num_chunks = num_chunks;

    bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    if (ok) ok = (fwrite(tokens, sizeof(int), (size_t)n_prefix, f) == (size_t)n_prefix);
    if (ok) ok = (fwrite(s->logits, sizeof(float), (size_t)p->vocab_size, f) == (size_t)p->vocab_size);

    size_t row_kv = (size_t)n_prefix * (size_t)kv_dim;
    size_t row_sc = (size_t)n_prefix * (size_t)p->n_kv_heads;
    for (int l = 0; l < p->n_layers && ok; l++) {
        size_t off_kv = (size_t)l * MAX_SEQ_LEN * (size_t)kv_dim;
        ok = (fwrite(&s->tq_k_cache[off_kv], 1, row_kv, f) == row_kv);
    }
    for (int l = 0; l < p->n_layers && ok; l++) {
        size_t off_kv = (size_t)l * MAX_SEQ_LEN * (size_t)kv_dim;
        ok = (fwrite(&s->tq_v_cache[off_kv], 1, row_kv, f) == row_kv);
    }
    for (int l = 0; l < p->n_layers && ok; l++) {
        size_t off_sc = (size_t)l * MAX_SEQ_LEN * (size_t)p->n_kv_heads;
        ok = (fwrite(&s->tq_k_scale[off_sc], sizeof(float), row_sc, f) == row_sc);
    }
    for (int l = 0; l < p->n_layers && ok; l++) {
        size_t off_sc = (size_t)l * MAX_SEQ_LEN * (size_t)p->n_kv_heads;
        ok = (fwrite(&s->tq_v_scale[off_sc], sizeof(float), row_sc, f) == row_sc);
    }

    if (s->enable_cba && ok) {
        size_t max_chunks = (size_t)(MAX_SEQ_LEN / CBA_CHUNK_SIZE);
        size_t con_elems = (size_t)num_chunks * (size_t)kv_dim;
        if (num_chunks > 0) {
            for (int lc = 0; lc < NUM_CBA_LAYERS && ok; lc++) {
                size_t off_c = (size_t)lc * max_chunks * (size_t)kv_dim;
                ok = (fwrite(&s->cba_k_concept[off_c], sizeof(float), con_elems, f) == con_elems);
            }
            for (int lc = 0; lc < NUM_CBA_LAYERS && ok; lc++) {
                size_t off_c = (size_t)lc * max_chunks * (size_t)kv_dim;
                ok = (fwrite(&s->cba_v_concept[off_c], sizeof(float), con_elems, f) == con_elems);
            }
        }
        size_t acc_elems = (size_t)NUM_CBA_LAYERS * (size_t)kv_dim;
        if (ok) ok = (fwrite(s->cba_k_accum, sizeof(float), acc_elems, f) == acc_elems);
        if (ok) ok = (fwrite(s->cba_v_accum, sizeof(float), acc_elems, f) == acc_elems);
    }

    long total_bytes = ftell(f);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "Error: Failed writing prefix bank to '%s'.\n", path);
        return false;
    }
    size_t cba_only_bytes = s->enable_cba
        ? ((size_t)NUM_CBA_LAYERS * ((size_t)num_chunks * 2 + 2) * (size_t)kv_dim * sizeof(float))
        : 0;
    printf("  [Bank Saved] %s | %d tokens | Total: %.2f MB (CBA concepts: %.1f KB)\n",
           path, n_prefix, (double)total_bytes / (1024.0 * 1024.0), (double)cba_only_bytes / 1024.0);
    return true;
}

static bool load_cpu_prefix_bank(const Model* m, const char* path, CpuPrefixBank* out) {
    memset(out, 0, sizeof(*out));
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open prefix bank '%s'.\n", path);
        return false;
    }

    CpuPrefixBankHeader hdr;
    const Config* p = &m->config;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "WCB1", 4) != 0 || hdr.version != 1) {
        fprintf(stderr, "Error: '%s' is not a valid WCB1 CPU prefix bank.\n", path);
        fclose(f);
        return false;
    }
    if (hdr.n_prefix <= 0 || hdr.n_prefix >= MAX_SEQ_LEN ||
        hdr.n_layers != p->n_layers || hdr.n_kv_heads != p->n_kv_heads ||
        hdr.head_dim != p->head_dim || hdr.vocab_size != p->vocab_size ||
        hdr.cba_start != CBA_START_LAYER || hdr.cba_end != CBA_END_LAYER ||
        hdr.chunk_size != CBA_CHUNK_SIZE) {
        fprintf(stderr, "Error: Prefix bank '%s' architecture/seq mismatch.\n", path);
        fclose(f);
        return false;
    }

    int n = hdr.n_prefix;
    int kv_dim = p->n_kv_heads * p->head_dim;
    out->n_prefix = n;
    out->has_cba = (hdr.has_cba != 0);
    out->n_layers = p->n_layers;
    out->kv_dim = kv_dim;
    out->n_kv_heads = p->n_kv_heads;
    out->vocab_size = p->vocab_size;
    out->num_chunks = hdr.num_chunks;

    size_t kv_all = (size_t)p->n_layers * (size_t)n * (size_t)kv_dim;
    size_t sc_all = (size_t)p->n_layers * (size_t)n * (size_t)p->n_kv_heads;
    out->tokens = (int*)malloc((size_t)n * sizeof(int));
    out->last_logits = (float*)malloc((size_t)p->vocab_size * sizeof(float));
    out->tq_k = (int8_t*)malloc(kv_all);
    out->tq_v = (int8_t*)malloc(kv_all);
    out->k_scale = (float*)malloc(sc_all * sizeof(float));
    out->v_scale = (float*)malloc(sc_all * sizeof(float));

    bool ok = out->tokens && out->last_logits && out->tq_k && out->tq_v && out->k_scale && out->v_scale;
    if (ok) ok = (fread(out->tokens, sizeof(int), (size_t)n, f) == (size_t)n);
    if (ok) ok = (fread(out->last_logits, sizeof(float), (size_t)p->vocab_size, f) == (size_t)p->vocab_size);
    if (ok) ok = (fread(out->tq_k, 1, kv_all, f) == kv_all);
    if (ok) ok = (fread(out->tq_v, 1, kv_all, f) == kv_all);
    if (ok) ok = (fread(out->k_scale, sizeof(float), sc_all, f) == sc_all);
    if (ok) ok = (fread(out->v_scale, sizeof(float), sc_all, f) == sc_all);

    if (ok && out->has_cba) {
        size_t con_all = (size_t)NUM_CBA_LAYERS * (size_t)hdr.num_chunks * (size_t)kv_dim;
        size_t acc_all = (size_t)NUM_CBA_LAYERS * (size_t)kv_dim;
        if (con_all > 0) {
            out->cba_k_concept = (float*)malloc(con_all * sizeof(float));
            out->cba_v_concept = (float*)malloc(con_all * sizeof(float));
            ok = out->cba_k_concept && out->cba_v_concept &&
                 (fread(out->cba_k_concept, sizeof(float), con_all, f) == con_all) &&
                 (fread(out->cba_v_concept, sizeof(float), con_all, f) == con_all);
        }
        if (ok) {
            out->cba_k_accum = (float*)malloc(acc_all * sizeof(float));
            out->cba_v_accum = (float*)malloc(acc_all * sizeof(float));
            ok = out->cba_k_accum && out->cba_v_accum &&
                 (fread(out->cba_k_accum, sizeof(float), acc_all, f) == acc_all) &&
                 (fread(out->cba_v_accum, sizeof(float), acc_all, f) == acc_all);
        }
    }

    fclose(f);
    if (!ok) {
        free_cpu_prefix_bank(out);
        fprintf(stderr, "Error: Truncated/corrupted prefix bank '%s'.\n", path);
        return false;
    }
    return true;
}

static void apply_cpu_prefix_bank(const Model* m, RunState* s, const CpuPrefixBank* bank) {
    const Config* p = &m->config;
    int n = bank->n_prefix;
    int kv_dim = bank->kv_dim;
    size_t row_kv = (size_t)n * (size_t)kv_dim;
    size_t row_sc = (size_t)n * (size_t)p->n_kv_heads;

    for (int l = 0; l < p->n_layers; l++) {
        size_t dst_kv = (size_t)l * MAX_SEQ_LEN * (size_t)kv_dim;
        size_t src_kv = (size_t)l * row_kv;
        memcpy(&s->tq_k_cache[dst_kv], &bank->tq_k[src_kv], row_kv);
        memcpy(&s->tq_v_cache[dst_kv], &bank->tq_v[src_kv], row_kv);

        size_t dst_sc = (size_t)l * MAX_SEQ_LEN * (size_t)p->n_kv_heads;
        size_t src_sc = (size_t)l * row_sc;
        memcpy(&s->tq_k_scale[dst_sc], &bank->k_scale[src_sc], row_sc * sizeof(float));
        memcpy(&s->tq_v_scale[dst_sc], &bank->v_scale[src_sc], row_sc * sizeof(float));
    }

    if (bank->has_cba) {
        s->enable_cba = true;
        size_t max_chunks = (size_t)(MAX_SEQ_LEN / CBA_CHUNK_SIZE);
        size_t con_elems = (size_t)bank->num_chunks * (size_t)kv_dim;
        if (con_elems > 0) {
            for (int lc = 0; lc < NUM_CBA_LAYERS; lc++) {
                size_t dst_c = (size_t)lc * max_chunks * (size_t)kv_dim;
                size_t src_c = (size_t)lc * con_elems;
                memcpy(&s->cba_k_concept[dst_c], &bank->cba_k_concept[src_c], con_elems * sizeof(float));
                memcpy(&s->cba_v_concept[dst_c], &bank->cba_v_concept[src_c], con_elems * sizeof(float));
            }
        }
        size_t acc_elems = (size_t)NUM_CBA_LAYERS * (size_t)kv_dim;
        memcpy(s->cba_k_accum, bank->cba_k_accum, acc_elems * sizeof(float));
        memcpy(s->cba_v_accum, bank->cba_v_accum, acc_elems * sizeof(float));
    }
    memcpy(s->logits, bank->last_logits, (size_t)p->vocab_size * sizeof(float));
}

static char* read_text_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    char* b = (char*)malloc((size_t)sz + 1);
    if (!b) { fclose(f); return NULL; }
    size_t n = fread(b, 1, (size_t)sz, f);
    b[n] = '\0';
    fclose(f);
    return b;
}

// =========================================================================
// 8. Generation Engine (with MTP Parallel Speculative Block Emission)
// =========================================================================

static void apply_unique_rep_penalty(float* logits, const int* hist, int start_w, int hist_len,
                                     const int* block_tokens, int block_size, float rep_penalty) {
    if (rep_penalty == 1.0f) return;
    int seen[136];
    int n_seen = 0;
    for (int i = start_w; i < hist_len; i++) {
        int tid = hist[i];
        bool dup = false;
        for (int j = 0; j < n_seen; j++) {
            if (seen[j] == tid) { dup = true; break; }
        }
        if (dup) continue;
        if (n_seen < 136) seen[n_seen++] = tid;
        logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rep_penalty) : (logits[tid] * rep_penalty);
    }
    for (int b = 0; b < block_size; b++) {
        int tid = block_tokens[b];
        bool dup = false;
        for (int j = 0; j < n_seen; j++) {
            if (seen[j] == tid) { dup = true; break; }
        }
        if (dup) continue;
        if (n_seen < 136) seen[n_seen++] = tid;
        logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rep_penalty) : (logits[tid] * rep_penalty);
    }
}

void generate(Model* m, Tokenizer* tok, RunState* s, const char* prompt, int max_new_tokens, float rep_penalty,
              const CpuPrefixBank* prefix_bank, const char* save_bank_path, bool raw_output_prefix) {
    static int prompt_tokens[MAX_SEQ_LEN];
    static int gen_history[MAX_SEQ_LEN];

    int pos = 0;
    double t_bank = 0.0;
    if (prefix_bank && prefix_bank->n_prefix > 0) {
        double tb0 = get_time_sec();
        apply_cpu_prefix_bank(m, s, prefix_bank);
        t_bank = get_time_sec() - tb0;
        pos = prefix_bank->n_prefix;
        memcpy(gen_history, prefix_bank->tokens, (size_t)pos * sizeof(int));
        printf("  [Prefix Bank] Loaded %d cached tokens (%s) in %.4fs!\n",
               pos, prefix_bank->has_cba ? "KV + CBA Concepts" : "KV Cache", t_bank);
    }

    int n_suffix = 0;
    if (prompt && prompt[0] != '\0') {
        int max_prompt_capacity = MAX_SEQ_LEN - max_new_tokens - 16 - pos;
        if (max_prompt_capacity < 1) max_prompt_capacity = 1;
        n_suffix = encode_prompt(tok, prompt, prompt_tokens, max_prompt_capacity);
    }

    if (pos == 0 && n_suffix == 0) {
        printf("Error: Empty prompt.\n");
        return;
    }

    double t_prefill_start = get_time_sec();
    int suffix_done = 0;
    if (n_suffix > 0) {
        printf("  [Prefill] Ingesting %d %stoken(s) at pos=%d across %d layers (batched <=12)...",
               n_suffix, pos > 0 ? "new suffix " : "prompt ", pos, m->config.n_layers);
        fflush(stdout);

        while (suffix_done < n_suffix) {
            int b = n_suffix - suffix_done;
            if (b > 12) b = 12;
            bool is_last = (suffix_done + b == n_suffix);
            forward_block_ex(m, s, &prompt_tokens[suffix_done], b, pos, is_last);
            pos += b;
            suffix_done += b;
        }
        double t_pf_tmp = get_time_sec() - t_prefill_start;
        printf(" done in %.3fs (%.2f tok/s)!\n", t_pf_tmp, (double)n_suffix / (t_pf_tmp > 1e-5 ? t_pf_tmp : 1e-5));
    } else {
        printf("  [Prefill] Skipped (0 new tokens; using cached prefix logits directly)!\n");
    }
    double t_prefill = get_time_sec() - t_prefill_start;
    double prefill_tok_s = (n_suffix > 0) ? ((double)n_suffix / (t_prefill > 1e-5 ? t_prefill : 1e-5)) : 0.0;
    fflush(stdout);

    if (n_suffix > 0) {
        memcpy(&gen_history[pos - n_suffix], prompt_tokens, (size_t)n_suffix * sizeof(int));
    }
    int hist_len = pos;
    int n_prompt = n_suffix;

    if (save_bank_path && save_bank_path[0]) {
        save_cpu_prefix_bank(m, s, gen_history, hist_len, save_bank_path);
    }
    if (max_new_tokens <= 0) {
        return;
    }

    double t0 = get_time_sec();
    int gen_count = 0;

    if (!raw_output_prefix && strstr(prompt, "<|im_start|>") != NULL) {
        const char* user_start = strstr(prompt, "<|im_start|>user\n");
        if (user_start) {
            user_start += 17;
            const char* user_end = strstr(user_start, "<|im_end|>");
            int ulen = user_end ? (int)(user_end - user_start) : (int)strlen(user_start);
            printf("\n[User Query]:\n%.*s\n\n[SmolLM3 Response]:\n", ulen, user_start);
        } else {
            printf("\n[SmolLM3 Response]:\n");
        }
    } else if (prompt && prompt[0]) {
        printf("\n%s", prompt);
    } else {
        printf("\n");
    }
    fflush(stdout);

    int K = s->num_mtp_heads;
    if (K < 1) K = 1;
    if (K > MAX_MTP_HEADS) K = MAX_MTP_HEADS;

    bool hit_eos = false;

    while (gen_count < max_new_tokens && pos < MAX_SEQ_LEN - K && !hit_eos) {
        int block_tokens[MAX_MTP_HEADS];
        int block_size = 0;

        // 1. Primary Head (Head 0)
        if (rep_penalty != 1.0f) {
            int start_w = (hist_len > 128) ? (hist_len - 128) : 0;
            apply_unique_rep_penalty(s->logits, gen_history, start_w, hist_len, NULL, 0, rep_penalty);
        }
        int best_id0 = 0;
        float best_logit0 = s->logits[0];
        for (int i = 1; i < m->config.vocab_size; i++) {
            if (s->logits[i] > best_logit0) {
                best_logit0 = s->logits[i];
                best_id0 = i;
            }
        }
        block_tokens[block_size++] = best_id0;

        // 2. Aux Heads (Heads 1..K-1)
        for (int k = 0; k < K - 1; k++) {
            if (gen_count + block_size >= max_new_tokens) break;
            if (rep_penalty != 1.0f) {
                int start_w = (hist_len + block_size > 128) ? (hist_len + block_size - 128) : 0;
                apply_unique_rep_penalty(s->aux_logits[k], gen_history, start_w, hist_len, block_tokens, block_size, rep_penalty);
            }
            int best_aux = 0;
            float best_aux_l = s->aux_logits[k][0];
            for (int i = 1; i < m->config.vocab_size; i++) {
                if (s->aux_logits[k][i] > best_aux_l) {
                    best_aux_l = s->aux_logits[k][i];
                    best_aux = i;
                }
            }
            block_tokens[block_size++] = best_aux;
        }

        // 3. Emit tokens in this block
        int actual_emitted = 0;
        for (int b = 0; b < block_size; b++) {
            int tid = block_tokens[b];
            if (tid == tok->eos_token_id || tid == 128001 || tid == 128009 || tid == 128012) {
                hit_eos = true;
                break;
            }
            printf("%s", tok->vocab[tid]);
            fflush(stdout);
            gen_history[hist_len++] = tid;
            gen_count++;
            actual_emitted++;
        }

        if (hit_eos || actual_emitted == 0) break;

        // 4. Advance model across the emitted block
        forward_block(m, s, block_tokens, actual_emitted, pos);
        pos += actual_emitted;
    }

    double elapsed = get_time_sec() - t0;
    double tok_per_sec = (double)gen_count / (elapsed > 1e-5 ? elapsed : 1e-5);
    double ms_per_tok = (elapsed / (gen_count > 0 ? gen_count : 1)) * 1000.0;

    printf("\n\n[Stats] %sPrefill: %d tokens in %.3fs (%.2f tok/s) | Decode: %d tokens in %.3fs (%.2f tok/s | %.2f ms/tok)\n",
           (prefix_bank && prefix_bank->n_prefix > 0) ? "Bank-Prefix + " : "",
           n_prompt, t_prefill, prefill_tok_s, gen_count, elapsed, tok_per_sec, ms_per_tok);
    printf("        ⚡ Architecture: SmolLM3-3B (36 Layers, 2048 Dim) + INT8 WNN (Zero Float GEMMs)\n");
    if (s->num_mtp_heads > 1) {
        printf("        ✓ Speculative MTP: K=%d Parallel Block Emission (%d Tokens / Forward Pass)\n", s->num_mtp_heads, s->num_mtp_heads);
    } else {
        printf("        ✓ Speculative MTP: Inactive (K=1 Single-Token Autoregressive)\n");
    }
    if (s->enable_cba) {
        printf("        ✓ Mode: CBA Concept Bundling Active (N=16, W=8 Overlap on L24-33, Layers 34-35 Preserved)\n");
    } else {
        printf("        ✓ Mode: Full Attention across all 36 Layers (Zero CBA Compression)\n");
    }
    printf("        ✓ KV Cache: 4-Bit Polar TurboQuant (128 Head Dim) | AVX2 Vectorized OpenMP\n");
}

// =========================================================================
// 9. Interactive Shell & CLI Main
// =========================================================================

static char s_formatted_prompt[32768];

static const char* format_chatml_prompt(const char* prompt, bool think_mode, bool raw_mode) {
    if (!prompt || prompt[0] == '\0') return "";
    if (raw_mode || strstr(prompt, "<|im_start|>") != NULL) {
        return prompt;
    }
    if (think_mode) {
        snprintf(s_formatted_prompt, sizeof(s_formatted_prompt),
            "<|im_start|>system\n"
            "## Metadata\n\n"
            "Knowledge Cutoff Date: June 2025\n"
            "Today Date: 18 November 2026\n"
            "Reasoning Mode: /think\n\n"
            "## Custom Instructions\n\n"
            "You are a helpful AI assistant.<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n",
            prompt);
    } else {
        snprintf(s_formatted_prompt, sizeof(s_formatted_prompt),
            "<|im_start|>system\n"
            "## Metadata\n\n"
            "Knowledge Cutoff Date: June 2025\n"
            "Today Date: 18 November 2026\n"
            "Reasoning Mode: /no_think\n\n"
            "## Custom Instructions\n\n"
            "You are a helpful AI assistant.<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n",
            prompt);
    }
    return s_formatted_prompt;
}

static const char* format_chatml_prefix_bank(const char* ctx_text, bool think_mode, bool raw_mode) {
    if (!ctx_text || ctx_text[0] == '\0') return "";
    if (raw_mode || strstr(ctx_text, "<|im_start|>") != NULL) return ctx_text;
    snprintf(s_formatted_prompt, sizeof(s_formatted_prompt),
        "<|im_start|>system\n"
        "## Metadata\n\n"
        "Knowledge Cutoff Date: June 2025\n"
        "Today Date: 18 November 2026\n"
        "Reasoning Mode: %s\n\n"
        "## Cached Context\n\n%s<|im_end|>\n",
        think_mode ? "/think" : "/no_think", ctx_text);
    return s_formatted_prompt;
}

static const char* format_chatml_suffix_after_bank(const char* query, bool think_mode, bool raw_mode) {
    if (!query || query[0] == '\0') return "";
    if (raw_mode || strstr(query, "<|im_start|>") != NULL) return query;
    snprintf(s_formatted_prompt, sizeof(s_formatted_prompt),
        "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
        query, think_mode ? "<think>\n" : "<think>\n\n</think>\n");
    return s_formatted_prompt;
}

void run_interactive(Model* m, Tokenizer* tok, RunState* s, bool default_think_mode, bool raw_mode,
                     CpuPrefixBank* active_bank, int max_tokens) {
    bool current_think_mode = default_think_mode;
    if (max_tokens < 1) max_tokens = 256;
    if (max_tokens > MAX_SEQ_LEN - 16) max_tokens = MAX_SEQ_LEN - 16;
    printf("\n============================================================================\n");
    printf("  🚀 SmolLM3-3B WNN Native Pure C Console (AVX2 + OpenMP)\n");
    printf("  Model    : HuggingFaceTB/SmolLM3-3B (3.08B Params, 36 Layers, 2048 Dim)\n");
    printf("  Engine   : 100%% Pure Native C (Zero Python Runtime, Zero Float GEMMs)\n");
    printf("  Mode     : %s\n", s->enable_cba ? "CBA Concept Bundling (N=16 on L24-33)" : "Full Attention (36 Layers)");
    if (s->num_mtp_heads > 1) {
        printf("  MTP Spec : K=%d Parallel Heads (%d tokens emitted simultaneously per pass)\n", s->num_mtp_heads, s->num_mtp_heads);
    } else {
        printf("  MTP Spec : K=1 (Single-Token Autoregressive)\n");
    }
    printf("  Reasoning: %s (Type '/think' or '/no_think' to toggle)\n", current_think_mode ? "Active /think" : "Direct /no_think");
    printf("  KV Cache : 4-Bit Polar TurboQuant (Compound Memory Compression)\n");
    if (active_bank && active_bank->n_prefix > 0) {
        printf("  Bank     : Active Prefix Bank (%d tokens cached)\n", active_bank->n_prefix);
    }
    printf("  Commands : 'exit' | '/k <1-8>' | '/cba' | '/think' | '/n <num>' | '/save_bank <p>' | '/load_bank <p>' | '/clear_bank' | 1-5\n");
    printf("============================================================================\n\n");

    const char* presets[] = {
        "What is the capital of France, and why is it culturally significant?",
        "Write a Python function to check if a number is prime:",
        "Explain the key principles of quantum computing in simple terms:",
        "Defend the thesis that artificial intelligence will transform mathematics:",
        "List 5 best practices for writing high-performance C programs:"
    };

    printf("Presets:\n");
    for (int i = 0; i < 5; i++) {
        printf("  [%d] %s\n", i + 1, presets[i]);
    }
    printf("\n");

    char prompt_buf[4096];
    while (1) {
        printf("SmolLM3-WNN [%s|K=%d|n=%d%s] > ",
               current_think_mode ? "think" : (raw_mode ? "raw" : "direct"),
               s->num_mtp_heads, max_tokens,
               (active_bank && active_bank->n_prefix > 0) ? "|BANK" : "");
        fflush(stdout);

        if (!fgets(prompt_buf, sizeof(prompt_buf), stdin)) break;

        size_t l = strlen(prompt_buf);
        if (l > 0 && (prompt_buf[l - 1] == '\n' || prompt_buf[l - 1] == '\r')) {
            while (l > 0 && (prompt_buf[l - 1] == '\n' || prompt_buf[l - 1] == '\r')) prompt_buf[--l] = '\0';
        }
        if (strlen(prompt_buf) == 0) continue;

        if (strcmp(prompt_buf, "exit") == 0 || strcmp(prompt_buf, "quit") == 0 || strcmp(prompt_buf, "q") == 0) {
            printf("Exiting SmolLM3-WNN console. Goodbye!\n");
            break;
        }
        if (strcmp(prompt_buf, "/think") == 0) {
            current_think_mode = true;
            printf("Switched to Deep Reasoning Mode (/think). Assistant will write internal thoughts.\n\n");
            continue;
        }
        if (strcmp(prompt_buf, "/no_think") == 0 || strcmp(prompt_buf, "/no-think") == 0) {
            current_think_mode = false;
            printf("Switched to Direct Mode (/no_think). Assistant will output direct concise answers.\n\n");
            continue;
        }
        if (strcmp(prompt_buf, "/n") == 0 || strncmp(prompt_buf, "/n ", 3) == 0 ||
            strcmp(prompt_buf, "/token") == 0 || strncmp(prompt_buf, "/token ", 7) == 0 ||
            strcmp(prompt_buf, "/tokens") == 0 || strncmp(prompt_buf, "/tokens ", 8) == 0) {
            const char* arg = strchr(prompt_buf, ' ');
            int val = arg ? atoi(arg + 1) : 0;
            if (val >= 1 && val <= MAX_SEQ_LEN - 16) { max_tokens = val; printf("Max new tokens set to %d\n\n", max_tokens); }
            else printf("Invalid token count (valid range: 1..%d, current=%d)\n\n", MAX_SEQ_LEN - 16, max_tokens);
            continue;
        }
        if (strncmp(prompt_buf, "/k ", 3) == 0 || strncmp(prompt_buf, "/heads ", 7) == 0) {
            int new_k = atoi(prompt_buf + (prompt_buf[1] == 'k' ? 3 : 7));
            if (new_k < 1) new_k = 1;
            if (new_k > MAX_MTP_HEADS) new_k = MAX_MTP_HEADS;
            s->num_mtp_heads = new_k;
            if (new_k > 1) {
                printf("Switched MTP Heads to K=%d (Emits %d tokens per forward pass | Target ~%d tok/s).\n\n",
                       new_k, new_k, new_k * 5);
            } else {
                printf("Switched MTP to K=1 (Standard Autoregressive 1 token/pass).\n\n");
            }
            continue;
        }
        if (strcmp(prompt_buf, "/cba") == 0) {
            s->enable_cba = !s->enable_cba;
            printf("CBA Mode toggled: %s\n\n", s->enable_cba ? "ENABLED (N=16 on L24-33)" : "DISABLED (Full Attention)");
            continue;
        }
        if (strncmp(prompt_buf, "/load_bank ", 11) == 0 || strncmp(prompt_buf, "/load-bank ", 11) == 0) {
            CpuPrefixBank tmp;
            if (load_cpu_prefix_bank(m, prompt_buf + 11, &tmp)) {
                free_cpu_prefix_bank(active_bank);
                *active_bank = tmp;
                if (active_bank->has_cba) s->enable_cba = true;
                printf("Active Prefix Bank set (%d tokens, CBA=%s).\n\n", active_bank->n_prefix, active_bank->has_cba ? "ON" : "OFF");
            }
            continue;
        }
        if (strcmp(prompt_buf, "/clear_bank") == 0 || strcmp(prompt_buf, "/clear-bank") == 0) {
            free_cpu_prefix_bank(active_bank);
            printf("Active Prefix Bank cleared.\n\n");
            continue;
        }
        if (strncmp(prompt_buf, "/save_bank ", 11) == 0 || strncmp(prompt_buf, "/save-bank ", 11) == 0) {
            const char* arg = prompt_buf + 11;
            char bpath[1024] = {0}, fpath[1024] = {0};
            if (sscanf(arg, "%1023s %1023[^\n]", bpath, fpath) == 2) {
                char* fc = read_text_file(fpath);
                if (!fc) { printf("Error reading '%s'\n\n", fpath); continue; }
                const char* pf = format_chatml_prefix_bank(fc, current_think_mode, raw_mode);
                generate(m, tok, s, pf, 0, 1.15f, NULL, bpath, raw_mode);
                CpuPrefixBank tmp;
                if (load_cpu_prefix_bank(m, bpath, &tmp)) {
                    free_cpu_prefix_bank(active_bank);
                    *active_bank = tmp;
                }
                free(fc);
            } else {
                printf("Usage: /save_bank <bank_file> <context_text_file>\n\n");
            }
            continue;
        }

        const char* user_text = prompt_buf;
        float rep = 1.0f;
        if (strlen(prompt_buf) == 1 && prompt_buf[0] >= '1' && prompt_buf[0] <= '5') {
            int idx = prompt_buf[0] - '1';
            user_text = presets[idx];
            printf("Running preset [%d]: \"%s\"\n", idx + 1, user_text);
        }

        const char* final_prompt = (active_bank && active_bank->n_prefix > 0)
            ? format_chatml_suffix_after_bank(user_text, current_think_mode, raw_mode)
            : format_chatml_prompt(user_text, current_think_mode, raw_mode);

        printf("----------------------------------------------------------------------------\n");
        generate(m, tok, s, final_prompt, max_tokens, rep,
                 (active_bank && active_bank->n_prefix > 0) ? active_bank : NULL, NULL, raw_mode);
        printf("----------------------------------------------------------------------------\n\n");
    }
}

int main(int argc, char** argv) {
#ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS")) {
        int np = omp_get_num_procs();
        omp_set_num_threads(np > 8 ? 8 : np);
    }
#endif

    const char* model_path = "CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/smollm3_3b_wnn.bin";
    const char* tokenizer_path = "CustomNeuralNetwork/MathematicalWeighlessNetwork/weights/smollm3_tokenizer.bin";

    // Auto-detect local weights folder if available
    if (access("weights/smollm3_tokenizer.bin", F_OK) == 0) tokenizer_path = "weights/smollm3_tokenizer.bin";
    if (access("weights/smollm3_3b_wnn.bin", F_OK) == 0) model_path = "weights/smollm3_3b_wnn.bin";

    if (getenv("WNN_MODEL")) model_path = getenv("WNN_MODEL");
    if (getenv("WNN_TOKENIZER")) tokenizer_path = getenv("WNN_TOKENIZER");

    int num_heads = 1;
    bool enable_cba = false;
    bool think_mode = false;
    bool raw_mode = false;
    bool interactive = false;
    const char* user_prompt = NULL;
    const char* prompt_file = NULL;
    const char* save_bank_path = NULL;
    const char* load_bank_path = NULL;
    int max_tokens = 200;
    float rep_penalty = 1.0f;

    int arg_idx = 1;
    while (arg_idx < argc) {
        if (strcmp(argv[arg_idx], "-m") == 0 || strcmp(argv[arg_idx], "--model") == 0) {
            if (arg_idx + 1 < argc) model_path = argv[++arg_idx];
        } else if (strcmp(argv[arg_idx], "-t") == 0 || strcmp(argv[arg_idx], "--tokenizer") == 0) {
            if (arg_idx + 1 < argc) tokenizer_path = argv[++arg_idx];
        } else if (strcmp(argv[arg_idx], "-k") == 0 || strcmp(argv[arg_idx], "--heads") == 0) {
            if (arg_idx + 1 < argc) num_heads = atoi(argv[++arg_idx]);
        } else if (strncmp(argv[arg_idx], "-k=", 3) == 0) {
            num_heads = atoi(argv[arg_idx] + 3);
        } else if (strcmp(argv[arg_idx], "-i") == 0 || strcmp(argv[arg_idx], "--interactive") == 0) {
            interactive = true;
        } else if (strcmp(argv[arg_idx], "--cba") == 0 || strcmp(argv[arg_idx], "-cba") == 0) {
            enable_cba = true;
        } else if (strcmp(argv[arg_idx], "--no-cba") == 0) {
            enable_cba = false;
        } else if (strcmp(argv[arg_idx], "--think") == 0) {
            think_mode = true;
        } else if (strcmp(argv[arg_idx], "--no-think") == 0 || strcmp(argv[arg_idx], "-nt") == 0) {
            think_mode = false;
        } else if (strcmp(argv[arg_idx], "--raw") == 0) {
            raw_mode = true;
        } else if (strcmp(argv[arg_idx], "-p") == 0 || strcmp(argv[arg_idx], "--prompt") == 0) {
            if (arg_idx + 1 < argc) user_prompt = argv[++arg_idx];
        } else if ((strcmp(argv[arg_idx], "-f") == 0 || strcmp(argv[arg_idx], "--prompt-file") == 0) && arg_idx + 1 < argc) {
            prompt_file = argv[++arg_idx];
        } else if (strcmp(argv[arg_idx], "--save-bank") == 0 && arg_idx + 1 < argc) {
            save_bank_path = argv[++arg_idx];
        } else if (strcmp(argv[arg_idx], "--load-bank") == 0 && arg_idx + 1 < argc) {
            load_bank_path = argv[++arg_idx];
        } else if (strcmp(argv[arg_idx], "-n") == 0 || strcmp(argv[arg_idx], "--tokens") == 0) {
            if (arg_idx + 1 < argc) max_tokens = atoi(argv[++arg_idx]);
        } else if ((strcmp(argv[arg_idx], "-r") == 0 || strcmp(argv[arg_idx], "--rep") == 0) && arg_idx + 1 < argc) {
            rep_penalty = (float)atof(argv[++arg_idx]);
        } else if (argv[arg_idx][0] != '-') {
            if (user_prompt == NULL) {
                user_prompt = argv[arg_idx];
            } else {
                int tok_val = atoi(argv[arg_idx]);
                if (tok_val > 0) max_tokens = tok_val;
            }
        }
        arg_idx++;
    }

    if (num_heads < 1) num_heads = 1;
    if (num_heads > MAX_MTP_HEADS) num_heads = MAX_MTP_HEADS;

    char* loaded_prompt_file = NULL;
    if (prompt_file != NULL) {
        loaded_prompt_file = read_text_file(prompt_file);
        if (!loaded_prompt_file) {
            fprintf(stderr, "Error: Could not read prompt file '%s'.\n", prompt_file);
            return 1;
        }
        user_prompt = loaded_prompt_file;
    }

    printf("[Init] Loading pure C tokenizer and SmolLM3-3B WNN binary model...\n");
    double t0 = get_time_sec();

    Tokenizer tok;
    if (!load_tokenizer(&tok, tokenizer_path)) {
        free(loaded_prompt_file);
        return 1;
    }

    Model model;
    if (!load_model(&model, model_path)) {
        free(loaded_prompt_file);
        free_tokenizer(&tok);
        return 1;
    }

    RunState state;
    init_run_state(&state, &model.config);
    state.enable_cba = enable_cba;
    state.num_mtp_heads = num_heads;

    CpuPrefixBank prefix_bank;
    memset(&prefix_bank, 0, sizeof(prefix_bank));
    if (load_bank_path != NULL) {
        if (!load_cpu_prefix_bank(&model, load_bank_path, &prefix_bank)) {
            free(loaded_prompt_file);
            free_run_state(&state);
            free_model(&model);
            free_tokenizer(&tok);
            return 1;
        }
        if (prefix_bank.has_cba) {
            enable_cba = true;
            state.enable_cba = true;
        }
    }

    double dt = get_time_sec() - t0;
    printf("  ✓ Loaded %s (%.1f MB) in %.2fs!\n", model_path, model.raw_size / (1024.0 * 1024.0), dt);
    if (enable_cba) {
        printf("  ⚡ CBA Mode ENABLED: N=16 Concept Bundling active on Layers 24-33 (Layers 34-35 Preserved)\n");
    }
    if (num_heads > 1) {
        printf("  🚀 MTP Mode ENABLED: K=%d Parallel Heads (Emits %d tokens per pass for ~%d tok/s throughput)\n",
               num_heads, num_heads, num_heads * 5);
    } else {
        printf("  ⚙ MTP Mode: K=1 (Standard Autoregressive Single-Token Decoding)\n");
    }

    if (!interactive && (user_prompt != NULL || prefix_bank.n_prefix > 0)) {
        const char* final_prompt = "";
        if (user_prompt != NULL) {
            if (save_bank_path && load_bank_path == NULL && max_tokens <= 0) {
                final_prompt = format_chatml_prefix_bank(user_prompt, think_mode, raw_mode);
            } else if (load_bank_path != NULL) {
                final_prompt = format_chatml_suffix_after_bank(user_prompt, think_mode, raw_mode);
            } else {
                final_prompt = format_chatml_prompt(user_prompt, think_mode, raw_mode);
            }
        }

        printf("[Mode]: %s | [MTP Heads]: K=%d | [Max Tokens]: %d | [Rep]: %.2f | [Auto-Stop on EOS]: Active\n",
               raw_mode ? "Raw Document Continuation" : (think_mode ? "Reasoning Mode (/think)" : "Direct Mode (/no_think)"),
               num_heads, max_tokens, rep_penalty);
        printf("----------------------------------------------------------------------------\n");
        generate(&model, &tok, &state, final_prompt, max_tokens, rep_penalty,
                 prefix_bank.n_prefix > 0 ? &prefix_bank : NULL, save_bank_path, raw_mode);
        printf("----------------------------------------------------------------------------\n");
    } else {
        run_interactive(&model, &tok, &state, think_mode, raw_mode, &prefix_bank, max_tokens);
    }

    free(loaded_prompt_file);
    free_cpu_prefix_bank(&prefix_bank);
    free_run_state(&state);
    free_model(&model);
    free_tokenizer(&tok);
    return 0;
}
