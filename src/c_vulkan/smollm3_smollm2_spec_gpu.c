/*
 * SmolLM3-3B (Full-GPU Vulkan Verifier) + SmolLM2-135M (CPU AVX2 Drafter)
 * Speculative WNN Console (Windows .exe & Linux)
 * =========================================================================
 * - Verifier : SmolLM3-3B WNN1 100% resident in GPU VRAM (KV Cache, Split-KV
 *              FlashAttention, RoPE, CBA L24-33, RMSNorm, SwiGLU) evaluating up
 *              to 8 tokens in ONE vkQueueSubmit per verification batch.
 * - Drafter  : SmolLM2-135M WNN1 -> CPU AVX2+FMA+OpenMP with UTF-8 bridge.
 * - Modes    : Default = Lossless Batched GPU Speculative Verification
 *              --two-stage = Stage 1 SmolLM2 draft + Stage 2 SmolLM3 continuation
 */

#define _CRT_SECURE_NO_WARNINGS
#include "wnn_smollm3_gpu_core.h"

#ifdef _OPENMP
  #include <omp.h>
#endif

// =========================================================================
// 1. Asset Discovery & Tokenizer
// =========================================================================

typedef struct {
    char** vocab;
    int* vocab_lens;
    int vocab_size;
    int max_token_len;
    int eos_token_id;
    int bos_token_id;
    int* bucket_tokens;
    int bucket_offsets[256];
    int bucket_counts[256];
} Tokenizer;

typedef struct {
    const int8_t* w_int;
    const float* alpha;
    int n_out;
    int n_in;
} ScaledWeight;

typedef struct {
    const float* ln1;
    ScaledWeight q_proj, k_proj, v_proj, o_proj;
    const float* ln2;
    ScaledWeight gate_proj, up_proj, down_proj;
} S2LayerWeights;

typedef struct {
    S3Config config;
    const float* embed_tokens;
    S2LayerWeights* layers;
    const float* final_ln;
    ScaledWeight lm_head;
    uint8_t* raw_buf;
    size_t raw_size;
} S2Model;

typedef struct {
    float* x;
    float* xb;
    float* hb;
    float* hb2;
    float* q;
    float* k;
    float* v;
    float* att;
    float* logits;
    int8_t* tq_k_cache;
    int8_t* tq_v_cache;
    float* tq_k_scale;
    float* tq_v_scale;
    float rope_freqs[128];
} S2RunState;

#define S2_ROPE_THETA 10000.0f
#define S2_RMS_EPS 1e-5f
#define S2_DRAFT_MAX_SEQ 4096
#define S2_PREFILL_BATCH 16

typedef enum {
    ASSET_S3_MODEL = 0,
    ASSET_S3_TOK = 1,
    ASSET_S2_MODEL = 2,
    ASSET_S2_TOK = 3
} AssetKind;

static bool wnn_file_exists(const char* p) {
    return p && p[0] && WNN_ACCESS(p, 0) == 0;
}

static bool wnn_contains_ci(const char* h, const char* n) {
    if (!h || !n || !n[0]) return false;
    size_t lh = strlen(h), ln = strlen(n);
    if (lh < ln) return false;
    for (size_t i = 0; i <= lh - ln; i++) {
        bool ok = true;
        for (size_t j = 0; j < ln; j++) if (tolower((unsigned char)h[i + j]) != tolower((unsigned char)n[j])) { ok = false; break; }
        if (ok) return true;
    }
    return false;
}

#ifndef _WIN32
static bool has_bin_ext(const char* name) {
    size_t len = strlen(name);
    return len >= 4 && tolower((unsigned char)name[len - 4]) == '.' &&
           tolower((unsigned char)name[len - 3]) == 'b' &&
           tolower((unsigned char)name[len - 2]) == 'i' &&
           tolower((unsigned char)name[len - 1]) == 'n';
}
#endif

static void wnn_join_path(char* out, size_t cap, const char* dir, const char* name) {
    if (!dir || !dir[0] || strcmp(dir, ".") == 0) snprintf(out, cap, "%s", name);
    else {
        size_t l = strlen(dir);
        char sep = (strchr(dir, '\\') && !strchr(dir, '/')) ? '\\' : '/';
        if (dir[l - 1] == '/' || dir[l - 1] == '\\') snprintf(out, cap, "%s%s", dir, name);
        else snprintf(out, cap, "%s%c%s", dir, sep, name);
    }
}

static void wnn_get_exe_dir(const char* argv0, char* out, size_t cap) {
    out[0] = '\0';
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, out, (DWORD)cap);
    if (n > 0 && n < cap) {
        for (DWORD i = n; i > 0; i--) if (out[i - 1] == '\\' || out[i - 1] == '/') { out[i - 1] = '\0'; return; }
    }
#else
    ssize_t n = readlink("/proc/self/exe", out, cap - 1);
    if (n > 0 && (size_t)n < cap) {
        out[n] = '\0';
        for (ssize_t i = n; i > 0; i--) if (out[i - 1] == '/') { out[i - 1] = '\0'; return; }
    }
#endif
    const char* s = NULL;
    if (argv0) for (const char* p = argv0; *p; p++) if (*p == '/' || *p == '\\') s = p;
    if (s && (size_t)(s - argv0) < cap) { memcpy(out, argv0, (size_t)(s - argv0)); out[s - argv0] = '\0'; }
    else snprintf(out, cap, ".");
}

static bool probe_model_header(const char* path, int* out_dim, int* out_vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char magic[4] = {0}; int hdr[7] = {0};
    bool ok = (fread(magic, 1, 4, f) == 4 && memcmp(magic, "WNN1", 4) == 0 && fread(hdr, sizeof(int), 7, f) == 7);
    fclose(f);
    if (!ok) return false;
    if (out_dim) *out_dim = hdr[0];
    if (out_vocab) *out_vocab = hdr[5];
    return true;
}

static bool probe_tok_header(const char* path, int* out_vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    int hdr[4] = {0};
    bool ok = (fread(hdr, sizeof(int), 4, f) == 4 && hdr[0] > 0 && hdr[0] < 4096 && hdr[1] >= 1000 && hdr[1] <= 500000);
    fclose(f);
    if (!ok) return false;
    if (out_vocab) *out_vocab = hdr[1];
    return true;
}

static int score_asset_candidate(const char* full, const char* name, AssetKind kind, int expected_vocab) {
    int dim = 0, voc = 0;
    if (kind == ASSET_S3_MODEL) {
        if (!probe_model_header(full, &dim, &voc) || dim <= 1024 || voc <= 65536) return -1;
        int s = 10;
        if (wnn_contains_ci(name, "ep5")) s += 40;
        if (wnn_contains_ci(name, "cba")) s += 20;
        if (wnn_contains_ci(name, "smollm3")) s += 15;
        return s;
    } else if (kind == ASSET_S2_MODEL) {
        if (!probe_model_header(full, &dim, &voc) || dim <= 0 || dim > 1024 || voc > 65536) return -1;
        int s = 10;
        if (wnn_contains_ci(name, "simple") || wnn_contains_ci(name, "smollm2")) s += 50;
        else if (wnn_contains_ci(name, "smollm_")) s += 30;
        if (wnn_contains_ci(name, "compressed")) s -= 5;
        return s;
    } else if (kind == ASSET_S3_TOK) {
        if (!probe_tok_header(full, &voc)) return -1;
        if (expected_vocab > 0 ? (voc != expected_vocab) : (voc <= 65536)) return -1;
        int s = 10;
        if (strcmp(name, "smollm3_tokenizer.bin") == 0) s += 50;
        else if (wnn_contains_ci(name, "smollm3")) s += 40;
        return s;
    } else {
        if (!probe_tok_header(full, &voc)) return -1;
        if (expected_vocab > 0 ? (voc != expected_vocab) : (voc > 65536)) return -1;
        int s = 10;
        if (strcmp(name, "tokenizer.bin") == 0) s += 50;
        else if (wnn_contains_ci(name, "smollm2")) s += 40;
        return s;
    }
}

static bool scan_dir_asset(const char* dir, AssetKind kind, int expected_vocab, char* out_path, size_t cap) {
    if (!dir || !dir[0]) return false;
    int best_score = -1; char best[1024] = {0};
#ifdef _WIN32
    char pat[1024]; wnn_join_path(pat, sizeof(pat), dir, "*.bin");
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return false;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        const char* name = fd.cFileName;
#else
    DIR* d = opendir(dir);
    if (!d) return false;
    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        const char* name = ent->d_name;
        if (!has_bin_ext(name)) continue;
#endif
        char full[1024]; wnn_join_path(full, sizeof(full), dir, name);
        int sc = score_asset_candidate(full, name, kind, expected_vocab);
        if (sc > best_score) { best_score = sc; snprintf(best, sizeof(best), "%s", full); }
#ifdef _WIN32
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    }
    closedir(d);
#endif
    if (best_score >= 0) { snprintf(out_path, cap, "%s", best); return true; }
    return false;
}

static bool resolve_asset(const char* explicit_p, const char* custom_dir, const char* exe_dir,
                          AssetKind kind, int expected_vocab, char* out_path, size_t cap) {
    if (explicit_p && explicit_p[0]) {
        if (wnn_file_exists(explicit_p)) { snprintf(out_path, cap, "%s", explicit_p); return true; }
        if (custom_dir && custom_dir[0]) {
            char cand[1024]; wnn_join_path(cand, sizeof(cand), custom_dir, explicit_p);
            if (wnn_file_exists(cand)) { snprintf(out_path, cap, "%s", cand); return true; }
        }
        if (exe_dir && exe_dir[0]) {
            char cand[1024]; wnn_join_path(cand, sizeof(cand), exe_dir, explicit_p);
            if (wnn_file_exists(cand)) { snprintf(out_path, cap, "%s", cand); return true; }
            char ew[1024]; wnn_join_path(ew, sizeof(ew), exe_dir, "weights");
            wnn_join_path(cand, sizeof(cand), ew, explicit_p);
            if (wnn_file_exists(cand)) { snprintf(out_path, cap, "%s", cand); return true; }
        }
    }
    char dirs[10][1024]; int nd = 0;
    if (custom_dir && custom_dir[0]) snprintf(dirs[nd++], 1024, "%s", custom_dir);
    snprintf(dirs[nd++], 1024, ".");
    snprintf(dirs[nd++], 1024, "weights");
    snprintf(dirs[nd++], 1024, "models");
    snprintf(dirs[nd++], 1024, "../weights");
    if (exe_dir && exe_dir[0]) {
        snprintf(dirs[nd++], 1024, "%s", exe_dir);
        wnn_join_path(dirs[nd++], 1024, exe_dir, "weights");
        wnn_join_path(dirs[nd++], 1024, exe_dir, "models");
        wnn_join_path(dirs[nd++], 1024, exe_dir, "../weights");
    }
    for (int d = 0; d < nd; d++) if (scan_dir_asset(dirs[d], kind, expected_vocab, out_path, cap)) return true;
    return false;
}

static bool load_tokenizer_wnn(Tokenizer* t, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: Cannot open tokenizer '%s'.\n", path); return false; }
    int hdr[4];
    if (fread(hdr, sizeof(int), 4, f) != 4) { fclose(f); return false; }
    t->max_token_len = hdr[0]; t->vocab_size = hdr[1]; t->eos_token_id = hdr[2]; t->bos_token_id = hdr[3];
    t->vocab = (char**)malloc((size_t)t->vocab_size * sizeof(char*));
    t->vocab_lens = (int*)malloc((size_t)t->vocab_size * sizeof(int));
    for (int i = 0; i < t->vocab_size; i++) {
        int len = 0;
        if (fread(&len, sizeof(int), 1, f) != 1 || len < 0 || len > 8192) { fclose(f); return false; }
        t->vocab_lens[i] = len;
        t->vocab[i] = (char*)malloc((size_t)len + 1);
        if (len > 0 && fread(t->vocab[i], 1, (size_t)len, f) != (size_t)len) { fclose(f); return false; }
        t->vocab[i][len] = '\0';
    }
    fclose(f);
    memset(t->bucket_counts, 0, sizeof(t->bucket_counts));
    for (int i = 0; i < t->vocab_size; i++) if (t->vocab_lens[i] > 0) t->bucket_counts[(unsigned char)t->vocab[i][0]]++;
    t->bucket_offsets[0] = 0;
    for (int c = 1; c < 256; c++) t->bucket_offsets[c] = t->bucket_offsets[c - 1] + t->bucket_counts[c - 1];
    t->bucket_tokens = (int*)malloc((size_t)t->vocab_size * sizeof(int));
    int cur[256]; memcpy(cur, t->bucket_offsets, sizeof(cur));
    for (int i = 0; i < t->vocab_size; i++) if (t->vocab_lens[i] > 0) t->bucket_tokens[cur[(unsigned char)t->vocab[i][0]]++] = i;
    return true;
}

static void free_tokenizer_wnn(Tokenizer* t) {
    if (t->vocab) { for (int i = 0; i < t->vocab_size; i++) free(t->vocab[i]); free(t->vocab); }
    free(t->vocab_lens); free(t->bucket_tokens);
}

static int encode_prompt_wnn(const Tokenizer* t, const char* text, int* tokens, int max_tokens) {
    int n_tokens = 0; const char* cur = text;
    while (*cur && n_tokens < max_tokens - 1) {
        unsigned char fc = (unsigned char)*cur;
        int off = t->bucket_offsets[fc], cnt = t->bucket_counts[fc];
        int best_id = -1, best_len = 0;
        for (int k = 0; k < cnt; k++) {
            int id = t->bucket_tokens[off + k], len = t->vocab_lens[id];
            if (len > best_len && strncmp(cur, t->vocab[id], (size_t)len) == 0) { best_len = len; best_id = id; }
        }
        if (best_id != -1 && best_len > 0) { tokens[n_tokens++] = best_id; cur += best_len; }
        else {
            int fb = 0; char hx[8]; snprintf(hx, sizeof(hx), "<0x%02X>", fc);
            for (int i = 0; i < 256 && i < t->vocab_size; i++) if (strcmp(t->vocab[i], hx) == 0) { fb = i; break; }
            tokens[n_tokens++] = fb; cur++;
        }
    }
    return n_tokens;
}

static char* read_file_to_string(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    char* b = (char*)malloc((size_t)sz + 1);
    if (!b) { fclose(f); return NULL; }
    size_t n = fread(b, 1, (size_t)sz, f); b[n] = '\0'; fclose(f);
    if (out_len) *out_len = n;
    return b;
}

// =========================================================================
// 2. SmolLM2-135M CPU AVX2 Engine (Drafter)
// =========================================================================

static inline void rmsnorm_cpu(float* out, const float* x, const float* w, int size, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < size; i++) ss += x[i] * x[i];
    float sc = 1.0f / sqrtf(ss / (float)size + eps);
    for (int i = 0; i < size; i++) out[i] = x[i] * sc * w[i];
}

static inline void tq_quantize_cpu(const float* vec, int8_t* q_out, float* scale_out, int size) {
    float ma = 1e-8f;
    for (int i = 0; i < size; i++) { float a = fabsf(vec[i]); if (a > ma) ma = a; }
    float sc = ma / 7.0f, inv = 1.0f / sc;
    for (int i = 0; i < size; i++) {
        int v = (int)lrintf(vec[i] * inv);
        if (v > 7) v = 7;
        if (v < -7) v = -7;
        q_out[i] = (int8_t)v;
    }
    *scale_out = sc;
}

static inline float tq_dot_cpu(const float* q, const int8_t* kq, float sk, int size) {
    float s = 0.0f;
    for (int i = 0; i < size; i++) s += q[i] * (float)kq[i];
    return s * sk;
}

static inline void softmax_cpu(float* x, int size) {
    float mv = x[0];
    for (int i = 1; i < size; i++) if (x[i] > mv) mv = x[i];
    float sm = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - mv); sm += x[i]; }
    float inv = 1.0f / sm;
    for (int i = 0; i < size; i++) x[i] *= inv;
}

static bool load_s2_model(S2Model* m, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: Cannot open SmolLM2 draft model '%s'.\n", path); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 32) { fclose(f); return false; }
    m->raw_size = (size_t)sz;
    m->raw_buf = (uint8_t*)malloc(m->raw_size);
    if (!m->raw_buf || fread(m->raw_buf, 1, m->raw_size, f) != m->raw_size) { fclose(f); return false; }
    fclose(f);

    const uint8_t* ptr = m->raw_buf;
    if (memcmp(ptr, "WNN1", 4) != 0) return false;
    ptr += 4;
    const int* cfg = (const int*)ptr;
    m->config.dim = cfg[0]; m->config.hidden_dim = cfg[1]; m->config.n_layers = cfg[2];
    m->config.n_heads = cfg[3]; m->config.n_kv_heads = cfg[4]; m->config.vocab_size = cfg[5];
    m->config.max_seq_len = cfg[6]; m->config.head_dim = m->config.dim / m->config.n_heads;
    ptr += 7 * sizeof(int);

    m->embed_tokens = (const float*)ptr;
    ptr += (size_t)m->config.vocab_size * m->config.dim * sizeof(float);
    int kv_dim = m->config.n_kv_heads * m->config.head_dim;
    m->layers = (S2LayerWeights*)calloc((size_t)m->config.n_layers, sizeof(S2LayerWeights));
    for (int i = 0; i < m->config.n_layers; i++) {
        S2LayerWeights* l = &m->layers[i];
        l->ln1 = (const float*)ptr; ptr += (size_t)m->config.dim * sizeof(float);
        struct { ScaledWeight* w; int out; int in; } ms[7] = {
            {&l->q_proj, m->config.dim, m->config.dim}, {&l->k_proj, kv_dim, m->config.dim},
            {&l->v_proj, kv_dim, m->config.dim}, {&l->o_proj, m->config.dim, m->config.dim},
            {&l->gate_proj, m->config.hidden_dim, m->config.dim}, {&l->up_proj, m->config.hidden_dim, m->config.dim},
            {&l->down_proj, m->config.dim, m->config.hidden_dim}
        };
        for (int k = 0; k < 7; k++) {
            if (k == 4) { l->ln2 = (const float*)ptr; ptr += (size_t)m->config.dim * sizeof(float); }
            ms[k].w->n_out = ms[k].out; ms[k].w->n_in = ms[k].in;
            ms[k].w->w_int = (const int8_t*)ptr; ptr += (size_t)ms[k].out * ms[k].in;
            ms[k].w->alpha = (const float*)ptr; ptr += (size_t)ms[k].out * sizeof(float);
        }
    }
    m->final_ln = (const float*)ptr; ptr += (size_t)m->config.dim * sizeof(float);
    m->lm_head.n_out = m->config.vocab_size; m->lm_head.n_in = m->config.dim;
    m->lm_head.w_int = (const int8_t*)ptr; ptr += (size_t)m->config.vocab_size * m->config.dim;
    m->lm_head.alpha = (const float*)ptr;
    printf("[SmolLM2 Host RAM] Draft weights loaded: %.1f MB (%d layers)\n",
           m->raw_size / (1024.0 * 1024.0), m->config.n_layers);
    return true;
}

static void init_s2_run_state(S2RunState* s, const S3Config* p) {
    int kv_dim = p->n_kv_heads * p->head_dim;
    s->x = (float*)calloc((size_t)S2_PREFILL_BATCH * p->dim, sizeof(float));
    s->xb = (float*)calloc((size_t)S2_PREFILL_BATCH * p->dim, sizeof(float));
    s->hb = (float*)calloc((size_t)S2_PREFILL_BATCH * p->hidden_dim, sizeof(float));
    s->hb2 = (float*)calloc((size_t)S2_PREFILL_BATCH * p->hidden_dim, sizeof(float));
    s->q = (float*)calloc((size_t)S2_PREFILL_BATCH * p->dim, sizeof(float));
    s->k = (float*)calloc((size_t)S2_PREFILL_BATCH * kv_dim, sizeof(float));
    s->v = (float*)calloc((size_t)S2_PREFILL_BATCH * kv_dim, sizeof(float));
    s->att = (float*)calloc((size_t)S2_PREFILL_BATCH * p->n_heads * S2_DRAFT_MAX_SEQ, sizeof(float));
    s->logits = (float*)calloc((size_t)p->vocab_size, sizeof(float));
    s->tq_k_cache = (int8_t*)calloc((size_t)p->n_layers * S2_DRAFT_MAX_SEQ * kv_dim, sizeof(int8_t));
    s->tq_v_cache = (int8_t*)calloc((size_t)p->n_layers * S2_DRAFT_MAX_SEQ * kv_dim, sizeof(int8_t));
    s->tq_k_scale = (float*)calloc((size_t)p->n_layers * S2_DRAFT_MAX_SEQ * p->n_kv_heads, sizeof(float));
    s->tq_v_scale = (float*)calloc((size_t)p->n_layers * S2_DRAFT_MAX_SEQ * p->n_kv_heads, sizeof(float));
    for (int i = 0; i < p->head_dim / 2; i++) s->rope_freqs[i] = 1.0f / powf(S2_ROPE_THETA, (float)(2 * i) / (float)p->head_dim);
}

static inline float s2_quantize_act_i16(const float* __restrict__ x, int16_t* __restrict__ x_q, int n_in) {
    __m256 max_v = _mm256_setzero_ps(), sign_mask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i <= n_in - 8; i += 8) max_v = _mm256_max_ps(max_v, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(&x[i])));
    float tmp[8]; _mm256_storeu_ps(tmp, max_v);
    float max_abs = 0.0f; for (int k = 0; k < 8; k++) if (tmp[k] > max_abs) max_abs = tmp[k];
    for (; i < n_in; i++) { float a = fabsf(x[i]); if (a > max_abs) max_abs = a; }
    if (max_abs < 1e-12f) { memset(x_q, 0, (size_t)n_in * sizeof(int16_t)); return 0.0f; }
    float x_scale = max_abs / 1024.0f, inv_scale = 1024.0f / max_abs;
    __m256 v_inv = _mm256_set1_ps(inv_scale);
    i = 0;
    for (; i <= n_in - 16; i += 16) {
        __m256i a0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(&x[i]), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i a1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(&x[i + 8]), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        _mm256_storeu_si256((__m256i*)&x_q[i], _mm256_permute4x64_epi64(_mm256_packs_epi32(a0, a1), 0xD8));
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
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi); s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline void s2_fast_wnn_proj(const float* __restrict__ x, const ScaledWeight* __restrict__ w, float* __restrict__ out) {
    int n_out = w->n_out, n_in = w->n_in;
    const int8_t* W = w->w_int; const float* alpha = w->alpha;
    int16_t stack_xq[4096];
    int16_t* x_q = (n_in <= 4096) ? stack_xq : (int16_t*)malloc((size_t)n_in * sizeof(int16_t));
    float x_scale = s2_quantize_act_i16(x, x_q, n_in);
    if (x_scale == 0.0f) { memset(out, 0, (size_t)n_out * sizeof(float)); if (x_q != stack_xq) free(x_q); return; }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row = W + (size_t)j * n_in;
        __m256i v0 = _mm256_setzero_si256(), v1 = _mm256_setzero_si256();
        int i = 0;
        for (; i <= n_in - 32; i += 32) {
            v0 = _mm256_add_epi32(v0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row[i])), _mm256_loadu_si256((const __m256i*)&x_q[i])));
            v1 = _mm256_add_epi32(v1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row[i + 16])), _mm256_loadu_si256((const __m256i*)&x_q[i + 16])));
        }
        int32_t acc = hsum_epi32_avx2(_mm256_add_epi32(v0, v1));
        for (; i < n_in; i++) acc += (int32_t)row[i] * (int32_t)x_q[i];
        out[j] = (float)acc * alpha[j] * x_scale;
    }
    if (x_q != stack_xq) free(x_q);
}

static inline void s2_fast_wnn_proj_batch(const float* __restrict__ X, int B, const ScaledWeight* __restrict__ w, float* __restrict__ Out) {
    if (B == 1) { s2_fast_wnn_proj(X, w, Out); return; }
    int n_out = w->n_out, n_in = w->n_in;
    const int8_t* W = w->w_int; const float* alpha = w->alpha;
    int16_t x_q[S2_PREFILL_BATCH][4096];
    float x_sc[S2_PREFILL_BATCH];
    for (int b = 0; b < B; b++) x_sc[b] = s2_quantize_act_i16(X + (size_t)b * n_in, x_q[b], n_in);

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row = W + (size_t)j * n_in;
        float aj = alpha[j];
        __m256i acc[S2_PREFILL_BATCH];
        for (int b = 0; b < B; b++) acc[b] = _mm256_setzero_si256();
        int i = 0;
        for (; i <= n_in - 16; i += 16) {
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row[i]));
            for (int b = 0; b < B; b++) {
                __m256i x0 = _mm256_loadu_si256((const __m256i*)&x_q[b][i]);
                acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(w0, x0));
            }
        }
        for (int b = 0; b < B; b++) {
            int32_t sum = hsum_epi32_avx2(acc[b]);
            for (int r = i; r < n_in; r++) sum += (int32_t)row[r] * (int32_t)x_q[b][r];
            Out[(size_t)b * n_out + j] = (float)sum * x_sc[b] * aj;
        }
    }
}

static void s2_forward_token(const S2Model* m, S2RunState* s, int token, int pos, bool compute_logits);

static void s2_forward_block(const S2Model* m, S2RunState* s, const int* tokens, int start_pos, int B, bool compute_logits) {
    if (B == 1) { s2_forward_token(m, s, tokens[0], start_pos, compute_logits); return; }
    const S3Config* p = &m->config;
    int dim = p->dim, hid = p->hidden_dim, hd = p->head_dim, kv_dim = p->n_kv_heads * hd;
    for (int b = 0; b < B; b++) memcpy(s->x + (size_t)b * dim, &m->embed_tokens[(size_t)tokens[b] * dim], (size_t)dim * sizeof(float));

    for (int l = 0; l < p->n_layers; l++) {
        const S2LayerWeights* lw = &m->layers[l];
        for (int b = 0; b < B; b++) rmsnorm_cpu(s->xb + (size_t)b * dim, s->x + (size_t)b * dim, lw->ln1, dim, S2_RMS_EPS);
        s2_fast_wnn_proj_batch(s->xb, B, &lw->q_proj, s->q);
        s2_fast_wnn_proj_batch(s->xb, B, &lw->k_proj, s->k);
        s2_fast_wnn_proj_batch(s->xb, B, &lw->v_proj, s->v);

        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            for (int h = 0; h < p->n_heads; h++) {
                float* qh = s->q + (size_t)b * dim + h * hd;
                for (int i = 0; i < hd / 2; i++) {
                    float val = (float)pos * s->rope_freqs[i], c = cosf(val), sn = sinf(val);
                    float q0 = qh[i], q1 = qh[i + hd / 2]; qh[i] = q0 * c - q1 * sn; qh[i + hd / 2] = q1 * c + q0 * sn;
                }
            }
            for (int h = 0; h < p->n_kv_heads; h++) {
                float* kh = s->k + (size_t)b * kv_dim + h * hd;
                for (int i = 0; i < hd / 2; i++) {
                    float val = (float)pos * s->rope_freqs[i], c = cosf(val), sn = sinf(val);
                    float k0 = kh[i], k1 = kh[i + hd / 2]; kh[i] = k0 * c - k1 * sn; kh[i + hd / 2] = k1 * c + k0 * sn;
                }
            }
            for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
                size_t hoff = (size_t)l * S2_DRAFT_MAX_SEQ * kv_dim + (size_t)pos * kv_dim + (size_t)kv_h * hd;
                size_t soff = (size_t)l * S2_DRAFT_MAX_SEQ * p->n_kv_heads + (size_t)pos * p->n_kv_heads + (size_t)kv_h;
                tq_quantize_cpu(s->k + (size_t)b * kv_dim + kv_h * hd, &s->tq_k_cache[hoff], &s->tq_k_scale[soff], hd);
                tq_quantize_cpu(s->v + (size_t)b * kv_dim + kv_h * hd, &s->tq_v_cache[hoff], &s->tq_v_scale[soff], hd);
            }
        }
        int kv_mul = p->n_heads / p->n_kv_heads; float inv_sqrt_d = 1.0f / sqrtf((float)hd);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < p->n_heads; h++) {
            int kv_h = h / kv_mul;
            for (int b = 0; b < B; b++) {
                int pos = start_pos + b;
                const float* qh = s->q + (size_t)b * dim + h * hd;
                float* att_h = s->att + ((size_t)b * p->n_heads + h) * S2_DRAFT_MAX_SEQ;
                float* xb_h = s->xb + (size_t)b * dim + h * hd;
                memset(xb_h, 0, (size_t)hd * sizeof(float));
                for (int t = 0; t <= pos; t++) {
                    const int8_t* kt = &s->tq_k_cache[(size_t)l * S2_DRAFT_MAX_SEQ * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * hd];
                    float sk = s->tq_k_scale[(size_t)l * S2_DRAFT_MAX_SEQ * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
                    att_h[t] = tq_dot_cpu(qh, kt, sk, hd) * inv_sqrt_d;
                }
                softmax_cpu(att_h, pos + 1);
                for (int t = 0; t <= pos; t++) {
                    const int8_t* vt = &s->tq_v_cache[(size_t)l * S2_DRAFT_MAX_SEQ * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * hd];
                    float a = att_h[t] * s->tq_v_scale[(size_t)l * S2_DRAFT_MAX_SEQ * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
                    for (int i = 0; i < hd; i++) xb_h[i] += a * (float)vt[i];
                }
            }
        }
        s2_fast_wnn_proj_batch(s->xb, B, &lw->o_proj, s->q);
        for (int i = 0; i < B * dim; i++) s->x[i] += s->q[i];
        for (int b = 0; b < B; b++) rmsnorm_cpu(s->xb + (size_t)b * dim, s->x + (size_t)b * dim, lw->ln2, dim, S2_RMS_EPS);
        s2_fast_wnn_proj_batch(s->xb, B, &lw->gate_proj, s->hb);
        s2_fast_wnn_proj_batch(s->xb, B, &lw->up_proj, s->hb2);
        for (int i = 0; i < B * hid; i++) { float g = s->hb[i]; s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i]; }
        s2_fast_wnn_proj_batch(s->hb, B, &lw->down_proj, s->xb);
        for (int i = 0; i < B * dim; i++) s->x[i] += s->xb[i];
    }
    if (compute_logits) {
        rmsnorm_cpu(s->xb, s->x + (size_t)(B - 1) * dim, m->final_ln, dim, S2_RMS_EPS);
        s2_fast_wnn_proj(s->xb, &m->lm_head, s->logits);
    }
}

static void s2_prefill_sequence(const S2Model* m, S2RunState* s, const int* tokens, int start_pos, int n_tok, bool compute_last_logits) {
    int done = 0;
    while (done < n_tok) {
        int b = n_tok - done;
        if (b > S2_PREFILL_BATCH) b = S2_PREFILL_BATCH;
        bool last = (done + b == n_tok) && compute_last_logits;
        s2_forward_block(m, s, tokens + done, start_pos + done, b, last);
        done += b;
    }
}

static void s2_forward_token(const S2Model* m, S2RunState* s, int token, int pos, bool compute_logits) {
    const S3Config* p = &m->config;
    int dim = p->dim, hid = p->hidden_dim, hd = p->head_dim, kv_dim = p->n_kv_heads * hd;
    memcpy(s->x, &m->embed_tokens[(size_t)token * dim], (size_t)dim * sizeof(float));

    for (int l = 0; l < p->n_layers; l++) {
        const S2LayerWeights* lw = &m->layers[l];
        rmsnorm_cpu(s->xb, s->x, lw->ln1, dim, S2_RMS_EPS);
        s2_fast_wnn_proj(s->xb, &lw->q_proj, s->q);
        s2_fast_wnn_proj(s->xb, &lw->k_proj, s->k);
        s2_fast_wnn_proj(s->xb, &lw->v_proj, s->v);

        for (int h = 0; h < p->n_heads; h++) {
            float* qh = s->q + h * hd;
            for (int i = 0; i < hd / 2; i++) {
                float val = (float)pos * s->rope_freqs[i], c = cosf(val), sn = sinf(val);
                float q0 = qh[i], q1 = qh[i + hd / 2]; qh[i] = q0 * c - q1 * sn; qh[i + hd / 2] = q1 * c + q0 * sn;
            }
        }
        for (int h = 0; h < p->n_kv_heads; h++) {
            float* kh = s->k + h * hd;
            for (int i = 0; i < hd / 2; i++) {
                float val = (float)pos * s->rope_freqs[i], c = cosf(val), sn = sinf(val);
                float k0 = kh[i], k1 = kh[i + hd / 2]; kh[i] = k0 * c - k1 * sn; kh[i + hd / 2] = k1 * c + k0 * sn;
            }
        }
        for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
            size_t hoff = (size_t)l * S2_DRAFT_MAX_SEQ * kv_dim + (size_t)pos * kv_dim + (size_t)kv_h * hd;
            size_t soff = (size_t)l * S2_DRAFT_MAX_SEQ * p->n_kv_heads + (size_t)pos * p->n_kv_heads + (size_t)kv_h;
            tq_quantize_cpu(s->k + kv_h * hd, &s->tq_k_cache[hoff], &s->tq_k_scale[soff], hd);
            tq_quantize_cpu(s->v + kv_h * hd, &s->tq_v_cache[hoff], &s->tq_v_scale[soff], hd);
        }
        int kv_mul = p->n_heads / p->n_kv_heads; float inv_sqrt_d = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < p->n_heads; h++) {
            int kv_h = h / kv_mul;
            const float* qh = s->q + h * hd; float* att_h = &s->att[h * S2_DRAFT_MAX_SEQ]; float* xb_h = s->xb + h * hd;
            memset(xb_h, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const int8_t* kt = &s->tq_k_cache[(size_t)l * S2_DRAFT_MAX_SEQ * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * hd];
                float sk = s->tq_k_scale[(size_t)l * S2_DRAFT_MAX_SEQ * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
                att_h[t] = tq_dot_cpu(qh, kt, sk, hd) * inv_sqrt_d;
            }
            softmax_cpu(att_h, pos + 1);
            for (int t = 0; t <= pos; t++) {
                const int8_t* vt = &s->tq_v_cache[(size_t)l * S2_DRAFT_MAX_SEQ * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * hd];
                float a = att_h[t] * s->tq_v_scale[(size_t)l * S2_DRAFT_MAX_SEQ * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
                for (int i = 0; i < hd; i++) xb_h[i] += a * (float)vt[i];
            }
        }
        s2_fast_wnn_proj(s->xb, &lw->o_proj, s->q);
        for (int i = 0; i < dim; i++) s->x[i] += s->q[i];

        rmsnorm_cpu(s->xb, s->x, lw->ln2, dim, S2_RMS_EPS);
        s2_fast_wnn_proj(s->xb, &lw->gate_proj, s->hb);
        s2_fast_wnn_proj(s->xb, &lw->up_proj, s->hb2);
        for (int i = 0; i < hid; i++) { float g = s->hb[i]; s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i]; }
        s2_fast_wnn_proj(s->hb, &lw->down_proj, s->xb);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }
    if (compute_logits) { rmsnorm_cpu(s->xb, s->x, m->final_ln, dim, S2_RMS_EPS); s2_fast_wnn_proj(s->xb, &m->lm_head, s->logits); }
}

// =========================================================================
// 3. ChatML Formatting, Generation Modes & Interactive Console
// =========================================================================

static char s_prompt_buf[65536];

static const char* format_chatml(const char* prompt, bool think_mode, bool raw_mode) {
    if (raw_mode || strstr(prompt, "<|im_start|>") != NULL) return prompt;
    if (think_mode) {
        snprintf(s_prompt_buf, sizeof(s_prompt_buf),
            "<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 18 November 2026\nReasoning Mode: /think\n\n"
            "## Custom Instructions\n\nYou are a helpful AI assistant.<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n", prompt);
    } else {
        snprintf(s_prompt_buf, sizeof(s_prompt_buf),
            "<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 18 November 2026\nReasoning Mode: /no_think\n\n"
            "## Custom Instructions\n\nYou are a helpful AI assistant.<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", prompt);
    }
    return s_prompt_buf;
}

static inline int pick_next_token_s3(float* logits, int vocab_size, float rep_penalty, const int* hist, int hist_len) {
    if (rep_penalty != 1.0f) {
        int sw = (hist_len > 128) ? (hist_len - 128) : 0;
        for (int i = sw; i < hist_len; i++) {
            int tid = hist[i];
            logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rep_penalty) : (logits[tid] * rep_penalty);
        }
    }
    int best_id = 0; float best_val = logits[0];
    for (int i = 1; i < vocab_size; i++) if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
    return best_id;
}

static inline bool is_s3_eos(int tid, const Tokenizer* tok) {
    return (tid == tok->eos_token_id || tid == 128001 || tid == 128009 || tid == 128012);
}

static void s3_batched_prefill(const S3Model* m3, const int* tokens, int n_tokens, bool enable_cba, bool hybrid_prefill, float* s3_logits) {
    bool prefill_cba_attn = enable_cba && !hybrid_prefill;
    int pos = 0;
    while (pos < n_tokens) {
        int b = n_tokens - pos;
        if (b > S3_MAX_PREFILL_BATCH) b = S3_MAX_PREFILL_BATCH;
        bool is_last = (pos + b == n_tokens);
        s3_gpu_forward_batch_ex(m3, tokens + pos, pos, b, enable_cba, prefill_cba_attn, is_last, false, s3_logits);
        pos += b;
    }
}

static void generate_speculative_lossless(
    const S3Model* m3, const Tokenizer* tok3, float* s3_logits, bool enable_cba, bool hybrid_prefill,
    const S2Model* m2, const Tokenizer* tok2, S2RunState* s2,
    const char* raw_user_prompt, const char* s3_formatted_prompt,
    int max_new_tokens, int draft_k, float rep_penalty
) {
    static int p3_toks[S3_MAX_SEQ_LEN], p2_toks[S3_MAX_SEQ_LEN];
    static int hist3[S3_MAX_SEQ_LEN], hist2[S3_MAX_SEQ_LEN];

    int cap = S3_MAX_SEQ_LEN - 128;
    if (cap < 64) cap = 64;
    int n3 = encode_prompt_wnn(tok3, s3_formatted_prompt, p3_toks, cap);
    if (n3 == 0) { printf("Error: Empty prompt.\n"); return; }

    printf("  [Full-GPU Prefill] Ingesting %d SmolLM3 tokens (VRAM KV+FlashAttn, batch<=%d)...", n3, S3_MAX_PREFILL_BATCH);
    fflush(stdout);
    double tp0 = wnn_time_sec();
    s3_batched_prefill(m3, p3_toks, n3, enable_cba, hybrid_prefill, s3_logits);
    double t_prefill = wnn_time_sec() - tp0;
    printf(" done in %.3fs (%.2f tok/s)\n", t_prefill, (double)n3 / (t_prefill > 1e-5 ? t_prefill : 1e-5));

    memcpy(hist3, p3_toks, (size_t)n3 * sizeof(int));
    int hist3_len = n3, pos3 = n3, gen_count = 0;

    int first_tok = pick_next_token_s3(s3_logits, m3->config.vocab_size, rep_penalty, hist3, hist3_len);
    if (is_s3_eos(first_tok, tok3)) { printf("\n[Immediate EOS]\n"); return; }

    int n2 = encode_prompt_wnn(tok2, raw_user_prompt, p2_toks, S2_DRAFT_MAX_SEQ / 2);
    if (n2 == 0) { p2_toks[0] = tok2->bos_token_id > 0 ? tok2->bos_token_id : 1; n2 = 1; }
    int lim2 = S2_DRAFT_MAX_SEQ - 64;
    int run2 = n2 < lim2 ? n2 : lim2;
    s2_prefill_sequence(m2, s2, p2_toks, 0, run2, false);
    for (int i = 0; i < run2; i++) hist2[i] = p2_toks[i];
    int pos2 = run2, hist2_len = run2;

    if (strstr(s3_formatted_prompt, "<|im_start|>") == NULL) printf("\n%s", s3_formatted_prompt);
    else printf("\n[SmolLM2+SmolLM3 Full-GPU Speculative]:\n");
    fflush(stdout);

    printf("%s", tok3->vocab[first_tok]);
    fflush(stdout);
    hist3[hist3_len++] = first_tok;
    gen_count++;

    int first2[64];
    int nf2 = encode_prompt_wnn(tok2, tok3->vocab[first_tok], first2, 64);
    for (int i = 0; i < nf2 && pos2 < S2_DRAFT_MAX_SEQ - 64; i++) {
        s2_forward_token(m2, s2, first2[i], pos2++, (i == nf2 - 1));
        hist2[hist2_len++] = first2[i];
    }
    if (nf2 == 0 && pos2 > 0) s2_forward_token(m2, s2, p2_toks[n2 - 1], pos2 - 1, true);

    int confirmed_tok = first_tok;
    uint64_t total_draft_slots = 0, total_accepted = 0, total_gpu_passes = 0;
    double td0 = wnn_time_sec(), total_draft_sec = 0.0;

    while (gen_count < max_new_tokens && pos3 < S3_MAX_SEQ_LEN - S3_MAX_BATCH - 2) {
        int remaining = max_new_tokens - gen_count;
        int want_draft = draft_k;
        if (want_draft > S3_MAX_BATCH - 1) want_draft = S3_MAX_BATCH - 1;
        if (want_draft > remaining) want_draft = remaining;

        int saved_pos2 = pos2, saved_hist2_len = hist2_len;
        char draft_text[2048] = {0}; size_t d_len = 0;

        double td_s0 = wnn_time_sec();
        if (want_draft > 0 && pos2 < S2_DRAFT_MAX_SEQ - 32 && nf2 >= 0) {
            for (int d = 0; d < want_draft; d++) {
                int sw2 = (hist2_len > 64) ? (hist2_len - 64) : 0;
                for (int r = sw2; r < hist2_len; r++) {
                    int pt = hist2[r];
                    if (tok2->vocab_lens[pt] <= 2) continue;
                    s2->logits[pt] = (s2->logits[pt] > 0.0f) ? (s2->logits[pt] / 1.08f) : (s2->logits[pt] * 1.08f);
                }
                int d_tok = 0; float d_best = s2->logits[0];
                for (int i = 1; i < m2->config.vocab_size; i++) if (s2->logits[i] > d_best) { d_best = s2->logits[i]; d_tok = i; }
                if (d_tok == tok2->eos_token_id) break;
                const char* piece = tok2->vocab[d_tok]; size_t pl = strlen(piece);
                if (d_len + pl >= sizeof(draft_text) - 1) break;
                memcpy(draft_text + d_len, piece, pl); d_len += pl; draft_text[d_len] = '\0';
                hist2[hist2_len++] = d_tok;
                s2_forward_token(m2, s2, d_tok, pos2++, (d + 1 < want_draft));
            }
        }
        total_draft_sec += (wnn_time_sec() - td_s0);

        int cand3[S3_MAX_BATCH];
        int m_cand = (d_len > 0) ? encode_prompt_wnn(tok3, draft_text, cand3, S3_MAX_BATCH - 1) : 0;
        if (m_cand > remaining) m_cand = remaining;

        int batch_toks[S3_MAX_BATCH];
        batch_toks[0] = confirmed_tok;
        for (int i = 0; i < m_cand; i++) batch_toks[1 + i] = cand3[i];
        int B = 1 + m_cand;

        s3_gpu_forward_batch(m3, batch_toks, pos3, B, enable_cba, true, true, s3_logits);
        total_gpu_passes++;
        total_draft_slots += (uint64_t)m_cand;

        char sync_text[4096] = {0}; size_t sync_len = 0;
        int accepted = 0; bool stop_now = false; int next_confirmed = -1;

        for (int i = 0; i < B; i++) {
            float* row_logits = s3_logits + (size_t)i * m3->config.vocab_size;
            int pred = pick_next_token_s3(row_logits, m3->config.vocab_size, rep_penalty, hist3, hist3_len);

            if (i < m_cand && pred == cand3[i] && !is_s3_eos(pred, tok3)) {
                printf("%s", tok3->vocab[pred]);
                fflush(stdout);
                size_t pl = strlen(tok3->vocab[pred]);
                if (sync_len + pl < sizeof(sync_text) - 1) { memcpy(sync_text + sync_len, tok3->vocab[pred], pl); sync_len += pl; sync_text[sync_len] = '\0'; }
                hist3[hist3_len++] = pred; accepted++; gen_count++;
                if (gen_count >= max_new_tokens) { stop_now = true; break; }
            } else {
                if (is_s3_eos(pred, tok3)) { stop_now = true; break; }
                printf("%s", tok3->vocab[pred]);
                fflush(stdout);
                size_t pl = strlen(tok3->vocab[pred]);
                if (sync_len + pl < sizeof(sync_text) - 1) { memcpy(sync_text + sync_len, tok3->vocab[pred], pl); sync_len += pl; sync_text[sync_len] = '\0'; }
                hist3[hist3_len++] = pred; gen_count++; next_confirmed = pred;
                if (gen_count >= max_new_tokens) stop_now = true;
                break;
            }
        }

        total_accepted += (uint64_t)accepted;
        if (enable_cba && accepted < m_cand) {
            s3_gpu_cba_restore_snap(m3, accepted);
        }
        pos3 += (1 + accepted);

        if (stop_now) break;
        confirmed_tok = next_confirmed;

        double td_s1 = wnn_time_sec();
        pos2 = saved_pos2; hist2_len = saved_hist2_len;
        int sync2[128];
        int ns2 = (sync_len > 0) ? encode_prompt_wnn(tok2, sync_text, sync2, 128) : 0;
        if (pos2 + ns2 + want_draft >= S2_DRAFT_MAX_SEQ - 16) { pos2 = 0; hist2_len = 0; nf2 = 0; }
        for (int i = 0; i < ns2 && pos2 < S2_DRAFT_MAX_SEQ - 32; i++) {
            s2_forward_token(m2, s2, sync2[i], pos2++, (i == ns2 - 1));
            hist2[hist2_len++] = sync2[i];
        }
        total_draft_sec += (wnn_time_sec() - td_s1);
    }

    double td_total = wnn_time_sec() - td0;
    double tok_s = (td_total > 1e-5) ? (double)gen_count / td_total : 0.0;
    double acc_pct = total_draft_slots > 0 ? (100.0 * (double)total_accepted / (double)total_draft_slots) : 0.0;
    printf("\n\n[Full-GPU Speculative Stats]\n");
    printf("  Prefill : %d tokens in %.3fs (%.2f tok/s | batched <=%d)\n",
           n3, t_prefill, (double)n3 / (t_prefill > 1e-5 ? t_prefill : 1e-5), S3_MAX_PREFILL_BATCH);
    printf("  Decode  : %d tokens in %.3fs (%.2f tok/s | %.2f ms/tok)\n",
           gen_count, td_total, tok_s, gen_count > 0 ? (td_total * 1000.0 / gen_count) : 0.0);
    printf("  Draft   : %llu / %llu accepted (%.1f%%) across %llu GPU batches | Drafter CPU time: %.3fs\n",
           (unsigned long long)total_accepted, (unsigned long long)total_draft_slots, acc_pct,
           (unsigned long long)total_gpu_passes, total_draft_sec);
    printf("  Target  : SmolLM3 %s | 100%% Resident VRAM (KV Cache + Split-KV FlashAttention)\n",
           enable_cba ? "GPU CBA (L24-33, N=16)" : "GPU Full FlashAttention (36L)");
}

static void generate_two_stage(
    const S3Model* m3, const Tokenizer* tok3, float* s3_logits, bool enable_cba, bool hybrid_prefill,
    const S2Model* m2, const Tokenizer* tok2, S2RunState* s2,
    const char* raw_prompt, int max_tokens, float rep_penalty, bool think_mode, bool raw_mode
) {
    static int toks2[S3_MAX_SEQ_LEN], hist2[S3_MAX_SEQ_LEN];
    static int toks3[S3_MAX_SEQ_LEN], hist3[S3_MAX_SEQ_LEN];

    printf("\n[Stage 1] SmolLM2-135M CPU Drafting (%d tokens)...\n", max_tokens);
    int n2 = encode_prompt_wnn(tok2, raw_prompt, toks2, S2_DRAFT_MAX_SEQ / 2);
    if (n2 == 0) { printf("Error: Empty prompt.\n"); return; }

    double t1_0 = wnn_time_sec();
    s2_prefill_sequence(m2, s2, toks2, 0, n2, true);
    for (int i = 0; i < n2; i++) hist2[i] = toks2[i];
    int pos2 = n2, h2 = n2; char draft_buf[8192] = {0}; size_t d_len = 0;
    for (int g = 0; g < max_tokens && pos2 < S2_DRAFT_MAX_SEQ - 16; g++) {
        int sw = (h2 > 64) ? (h2 - 64) : 0;
        for (int r = sw; r < h2; r++) {
            int pt = hist2[r]; if (tok2->vocab_lens[pt] <= 2) continue;
            s2->logits[pt] = (s2->logits[pt] > 0.0f) ? (s2->logits[pt] / 1.08f) : (s2->logits[pt] * 1.08f);
        }
        int best = 0; float bv = s2->logits[0];
        for (int i = 1; i < m2->config.vocab_size; i++) if (s2->logits[i] > bv) { bv = s2->logits[i]; best = i; }
        if (best == tok2->eos_token_id) break;
        const char* piece = tok2->vocab[best]; size_t pl = strlen(piece);
        if (d_len + pl < sizeof(draft_buf) - 1) { memcpy(draft_buf + d_len, piece, pl); d_len += pl; draft_buf[d_len] = '\0'; }
        hist2[h2++] = best;
        if (g + 1 < max_tokens) s2_forward_token(m2, s2, best, pos2++, true);
    }
    double t1 = wnn_time_sec() - t1_0;
    printf("  Draft (%.3fs): %s\n", t1, draft_buf);

    printf("\n[Stage 2] SmolLM3-3B Full-GPU Verifying & Continuing (%d tokens)...\n", max_tokens);
    static char combined[32768];
    snprintf(combined, sizeof(combined), "%s\n%s", raw_prompt, draft_buf);
    const char* s3_prompt = format_chatml(combined, think_mode, raw_mode);

    int n3 = encode_prompt_wnn(tok3, s3_prompt, toks3, S3_MAX_SEQ_LEN - max_tokens - 16);
    double tp0 = wnn_time_sec();
    s3_batched_prefill(m3, toks3, n3, enable_cba, hybrid_prefill, s3_logits);
    double tp = wnn_time_sec() - tp0;

    memcpy(hist3, toks3, (size_t)n3 * sizeof(int));
    int h3 = n3, pos3 = n3, g3 = 0;
    printf("\n[SmolLM3 Continuation]:\n");
    double td0 = wnn_time_sec();
    while (g3 < max_tokens && pos3 < S3_MAX_SEQ_LEN - 1) {
        int best = pick_next_token_s3(s3_logits, m3->config.vocab_size, rep_penalty, hist3, h3);
        if (is_s3_eos(best, tok3)) break;
        printf("%s", tok3->vocab[best]); fflush(stdout);
        hist3[h3++] = best; g3++;
        if (g3 < max_tokens && pos3 < S3_MAX_SEQ_LEN - 1) {
            s3_gpu_forward_batch(m3, &best, pos3++, 1, enable_cba, true, false, s3_logits);
        }
    }
    double td = wnn_time_sec() - td0;
    printf("\n\n[Two-Stage Stats] Stage 1 Draft: %.3fs | Stage 2 Prefill: %d tok in %.3fs (%.2f tok/s) | Decode: %d tok in %.3fs (%.2f tok/s)\n",
           t1, n3, tp, (double)n3 / (tp > 1e-5 ? tp : 1e-5), g3, td, g3 / (td > 1e-5 ? td : 1e-5));
}

static void run_interactive(
    const S3Model* m3, const Tokenizer* tok3, float* s3_logits, bool enable_cba, bool hybrid_prefill,
    const S2Model* m2, const Tokenizer* tok2, S2RunState* s2,
    bool think_mode, bool raw_mode, bool two_stage, int draft_k, int max_tokens, float rep_penalty
) {
    const char* presets[] = {
        "What is the capital of France, and why is it culturally significant?",
        "Write a Python function for binary search:",
        "Explain the key principles of quantum computing in simple terms:",
        "Defend the thesis that artificial intelligence will transform mathematics:",
        "List 5 best practices for writing high-performance C programs:"
    };
    if (max_tokens < 1) max_tokens = 256;
    if (max_tokens > S3_MAX_SEQ_LEN - 32) max_tokens = S3_MAX_SEQ_LEN - 32;
    if (draft_k < 1) draft_k = 1;
    if (draft_k > S3_MAX_BATCH - 1) draft_k = S3_MAX_BATCH - 1;

    printf("\n============================================================================\n");
    printf("  SmolLM3-3B (Full-GPU VRAM KV+FlashAttn) + SmolLM2-135M (CPU) Console\n");
    printf("  Commands: exit | /mode spec|two-stage | /k <1-7> | /n <num> | /cba | /hybrid | /think | /raw | /file <p> | 1-5 | /help\n");
    printf("============================================================================\n");
    for (int i = 0; i < 5; i++) printf("  [%d] %s\n", i + 1, presets[i]);
    printf("\n");

    char buf[4096];
    while (1) {
        printf("Spec-FullGPU [%s|k=%d|%s|%s|n=%d] > ",
               two_stage ? "2-stage" : "spec", draft_k,
               think_mode ? "think" : (raw_mode ? "raw" : "direct"),
               enable_cba ? (hybrid_prefill ? "HybridCBA" : "CBA") : "FlashAttn", max_tokens);
        fflush(stdout);
        if (!fgets(buf, sizeof(buf), stdin)) break;
        buf[strcspn(buf, "\r\n")] = 0;
        if (strlen(buf) == 0) continue;
        if (strcmp(buf, "exit") == 0 || strcmp(buf, "quit") == 0 || strcmp(buf, "q") == 0) break;

        if (strcmp(buf, "/help") == 0 || strcmp(buf, "/?") == 0) {
            printf("  /mode spec | /mode two-stage   Switch speculative verification vs 2-stage draft\n");
            printf("  /k <1..7> | /draft <1..7>      Draft tokens per GPU batch (current=%d)\n", draft_k);
            printf("  /n <N> | /token <N>            Set max tokens (current=%d)\n", max_tokens);
            printf("  /rep <F>                       Set repetition penalty (current=%.2f)\n", rep_penalty);
            printf("  /cba | /hybrid | /think | /no_think | /raw | /file <path>\n\n");
            continue;
        }
        if (strcmp(buf, "/cba") == 0) { enable_cba = !enable_cba; printf("CBA Mode: %s\n", enable_cba ? "ENABLED" : "DISABLED"); continue; }
        if (strcmp(buf, "/hybrid") == 0) { hybrid_prefill = !hybrid_prefill; if (hybrid_prefill) enable_cba = true; printf("Hybrid Prefill (Full-KV Prefill -> CBA Decode): %s\n", hybrid_prefill ? "ON" : "OFF"); continue; }
        if (strcmp(buf, "/think") == 0) { think_mode = true; raw_mode = false; printf("Think mode ON\n"); continue; }
        if (strcmp(buf, "/no_think") == 0) { think_mode = false; printf("Think mode OFF\n"); continue; }
        if (strcmp(buf, "/raw") == 0) { raw_mode = !raw_mode; printf("Raw mode: %s\n", raw_mode ? "ON" : "OFF"); continue; }
        if (strncmp(buf, "/mode ", 6) == 0) {
            const char* a = buf + 6;
            if (wnn_contains_ci(a, "two") || strcmp(a, "2") == 0) { two_stage = true; printf("Mode: TWO-STAGE\n"); }
            else { two_stage = false; printf("Mode: LOSSLESS BATCHED SPECULATIVE\n"); }
            continue;
        }
        if (strcmp(buf, "/n") == 0 || strncmp(buf, "/n ", 3) == 0 ||
            strcmp(buf, "/token") == 0 || strncmp(buf, "/token ", 7) == 0 ||
            strcmp(buf, "/tokens") == 0 || strncmp(buf, "/tokens ", 8) == 0) {
            const char* arg = strchr(buf, ' '); int val = arg ? atoi(arg + 1) : 0;
            if (val <= 0) printf("  Usage: /n <num> (current=%d)\n", max_tokens);
            else { if (val > S3_MAX_SEQ_LEN - 32) val = S3_MAX_SEQ_LEN - 32; max_tokens = val; printf("  [Config] Max tokens set to %d\n", max_tokens); }
            continue;
        }
        if (strcmp(buf, "/k") == 0 || strncmp(buf, "/k ", 3) == 0 || strncmp(buf, "/draft ", 7) == 0) {
            const char* arg = strchr(buf, ' '); int val = arg ? atoi(arg + 1) : 0;
            if (val < 1 || val > S3_MAX_BATCH - 1) printf("  Usage: /k <1..%d> (current=%d)\n", S3_MAX_BATCH - 1, draft_k);
            else { draft_k = val; printf("  [Config] Draft k set to %d\n", draft_k); }
            continue;
        }
        if (strncmp(buf, "/rep ", 5) == 0) {
            float v = (float)atof(buf + 5);
            if (v >= 1.0f && v <= 3.0f) { rep_penalty = v; printf("  [Config] rep=%.2f\n", rep_penalty); }
            continue;
        }

        const char* raw_p = buf; char* loaded_file = NULL;
        if (strncmp(buf, "/file ", 6) == 0) {
            size_t fl = 0; loaded_file = read_file_to_string(buf + 6, &fl);
            if (!loaded_file) { printf("Error reading '%s'\n", buf + 6); continue; }
            raw_p = loaded_file;
        } else if (strlen(buf) == 1 && buf[0] >= '1' && buf[0] <= '5') {
            raw_p = presets[buf[0] - '1']; printf("Running preset: %s\n", raw_p);
        }

        printf("----------------------------------------------------------------------------\n");
        if (two_stage) generate_two_stage(m3, tok3, s3_logits, enable_cba, hybrid_prefill, m2, tok2, s2, raw_p, max_tokens, rep_penalty, think_mode, raw_mode);
        else generate_speculative_lossless(m3, tok3, s3_logits, enable_cba, hybrid_prefill, m2, tok2, s2, raw_p, format_chatml(raw_p, think_mode, raw_mode), max_tokens, draft_k, rep_penalty);
        printf("----------------------------------------------------------------------------\n\n");
        if (loaded_file) free(loaded_file);
    }
}

static void print_usage(const char* prog) {
    printf("Usage: %s [options] [prompt_or_file [max_tokens]]\n", prog);
    printf("Options:\n");
    printf("  -m, --model <path>         SmolLM3 verifier .bin (auto-discovered)\n");
    printf("  -t, --tokenizer <path>     SmolLM3 128K tokenizer .bin (auto-discovered)\n");
    printf("  -dm, --draft-model <path>  SmolLM2 draft .bin (auto-discovered)\n");
    printf("  -dt, --draft-tok <path>    SmolLM2 49K tokenizer .bin (auto-discovered)\n");
    printf("  -d, --dir <folder>         Directory containing model & tokenizer .bin files\n");
    printf("  -k, --draft-k <1..7>       Candidate draft length per batch (default: 5)\n");
    printf("  -n, --tokens <N>           Max tokens to generate\n");
    printf("  -r, --rep <F>              Repetition penalty (default: 1.15)\n");
    printf("  --two-stage                2-Stage SmolLM2 draft + SmolLM3 continuation\n");
    printf("  --cba                      Enable Hadamard CBA on SmolLM3 layers 24..33\n");
    printf("  --hybrid                   Hybrid mode: Full-KV Prefill + CBA Decode\n");
    printf("  --think / --raw            Enable SmolLM3 thinking / skip ChatML wrapper\n");
    printf("  --gpu <idx> / --list-gpus  Select / list Vulkan GPUs\n");
    printf("  -p, --prompt <text>        One-shot prompt\n");
    printf("  -i, --interactive          Interactive shell\n");
    printf("  -h, --help                 Show this help\n");
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif
#ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS")) { int np = omp_get_num_procs(); omp_set_num_threads(np > 8 ? 8 : np); }
#endif

    const char* s3_m_arg = getenv("WNN_MODEL");
    const char* s3_t_arg = getenv("WNN_TOKENIZER");
    const char* s2_m_arg = getenv("WNN_DRAFT_MODEL");
    const char* s2_t_arg = getenv("WNN_DRAFT_TOKENIZER");
    const char* dir_arg  = getenv("WNN_DIR");
    const char* prompt_arg = NULL;
    int gpu_idx = -1, draft_k = 5, max_tokens = -1;
    float rep_penalty = 1.15f;
    bool list_gpus = false, interactive = false, enable_cba = false, hybrid_prefill = false;
    bool think_mode = false, raw_mode = false, two_stage = false;

    const char* pos_args[8]; int n_pos = 0;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(a, "--list-gpus") == 0) list_gpus = true;
        else if (strcmp(a, "--gpu") == 0 && i + 1 < argc) gpu_idx = atoi(argv[++i]);
        else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) s3_m_arg = argv[++i];
        else if ((strcmp(a, "-t") == 0 || strcmp(a, "--tokenizer") == 0) && i + 1 < argc) s3_t_arg = argv[++i];
        else if ((strcmp(a, "-dm") == 0 || strcmp(a, "--draft-model") == 0) && i + 1 < argc) s2_m_arg = argv[++i];
        else if ((strcmp(a, "-dt") == 0 || strcmp(a, "--draft-tok") == 0) && i + 1 < argc) s2_t_arg = argv[++i];
        else if ((strcmp(a, "-d") == 0 || strcmp(a, "--dir") == 0) && i + 1 < argc) dir_arg = argv[++i];
        else if ((strcmp(a, "-k") == 0 || strcmp(a, "--draft-k") == 0) && i + 1 < argc) draft_k = atoi(argv[++i]);
        else if ((strcmp(a, "-n") == 0 || strcmp(a, "--tokens") == 0 || strcmp(a, "--token") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((strcmp(a, "-r") == 0 || strcmp(a, "--rep") == 0) && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) prompt_arg = argv[++i];
        else if (strcmp(a, "--two-stage") == 0) two_stage = true;
        else if (strcmp(a, "--cba") == 0 || strcmp(a, "-cba") == 0) enable_cba = true;
        else if (strcmp(a, "--hybrid") == 0 || strcmp(a, "-hybrid") == 0) { hybrid_prefill = true; enable_cba = true; }
        else if (strcmp(a, "--think") == 0) { think_mode = true; raw_mode = false; }
        else if (strcmp(a, "--raw") == 0) raw_mode = true;
        else if (strcmp(a, "-i") == 0 || strcmp(a, "--interactive") == 0) interactive = true;
        else if (n_pos < 8) pos_args[n_pos++] = a;
    }

    if (!s3_init_vulkan(gpu_idx, list_gpus)) return 1;
    if (list_gpus) return 0;

    char exe_dir[1024];
    wnn_get_exe_dir(argc > 0 ? argv[0] : NULL, exe_dir, sizeof(exe_dir));

    char s3_m_path[1024] = {0}, s3_t_path[1024] = {0}, s2_m_path[1024] = {0}, s2_t_path[1024] = {0};
    if (!resolve_asset(s3_m_arg, dir_arg, exe_dir, ASSET_S3_MODEL, 0, s3_m_path, sizeof(s3_m_path))) {
        fprintf(stderr, "Error: Could not locate SmolLM3 verifier WNN1 .bin.\n"); return 1;
    }
    int s3_vocab = 0; probe_model_header(s3_m_path, NULL, &s3_vocab);
    if (!resolve_asset(s3_t_arg, dir_arg, exe_dir, ASSET_S3_TOK, s3_vocab, s3_t_path, sizeof(s3_t_path))) {
        fprintf(stderr, "Error: Could not locate SmolLM3 tokenizer (vocab=%d).\n", s3_vocab); return 1;
    }
    if (!resolve_asset(s2_m_arg, dir_arg, exe_dir, ASSET_S2_MODEL, 0, s2_m_path, sizeof(s2_m_path))) {
        fprintf(stderr, "Error: Could not locate SmolLM2 draft WNN1 .bin.\n"); return 1;
    }
    int s2_vocab = 0; probe_model_header(s2_m_path, NULL, &s2_vocab);
    if (!resolve_asset(s2_t_arg, dir_arg, exe_dir, ASSET_S2_TOK, s2_vocab, s2_t_path, sizeof(s2_t_path))) {
        fprintf(stderr, "Error: Could not locate SmolLM2 tokenizer (vocab=%d).\n", s2_vocab); return 1;
    }

    printf("[Init] Loading Full-GPU Dual-Model Speculative Assets:\n");
    printf("  Verifier (Full-GPU): %s + %s\n", s3_m_path, s3_t_path);
    printf("  Drafter  (CPU AVX2): %s + %s\n", s2_m_path, s2_t_path);

    Tokenizer tok3, tok2;
    if (!load_tokenizer_wnn(&tok3, s3_t_path) || !load_tokenizer_wnn(&tok2, s2_t_path)) return 1;

    S3Model m3; memset(&m3, 0, sizeof(m3));
    if (!s3_load_model_and_init_gpu(&m3, s3_m_path, S3_MAX_BATCH)) return 1;

    S2Model m2; memset(&m2, 0, sizeof(m2));
    if (!load_s2_model(&m2, s2_m_path)) return 1;

    float* s3_logits = (float*)malloc((size_t)S3_MAX_BATCH * (size_t)m3.config.vocab_size * sizeof(float));
    S2RunState s2; init_s2_run_state(&s2, &m2.config);

    if (!interactive && (prompt_arg != NULL || n_pos > 0)) {
        const char* raw_in = prompt_arg ? prompt_arg : pos_args[0];
        if (!prompt_arg && n_pos > 1 && atoi(pos_args[1]) > 0 && max_tokens < 0) max_tokens = atoi(pos_args[1]);
        if (max_tokens < 1) max_tokens = 120;
        if (max_tokens > S3_MAX_SEQ_LEN - 32) max_tokens = S3_MAX_SEQ_LEN - 32;
        if (draft_k < 1) draft_k = 1;
        if (draft_k > S3_MAX_BATCH - 1) draft_k = S3_MAX_BATCH - 1;

        char* file_data = NULL;
        if (!prompt_arg) { file_data = read_file_to_string(raw_in, NULL); if (file_data) raw_in = file_data; }

        if (two_stage) generate_two_stage(&m3, &tok3, s3_logits, enable_cba, hybrid_prefill, &m2, &tok2, &s2, raw_in, max_tokens, rep_penalty, think_mode, raw_mode);
        else generate_speculative_lossless(&m3, &tok3, s3_logits, enable_cba, hybrid_prefill, &m2, &tok2, &s2, raw_in, format_chatml(raw_in, think_mode, raw_mode), max_tokens, draft_k, rep_penalty);
        if (file_data) free(file_data);
    } else {
        run_interactive(&m3, &tok3, s3_logits, enable_cba, hybrid_prefill, &m2, &tok2, &s2, think_mode, raw_mode, two_stage, draft_k, max_tokens, rep_penalty);
    }

    pfn_vkQueueWaitIdle(g_s3.computeQueue);
    free(s3_logits);
    free_tokenizer_wnn(&tok3);
    free_tokenizer_wnn(&tok2);
    return 0;
}
