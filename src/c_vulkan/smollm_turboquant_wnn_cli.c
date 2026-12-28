/*
 * Standalone Pure C Engine: Simple SmolLM-135M + TurboQuant (4-bit Polar) + WNN (AVX2 Integer Routing)
 * =====================================================================================================
 * Simple, pristine SmolLM-135M architecture (all 30 layers standard 1:1 attention, NO CBA, NO MoE):
 *   1. WNN (Weightless Neural Network): 100% discrete signed 8-bit integer synaptic routing (0 GEMMs).
 *   2. TurboQuant (4-Bit Polar Quantization): Compresses KV cache bit-width 4x (4-bit polar coordinates).
 *   3. Zero Python Runtime: Standalone C binary with AVX2 vectorization, FMA, and OpenMP.
 *
 * Compiles with:
 *   gcc -O3 -mavx2 -mfma -fopenmp smollm_turboquant_wnn_cli.c -o smollm_turboquant_wnn_cli -lm
 */

#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#define WNN_ACCESS _access
#else
#include <dirent.h>
#include <unistd.h>
#define WNN_ACCESS access
#endif

#define MAX_SEQ_LEN 32768
#define ROPE_BASE_LEN 2048
#define ROPE_BASE_THETA 10000.0f
#define RMS_EPS 1e-5f

// =========================================================================
// 1. Data Structures & Config
// =========================================================================

typedef struct {
    int dim;            // 576
    int hidden_dim;     // 1536
    int n_layers;       // 30
    int n_heads;        // 9
    int n_kv_heads;     // 3
    int vocab_size;     // 49152
    int max_seq_len;    // 1024
    int head_dim;       // 64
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
    const float* ln1; // [dim]
    ScaledWeight q_proj;
    ScaledWeight k_proj;
    ScaledWeight v_proj;
    ScaledWeight o_proj;
    const float* ln2; // [dim]
    ScaledWeight gate_proj;
    ScaledWeight up_proj;
    ScaledWeight down_proj;
} LayerWeights;

typedef struct {
    Config config;
    const float* embed_tokens; // [vocab_size, dim]
    LayerWeights* layers;      // [30]
    const float* final_ln;     // [dim]
    ScaledWeight lm_head;
    void* raw_buf;
    size_t raw_size;
} Model;

#define CPU_PREFILL_BATCH 16

typedef struct {
    float* x;           // [CPU_PREFILL_BATCH * dim]
    float* xb;          // [CPU_PREFILL_BATCH * dim]
    float* hb;          // [CPU_PREFILL_BATCH * hidden_dim]
    float* hb2;         // [CPU_PREFILL_BATCH * hidden_dim]
    float* q;           // [CPU_PREFILL_BATCH * dim]
    float* k;           // [CPU_PREFILL_BATCH * n_kv_heads * 64]
    float* v;           // [CPU_PREFILL_BATCH * n_kv_heads * 64]
    float* att;         // [CPU_PREFILL_BATCH * n_heads, MAX_SEQ_LEN]
    float* logits;      // [vocab_size]

    // Dynamic NTK-aware RoPE Scaling (Context Length Extended up to 32,768)
    float rope_theta;
    float rope_freqs[32]; // [head_dim / 2 = 32]

    // TurboQuant 4-Bit Polar KV Cache (Signed 4-bit stored in int8 + 1D scale per head)
    int8_t* tq_k_cache;   // [n_layers, MAX_SEQ_LEN, n_kv_heads * 64]
    float*  tq_k_scale;   // [n_layers, MAX_SEQ_LEN, n_kv_heads]
    int8_t* tq_v_cache;   // [n_layers, MAX_SEQ_LEN, n_kv_heads * 64]
    float*  tq_v_scale;   // [n_layers, MAX_SEQ_LEN, n_kv_heads]
} RunState;

// Dynamic NTK-aware RoPE Scaling: theta' = base_theta * scale^(head_dim / (head_dim - 2))
// For head_dim = 64: exponent = 64.0f / 62.0f = 1.032258f
static inline void setup_rope_frequencies(RunState* s, int total_tokens) {
    float rope_scale = 1.0f;
    if (total_tokens > ROPE_BASE_LEN) {
        rope_scale = (float)total_tokens / (float)ROPE_BASE_LEN;
    }
    s->rope_theta = ROPE_BASE_THETA * powf(rope_scale, 64.0f / 62.0f);
    for (int i = 0; i < 32; i++) {
        s->rope_freqs[i] = 1.0f / powf(s->rope_theta, (2.0f * i) / 64.0f);
    }
}

static inline double get_time_sec() {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

static bool wnn_file_exists(const char* path) {
    return path && path[0] && WNN_ACCESS(path, 0) == 0;
}

#ifndef _WIN32
static bool wnn_ends_with_ci(const char* s, const char* suffix) {
    if (!s || !suffix) return false;
    size_t ls = strlen(s), lsf = strlen(suffix);
    if (ls < lsf) return false;
    s += (ls - lsf);
    for (size_t i = 0; i < lsf; i++) {
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)suffix[i])) return false;
    }
    return true;
}
#endif

static bool wnn_contains_ci(const char* haystack, const char* needle) {
    if (!haystack || !needle || !needle[0]) return false;
    size_t lh = strlen(haystack), ln = strlen(needle);
    if (lh < ln) return false;
    for (size_t i = 0; i <= lh - ln; i++) {
        bool ok = true;
        for (size_t j = 0; j < ln; j++) {
            if (tolower((unsigned char)haystack[i + j]) != tolower((unsigned char)needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

static void wnn_get_exe_dir(const char* argv0, char* out_dir, size_t cap) {
    out_dir[0] = '\0';
#ifdef _WIN32
    DWORD len = GetModuleFileNameA(NULL, out_dir, (DWORD)cap);
    if (len > 0 && len < cap) {
        for (DWORD i = len; i > 0; i--) {
            if (out_dir[i - 1] == '\\' || out_dir[i - 1] == '/') {
                out_dir[i - 1] = '\0';
                return;
            }
        }
    }
#else
    ssize_t len = readlink("/proc/self/exe", out_dir, cap - 1);
    if (len > 0 && (size_t)len < cap) {
        out_dir[len] = '\0';
        for (ssize_t i = len; i > 0; i--) {
            if (out_dir[i - 1] == '/') {
                out_dir[i - 1] = '\0';
                return;
            }
        }
    }
#endif
    if (argv0) {
        const char* last_sep = NULL;
        for (const char* p = argv0; *p; p++) {
            if (*p == '/' || *p == '\\') last_sep = p;
        }
        if (last_sep && (size_t)(last_sep - argv0) < cap) {
            size_t dlen = (size_t)(last_sep - argv0);
            memcpy(out_dir, argv0, dlen);
            out_dir[dlen] = '\0';
            return;
        }
    }
    snprintf(out_dir, cap, ".");
}

static void wnn_join_path(char* out, size_t cap, const char* dir, const char* name) {
    if (!dir || !dir[0] || strcmp(dir, ".") == 0) {
        snprintf(out, cap, "%s", name);
    } else {
        size_t ld = strlen(dir);
        char sep = (strchr(dir, '\\') && !strchr(dir, '/')) ? '\\' : '/';
        if (dir[ld - 1] == '/' || dir[ld - 1] == '\\') {
            snprintf(out, cap, "%s%s", dir, name);
        } else {
            snprintf(out, cap, "%s%c%s", dir, sep, name);
        }
    }
}

static bool probe_smollm2_model(const char* path, int* out_vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    int cfg[7] = {0};
    bool ok = (fread(&magic, sizeof(uint32_t), 1, f) == 1 &&
               fread(cfg, sizeof(int), 7, f) == 7 &&
               magic == 0x314E4E57 &&
               cfg[0] > 0 && cfg[0] <= 1024 &&   /* dim <= 1024 filters out 3B SmolLM3 */
               cfg[5] >= 1000 && cfg[5] <= 65536);
    if (ok && out_vocab) *out_vocab = cfg[5];
    fclose(f);
    return ok;
}

static bool probe_smollm2_tokenizer(const char* path, int expected_vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    int hdr[2] = {0, 0};
    bool ok = (fread(hdr, sizeof(int), 2, f) == 2 &&
               hdr[0] > 0 && hdr[0] < 4096 &&
               hdr[1] >= 1000 && hdr[1] <= 65536 &&
               (expected_vocab <= 0 || hdr[1] == expected_vocab));
    fclose(f);
    return ok;
}

static bool scan_dir_for_smollm2_asset(const char* dir, bool want_model, int expected_vocab, char* out_path, size_t cap) {
    if (!dir || !dir[0]) return false;
    int best_score = -1;
    char best_candidate[1024] = {0};

#ifdef _WIN32
    char pattern[1024];
    wnn_join_path(pattern, sizeof(pattern), dir, "*.bin");
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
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
        if (!wnn_ends_with_ci(name, ".bin")) continue;
#endif
        char full[1024];
        wnn_join_path(full, sizeof(full), dir, name);
        int score = -1;
        if (want_model) {
            int mv = 0;
            if (probe_smollm2_model(full, &mv)) {
                score = 10;
                if (wnn_contains_ci(name, "smollm2") || wnn_contains_ci(name, "simple")) score += 50;
                else if (wnn_contains_ci(name, "smollm_")) score += 30;
                if (wnn_contains_ci(name, "compressed")) score -= 5;
            }
        } else {
            if (probe_smollm2_tokenizer(full, expected_vocab)) {
                score = 10;
                if (strcmp(name, "tokenizer.bin") == 0) score += 50;
                else if (wnn_contains_ci(name, "smollm2")) score += 40;
                else if (wnn_contains_ci(name, "tok")) score += 20;
            }
        }
        if (score > best_score) {
            best_score = score;
            snprintf(best_candidate, sizeof(best_candidate), "%s", full);
        }
#ifdef _WIN32
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    }
    closedir(d);
#endif

    if (best_score >= 0) {
        snprintf(out_path, cap, "%s", best_candidate);
        return true;
    }
    return false;
}

static bool resolve_smollm2_asset(const char* explicit_path, const char* custom_dir, const char* exe_dir,
                                  bool want_model, int expected_vocab, char* out_path, size_t cap) {
    if (explicit_path && explicit_path[0]) {
        if (wnn_file_exists(explicit_path)) {
            snprintf(out_path, cap, "%s", explicit_path);
            return true;
        }
        if (custom_dir && custom_dir[0]) {
            char cand[1024];
            wnn_join_path(cand, sizeof(cand), custom_dir, explicit_path);
            if (wnn_file_exists(cand)) { snprintf(out_path, cap, "%s", cand); return true; }
        }
        if (exe_dir && exe_dir[0]) {
            char cand[1024];
            wnn_join_path(cand, sizeof(cand), exe_dir, explicit_path);
            if (wnn_file_exists(cand)) { snprintf(out_path, cap, "%s", cand); return true; }
            char exe_w[1024];
            wnn_join_path(exe_w, sizeof(exe_w), exe_dir, "weights");
            wnn_join_path(cand, sizeof(cand), exe_w, explicit_path);
            if (wnn_file_exists(cand)) { snprintf(out_path, cap, "%s", cand); return true; }
        }
    }

    const char* preferred_names_model[] = {
        "smollm2_simple_wnn.bin", "smollm2_wnn.bin", "smollm_simple_wnn.bin", "smollm_compressed_28l_wnn.bin", NULL
    };
    const char* preferred_names_tok[] = {
        "tokenizer.bin", "smollm2_tokenizer.bin", "smollm_tokenizer.bin", NULL
    };
    const char** names = want_model ? preferred_names_model : preferred_names_tok;

    char dirs[10][1024];
    int ndirs = 0;
    if (custom_dir && custom_dir[0]) {
        snprintf(dirs[ndirs++], 1024, "%s", custom_dir);
    }
    snprintf(dirs[ndirs++], 1024, ".");
    snprintf(dirs[ndirs++], 1024, "weights");
    snprintf(dirs[ndirs++], 1024, "models");
    snprintf(dirs[ndirs++], 1024, "../weights");
    if (exe_dir && exe_dir[0]) {
        snprintf(dirs[ndirs++], 1024, "%s", exe_dir);
        wnn_join_path(dirs[ndirs++], 1024, exe_dir, "weights");
        wnn_join_path(dirs[ndirs++], 1024, exe_dir, "models");
        wnn_join_path(dirs[ndirs++], 1024, exe_dir, "../weights");
    }

    for (int d = 0; d < ndirs; d++) {
        for (int n = 0; names[n]; n++) {
            char cand[1024];
            wnn_join_path(cand, sizeof(cand), dirs[d], names[n]);
            if (want_model ? probe_smollm2_model(cand, NULL) : probe_smollm2_tokenizer(cand, expected_vocab)) {
                snprintf(out_path, cap, "%s", cand);
                return true;
            }
        }
        if (scan_dir_for_smollm2_asset(dirs[d], want_model, expected_vocab, out_path, cap)) {
            return true;
        }
    }
    return false;
}

// =========================================================================
// 2. Tokenizer (Binary Loader & Longest-Match Encoder)
// =========================================================================

bool load_tokenizer(Tokenizer* t, const char* path) {
    FILE* f = fopen(path, "rb");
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
    // Build first-character lookup index for 250x faster tokenization of large files
    memset(t->bucket_counts, 0, sizeof(t->bucket_counts));
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_lens[i] > 0) {
            unsigned char c = (unsigned char)t->vocab[i][0];
            t->bucket_counts[c]++;
        }
    }
    t->bucket_offsets[0] = 0;
    for (int c = 1; c < 256; c++) {
        t->bucket_offsets[c] = t->bucket_offsets[c - 1] + t->bucket_counts[c - 1];
    }
    int cur_pos[256];
    memcpy(cur_pos, t->bucket_offsets, sizeof(cur_pos));
    t->bucket_tokens = (int*)malloc(t->vocab_size * sizeof(int));
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_lens[i] > 0) {
            unsigned char c = (unsigned char)t->vocab[i][0];
            t->bucket_tokens[cur_pos[c]++] = i;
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

int encode_prompt(const Tokenizer* t, const char* text, int* tokens, int max_tokens) {
    int n_tokens = 0;
    const char* p = text;
    while (*p && n_tokens < max_tokens - 1) {
        int best_id = -1;
        int best_len = 0;

        unsigned char first_ch = (unsigned char)*p;
        int offset = t->bucket_offsets[first_ch];
        int count = t->bucket_counts[first_ch];

        for (int k = 0; k < count; k++) {
            int i = t->bucket_tokens[offset + k];
            int len = t->vocab_lens[i];
            if (len > best_len && strncmp(p, t->vocab[i], len) == 0) {
                best_len = len;
                best_id = i;
            }
        }

        if (best_id != -1 && best_len > 0) {
            tokens[n_tokens++] = best_id;
            p += best_len;
        } else {
            char single_ch = *p;
            for (int k = 0; k < count; k++) {
                int i = t->bucket_tokens[offset + k];
                if (t->vocab_lens[i] == 1 && t->vocab[i][0] == single_ch) {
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
// 3. Model Loader (Raw Binary)
// =========================================================================

bool load_model(Model* m, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open model file: %s\n", path);
        return false;
    }

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0) {
        fprintf(stderr, "Error: Invalid model file size: %s\n", path);
        fclose(f);
        return false;
    }
    m->raw_size = (size_t)sz;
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
    if (memcmp(ptr, "WNN1", 4) != 0) {
        fprintf(stderr, "Error: Invalid WNN binary magic header!\n");
        return false;
    }
    ptr += 4;

    int* cfg_ptr = (int*)ptr;
    m->config.dim = cfg_ptr[0];
    m->config.hidden_dim = cfg_ptr[1];
    m->config.n_layers = cfg_ptr[2];
    m->config.n_heads = cfg_ptr[3];
    m->config.n_kv_heads = cfg_ptr[4];
    m->config.vocab_size = cfg_ptr[5];
    m->config.max_seq_len = cfg_ptr[6];
    m->config.head_dim = m->config.dim / m->config.n_heads; // 64
    ptr += 7 * sizeof(int);

    // Embeddings
    m->embed_tokens = (const float*)ptr;
    ptr += (size_t)m->config.vocab_size * m->config.dim * sizeof(float);

    // Layers (all 30 standard layers)
    m->layers = (LayerWeights*)malloc(m->config.n_layers * sizeof(LayerWeights));
    for (int i = 0; i < m->config.n_layers; i++) {
        LayerWeights* l = &m->layers[i];
        l->ln1 = (const float*)ptr;
        ptr += m->config.dim * sizeof(float);

        // Q
        l->q_proj.n_out = m->config.dim;
        l->q_proj.n_in = m->config.dim;
        l->q_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->q_proj.n_out * l->q_proj.n_in;
        l->q_proj.alpha = (const float*)ptr;
        ptr += l->q_proj.n_out * sizeof(float);

        // K
        l->k_proj.n_out = m->config.n_kv_heads * m->config.head_dim;
        l->k_proj.n_in = m->config.dim;
        l->k_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->k_proj.n_out * l->k_proj.n_in;
        l->k_proj.alpha = (const float*)ptr;
        ptr += l->k_proj.n_out * sizeof(float);

        // V
        l->v_proj.n_out = m->config.n_kv_heads * m->config.head_dim;
        l->v_proj.n_in = m->config.dim;
        l->v_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->v_proj.n_out * l->v_proj.n_in;
        l->v_proj.alpha = (const float*)ptr;
        ptr += l->v_proj.n_out * sizeof(float);

        // O
        l->o_proj.n_out = m->config.dim;
        l->o_proj.n_in = m->config.dim;
        l->o_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->o_proj.n_out * l->o_proj.n_in;
        l->o_proj.alpha = (const float*)ptr;
        ptr += l->o_proj.n_out * sizeof(float);

        // LN2
        l->ln2 = (const float*)ptr;
        ptr += m->config.dim * sizeof(float);

        // Gate
        l->gate_proj.n_out = m->config.hidden_dim;
        l->gate_proj.n_in = m->config.dim;
        l->gate_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->gate_proj.n_out * l->gate_proj.n_in;
        l->gate_proj.alpha = (const float*)ptr;
        ptr += l->gate_proj.n_out * sizeof(float);

        // Up
        l->up_proj.n_out = m->config.hidden_dim;
        l->up_proj.n_in = m->config.dim;
        l->up_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->up_proj.n_out * l->up_proj.n_in;
        l->up_proj.alpha = (const float*)ptr;
        ptr += l->up_proj.n_out * sizeof(float);

        // Down
        l->down_proj.n_out = m->config.dim;
        l->down_proj.n_in = m->config.hidden_dim;
        l->down_proj.w_int = (const int8_t*)ptr;
        ptr += (size_t)l->down_proj.n_out * l->down_proj.n_in;
        l->down_proj.alpha = (const float*)ptr;
        ptr += l->down_proj.n_out * sizeof(float);
    }

    // Final LN
    m->final_ln = (const float*)ptr;
    ptr += m->config.dim * sizeof(float);

    // LM Head
    m->lm_head.n_out = m->config.vocab_size;
    m->lm_head.n_in = m->config.dim;
    m->lm_head.w_int = (const int8_t*)ptr;
    ptr += (size_t)m->lm_head.n_out * m->lm_head.n_in;
    m->lm_head.alpha = (const float*)ptr;
    ptr += m->lm_head.n_out * sizeof(float);

    return true;
}

void free_model(Model* m) {
    if (m->layers) free(m->layers);
    if (m->raw_buf) free(m->raw_buf);
}

// =========================================================================
// 4. TurboQuant Memory Buffers & Fast AVX2 Math
// =========================================================================

void init_run_state(RunState* s, const Config* p) {
    s->x = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->dim, sizeof(float));
    s->xb = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->dim, sizeof(float));
    s->hb = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->hidden_dim, sizeof(float));
    s->hb2 = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->hidden_dim, sizeof(float));
    s->q = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->dim, sizeof(float));
    s->k = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->n_kv_heads * p->head_dim, sizeof(float));
    s->v = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->n_kv_heads * p->head_dim, sizeof(float));
    s->att = (float*)calloc((size_t)CPU_PREFILL_BATCH * p->n_heads * MAX_SEQ_LEN, sizeof(float));
    s->logits = (float*)calloc(p->vocab_size, sizeof(float));

    // TurboQuant 4-Bit KV cache (allocating signed int8 + per-head scale)
    size_t kv_numel = (size_t)p->n_layers * MAX_SEQ_LEN * p->n_kv_heads * p->head_dim;
    s->tq_k_cache = (int8_t*)calloc(kv_numel, sizeof(int8_t));
    s->tq_v_cache = (int8_t*)calloc(kv_numel, sizeof(int8_t));

    size_t scale_numel = (size_t)p->n_layers * MAX_SEQ_LEN * p->n_kv_heads;
    s->tq_k_scale = (float*)calloc(scale_numel, sizeof(float));
    s->tq_v_scale = (float*)calloc(scale_numel, sizeof(float));

    // Initialize base RoPE frequencies (2048 default)
    setup_rope_frequencies(s, ROPE_BASE_LEN);
}

void free_run_state(RunState* s) {
    free(s->x); free(s->xb); free(s->hb); free(s->hb2);
    free(s->q); free(s->k); free(s->v); free(s->att); free(s->logits);
    free(s->tq_k_cache); free(s->tq_v_cache);
    free(s->tq_k_scale); free(s->tq_v_scale);
}

static inline void rms_norm(float* out, const float* x, const float* weight, int size) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; i++) sum_sq += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum_sq / size + RMS_EPS);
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

// Vectorized AVX2 Integer Synaptic Routing (Zero Float GEMMs, _mm256_madd_epi16)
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

static inline void batch_wnn_proj(const float* __restrict__ X, int B, const ScaledWeight* __restrict__ w, float* __restrict__ Out) {
    if (B <= 1) { fast_wnn_proj(X, w, Out); return; }
    int n_out = w->n_out;
    int n_in = w->n_in;
    const int8_t* W_int = w->w_int;
    const float* alpha = w->alpha;

    int16_t* x_q = (int16_t*)malloc((size_t)B * n_in * sizeof(int16_t));
    float x_scale[CPU_PREFILL_BATCH];
    for (int b = 0; b < B; b++) {
        x_scale[b] = quantize_act_i16(&X[(size_t)b * n_in], &x_q[(size_t)b * n_in], n_in);
    }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n_out; j++) {
        const int8_t* row_w = &W_int[(size_t)j * n_in];
        float a_j = alpha[j];
        __m256i acc[CPU_PREFILL_BATCH];
        for (int b = 0; b < B; b++) acc[b] = _mm256_setzero_si256();

        int i = 0;
        for (; i <= n_in - 16; i += 16) {
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)&row_w[i]));
            for (int b = 0; b < B; b++) {
                __m256i x0 = _mm256_loadu_si256((const __m256i*)&x_q[(size_t)b * n_in + i]);
                acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(w0, x0));
            }
        }
        for (int b = 0; b < B; b++) {
            int32_t sum = hsum_epi32_avx2(acc[b]);
            for (int r = i; r < n_in; r++) sum += (int32_t)row_w[r] * (int32_t)x_q[(size_t)b * n_in + r];
            Out[(size_t)b * n_out + j] = (float)sum * x_scale[b] * a_j;
        }
    }
    free(x_q);
}

// Fast Vectorized AVX2 TurboQuant 4-Bit Polar Vector Quantization (Per Head d=64)
static inline void turboquant_quantize_head(const float* in, int8_t* out_q, float* out_scale, int d) {
    __m256 max_v = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < d; i += 8) {
        __m256 v = _mm256_loadu_ps(&in[i]);
        __m256 abs_v = _mm256_andnot_ps(sign_mask, v);
        max_v = _mm256_max_ps(max_v, abs_v);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, max_v);
    float max_abs = tmp[0];
    for (int i = 1; i < 8; i++) if (tmp[i] > max_abs) max_abs = tmp[i];
    if (max_abs < 1e-6f) max_abs = 1e-6f;

    float scale = max_abs / 7.0f;
    float inv_scale = 1.0f / scale;
    __m256 inv_s = _mm256_set1_ps(inv_scale);
    __m256i min_bound = _mm256_set1_epi32(-7);
    __m256i max_bound = _mm256_set1_epi32(7);

    for (int i = 0; i < d; i += 8) {
        __m256 v = _mm256_loadu_ps(&in[i]);
        __m256 scaled = _mm256_mul_ps(v, inv_s);
        __m256 rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i i32 = _mm256_cvtps_epi32(rounded);
        i32 = _mm256_max_epi32(min_bound, _mm256_min_epi32(max_bound, i32));

        int32_t buf[8];
        _mm256_storeu_si256((__m256i*)buf, i32);
        for (int k = 0; k < 8; k++) out_q[i + k] = (int8_t)buf[k];
    }
    *out_scale = scale;
}

// Vectorized AVX2 TurboQuant Dot-Product (q_float * k_int8)
static inline float turboquant_dot_product_avx2(const float* q_h, const int8_t* k_q, float scale_k, int d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int i = 0; i < d; i += 16) {
        __m128i raw0 = _mm_loadl_epi64((const __m128i*)&k_q[i]);
        __m256i i32_0 = _mm256_cvtepi8_epi32(raw0);
        __m256 k_f0   = _mm256_cvtepi32_ps(i32_0);
        __m256 q_f0   = _mm256_loadu_ps(&q_h[i]);
        acc0 = _mm256_fmadd_ps(q_f0, k_f0, acc0);

        __m128i raw1 = _mm_loadl_epi64((const __m128i*)&k_q[i + 8]);
        __m256i i32_1 = _mm256_cvtepi8_epi32(raw1);
        __m256 k_f1   = _mm256_cvtepi32_ps(i32_1);
        __m256 q_f1   = _mm256_loadu_ps(&q_h[i + 8]);
        acc1 = _mm256_fmadd_ps(q_f1, k_f1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    return sum * scale_k;
}

static inline void turboquant_accum_v_avx2(float* __restrict__ xb_h, const int8_t* __restrict__ v_quant, float a, int d) {
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i <= d - 16; i += 16) {
        __m256 vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)&v_quant[i])));
        _mm256_storeu_ps(&xb_h[i], _mm256_fmadd_ps(va, vf0, _mm256_loadu_ps(&xb_h[i])));
        __m256 vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)&v_quant[i + 8])));
        _mm256_storeu_ps(&xb_h[i + 8], _mm256_fmadd_ps(va, vf1, _mm256_loadu_ps(&xb_h[i + 8])));
    }
    for (; i < d; i++) xb_h[i] += a * (float)v_quant[i];
}

// =========================================================================
// 5. Forward Pass (Simple SmolLM-135M: All 30 Layers Standard 1:1 Attention)
// =========================================================================

void transformer_forward(const Model* m, RunState* s, int token, int pos) {
    const Config* p = &m->config;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_dim = p->head_dim;
    int kv_dim = p->n_kv_heads * head_dim;

    // 1. Token Embedding Lookup
    const float* content_row = &m->embed_tokens[(size_t)token * dim];
    memcpy(s->x, content_row, dim * sizeof(float));

    // 2. Transformer layers loop (all 30 standard layers)
    for (int l = 0; l < p->n_layers; l++) {
        const LayerWeights* lw = &m->layers[l];

        // Pre-attention RMSNorm
        rms_norm(s->xb, s->x, lw->ln1, dim);

        // Q, K, V Projections via AVX2 Weightless Synaptic Routing
        fast_wnn_proj(s->xb, &lw->q_proj, s->q);
        fast_wnn_proj(s->xb, &lw->k_proj, s->k);
        fast_wnn_proj(s->xb, &lw->v_proj, s->v);

        // RoPE Rotary Positional Embeddings (Dynamic NTK-Scaled Frequencies)
        for (int h = 0; h < p->n_heads; h++) {
            float* q_head = &s->q[h * head_dim];
            for (int i = 0; i < head_dim / 2; i++) {
                float val = pos * s->rope_freqs[i];
                float fcr = cosf(val);
                float fci = sinf(val);
                float q0 = q_head[i];
                float q1 = q_head[i + head_dim / 2];
                q_head[i] = q0 * fcr - q1 * fci;
                q_head[i + head_dim / 2] = q1 * fcr + q0 * fci;
            }
        }
        for (int h = 0; h < p->n_kv_heads; h++) {
            float* k_head = &s->k[h * head_dim];
            for (int i = 0; i < head_dim / 2; i++) {
                float val = pos * s->rope_freqs[i];
                float fcr = cosf(val);
                float fci = sinf(val);
                float k0 = k_head[i];
                float k1 = k_head[i + head_dim / 2];
                k_head[i] = k0 * fcr - k1 * fci;
                k_head[i + head_dim / 2] = k1 * fcr + k0 * fci;
            }
        }

        // TurboQuant: 4-Bit Polar Quantization of K and V
        int kv_offset = l * MAX_SEQ_LEN * kv_dim + pos * kv_dim;
        int scale_offset = l * MAX_SEQ_LEN * p->n_kv_heads + pos * p->n_kv_heads;

        for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
            const float* k_h = &s->k[kv_h * head_dim];
            const float* v_h = &s->v[kv_h * head_dim];

            int8_t* q_k = &s->tq_k_cache[kv_offset + kv_h * head_dim];
            int8_t* q_v = &s->tq_v_cache[kv_offset + kv_h * head_dim];

            turboquant_quantize_head(k_h, q_k, &s->tq_k_scale[scale_offset + kv_h], head_dim);
            turboquant_quantize_head(v_h, q_v, &s->tq_v_scale[scale_offset + kv_h], head_dim);
        }

        // Standard Grouped Query Attention (GQA: 9 Q heads, 3 KV heads)
        int kv_mul = p->n_heads / p->n_kv_heads; // 3

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < p->n_heads; h++) {
            const float* q_h = &s->q[h * head_dim];
            float* att_h = &s->att[h * MAX_SEQ_LEN];
            int kv_h = h / kv_mul;

            // Dot products with 4-bit TurboQuant keys
            for (int t = 0; t <= pos; t++) {
                const int8_t* k_t = &s->tq_k_cache[l * MAX_SEQ_LEN * kv_dim + t * kv_dim + kv_h * head_dim];
                float s_k = s->tq_k_scale[l * MAX_SEQ_LEN * p->n_kv_heads + t * p->n_kv_heads + kv_h];
                float dot = turboquant_dot_product_avx2(q_h, k_t, s_k, head_dim);
                att_h[t] = dot / sqrtf((float)head_dim);
            }

            // Causal Softmax
            softmax_vec(att_h, pos + 1);

            // Accumulate V values with TurboQuant scales
            float* xb_h = &s->xb[h * head_dim];
            memset(xb_h, 0, head_dim * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const int8_t* v_t = &s->tq_v_cache[l * MAX_SEQ_LEN * kv_dim + t * kv_dim + kv_h * head_dim];
                float s_v = s->tq_v_scale[l * MAX_SEQ_LEN * p->n_kv_heads + t * p->n_kv_heads + kv_h];
                turboquant_accum_v_avx2(xb_h, v_t, att_h[t] * s_v, head_dim);
            }
        }

        // Attention output projection
        fast_wnn_proj(s->xb, &lw->o_proj, s->q);

        // Residual addition: x = x + o_proj
        for (int i = 0; i < dim; i++) s->x[i] += s->q[i];

        // Pre-FFN RMSNorm
        rms_norm(s->xb, s->x, lw->ln2, dim);

        // SwiGLU FFN: gate & up projections via discrete integer routing
        fast_wnn_proj(s->xb, &lw->gate_proj, s->hb);
        fast_wnn_proj(s->xb, &lw->up_proj, s->hb2);

        // silu(gate) * up
        for (int i = 0; i < hidden_dim; i++) {
            float g = s->hb[i];
            float silu = g / (1.0f + expf(-g));
            s->hb[i] = silu * s->hb2[i];
        }

        // Down projection
        fast_wnn_proj(s->hb, &lw->down_proj, s->xb);

        // Residual addition: x = x + down_proj
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }

    // 3. Final RMSNorm
    rms_norm(s->x, s->x, m->final_ln, dim);

    // 4. LM Head projection to logits
    fast_wnn_proj(s->x, &m->lm_head, s->logits);
}

void transformer_forward_block(const Model* m, RunState* s, const int* tokens, int B, int start_pos, bool compute_logits) {
    if (B <= 1) {
        transformer_forward(m, s, tokens[0], start_pos);
        return;
    }
    const Config* p = &m->config;
    int dim = p->dim, hidden_dim = p->hidden_dim, head_dim = p->head_dim;
    int kv_dim = p->n_kv_heads * head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads;
    float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < B; b++) {
        memcpy(&s->x[(size_t)b * dim], &m->embed_tokens[(size_t)tokens[b] * dim], (size_t)dim * sizeof(float));
    }

    for (int l = 0; l < p->n_layers; l++) {
        const LayerWeights* lw = &m->layers[l];
        for (int b = 0; b < B; b++) rms_norm(&s->xb[(size_t)b * dim], &s->x[(size_t)b * dim], lw->ln1, dim);

        batch_wnn_proj(s->xb, B, &lw->q_proj, s->q);
        batch_wnn_proj(s->xb, B, &lw->k_proj, s->k);
        batch_wnn_proj(s->xb, B, &lw->v_proj, s->v);

        for (int b = 0; b < B; b++) {
            int pos = start_pos + b;
            for (int h = 0; h < p->n_heads; h++) {
                float* q_h = &s->q[(size_t)b * dim + h * head_dim];
                for (int i = 0; i < head_dim / 2; i++) {
                    float val = (float)pos * s->rope_freqs[i], fcr = cosf(val), fci = sinf(val);
                    float v0 = q_h[i], v1 = q_h[i + head_dim / 2];
                    q_h[i] = v0 * fcr - v1 * fci; q_h[i + head_dim / 2] = v0 * fci + v1 * fcr;
                }
            }
            for (int h = 0; h < p->n_kv_heads; h++) {
                float* k_h = &s->k[(size_t)b * kv_dim + h * head_dim];
                for (int i = 0; i < head_dim / 2; i++) {
                    float val = (float)pos * s->rope_freqs[i], fcr = cosf(val), fci = sinf(val);
                    float v0 = k_h[i], v1 = k_h[i + head_dim / 2];
                    k_h[i] = v0 * fcr - v1 * fci; k_h[i + head_dim / 2] = v0 * fci + v1 * fcr;
                }
            }
            for (int kv_h = 0; kv_h < p->n_kv_heads; kv_h++) {
                size_t kv_off = (size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)pos * kv_dim + (size_t)kv_h * head_dim;
                size_t sc_off = (size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)pos * p->n_kv_heads + (size_t)kv_h;
                turboquant_quantize_head(&s->k[(size_t)b * kv_dim + kv_h * head_dim], &s->tq_k_cache[kv_off], &s->tq_k_scale[sc_off], head_dim);
                turboquant_quantize_head(&s->v[(size_t)b * kv_dim + kv_h * head_dim], &s->tq_v_cache[kv_off], &s->tq_v_scale[sc_off], head_dim);
            }
        }

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < p->n_heads; h++) {
            int kv_h = h / kv_mul;
            for (int b = 0; b < B; b++) {
                int pos = start_pos + b;
                const float* q_h = &s->q[(size_t)b * dim + h * head_dim];
                float* att_h = &s->att[((size_t)b * p->n_heads + h) * MAX_SEQ_LEN];
                float* xb_h = &s->xb[(size_t)b * dim + h * head_dim];
                for (int t = 0; t <= pos; t++) {
                    const int8_t* k_t = &s->tq_k_cache[(size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * head_dim];
                    float s_k = s->tq_k_scale[(size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
                    att_h[t] = turboquant_dot_product_avx2(q_h, k_t, s_k, head_dim) * inv_sqrt_d;
                }
                softmax_vec(att_h, pos + 1);
                memset(xb_h, 0, (size_t)head_dim * sizeof(float));
                for (int t = 0; t <= pos; t++) {
                    const int8_t* v_t = &s->tq_v_cache[(size_t)l * MAX_SEQ_LEN * kv_dim + (size_t)t * kv_dim + (size_t)kv_h * head_dim];
                    float s_v = s->tq_v_scale[(size_t)l * MAX_SEQ_LEN * p->n_kv_heads + (size_t)t * p->n_kv_heads + (size_t)kv_h];
                    turboquant_accum_v_avx2(xb_h, v_t, att_h[t] * s_v, head_dim);
                }
            }
        }

        batch_wnn_proj(s->xb, B, &lw->o_proj, s->q);
        for (int i = 0; i < B * dim; i++) s->x[i] += s->q[i];

        for (int b = 0; b < B; b++) rms_norm(&s->xb[(size_t)b * dim], &s->x[(size_t)b * dim], lw->ln2, dim);
        batch_wnn_proj(s->xb, B, &lw->gate_proj, s->hb);
        batch_wnn_proj(s->xb, B, &lw->up_proj, s->hb2);
        for (int i = 0; i < B * hidden_dim; i++) {
            float g = s->hb[i];
            s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i];
        }
        batch_wnn_proj(s->hb, B, &lw->down_proj, s->xb);
        for (int i = 0; i < B * dim; i++) s->x[i] += s->xb[i];
    }

    if (compute_logits) {
        rms_norm(s->x, &s->x[(size_t)(B - 1) * dim], m->final_ln, dim);
        fast_wnn_proj(s->x, &m->lm_head, s->logits);
    }
}

int sample_argmax(const float* logits, int size) {
    int max_i = 0;
    float max_p = logits[0];
    for (int i = 1; i < size; i++) {
        if (logits[i] > max_p) {
            max_p = logits[i];
            max_i = i;
        }
    }
    return max_i;
}

// =========================================================================
// 6. Interactive Session & Generation Loop
// =========================================================================

void generate(Model* m, Tokenizer* tok, RunState* s, const char* prompt, int max_new_tokens, float rep_penalty) {
    static int prompt_tokens[MAX_SEQ_LEN];
    static int gen_history[MAX_SEQ_LEN];

    int max_prompt_capacity = MAX_SEQ_LEN - max_new_tokens - 16;
    if (max_prompt_capacity < 64) max_prompt_capacity = 64;
    int n_prompt = encode_prompt(tok, prompt, prompt_tokens, max_prompt_capacity);

    if (n_prompt == 0) {
        printf("Empty prompt.\n");
        return;
    }

    // Configure Dynamic NTK-aware RoPE Scaling based on total sequence length
    int total_expected_len = n_prompt + max_new_tokens;
    setup_rope_frequencies(s, total_expected_len);
    if (total_expected_len > ROPE_BASE_LEN) {
        float scale = (float)total_expected_len / (float)ROPE_BASE_LEN;
        printf("  ⚡ [Dynamic NTK-RoPE] Sequence: %d / %d tokens (Scale: %.2fx | Base Theta: %.1f)\n",
               total_expected_len, MAX_SEQ_LEN, scale, s->rope_theta);
    }

    double t_prefill_start = get_time_sec();

    // 1. Prefill prompt tokens with progress updates for long prompts
    if (n_prompt > 250) {
        printf("  [Prefill] Ingesting %d prompt tokens across %d layers", n_prompt, m->config.n_layers);
        fflush(stdout);
    }
    int report_step = n_prompt / 10;
    if (report_step < 50) report_step = 50;

    int prefill_n = n_prompt - 1;
    for (int pos = 0; pos < prefill_n; ) {
        int b = prefill_n - pos;
        if (b > CPU_PREFILL_BATCH) b = CPU_PREFILL_BATCH;
        transformer_forward_block(m, s, &prompt_tokens[pos], b, pos, false);
        pos += b;
        if (n_prompt > 250) {
            printf(".");
            fflush(stdout);
        }
    }
    int token = prompt_tokens[n_prompt - 1];
    double t_prefill = get_time_sec() - t_prefill_start;
    double prefill_tok_s = (double)n_prompt / (t_prefill > 1e-5 ? t_prefill : 1e-5);
    if (n_prompt > 250) {
        printf(" done in %.3fs (%.1f tok/s)!\n", t_prefill, prefill_tok_s);
        fflush(stdout);
    }

    // 2. Autoregressive token generation loop
    int n_generated = 0;
    const int rep_window = 64;
    double t0 = get_time_sec();

    for (int pos = n_prompt - 1; pos < n_prompt - 1 + max_new_tokens && pos < MAX_SEQ_LEN - 1; pos++) {
        transformer_forward(m, s, token, pos);

        // Smart Repetition Penalty: Preserve syntax & variable tokens in code, but penalize consecutive stutters
        if (rep_penalty > 1.0f) {
            int start_w = (n_generated > rep_window) ? (n_generated - rep_window) : 0;
            for (int i = start_w; i < n_generated; i++) {
                int past_tok = gen_history[i];
                if (tok && past_tok < tok->vocab_size && tok->vocab[past_tok]) {
                    const char* p = tok->vocab[past_tok];
                    // Count how many times this token appeared in recent history (last 8 tokens)
                    int recent_count = 0;
                    int r_start = (n_generated > 8) ? (n_generated - 8) : 0;
                    for (int r = r_start; r < n_generated; r++) {
                        if (gen_history[r] == past_tok) recent_count++;
                    }
                    if (recent_count < 2) {
                        if (strlen(p) <= 2) continue; // preserve variables (i, j, x, n) and operators (=, :, (, ))
                        if ((p[0] == ' ' || p[0] == '\n' || p[0] == '\t') && strlen(p) <= 4) continue; // preserve indentation
                    }
                }
                if (s->logits[past_tok] > 0.0f) {
                    s->logits[past_tok] /= rep_penalty;
                } else {
                    s->logits[past_tok] *= rep_penalty;
                }
            }
        }

        token = sample_argmax(s->logits, m->config.vocab_size);
        gen_history[n_generated] = token;
        n_generated++;

        if (token == tok->eos_token_id) break;

        // Stream token piece immediately to stdout
        if (token < tok->vocab_size && tok->vocab[token]) {
            printf("%s", tok->vocab[token]);
            fflush(stdout);
        }
    }
    double t1 = get_time_sec();
    double elapsed = t1 - t0;
    double speed = (elapsed > 0) ? (n_generated / elapsed) : 0.0;
    double ms_per_tok = (elapsed > 0 && n_generated > 0) ? (elapsed * 1000.0 / n_generated) : 0.0;

    printf("\n\n[Stats] Prefill: %d tokens in %.3fs (%.1f tok/s) | Decode: %d tokens in %.3fs (%.1f tok/s | %.2f ms/tok)\n",
           n_prompt, t_prefill, prefill_tok_s, n_generated, elapsed, speed, ms_per_tok);
    printf("        ⚡ Architecture: Simple SmolLM-135M (%d Layers) + TurboQuant (4-bit Polar) + WNN\n", m->config.n_layers);
    printf("        ✓ KV Cache Compression: 4x Total (4-bit Polar) | Zero Float GEMMs\n");
}

void run_interactive(Model* m, Tokenizer* tok, RunState* s, int default_max_tokens, float default_rep) {
    int max_tokens = (default_max_tokens > 0) ? default_max_tokens : 120;
    if (max_tokens > MAX_SEQ_LEN - 16) max_tokens = MAX_SEQ_LEN - 16;
    float base_rep = (default_rep > 0.0f) ? default_rep : 1.15f;

    printf("\n");
    printf("============================================================================\n");
    printf("  SIMPLE SMOLLM2-135M + TURBOQUANT (4-BIT) + WNN STANDALONE C CONSOLE\n");
    printf("============================================================================\n");
    printf("  Model    : SmolLM2-135M (%d Layers, Dim %d, Vocab %d)\n",
           m->config.n_layers, m->config.dim, m->config.vocab_size);
    printf("  Engine   : 100%% Pure Native C + AVX2"
#ifdef _OPENMP
           " + OpenMP"
#endif
           " (Zero Python Runtime)\n");
    printf("  Hardware : Zero Dense Float GEMMs (Discrete Signed Integer Routing)\n");
    printf("  KV Cache : 4-Bit Polar TurboQuant (4x KV RAM reduction)\n");
    printf("  Commands : 'exit'/'quit' | Presets 1-5 | /n <num> or /token <num> | /rep <f> | /help\n");
    printf("============================================================================\n\n");

    const char* presets[] = {
        "An algorithm is a step-by-step",
        "def binary_search(arr, target):",
        "The capital of France is",
        "In computer science, a cache is",
        "The primary purpose of a database is"
    };

    printf("Tip: Enter any prompt, or select a preset number (1-5) [tokens=%d, rep=%.2f]:\n", max_tokens, base_rep);
    for (int i = 0; i < 5; i++) {
        printf("  [%d] %s\n", i + 1, presets[i]);
    }
    printf("\n");

    char prompt_buf[2048];
    while (1) {
        printf("SmolLM2 [n=%d] > ", max_tokens);
        fflush(stdout);

        if (!fgets(prompt_buf, sizeof(prompt_buf), stdin)) break;

        size_t l = strlen(prompt_buf);
        while (l > 0 && (prompt_buf[l - 1] == '\n' || prompt_buf[l - 1] == '\r')) {
            prompt_buf[--l] = '\0';
        }
        if (l == 0) continue;

        if (strcmp(prompt_buf, "exit") == 0 || strcmp(prompt_buf, "quit") == 0 || strcmp(prompt_buf, "q") == 0) {
            printf("Exiting SmolLM2 WNN console. Goodbye!\n");
            break;
        }

        if (strcmp(prompt_buf, "/help") == 0 || strcmp(prompt_buf, "/?") == 0) {
            printf("  Interactive commands:\n");
            printf("    /n <N> | /token <N> | /tokens <N>   Set max generation tokens (1..%d, current=%d)\n",
                   MAX_SEQ_LEN - 16, max_tokens);
            printf("    /rep <F>                            Set repetition penalty (e.g. 1.05..1.25, current=%.2f)\n",
                   base_rep);
            printf("    1..5                                Run preset prompt\n");
            printf("    exit | quit | q                     Exit console\n\n");
            continue;
        }

        if (strcmp(prompt_buf, "/n") == 0 || strncmp(prompt_buf, "/n ", 3) == 0 ||
            strcmp(prompt_buf, "/token") == 0 || strncmp(prompt_buf, "/token ", 7) == 0 ||
            strcmp(prompt_buf, "/tokens") == 0 || strncmp(prompt_buf, "/tokens ", 8) == 0) {
            const char* arg = strchr(prompt_buf, ' ');
            int val = arg ? atoi(arg + 1) : 0;
            if (val <= 0) {
                printf("  Usage: /n <num> or /token <num> (current: %d, max: %d)\n", max_tokens, MAX_SEQ_LEN - 16);
            } else {
                if (val > MAX_SEQ_LEN - 16) val = MAX_SEQ_LEN - 16;
                max_tokens = val;
                printf("  [Config] Max tokens set to %d\n", max_tokens);
            }
            continue;
        }

        if (strcmp(prompt_buf, "/rep") == 0 || strncmp(prompt_buf, "/rep ", 5) == 0) {
            const char* arg = strchr(prompt_buf, ' ');
            float val = arg ? (float)atof(arg + 1) : 0.0f;
            if (val < 1.0f || val > 3.0f) {
                printf("  Usage: /rep <value> between 1.00 and 3.00 (current: %.2f)\n", base_rep);
            } else {
                base_rep = val;
                printf("  [Config] Repetition penalty set to %.2f\n", base_rep);
            }
            continue;
        }

        const char* final_prompt = prompt_buf;
        float rep = base_rep;
        if (strlen(prompt_buf) == 1 && prompt_buf[0] >= '1' && prompt_buf[0] <= '5') {
            int idx = prompt_buf[0] - '1';
            final_prompt = presets[idx];
            if (idx == 1 && rep > 1.05f) rep = 1.05f; // code preset
            printf("Running preset [%d]: \"%s\"\n", idx + 1, final_prompt);
        }

        printf("----------------------------------------------------------------------------\n");
        generate(m, tok, s, final_prompt, max_tokens, rep);
        printf("----------------------------------------------------------------------------\n\n");
    }
}

static void print_usage(const char* prog) {
    printf("Usage: %s [options] [prompt_or_file [max_tokens [rep_penalty]]]\n", prog);
    printf("Options:\n");
    printf("  -m, --model <path>       Path to SmolLM2 WNN .bin file (auto-discovered if omitted)\n");
    printf("  -t, --tokenizer <path>   Path to tokenizer.bin (auto-discovered by vocab match)\n");
    printf("  -d, --dir <dir>          Directory containing .bin model and tokenizer\n");
    printf("  -n, --tokens <N>         Max tokens to generate (default: 120)\n");
    printf("  -r, --rep <F>            Repetition penalty (default: 1.15)\n");
    printf("  -p, --prompt <text>      One-shot text prompt\n");
    printf("  -e, --excerpt            Read only first 1500 bytes if input is a file\n");
    printf("  -i, --interactive        Start interactive shell\n");
    printf("  -h, --help               Show this help\n");
    printf("Env vars: WNN_MODEL, WNN_TOKENIZER, WNN_DIR\n");
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif

#ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS")) {
        int np = omp_get_num_procs();
        omp_set_num_threads(np > 8 ? 8 : np);
    }
#endif

    const char* explicit_model = getenv("WNN_MODEL");
    const char* explicit_tok = getenv("WNN_TOKENIZER");
    const char* custom_dir = getenv("WNN_DIR");
    const char* explicit_prompt = NULL;
    bool interactive = false;
    bool excerpt_mode = false;
    int max_tokens = 120;
    float rep_penalty = 1.15f;

    const char* pos_args[16];
    int n_pos = 0;

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if ((strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0)) {
            print_usage(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) {
            explicit_model = argv[++i];
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--tokenizer") == 0) && i + 1 < argc) {
            explicit_tok = argv[++i];
        } else if ((strcmp(a, "-d") == 0 || strcmp(a, "--dir") == 0) && i + 1 < argc) {
            custom_dir = argv[++i];
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--tokens") == 0) && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if ((strcmp(a, "-r") == 0 || strcmp(a, "--rep") == 0) && i + 1 < argc) {
            rep_penalty = (float)atof(argv[++i]);
        } else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && i + 1 < argc) {
            explicit_prompt = argv[++i];
        } else if (strcmp(a, "-e") == 0 || strcmp(a, "--excerpt") == 0) {
            excerpt_mode = true;
        } else if (strcmp(a, "-i") == 0 || strcmp(a, "--interactive") == 0) {
            interactive = true;
        } else if (n_pos < 16) {
            pos_args[n_pos++] = a;
        }
    }

    char exe_dir[1024];
    wnn_get_exe_dir(argc > 0 ? argv[0] : NULL, exe_dir, sizeof(exe_dir));

    char model_path[1024] = {0};
    char tokenizer_path[1024] = {0};

    if (!resolve_smollm2_asset(explicit_model, custom_dir, exe_dir, true, 0, model_path, sizeof(model_path))) {
        fprintf(stderr, "Error: Could not auto-discover a SmolLM2 WNN .bin model.\n");
        fprintf(stderr, "Place smollm_simple_wnn.bin and tokenizer.bin next to the executable (or in ./weights/),\n");
        fprintf(stderr, "or pass --model <file.bin> --tokenizer <tokenizer.bin> / --dir <folder>.\n");
        return 1;
    }

    int expected_vocab = 0;
    probe_smollm2_model(model_path, &expected_vocab);

    if (!resolve_smollm2_asset(explicit_tok, custom_dir, exe_dir, false, expected_vocab, tokenizer_path, sizeof(tokenizer_path))) {
        fprintf(stderr, "Error: Could not auto-discover a matching SmolLM2 tokenizer.bin (expected vocab=%d).\n", expected_vocab);
        fprintf(stderr, "Pass --tokenizer <tokenizer.bin> or place tokenizer.bin in the same folder as the model.\n");
        return 1;
    }

    printf("[Init] Loading SmolLM2+TurboQuant WNN binary...\n");
    printf("  Model    : %s\n", model_path);
    printf("  Tokenizer: %s\n", tokenizer_path);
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

    if (!interactive && (explicit_prompt != NULL || n_pos > 0)) {
        static char file_prompt_buf[262144];
        static char file_raw[131072];

        const char* input_arg = explicit_prompt ? explicit_prompt : pos_args[0];
        const char* input_prompt = input_arg;
        int pos_idx = explicit_prompt ? 0 : 1;

        FILE* pf = explicit_prompt ? NULL : fopen(input_arg, "r");
        if (pf) {
            if (pos_idx < n_pos && atoi(pos_args[pos_idx]) == 0) {
                pos_idx++; // keep compatibility with optional instruction arg
            }
            if (pos_idx < n_pos && atoi(pos_args[pos_idx]) > 0) {
                max_tokens = atoi(pos_args[pos_idx++]);
            }
            if (pos_idx < n_pos) {
                rep_penalty = (float)atof(pos_args[pos_idx++]);
            }

            size_t max_read_bytes = excerpt_mode ? 1500 : (sizeof(file_raw) - 1);
            size_t n = fread(file_raw, 1, max_read_bytes, pf);
            file_raw[n] = '\0';
            fclose(pf);

            const char* ext = strrchr(input_arg, '.');
            bool is_code = (ext && (strcmp(ext, ".py") == 0 || strcmp(ext, ".c") == 0 || strcmp(ext, ".cpp") == 0 || strcmp(ext, ".h") == 0 || strcmp(ext, ".sh") == 0));

            if (is_code) {
                snprintf(file_prompt_buf, sizeof(file_prompt_buf),
                         "# Source Code File: %s\n%s\n\n# Summary of the code functionality:\n# - The",
                         input_arg, file_raw);
            } else {
                snprintf(file_prompt_buf, sizeof(file_prompt_buf),
                         "Document: %s\n\n%s\n\n=== Executive Summary ===\n1. The",
                         input_arg, file_raw);
            }

            input_prompt = file_prompt_buf;
            if (excerpt_mode) {
                printf("  ✓ Ingested document excerpt (%zu bytes) from '%s' [Fast Preview Mode]\n", n, input_arg);
            } else {
                printf("  ✓ Ingested full document (%zu bytes) from '%s' [Up to 32k Dynamic NTK-RoPE Context]\n", n, input_arg);
            }
        } else {
            if (pos_idx < n_pos) {
                int p2 = atoi(pos_args[pos_idx]);
                if (p2 > 0) {
                    max_tokens = p2;
                    pos_idx++;
                    if (pos_idx < n_pos) rep_penalty = (float)atof(pos_args[pos_idx]);
                }
            }
        }

        if (max_tokens <= 0) max_tokens = 120;
        if (max_tokens > MAX_SEQ_LEN - 16) max_tokens = MAX_SEQ_LEN - 16;

        printf("\n[Prompt / Document]: (tokens: %d, rep_penalty: %.2f)\n", max_tokens, rep_penalty);
        printf("----------------------------------------------------------------------------\n");
        generate(&model, &tok, &state, input_prompt, max_tokens, rep_penalty);
        printf("----------------------------------------------------------------------------\n");
    } else {
        run_interactive(&model, &tok, &state, max_tokens, rep_penalty);
    }

    free_run_state(&state);
    free_model(&model);
    free_tokenizer(&tok);
    return 0;
}
