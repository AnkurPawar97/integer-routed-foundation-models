/*
 * SmolLM3-3B WNN Full-GPU Vulkan Compute Inference Engine (Windows .exe & Linux)
 * ==============================================================================
 * All Transformer layers, TurboQuant KV cache (4-bit packed in VRAM), RoPE,
 * Split-KV FlashAttention (Full & Hadamard CBA L24-33), RMSNorm, SwiGLU, and
 * Residuals run inside DEVICE_LOCAL GPU VRAM with 1 vkQueueSubmit per batch.
 *
 * Build Linux:
 *   gcc -O3 -mavx2 -mfma -fopenmp -o smollm3_wnn_gpu smollm3_wnn_gpu.c -lm -ldl
 * Build Windows .exe:
 *   zig cc -target x86_64-windows-gnu -O3 -mavx2 -mfma -Wl,--stack,8388608 -o smollm3_wnn_gpu.exe smollm3_wnn_gpu.c -lm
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

static void wnn_join_path(char* out, size_t cap, const char* dir, const char* name) {
    if (!dir || !dir[0] || strcmp(dir, ".") == 0) snprintf(out, cap, "%s", name);
    else {
        size_t l = strlen(dir);
        char sep = (strchr(dir, '\\') && !strchr(dir, '/')) ? '\\' : '/';
        if (dir[l - 1] == '/' || dir[l - 1] == '\\') snprintf(out, cap, "%s%s", dir, name);
        else snprintf(out, cap, "%s%c%s", dir, sep, name);
    }
}

static void get_exe_dir(const char* argv0, char* out, size_t cap) {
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

static bool probe_s3_asset(const char* path, bool want_model, int expected_vocab, int* out_vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    bool ok = false;
    if (want_model) {
        char magic[4] = {0};
        int hdr[7] = {0};
        if (fread(magic, 1, 4, f) == 4 && memcmp(magic, "WNN1", 4) == 0 && fread(hdr, sizeof(int), 7, f) == 7) {
            ok = (hdr[0] > 1024 && hdr[5] > 65536);
            if (ok && out_vocab) *out_vocab = hdr[5];
        }
    } else {
        int hdr[4] = {0};
        if (fread(hdr, sizeof(int), 4, f) == 4 && hdr[0] > 0 && hdr[0] < 4096 &&
            hdr[1] > 65536 && hdr[1] < 500000 && (expected_vocab <= 0 || hdr[1] == expected_vocab)) {
            ok = true;
            if (out_vocab) *out_vocab = hdr[1];
        }
    }
    fclose(f);
    return ok;
}

static bool scan_dir_s3(const char* dir, bool want_model, int expected_vocab, char* out_path, size_t cap) {
    if (!dir || !dir[0]) return false;
    int best_sc = -1;
    char best[1024] = {0};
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
        if (probe_s3_asset(full, want_model, expected_vocab, NULL)) {
            int sc = 10;
            if (want_model) {
                if (wnn_contains_ci(name, "ep5")) sc += 40;
                if (wnn_contains_ci(name, "cba")) sc += 20;
                if (wnn_contains_ci(name, "smollm3")) sc += 15;
            } else {
                if (strcmp(name, "smollm3_tokenizer.bin") == 0) sc += 50;
                else if (wnn_contains_ci(name, "smollm3")) sc += 30;
            }
            if (sc > best_sc) { best_sc = sc; snprintf(best, sizeof(best), "%s", full); }
        }
#ifdef _WIN32
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    }
    closedir(d);
#endif
    if (best_sc >= 0) { snprintf(out_path, cap, "%s", best); return true; }
    return false;
}

static bool resolve_s3_asset(const char* explicit_p, const char* env_name, const char* custom_dir,
                             const char* exe_dir, bool want_model, int expected_vocab, char* out_path, size_t cap) {
    const char* cand = (explicit_p && explicit_p[0]) ? explicit_p : getenv(env_name);
    if (cand && cand[0]) {
        if (WNN_ACCESS(cand, 0) == 0) { snprintf(out_path, cap, "%s", cand); return true; }
        if (custom_dir && custom_dir[0]) {
            char j[1024]; wnn_join_path(j, sizeof(j), custom_dir, cand);
            if (WNN_ACCESS(j, 0) == 0) { snprintf(out_path, cap, "%s", j); return true; }
        }
    }
    const char* rels[] = {".", "weights", "models", "../weights"};
    if (custom_dir && custom_dir[0] && scan_dir_s3(custom_dir, want_model, expected_vocab, out_path, cap)) return true;
    for (int i = 0; i < 4; i++) if (scan_dir_s3(rels[i], want_model, expected_vocab, out_path, cap)) return true;
    if (exe_dir && exe_dir[0]) {
        if (scan_dir_s3(exe_dir, want_model, expected_vocab, out_path, cap)) return true;
        char sub[1024]; wnn_join_path(sub, sizeof(sub), exe_dir, "weights");
        if (scan_dir_s3(sub, want_model, expected_vocab, out_path, cap)) return true;
    }
    return false;
}

static bool load_tokenizer(Tokenizer* t, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: Could not open tokenizer '%s'.\n", path); return false; }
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

static int encode_prompt(const Tokenizer* t, const char* text, int* tokens, int max_tokens) {
    int n_tokens = 0;
    const char* cur = text;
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

static char* read_file_to_string(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    char* b = (char*)malloc((size_t)sz + 1);
    if (!b) { fclose(f); return NULL; }
    size_t n = fread(b, 1, (size_t)sz, f); b[n] = '\0'; fclose(f);
    return b;
}

// =========================================================================
// 2. Generation Loop & Interactive CLI
// =========================================================================

static char s_prompt_buf[65536];

static const char* format_chatml(const char* prompt, bool think_mode, bool raw_mode) {
    if (!prompt || prompt[0] == '\0') return "";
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

static const char* format_chatml_prefix_bank(const char* ctx_text, bool think_mode, bool raw_mode) {
    if (!ctx_text || ctx_text[0] == '\0') return "";
    if (raw_mode || strstr(ctx_text, "<|im_start|>") != NULL) return ctx_text;
    snprintf(s_prompt_buf, sizeof(s_prompt_buf),
        "<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 18 November 2026\nReasoning Mode: %s\n\n"
        "## Cached Context\n\n%s<|im_end|>\n",
        think_mode ? "/think" : "/no_think", ctx_text);
    return s_prompt_buf;
}

static const char* format_chatml_suffix_after_bank(const char* query, bool think_mode, bool raw_mode) {
    if (!query || query[0] == '\0') return "";
    if (raw_mode || strstr(query, "<|im_start|>") != NULL) return query;
    snprintf(s_prompt_buf, sizeof(s_prompt_buf),
        "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
        query, think_mode ? "<think>\n" : "<think>\n\n</think>\n");
    return s_prompt_buf;
}

static void generate(const S3Model* m, const Tokenizer* tok, float* logits_buf, bool enable_cba, bool hybrid_prefill,
                     const char* prompt, int max_new_tokens, float rep_penalty, int prefill_batch,
                     const S3GpuPrefixBank* prefix_bank, const char* save_bank_path, bool raw_mode) {
    static int prompt_tokens[S3_MAX_SEQ_LEN];
    static int history[S3_MAX_SEQ_LEN];

    if (prefill_batch < 1) prefill_batch = g_s3.safe_prefill_batch > 0 ? g_s3.safe_prefill_batch : S3_MAX_PREFILL_BATCH;
    if (prefill_batch > S3_MAX_PREFILL_BATCH) prefill_batch = S3_MAX_PREFILL_BATCH;

    int pos = 0;
    if (prefix_bank && prefix_bank->n_prefix > 0) {
        double tb0 = wnn_time_sec();
        s3_gpu_apply_prefix_bank(m, prefix_bank, logits_buf);
        double t_bank = wnn_time_sec() - tb0;
        pos = prefix_bank->n_prefix;
        memcpy(history, prefix_bank->tokens, (size_t)pos * sizeof(int));
        if (prefix_bank->has_cba) enable_cba = true;
        printf("  [GPU Prefix Bank] Loaded %d cached tokens (%s) into VRAM in %.4fs!\n",
               pos, prefix_bank->has_cba ? "KV + CBA Concepts" : "KV Cache", t_bank);
    }

    int n_suffix = 0;
    if (prompt && prompt[0] != '\0') {
        int cap = S3_MAX_SEQ_LEN - 128 - pos;
        if (cap < 1) cap = 1;
        n_suffix = encode_prompt(tok, prompt, prompt_tokens, cap);
    }
    if (pos == 0 && n_suffix == 0) { printf("Error: Empty prompt.\n"); return; }

    bool prefill_cba_attn = enable_cba && !hybrid_prefill;
    double tp0 = wnn_time_sec();
    int suffix_done = 0;
    if (n_suffix > 0) {
        printf("  [GPU Prefill] Ingesting %d %stoken(s) at pos=%d (All-on-GPU KV+FlashAttn, batch<=%d)...",
               n_suffix, pos > 0 ? "new suffix " : "", pos, prefill_batch);
        fflush(stdout);
        while (suffix_done < n_suffix) {
            int b = n_suffix - suffix_done;
            if (b > prefill_batch) b = prefill_batch;
            bool is_last = (suffix_done + b == n_suffix);
            s3_gpu_forward_batch_ex(m, prompt_tokens + suffix_done, pos, b, enable_cba, prefill_cba_attn, is_last, false, logits_buf);
            pos += b;
            suffix_done += b;
        }
        double t_pf = wnn_time_sec() - tp0;
        printf(" done in %.3fs (%.2f tok/s)\n", t_pf, (double)n_suffix / (t_pf > 1e-5 ? t_pf : 1e-5));
    } else {
        printf("  [GPU Prefill] Skipped (0 new tokens; using cached VRAM bank logits directly)\n");
    }
    double t_prefill = wnn_time_sec() - tp0;

    if (n_suffix > 0) memcpy(&history[pos - n_suffix], prompt_tokens, (size_t)n_suffix * sizeof(int));
    int hist_len = pos;
    int n_prompt = n_suffix;

    if (save_bank_path && save_bank_path[0]) {
        s3_gpu_save_prefix_bank(m, history, hist_len, logits_buf, enable_cba, save_bank_path);
    }
    if (max_new_tokens <= 0) return;

    int gen_count = 0;

    if (!raw_mode && prompt && strstr(prompt, "<|im_start|>") != NULL) printf("\n[SmolLM3 Full-GPU Response]:\n");
    else if (prompt && prompt[0]) printf("\n%s", prompt);
    else printf("\n");
    fflush(stdout);

    double td0 = wnn_time_sec();
    while (gen_count < max_new_tokens && pos < S3_MAX_SEQ_LEN - 1) {
        if (rep_penalty != 1.0f) {
            int sw = (hist_len > 128) ? (hist_len - 128) : 0;
            int seen[128];
            int n_seen = 0;
            for (int i = sw; i < hist_len; i++) {
                int tid = history[i];
                bool dup = false;
                for (int j = 0; j < n_seen; j++) {
                    if (seen[j] == tid) { dup = true; break; }
                }
                if (dup) continue;
                if (n_seen < 128) seen[n_seen++] = tid;
                logits_buf[tid] = (logits_buf[tid] > 0.0f) ? (logits_buf[tid] / rep_penalty) : (logits_buf[tid] * rep_penalty);
            }
        }
        int best_id = 0;
        float best_val = logits_buf[0];
        for (int i = 1; i < m->config.vocab_size; i++) {
            if (logits_buf[i] > best_val) { best_val = logits_buf[i]; best_id = i; }
        }
        if (best_id == tok->eos_token_id || best_id == 128001 || best_id == 128009 || best_id == 128012) break;

        printf("%s", tok->vocab[best_id]);
        fflush(stdout);

        history[hist_len++] = best_id;
        gen_count++;
        if (gen_count < max_new_tokens && pos < S3_MAX_SEQ_LEN - 1) {
            s3_gpu_forward_batch(m, &best_id, pos++, 1, enable_cba, true, false, logits_buf);
        }
    }

    double elapsed = wnn_time_sec() - td0;
    double tok_s = (elapsed > 1e-5) ? (double)gen_count / elapsed : 0.0;
    printf("\n\n[Full-GPU Stats] %sPrefill: %d tok in %.3fs (%.2f tok/s) | Decode: %d tok in %.3fs (%.2f tok/s | %.2f ms/tok)\n",
           (prefix_bank && prefix_bank->n_prefix > 0) ? "Bank-Prefix + " : "",
           n_prompt, t_prefill, n_prompt > 0 ? (double)n_prompt / (t_prefill > 1e-5 ? t_prefill : 1e-5) : 0.0,
           gen_count, elapsed, tok_s, gen_count > 0 ? (elapsed * 1000.0 / gen_count) : 0.0);
    printf("                 Mode: %s | 100%% Resident VRAM (KV Cache + Split-KV FlashAttention)\n",
           enable_cba ? (hybrid_prefill ? "Hybrid (Full-KV Prefill -> GPU CBA Decode)" : "GPU CBA (N=16, W=8, L24-33)") : "GPU Full FlashAttention (36L)");
}

static void run_interactive(const S3Model* m, const Tokenizer* tok, float* logits_buf,
                            bool enable_cba, bool hybrid_prefill, bool think_mode, bool raw_mode, int max_tokens, float rep_penalty,
                            int prefill_batch, S3GpuPrefixBank* active_bank) {
    const char* presets[] = {
        "What is the capital of France, and why is it culturally significant?",
        "Write a Python function for binary search:",
        "Explain the key principles of quantum computing in simple terms:",
        "Defend the thesis that artificial intelligence will transform mathematics:",
        "List 5 best practices for writing high-performance C programs:"
    };
    if (max_tokens < 1) max_tokens = 256;
    if (max_tokens > S3_MAX_SEQ_LEN - 16) max_tokens = S3_MAX_SEQ_LEN - 16;

    printf("\n============================================================================\n");
    printf("  SmolLM3-3B Full-GPU Vulkan Compute Console (1-Submit/Token, VRAM KV+FlashAttn)\n");
    printf("  Commands: exit | /cba | /hybrid | /think | /no_think | /raw | /n <num> | /rep <f> | /file <p> | /save_bank <bk> <file> | /load_bank <bk> | /clear_bank | 1-5\n");
    printf("  Max New Tokens: %d (change anytime with '/n 2000' or '/tokens 2000')\n", max_tokens);
    if (active_bank && active_bank->n_prefix > 0) {
        printf("  Active Prefix Bank: %d tokens cached\n", active_bank->n_prefix);
    }
    printf("============================================================================\n");
    for (int i = 0; i < 5; i++) printf("  [%d] %s\n", i + 1, presets[i]);
    printf("\n");

    char buf[4096];
    while (1) {
        printf("SmolLM3-FullGPU [%s|%s|n=%d%s] > ",
               think_mode ? "think" : (raw_mode ? "raw" : "direct"),
               enable_cba ? (hybrid_prefill ? "HybridCBA" : "CBA") : "FlashAttn", max_tokens,
               (active_bank && active_bank->n_prefix > 0) ? "|BANK" : "");
        fflush(stdout);
        if (!fgets(buf, sizeof(buf), stdin)) break;
        buf[strcspn(buf, "\r\n")] = 0;
        if (strlen(buf) == 0) continue;
        if (strcmp(buf, "exit") == 0 || strcmp(buf, "quit") == 0 || strcmp(buf, "q") == 0) break;
        if (strcmp(buf, "/cba") == 0) { enable_cba = !enable_cba; printf("CBA Mode: %s\n", enable_cba ? "ENABLED" : "DISABLED"); continue; }
        if (strcmp(buf, "/hybrid") == 0) { hybrid_prefill = !hybrid_prefill; if (hybrid_prefill) enable_cba = true; printf("Hybrid Prefill (Full-KV Prefill -> CBA Decode): %s\n", hybrid_prefill ? "ON" : "OFF"); continue; }
        if (strcmp(buf, "/think") == 0) { think_mode = true; raw_mode = false; printf("Think mode ON\n"); continue; }
        if (strcmp(buf, "/no_think") == 0) { think_mode = false; printf("Think mode OFF\n"); continue; }
        if (strcmp(buf, "/raw") == 0) { raw_mode = !raw_mode; printf("Raw mode: %s\n", raw_mode ? "ON" : "OFF"); continue; }
        if (strcmp(buf, "/n") == 0 || strncmp(buf, "/n ", 3) == 0 ||
            strcmp(buf, "/token") == 0 || strncmp(buf, "/token ", 7) == 0 ||
            strcmp(buf, "/tokens") == 0 || strncmp(buf, "/tokens ", 8) == 0) {
            const char* arg = strchr(buf, ' ');
            int val = arg ? atoi(arg + 1) : 0;
            if (val >= 1 && val <= S3_MAX_SEQ_LEN - 16) { max_tokens = val; printf("Max new tokens set to %d\n", max_tokens); }
            else printf("Invalid token count (valid range: 1..%d, current=%d)\n", S3_MAX_SEQ_LEN - 16, max_tokens);
            continue;
        }
        if (strncmp(buf, "/rep ", 5) == 0) {
            float v = (float)atof(buf + 5);
            if (v >= 1.0f && v <= 3.0f) { rep_penalty = v; printf("Repetition penalty set to %.2f\n", rep_penalty); }
            continue;
        }
        if (strncmp(buf, "/load_bank ", 11) == 0 || strncmp(buf, "/load-bank ", 11) == 0) {
            S3GpuPrefixBank tmp;
            if (s3_gpu_load_prefix_bank(m, buf + 11, &tmp)) {
                s3_gpu_free_prefix_bank(active_bank);
                *active_bank = tmp;
                if (active_bank->has_cba) enable_cba = true;
                printf("Active GPU Prefix Bank set (%d tokens, CBA=%s).\n", active_bank->n_prefix, active_bank->has_cba ? "ON" : "OFF");
            }
            continue;
        }
        if (strcmp(buf, "/clear_bank") == 0 || strcmp(buf, "/clear-bank") == 0) {
            s3_gpu_free_prefix_bank(active_bank);
            printf("Active GPU Prefix Bank cleared.\n");
            continue;
        }
        if (strncmp(buf, "/save_bank ", 11) == 0 || strncmp(buf, "/save-bank ", 11) == 0) {
            char bpath[1024] = {0}, fpath[1024] = {0};
            if (sscanf(buf + 11, "%1023s %1023[^\n]", bpath, fpath) == 2) {
                char* fc = read_file_to_string(fpath);
                if (!fc) { printf("Error reading '%s'\n", fpath); continue; }
                const char* pf = format_chatml_prefix_bank(fc, think_mode, raw_mode);
                generate(m, tok, logits_buf, enable_cba, hybrid_prefill, pf, 0, rep_penalty, prefill_batch, NULL, bpath, raw_mode);
                S3GpuPrefixBank tmp;
                if (s3_gpu_load_prefix_bank(m, bpath, &tmp)) {
                    s3_gpu_free_prefix_bank(active_bank);
                    *active_bank = tmp;
                }
                free(fc);
            } else {
                printf("Usage: /save_bank <bank_file> <context_text_file>\n");
            }
            continue;
        }

        const char* p_str = buf;
        if (strlen(buf) == 1 && buf[0] >= '1' && buf[0] <= '5') p_str = presets[buf[0] - '1'];
        if (strncmp(buf, "/file ", 6) == 0) {
            char* fc = read_file_to_string(buf + 6);
            if (!fc) { printf("Error reading '%s'\n", buf + 6); continue; }
            char* fp = (char*)malloc(strlen(fc) + 512);
            snprintf(fp, strlen(fc) + 512,
                     "<|im_start|>user\n[File: %s]\n```\n%s\n```\nSummarize this file.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                     buf + 6, fc);
            generate(m, tok, logits_buf, enable_cba, hybrid_prefill, fp, max_tokens, rep_penalty, prefill_batch,
                     (active_bank && active_bank->n_prefix > 0) ? active_bank : NULL, NULL, raw_mode);
            free(fc); free(fp);
            continue;
        }
        const char* final_p = (active_bank && active_bank->n_prefix > 0)
            ? format_chatml_suffix_after_bank(p_str, think_mode, raw_mode)
            : format_chatml(p_str, think_mode, raw_mode);
        generate(m, tok, logits_buf, enable_cba, hybrid_prefill, final_p, max_tokens, rep_penalty, prefill_batch,
                 (active_bank && active_bank->n_prefix > 0) ? active_bank : NULL, NULL, raw_mode);
    }
}

static void print_usage(const char* prog) {
    printf("Usage: %s [options]\n"
           "  -m, --model <path>       Path to WNN1 INT8 model .bin (or env WNN_MODEL)\n"
           "  -t, --tokenizer <path>   Path to WNN tokenizer .bin (or env WNN_TOKENIZER)\n"
           "  -d, --dir <folder>       Folder containing downloaded .bin & tokenizer files\n"
           "  --cba / --no-cba         Enable/disable GPU CBA N=16 W=8 on Layers 24-33\n"
           "  --hybrid                 Hybrid mode: Full-KV Prefill + CBA Concept Decode\n"
           "  --save-bank <path>       Save Prefix KV + CBA Concept Bank after prefill\n"
           "  --load-bank <path>       Load saved Prefix Bank into VRAM (skip prefix prefill)\n"
           "  -f, --prompt-file <path> Read prompt/context text from file\n"
           "  --gpu <idx>              Select Vulkan GPU index (auto-prefers discrete NVIDIA)\n"
           "  --prefill-batch <1..64>  Override GPU prefill batch size (auto: 64 discrete, 12 iGPU)\n"
           "  --list-gpus              List Vulkan GPUs and VRAM heaps\n"
           "  -i, --interactive        Launch interactive console\n"
           "  -p, --prompt <text>      Single-shot prompt\n"
           "  -n, --tokens <count>     Max new tokens (default: 200; 0 with --save-bank)\n"
           "  -r, --rep <F>            Repetition penalty (default: 1.15)\n"
           "  --think / --no-think     Toggle ChatML reasoning tags\n"
           "  --raw                    Skip ChatML wrapper\n",
           prog);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif

    const char* model_path = NULL;
    const char* tok_path = NULL;
    const char* search_dir = NULL;
    const char* user_prompt = NULL;
    const char* prompt_file = NULL;
    const char* save_bank_path = NULL;
    const char* load_bank_path = NULL;
    bool enable_cba = false;
    bool hybrid_prefill = false;
    bool think_mode = false;
    bool raw_mode = false;
    bool interactive = false;
    bool list_gpus = false;
    int gpu_idx = -1;
    int prefill_batch = 0;
    int max_tokens = 200;
    float rep_penalty = 1.15f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "--list-gpus") == 0) list_gpus = true;
        else if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_idx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-batch") == 0 && i + 1 < argc) prefill_batch = atoi(argv[++i]);
        else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--tokenizer") == 0) && i + 1 < argc) tok_path = argv[++i];
        else if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--dir") == 0) && i + 1 < argc) search_dir = argv[++i];
        else if (strcmp(argv[i], "--cba") == 0 || strcmp(argv[i], "-cba") == 0) enable_cba = true;
        else if (strcmp(argv[i], "--no-cba") == 0) { enable_cba = false; hybrid_prefill = false; }
        else if (strcmp(argv[i], "--hybrid") == 0 || strcmp(argv[i], "-hybrid") == 0) { hybrid_prefill = true; enable_cba = true; }
        else if (strcmp(argv[i], "--save-bank") == 0 && i + 1 < argc) save_bank_path = argv[++i];
        else if (strcmp(argv[i], "--load-bank") == 0 && i + 1 < argc) load_bank_path = argv[++i];
        else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--prompt-file") == 0) && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--think") == 0) think_mode = true;
        else if (strcmp(argv[i], "--no-think") == 0) think_mode = false;
        else if (strcmp(argv[i], "--raw") == 0) raw_mode = true;
        else if (strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--interactive") == 0) interactive = true;
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) user_prompt = argv[++i];
        else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--tokens") == 0 || strcmp(argv[i], "--token") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strncmp(argv[i], "-n=", 3) == 0) max_tokens = atoi(argv[i] + 3);
        else if (strncmp(argv[i], "--tokens=", 9) == 0) max_tokens = atoi(argv[i] + 9);
        else if ((strcmp(argv[i], "-r") == 0 || strcmp(argv[i], "--rep") == 0) && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if (argv[i][0] != '-' && user_prompt == NULL) user_prompt = argv[i];
    }
    if (max_tokens < 0 || (max_tokens == 0 && save_bank_path == NULL)) max_tokens = 256;
    if (max_tokens > S3_MAX_SEQ_LEN - 16) max_tokens = S3_MAX_SEQ_LEN - 16;

    if (list_gpus) {
        s3_init_vulkan(-1, true);
        return 0;
    }

    char* loaded_prompt_file = NULL;
    if (prompt_file != NULL) {
        loaded_prompt_file = read_file_to_string(prompt_file);
        if (!loaded_prompt_file) { fprintf(stderr, "Error: Could not read prompt file '%s'.\n", prompt_file); return 1; }
        user_prompt = loaded_prompt_file;
    }

    char exe_dir[1024], resolved_model[1024], resolved_tok[1024];
    get_exe_dir(argv[0], exe_dir, sizeof(exe_dir));

    if (!resolve_s3_asset(model_path, "WNN_MODEL", search_dir, exe_dir, true, 0, resolved_model, sizeof(resolved_model))) {
        fprintf(stderr, "Error: Could not find SmolLM3 WNN1 model .bin in ., ./weights, ./models, ../weights, or %s.\n", exe_dir);
        free(loaded_prompt_file);
        print_usage(argv[0]); return 1;
    }
    int s3_vocab = 0;
    probe_s3_asset(resolved_model, true, 0, &s3_vocab);
    if (!resolve_s3_asset(tok_path, "WNN_TOKENIZER", search_dir, exe_dir, false, s3_vocab, resolved_tok, sizeof(resolved_tok))) {
        fprintf(stderr, "Error: Could not find SmolLM3 tokenizer (vocab=%d).\n", s3_vocab);
        free(loaded_prompt_file);
        print_usage(argv[0]); return 1;
    }

    printf("[Init] Initializing Full-GPU Vulkan Compute (VRAM KV + FlashAttn) + SmolLM3-3B WNN...\n");
    if (!s3_init_vulkan(gpu_idx, false)) { free(loaded_prompt_file); return 1; }

    Tokenizer tok;
    if (!load_tokenizer(&tok, resolved_tok)) { free(loaded_prompt_file); return 1; }
    printf("[✓] Tokenizer loaded: %s (%d tokens)\n", resolved_tok, tok.vocab_size);

    S3Model model;
    memset(&model, 0, sizeof(model));
    if (!s3_load_model_and_init_gpu(&model, resolved_model, S3_MAX_BATCH)) { free(loaded_prompt_file); return 1; }
    printf("[✓] Loaded into VRAM: %s\n", resolved_model);

    S3GpuPrefixBank prefix_bank;
    memset(&prefix_bank, 0, sizeof(prefix_bank));
    if (load_bank_path != NULL) {
        if (!s3_gpu_load_prefix_bank(&model, load_bank_path, &prefix_bank)) {
            free(loaded_prompt_file);
            return 1;
        }
        if (prefix_bank.has_cba) enable_cba = true;
    }

    float* logits_buf = (float*)malloc((size_t)model.config.vocab_size * sizeof(float));
    printf("[✓] Mode: %s | Ready!\n",
           enable_cba ? (hybrid_prefill ? "Hybrid (Full-KV Prefill -> GPU CBA Decode)" : "GPU CBA (N=16, W=8, L24-33)") : "GPU Full FlashAttention (36L)");

    if (!interactive && (user_prompt != NULL || prefix_bank.n_prefix > 0)) {
        const char* final_p = "";
        if (user_prompt != NULL) {
            if (save_bank_path && load_bank_path == NULL && max_tokens == 0) {
                final_p = format_chatml_prefix_bank(user_prompt, think_mode, raw_mode);
            } else if (load_bank_path != NULL) {
                final_p = format_chatml_suffix_after_bank(user_prompt, think_mode, raw_mode);
            } else {
                final_p = format_chatml(user_prompt, think_mode, raw_mode);
            }
        }
        generate(&model, &tok, logits_buf, enable_cba, hybrid_prefill, final_p, max_tokens, rep_penalty, prefill_batch,
                 prefix_bank.n_prefix > 0 ? &prefix_bank : NULL, save_bank_path, raw_mode);
    } else {
        run_interactive(&model, &tok, logits_buf, enable_cba, hybrid_prefill, think_mode, raw_mode, max_tokens, rep_penalty, prefill_batch, &prefix_bank);
    }
    pfn_vkQueueWaitIdle(g_s3.computeQueue);
    s3_gpu_free_prefix_bank(&prefix_bank);
    free(loaded_prompt_file);
    free(logits_buf);
    return 0;
}
