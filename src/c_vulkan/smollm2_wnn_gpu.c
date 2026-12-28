/*
 * SmolLM2-135M WNN Full-GPU Vulkan Compute Console (Windows .exe & Linux)
 * =========================================================================
 * - 100% Resident VRAM: Weights, 16,640-token packed 4-bit TurboQuant KV Cache,
 *   Dynamic NTK-RoPE, Split-KV FlashAttention (hd=64), RMSNorm, SwiGLU, LM Head.
 * - Zero CPU attention bottleneck on long stories; 1 vkQueueSubmit per batch.
 *
 * Build Linux:
 *   gcc -O3 -mavx2 -mfma -fopenmp -o smollm2_wnn_gpu smollm2_wnn_gpu.c -lm -ldl
 * Build Windows .exe:
 *   zig cc -target x86_64-windows-gnu -O3 -mavx2 -mfma -Wl,--stack,8388608 -o smollm2_wnn_gpu.exe smollm2_wnn_gpu.c -lm
 */

#define _CRT_SECURE_NO_WARNINGS
#include "wnn_smollm3_gpu_core.h"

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

static bool probe_s2_asset(const char* path, bool want_model, int expected_vocab, int* out_vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    bool ok = false;
    if (want_model) {
        char magic[4] = {0}; int hdr[7] = {0};
        if (fread(magic, 1, 4, f) == 4 && memcmp(magic, "WNN1", 4) == 0 && fread(hdr, sizeof(int), 7, f) == 7) {
            ok = (hdr[0] > 0 && hdr[0] <= 1024 && hdr[5] >= 1000 && hdr[5] <= 65536);
            if (ok && out_vocab) *out_vocab = hdr[5];
        }
    } else {
        int hdr[4] = {0};
        if (fread(hdr, sizeof(int), 4, f) == 4 && hdr[0] > 0 && hdr[0] < 4096 &&
            hdr[1] >= 1000 && hdr[1] <= 65536 && (expected_vocab <= 0 || hdr[1] == expected_vocab)) {
            ok = true;
            if (out_vocab) *out_vocab = hdr[1];
        }
    }
    fclose(f);
    return ok;
}

static bool scan_dir_s2(const char* dir, bool want_model, int expected_vocab, char* out_path, size_t cap) {
    if (!dir || !dir[0]) return false;
    int best_sc = -1; char best[1024] = {0};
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
        if (probe_s2_asset(full, want_model, expected_vocab, NULL)) {
            int sc = 10;
            if (want_model) {
                if (wnn_contains_ci(name, "simple") || wnn_contains_ci(name, "smollm2")) sc += 50;
                else if (wnn_contains_ci(name, "smollm_")) sc += 30;
                if (wnn_contains_ci(name, "compressed")) sc -= 5;
            } else {
                if (strcmp(name, "tokenizer.bin") == 0) sc += 50;
                else if (wnn_contains_ci(name, "smollm2")) sc += 40;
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

static bool resolve_s2_asset(const char* explicit_p, const char* env_name, const char* custom_dir,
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
    if (custom_dir && custom_dir[0] && scan_dir_s2(custom_dir, want_model, expected_vocab, out_path, cap)) return true;
    for (int i = 0; i < 4; i++) if (scan_dir_s2(rels[i], want_model, expected_vocab, out_path, cap)) return true;
    if (exe_dir && exe_dir[0]) {
        if (scan_dir_s2(exe_dir, want_model, expected_vocab, out_path, cap)) return true;
        char sub[1024]; wnn_join_path(sub, sizeof(sub), exe_dir, "weights");
        if (scan_dir_s2(sub, want_model, expected_vocab, out_path, cap)) return true;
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

static void generate(const S3Model* m, const Tokenizer* tok, float* logits_buf, bool enable_cba,
                     const char* prompt, int max_new_tokens, float rep_penalty) {
    static int prompt_tokens[S3_MAX_SEQ_LEN];
    static int gen_history[S3_MAX_SEQ_LEN];

    int cap = S3_MAX_SEQ_LEN - 128;
    int n_prompt = encode_prompt(tok, prompt, prompt_tokens, cap);
    if (n_prompt == 0) { printf("Error: Empty prompt.\n"); return; }

    int total_expected = n_prompt + max_new_tokens;
    if (total_expected > S3_MAX_SEQ_LEN) total_expected = S3_MAX_SEQ_LEN;
    s3_gpu_update_rope_ntk(m, total_expected);

    printf("  [GPU Prefill] Ingesting %d SmolLM2 tokens (All-on-GPU KV+FlashAttn, batch<=%d)...", n_prompt, S3_MAX_PREFILL_BATCH);
    fflush(stdout);
    double tp0 = wnn_time_sec();
    int pos = 0;
    while (pos < n_prompt) {
        int b = n_prompt - pos;
        if (b > S3_MAX_PREFILL_BATCH) b = S3_MAX_PREFILL_BATCH;
        bool is_last = (pos + b == n_prompt);
        s3_gpu_forward_batch(m, prompt_tokens + pos, pos, b, enable_cba, is_last, false, logits_buf);
        pos += b;
    }
    double t_prefill = wnn_time_sec() - tp0;
    printf(" done in %.3fs (%.2f tok/s)\n", t_prefill, (double)n_prompt / (t_prefill > 1e-5 ? t_prefill : 1e-5));

    printf("\n[SmolLM2 Full-GPU Response]:\n%s", prompt);
    fflush(stdout);

    int n_gen = 0;
    const int rep_window = 64;
    double td0 = wnn_time_sec();

    while (n_gen < max_new_tokens && pos < S3_MAX_SEQ_LEN - 1) {
        if (rep_penalty > 1.0f) {
            int sw = (n_gen > rep_window) ? (n_gen - rep_window) : 0;
            for (int i = sw; i < n_gen; i++) {
                int pt = gen_history[i];
                const char* ps = (pt < tok->vocab_size && tok->vocab[pt]) ? tok->vocab[pt] : "";
                int recent_cnt = 0;
                int rs = (n_gen > 8) ? (n_gen - 8) : 0;
                for (int r = rs; r < n_gen; r++) if (gen_history[r] == pt) recent_cnt++;
                if (recent_cnt < 2) {
                    if (strlen(ps) <= 2) continue;
                    if ((ps[0] == ' ' || ps[0] == '\n' || ps[0] == '\t') && strlen(ps) <= 4) continue;
                }
                logits_buf[pt] = (logits_buf[pt] > 0.0f) ? (logits_buf[pt] / rep_penalty) : (logits_buf[pt] * rep_penalty);
            }
        }
        int best = 0; float bv = logits_buf[0];
        for (int i = 1; i < m->config.vocab_size; i++) if (logits_buf[i] > bv) { bv = logits_buf[i]; best = i; }
        if (best == tok->eos_token_id) break;

        printf("%s", tok->vocab[best]);
        fflush(stdout);
        gen_history[n_gen++] = best;
        if (n_gen < max_new_tokens && pos < S3_MAX_SEQ_LEN - 1) {
            s3_gpu_forward_batch(m, &best, pos++, 1, enable_cba, true, false, logits_buf);
        }
    }
    double td = wnn_time_sec() - td0;
    double speed = (td > 1e-5) ? (double)n_gen / td : 0.0;
    printf("\n\n[SmolLM2 Full-GPU Stats] Prefill: %d tok in %.3fs (%.2f tok/s) | Decode: %d tok in %.3fs (%.2f tok/s | %.2f ms/tok)\n",
           n_prompt, t_prefill, (double)n_prompt / (t_prefill > 1e-5 ? t_prefill : 1e-5),
           n_gen, td, speed, n_gen > 0 ? (td * 1000.0 / n_gen) : 0.0);
    printf("                         Mode: %s | 100%% Resident VRAM (hd=64 | <=16k ctx)\n",
           enable_cba ? "GPU CBA (N=16, W=8, L20-29)" : "GPU Full FlashAttention");
}

static void run_interactive(const S3Model* m, const Tokenizer* tok, float* logits_buf, bool enable_cba, int max_tokens, float rep_penalty) {
    const char* presets[] = {
        "An algorithm is a step-by-step",
        "def binary_search(arr, target):",
        "The capital of France is",
        "In computer science, a cache is",
        "The primary purpose of a database is"
    };
    if (max_tokens < 1) max_tokens = 256;
    if (max_tokens > S3_MAX_SEQ_LEN - 16) max_tokens = S3_MAX_SEQ_LEN - 16;

    printf("\n============================================================================\n");
    printf("  SmolLM2-135M Full-GPU Vulkan Console (VRAM KV + Split-KV FlashAttn + NTK)\n");
    printf("  Commands: exit | /cba | /n <num> | /token <num> | /rep <f> | /file <path> | 1-5\n");
    printf("  Max New Tokens: %d (valid up to %d)\n", max_tokens, S3_MAX_SEQ_LEN - 16);
    printf("============================================================================\n");
    for (int i = 0; i < 5; i++) printf("  [%d] %s\n", i + 1, presets[i]);
    printf("\n");

    char buf[4096];
    while (1) {
        printf("SmolLM2-FullGPU [%s|n=%d|rep=%.2f] > ", enable_cba ? "CBA" : "FlashAttn", max_tokens, rep_penalty);
        fflush(stdout);
        if (!fgets(buf, sizeof(buf), stdin)) break;
        buf[strcspn(buf, "\r\n")] = 0;
        if (strlen(buf) == 0) continue;
        if (strcmp(buf, "exit") == 0 || strcmp(buf, "quit") == 0 || strcmp(buf, "q") == 0) break;
        if (strcmp(buf, "/cba") == 0) { enable_cba = !enable_cba; printf("CBA Mode: %s\n", enable_cba ? "ENABLED (L20-29)" : "DISABLED"); continue; }
        if (strcmp(buf, "/n") == 0 || strncmp(buf, "/n ", 3) == 0 ||
            strcmp(buf, "/token") == 0 || strncmp(buf, "/token ", 7) == 0 ||
            strcmp(buf, "/tokens") == 0 || strncmp(buf, "/tokens ", 8) == 0) {
            const char* arg = strchr(buf, ' '); int val = arg ? atoi(arg + 1) : 0;
            if (val >= 1 && val <= S3_MAX_SEQ_LEN - 16) { max_tokens = val; printf("Max new tokens set to %d\n", max_tokens); }
            else printf("Invalid token count (valid range: 1..%d, current=%d)\n", S3_MAX_SEQ_LEN - 16, max_tokens);
            continue;
        }
        if (strncmp(buf, "/rep ", 5) == 0) {
            float v = (float)atof(buf + 5);
            if (v >= 1.0f && v <= 3.0f) { rep_penalty = v; printf("Repetition penalty set to %.2f\n", rep_penalty); }
            continue;
        }
        if (strncmp(buf, "/file ", 6) == 0) {
            char* fc = read_file_to_string(buf + 6);
            if (!fc) { printf("Error reading '%s'\n", buf + 6); continue; }
            generate(m, tok, logits_buf, enable_cba, fc, max_tokens, rep_penalty);
            free(fc);
            continue;
        }
        const char* p_str = buf; float r = rep_penalty;
        if (strlen(buf) == 1 && buf[0] >= '1' && buf[0] <= '5') {
            int idx = buf[0] - '1'; p_str = presets[idx];
            if (idx == 1 && r > 1.05f) r = 1.05f;
        }
        generate(m, tok, logits_buf, enable_cba, p_str, max_tokens, r);
    }
}

static void print_usage(const char* prog) {
    printf("Usage: %s [options]\n"
           "  -m, --model <path>       Path to SmolLM2 WNN1 .bin (auto-discovered)\n"
           "  -t, --tokenizer <path>   Path to SmolLM2 49K tokenizer.bin (auto-discovered)\n"
           "  -d, --dir <folder>       Folder containing .bin & tokenizer files\n"
           "  --cba / --no-cba         Enable/disable GPU CBA N=16 W=8 on Layers 20-29\n"
           "  --gpu <idx> / --list-gpus Select or list Vulkan GPUs\n"
           "  -n, --tokens <count>     Max new tokens (up to %d, default 200)\n"
           "  -r, --rep <F>            Repetition penalty (default 1.15)\n"
           "  -p, --prompt <text>      Single-shot prompt\n"
           "  -i, --interactive        Interactive shell\n", prog, S3_MAX_SEQ_LEN - 16);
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
    bool interactive = false, list_gpus = false, enable_cba = false;
    int gpu_idx = -1, max_tokens = 200;
    float rep_penalty = 1.15f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "--list-gpus") == 0) list_gpus = true;
        else if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_idx = atoi(argv[++i]);
        else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--tokenizer") == 0) && i + 1 < argc) tok_path = argv[++i];
        else if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--dir") == 0) && i + 1 < argc) search_dir = argv[++i];
        else if (strcmp(argv[i], "--cba") == 0 || strcmp(argv[i], "-cba") == 0) enable_cba = true;
        else if (strcmp(argv[i], "--no-cba") == 0) enable_cba = false;
        else if (strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--interactive") == 0) interactive = true;
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) user_prompt = argv[++i];
        else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--tokens") == 0 || strcmp(argv[i], "--token") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((strcmp(argv[i], "-r") == 0 || strcmp(argv[i], "--rep") == 0) && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if (argv[i][0] != '-' && user_prompt == NULL) user_prompt = argv[i];
    }
    if (max_tokens < 1) max_tokens = 256;
    if (max_tokens > S3_MAX_SEQ_LEN - 16) max_tokens = S3_MAX_SEQ_LEN - 16;

    if (list_gpus) { s3_init_vulkan(-1, true); return 0; }

    char exe_dir[1024], resolved_model[1024], resolved_tok[1024];
    get_exe_dir(argv[0], exe_dir, sizeof(exe_dir));
    if (!resolve_s2_asset(model_path, "WNN_MODEL", search_dir, exe_dir, true, 0, resolved_model, sizeof(resolved_model))) {
        fprintf(stderr, "Error: Could not find SmolLM2 WNN1 .bin.\n"); print_usage(argv[0]); return 1;
    }
    int s2_vocab = 0; probe_s2_asset(resolved_model, true, 0, &s2_vocab);
    if (!resolve_s2_asset(tok_path, "WNN_TOKENIZER", search_dir, exe_dir, false, s2_vocab, resolved_tok, sizeof(resolved_tok))) {
        fprintf(stderr, "Error: Could not find SmolLM2 tokenizer.bin (vocab=%d).\n", s2_vocab); print_usage(argv[0]); return 1;
    }

    printf("[Init] Initializing Full-GPU Vulkan Compute + SmolLM2-135M WNN...\n");
    if (!s3_init_vulkan(gpu_idx, false)) return 1;

    Tokenizer tok;
    if (!load_tokenizer(&tok, resolved_tok)) return 1;
    printf("[✓] Tokenizer loaded: %s (%d tokens)\n", resolved_tok, tok.vocab_size);

    S3Model model; memset(&model, 0, sizeof(model));
    if (!s3_load_model_and_init_gpu(&model, resolved_model, S3_MAX_BATCH)) return 1;
    printf("[✓] Loaded into VRAM: %s (%dL, head_dim=%d)\n", resolved_model, model.config.n_layers, model.config.head_dim);

    float* logits_buf = (float*)malloc((size_t)model.config.vocab_size * sizeof(float));
    if (!interactive && user_prompt != NULL) {
        generate(&model, &tok, logits_buf, enable_cba, user_prompt, max_tokens, rep_penalty);
    } else {
        run_interactive(&model, &tok, logits_buf, enable_cba, max_tokens, rep_penalty);
    }
    pfn_vkQueueWaitIdle(g_s3.computeQueue);
    free(logits_buf);
    return 0;
}
