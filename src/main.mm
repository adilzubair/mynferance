// mynf CLI: generate text / benchmark / dump logits.
#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <sys/sysctl.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<std::string> list_dir(const std::string &dir) {
    std::vector<std::string> out;
    if (DIR *d = opendir(dir.c_str())) {
        while (dirent *e = readdir(d)) if (e->d_name[0] != '.') out.push_back(dir + "/" + e->d_name);
        closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}
// Hugging Face hub cache: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub
static std::string hf_cache() {
    if (const char *c = getenv("HF_HUB_CACHE")) return c;
    if (const char *h = getenv("HF_HOME")) return std::string(h) + "/hub";
    return std::string(getenv("HOME") ? getenv("HOME") : "") + "/.cache/huggingface/hub";
}
static bool ends_with(const std::string &s, const std::string &x) { return s.size() >= x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0; }

// model argument: a .gguf file (sibling shards are added), a directory of shards, or empty for the HF cache default
static std::vector<std::string> find_model(const std::string &arg) {
    std::string dir = arg;
    if (dir.empty()) {
        auto snaps = list_dir(hf_cache() + "/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots");
        if (snaps.empty()) return {};
        dir = snaps.back() + "/UD-Q4_K_XL";
    }
    if (ends_with(dir, ".gguf")) {
        if (dir.find("-00001-of-") == std::string::npos) return {dir};
        const std::string base = dir.substr(dir.rfind('/') + 1, dir.find("-00001-of-") - dir.rfind('/') - 1);
        dir = dir.substr(0, dir.rfind('/'));
        std::vector<std::string> out;
        for (auto &f : list_dir(dir)) if (f.find("/" + base + "-0000") != std::string::npos && ends_with(f, ".gguf")) out.push_back(f);
        return out;
    }
    std::vector<std::string> out;
    for (auto &f : list_dir(dir)) if (ends_with(f, ".gguf") && f.find("mmproj") == std::string::npos) out.push_back(f);
    return out;
}

static std::string chat_prompt(const std::string &user, bool think) {
    std::string s = "<|im_start|>system\nReasoning effort is set to ";
    s += think ? "high" : "off";
    s += ".<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>";
    if (!think) s += "</think>";
    return s;
}

#ifndef MYNF_VERSION
#define MYNF_VERSION "dev"
#endif

static const char *kUsage =
    "mynf " MYNF_VERSION ": Qwen4-35B-A3B inference on Apple M5 GPUs\n"
    "\n"
    "usage: mynf [options]\n"
    "\n"
    "input\n"
    "  -p TEXT              prompt text (default: \"The capital of France is\")\n"
    "  -f FILE              read the prompt from FILE\n"
    "  --chat               wrap the prompt in the chat template, thinking off\n"
    "  --think              chat template with thinking on\n"
    "\n"
    "generation\n"
    "  -n N                 tokens to generate (default 256); stops at end of turn\n"
    "  -c N                 context size (default 32768)\n"
    "  --draft K            speculative decoding (default on); 0 = plain decoding,\n"
    "                       K = drafts per step when drafting with the MTP layer\n"
    "  --dflash DIR         DFlash2 draft model directory (default: Hugging Face cache)\n"
    "  --no-dflash          draft with the model's MTP layer instead of DFlash2\n"
    "\n"
    "model\n"
    "  -m PATH              a .gguf file (other shards are found) or a directory of shards\n"
    "                       (default: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL in the Hugging Face cache)\n"
    "\n"
    "other\n"
    "  -q                   quiet: print only the generated text and speeds\n"
    "  --profile            GPU time by kernel category for one forward pass\n"
    "  --dump-logits FILE   write every prompt position's logits (float32) and exit\n"
    "  --tokenize           print the prompt's token ids and exit\n"
    "  --kernels FILE       read Metal sources from disk (src/kernels.metal) instead of the built-in copy\n"
    "  -h, --help           show this help\n"
    "  --version            show the version\n"
    "\n"
    "Generated text goes to stdout; load and speed information to stderr.\n";

static const char *kNoModel =
    "error: model not found.\n"
    "\n"
    "mynf runs unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL). Download it, and the DFlash2 draft model, with:\n"
    "\n"
    "  scripts/download-models.sh\n"
    "\n"
    "or pass its location with -m (a .gguf file or a directory of shards).\n";

// Warn, don't fail: the checks are about what has been tested, and a newer machine may well work
static void check_machine() {
    @autoreleasepool {
        if (![[NSProcessInfo processInfo] isOperatingSystemAtLeastVersion:{26, 0, 0}])
            fprintf(stderr, "warning: mynf needs macOS 26 or later (Metal 4); the Metal kernels will probably fail to compile\n");
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        const std::string name = dev ? dev.name.UTF8String : "no Metal device";
        if (name.find("M5") == std::string::npos)
            fprintf(stderr, "warning: mynf is built for Apple M5-generation GPUs (matrix units); this GPU is \"%s\"\n", name.c_str());
        uint64_t mem = 0; size_t len = sizeof(mem);
        sysctlbyname("hw.memsize", &mem, &len, nullptr, 0);
        if (mem && mem < 47ull << 30)
            fprintf(stderr, "warning: mynf needs about 40 GB of memory and was tuned for 48 GB; this Mac has %.0f GB\n", mem / 1073741824.0);
    }
}

static int run(int argc, char **argv) {
    std::string model, prompt = "The capital of France is", dump, kernels, save_toks, load_toks;
    int n_gen = 256, ctx = 32768, draft = 2;
    std::string dflash;
    bool profile = false, chat = false, think = false, quiet = false, tokens_only = false;
    auto usage_error = [](const std::string &msg) {
        fprintf(stderr, "error: %s\nrun 'mynf --help' for usage\n", msg.c_str());
        exit(2);
    };
    auto to_int = [&](const std::string &flag, const std::string &v) {
        char *end = nullptr; const long x = strtol(v.c_str(), &end, 10);
        if (v.empty() || *end) usage_error(flag + " expects a number, got \"" + v + "\"");
        return (int)x;
    };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage_error("missing value for " + a); return argv[++i]; };
        if (a == "-h" || a == "--help") { fputs(kUsage, stdout); return 0; }
        else if (a == "--version") { printf("mynf %s\n", MYNF_VERSION); return 0; }
        else if (a == "-m") model = next();
        else if (a == "-p") prompt = next();
        else if (a == "-f") {
            const std::string path = next();
            FILE *f = fopen(path.c_str(), "rb");
            if (!f) { fprintf(stderr, "error: cannot read %s\n", path.c_str()); return 1; }
            std::string s; char buf[65536]; size_t n;
            while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
            fclose(f); prompt = s;
        }
        else if (a == "-n") n_gen = to_int(a, next());
        else if (a == "-c") ctx = to_int(a, next());
        else if (a == "--chat") chat = true;
        else if (a == "--think") { chat = true; think = true; }
        else if (a == "--dump-logits") dump = next();
        else if (a == "--kernels") kernels = next();
        else if (a == "--tokenize") tokens_only = true;
        else if (a == "-q") quiet = true;
        else if (a == "--profile") profile = true;
        else if (a == "--draft") draft = to_int(a, next());
        else if (a == "--dflash") dflash = next();
        else if (a == "--no-dflash") dflash = "-";
        else if (a == "--save-tokens") save_toks = next();       // debug: write the prompt + output token ids
        else if (a == "--prefill-tokens") load_toks = next();    // debug: prefill a saved token file only
        else usage_error("unknown option " + a);
    }
    if (n_gen < 1 || ctx < 64) usage_error("-n must be at least 1 and -c at least 64");
    check_machine();
    Options o;
    o.model_files = find_model(model);
    if (o.model_files.empty()) { fputs(kNoModel, stderr); return 1; }
    o.kernel_path = kernels;   // empty: the copy built into the binary
    o.ctx = ctx;
    o.draft = draft;
    if (dflash.empty() && draft > 0) {   // default: RadixArk's DFlash2 draft from the HF cache, when present
        auto snaps = list_dir(hf_cache() + "/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots");
        if (!snaps.empty()) dflash = snaps.back();
    }
    if (dflash != "-" && draft > 0) o.dflash = dflash;

    double t0 = now_s();
    Engine eng(o);
    double t_load = now_s() - t0;
    const std::string text = chat ? chat_prompt(prompt, think) : prompt;
    std::vector<int> toks = eng.tok.encode(text);
    if (tokens_only) { for (int t : toks) printf("%d ", t); printf("\n"); return 0; }
    if (!quiet) fprintf(stderr, "loaded in %.2fs, prompt %zu tokens\n", t_load, toks.size());

    if (!dump.empty()) {
        std::vector<float> lg;
        eng.prefill(toks, &lg);
        FILE *f = fopen(dump.c_str(), "wb");
        fwrite(lg.data(), 4, lg.size(), f);
        fclose(f);
        fprintf(stderr, "wrote %zu logits for %zu positions\n", lg.size(), toks.size());
        return 0;
    }

    if (!load_toks.empty()) {   // debug: prefill a saved token file only (with MYNF_CAPDUMP, dumps the DFlash captures)
        FILE *f = fopen(load_toks.c_str(), "rb"); std::vector<int> t(1 << 20); t.resize(fread(t.data(), 4, t.size(), f)); fclose(f);
        eng.prefill(t);
        fprintf(stderr, "prefilled %zu tokens\n", t.size());
        return 0;
    }
    if (profile) { int nx = eng.prefill(toks); eng.profile(nx, 60); return 0; }
    // MYNF_REPEAT=R: run the prompt R times in one process (a warm server's numbers: load-time costs and the first
    // use of the weights fall in the first run); text is printed for the first run only
    const int reps = getenv("MYNF_REPEAT") ? std::max(1, atoi(getenv("MYNF_REPEAT"))) : 1;
    int cyc0 = 0, acc0 = 0;
    for (int rep = 0; rep < reps; rep++) {
    if (rep) eng.reset();
    const bool show = rep == 0;
    double tp = now_s();
    if (getenv("MYNF_PF2")) {   // debug: time a second prefill of the prompt (the first pays one-time costs)
        fprintf(stderr, "first prefill %.3fs\n", (eng.prefill(toks), now_s() - tp)); tp = now_s();
    }
    int next = eng.prefill(toks);
    double t_prefill = now_s() - tp;
    if (!quiet && show) { fputs(text.c_str(), stdout); fflush(stdout); }
    double tg = now_s();
    int n = 1;
    std::vector<int> all = toks; all.push_back(next);
    auto is_end = [&](int t) { return t == eng.tok.im_end_id || t == eng.tok.endoftext_id; };
    if (!is_end(next) && show) printf("%s", eng.tok.decode(next).c_str());
    fflush(stdout);
    if (!is_end(next))
        eng.generate(next, n_gen - 1, [&](int t) {
            n++;
            all.push_back(t);
            if (is_end(t)) return false;
            if (show) printf("%s", eng.tok.decode(t).c_str());
            fflush(stdout);
            return true;
        });
    double t_gen = now_s() - tg;
    if (!save_toks.empty()) { FILE *f = fopen(save_toks.c_str(), "wb"); fwrite(all.data(), 4, all.size(), f); fclose(f); }
    if (show) printf("\n");
    fprintf(stderr, "\nprefill: %zu tok in %.3fs (%.1f tok/s) | decode: %d tok in %.3fs (%.2f tok/s)\n",
            toks.size(), t_prefill, toks.size() / t_prefill, n, t_gen, n > 1 ? (n - 1) / t_gen : 0.0);
    int cyc = 0, acc = 0; eng.spec_stats(cyc, acc);
    const int dc = cyc - cyc0, da = acc - acc0; cyc0 = cyc; acc0 = acc;
    if (dc) fprintf(stderr, "speculative: %d cycles, %.2f drafts accepted per cycle (%.2f tokens/cycle)\n", dc, (double)da / dc, (double)(da + dc) / dc);
    }
    return 0;
}

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        const std::string m = e.what();
        fprintf(stderr, "error: %s\n", m.c_str());
        if (m.find("metal compile") != std::string::npos)
            fprintf(stderr, "mynf's kernels need an Apple M5-generation GPU and macOS 26 or later (Metal 4).\n");
        else if (m.find("out of memory") != std::string::npos || m.find("alloc") != std::string::npos)
            fprintf(stderr, "mynf needs about 40 GB of free memory: close other large applications and try again.\n");
        return 1;
    }
}
