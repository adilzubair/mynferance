#pragma once
#include "tokenizer.hpp"
#include <string>
#include <vector>
#include <functional>

struct Options {
    std::vector<std::string> model_files;
    std::string kernel_path;
    int ctx = 2048;
    int draft = 2;   // MTP draft tokens per cycle (0: plain decode)
    std::string dflash;   // DFlash2 draft model directory (config.json + model.safetensors); empty: MTP drafting
};

class Engine {
public:
    explicit Engine(const Options &o);
    ~Engine();
    void reset();
    // feed prompt tokens; returns greedy next token. If all_logits, appends logits of every position.
    int prefill(const std::vector<int> &toks, std::vector<float> *all_logits = nullptr);
    // feed one token; returns greedy next token
    int step(int token);
    // pipelined greedy decode of up to n tokens after `first`; on_token returns false to stop
    void generate(int first, int n, const std::function<bool(int)> &on_token);
    int n_past() const;
    void profile(int token, int iters);
    void spec_stats(int &cycles, int &accepted) const;
    Tokenizer tok;

    struct Impl;
private:
    Impl *d;
};
