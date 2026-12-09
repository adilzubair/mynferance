// Byte-level BPE tokenizer for the Qwen4 GGUF vocabulary (qwen3.5-style pre-tokenizer regex, hand-compiled).
#pragma once
#include "gguf.hpp"
#include "unicode_tables.hpp"
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

class Tokenizer {
public:
    std::vector<std::string> tokens;
    std::vector<int> types;
    int eos_id = -1, im_end_id = -1, endoftext_id = -1;

    void load(const gguf::Reader &r) {
        tokens = r.get("tokenizer.ggml.tokens").strs;
        auto tt = r.arr_u("tokenizer.ggml.token_type");
        types.assign(tt.begin(), tt.end());
        const auto &merges = r.get("tokenizer.ggml.merges").strs;
        ranks.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); i++) ranks[merges[i]] = (int)i;
        vocab.reserve(tokens.size() * 2);
        for (size_t i = 0; i < tokens.size(); i++) {
            vocab[tokens[i]] = (int)i;
            if (types[i] == 3) specials.push_back((int)i);
        }
        std::sort(specials.begin(), specials.end(), [&](int a, int b) { return tokens[a].size() > tokens[b].size(); });
        eos_id = (int)r.u("tokenizer.ggml.eos_token_id");
        im_end_id = id_of("<|im_end|>");
        endoftext_id = id_of("<|endoftext|>");
        // byte <-> unicode map (GPT-2)
        int n = 0;
        for (int b = 0; b < 256; b++) {
            bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + n++);
            byte2cp[b] = cp;
            cp2byte[cp] = (uint8_t)b;
        }
    }

    int id_of(const std::string &s) const { auto it = vocab.find(s); return it == vocab.end() ? -1 : it->second; }

    std::vector<int> encode(const std::string &text) const {
        std::vector<int> out;
        size_t i = 0, start = 0;
        while (i < text.size()) {
            int sp = -1;
            if (text[i] == '<') {
                for (int id : specials) {
                    const std::string &s = tokens[id];
                    if (text.compare(i, s.size(), s) == 0) { sp = id; break; }
                }
            }
            if (sp >= 0) {
                encode_plain(text.substr(start, i - start), out);
                out.push_back(sp);
                i += tokens[sp].size();
                start = i;
            } else {
                i++;
            }
        }
        encode_plain(text.substr(start), out);
        return out;
    }

    std::string decode(int id) const {
        if (id < 0 || id >= (int)tokens.size()) return "";
        const std::string &t = tokens[id];
        if (types[id] == 3) return t;
        std::string out;
        size_t i = 0;
        while (i < t.size()) {
            uint32_t cp = next_cp(t, i);
            auto it = cp2byte.find(cp);
            if (it != cp2byte.end()) out.push_back((char)it->second);
        }
        return out;
    }

private:
    std::unordered_map<std::string, int> vocab, ranks;
    std::vector<int> specials;
    uint32_t byte2cp[256];
    std::unordered_map<uint32_t, uint8_t> cp2byte;

    static uint32_t next_cp(const std::string &s, size_t &i) {
        uint8_t c = (uint8_t)s[i];
        uint32_t cp; int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 6) { cp = c & 0x1f; len = 2; }
        else if ((c >> 4) == 14) { cp = c & 0x0f; len = 3; }
        else if ((c >> 3) == 30) { cp = c & 0x07; len = 4; }
        else { i++; return 0xFFFD; }
        if (i + len > s.size()) { i = s.size(); return 0xFFFD; }
        for (int k = 1; k < len; k++) cp = (cp << 6) | ((uint8_t)s[i + k] & 0x3f);
        i += len;
        return cp;
    }
    static void put_cp(std::string &o, uint32_t cp) {
        if (cp < 0x80) o.push_back((char)cp);
        else if (cp < 0x800) { o.push_back((char)(0xC0 | (cp >> 6))); o.push_back((char)(0x80 | (cp & 0x3f))); }
        else if (cp < 0x10000) { o.push_back((char)(0xE0 | (cp >> 12))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3f))); o.push_back((char)(0x80 | (cp & 0x3f))); }
        else { o.push_back((char)(0xF0 | (cp >> 18))); o.push_back((char)(0x80 | ((cp >> 12) & 0x3f))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3f))); o.push_back((char)(0x80 | (cp & 0x3f))); }
    }
    static bool in(const uint32_t (*tab)[2], int n, uint32_t cp) {
        int lo = 0, hi = n - 1;
        while (lo <= hi) { int m = (lo + hi) / 2; if (cp < tab[m][0]) hi = m - 1; else if (cp > tab[m][1]) lo = m + 1; else return true; }
        return false;
    }
    static bool isL(uint32_t c) { return in(ucat_L, ucat_L_n, c); }
    static bool isM(uint32_t c) { return in(ucat_M, ucat_M_n, c); }
    static bool isN(uint32_t c) { return in(ucat_N, ucat_N_n, c); }
    static bool isS(uint32_t c) {
        return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
               c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }
    static bool isNL(uint32_t c) { return c == '\r' || c == '\n'; }
    static uint32_t lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

    // returns match length (in codepoints) at position i, following the alternation order of the regex
    static size_t match(const std::vector<uint32_t> &cp, size_t i) {
        const size_t n = cp.size();
        // 1: contractions
        if (cp[i] == '\'' && i + 1 < n) {
            uint32_t a = lower(cp[i + 1]);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
            if (i + 2 < n) {
                uint32_t b = lower(cp[i + 2]);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
            }
        }
        // 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        {
            auto lm = [&](size_t j) { size_t k = j; while (k < n && (isL(cp[k]) || isM(cp[k]))) k++; return k - j; };
            uint32_t c = cp[i];
            if (!isNL(c) && !isL(c) && !isN(c) && i + 1 < n) {
                size_t r = lm(i + 1);
                if (r > 0) return 1 + r;
            }
            size_t r = lm(i);
            if (r > 0) return r;
        }
        // 3: \p{N}
        if (isN(cp[i])) return 1;
        // 4: ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        {
            auto other = [&](uint32_t c) { return !isS(c) && !isL(c) && !isM(c) && !isN(c); };
            size_t j = i;
            if (cp[j] == ' ' && j + 1 < n && other(cp[j + 1])) j++;
            if (other(cp[j])) {
                while (j < n && other(cp[j])) j++;
                while (j < n && isNL(cp[j])) j++;
                return j - i;
            }
        }
        // 5: \s*[\r\n]+
        {
            size_t j = i; while (j < n && isS(cp[j])) j++;
            size_t last = SIZE_MAX;
            for (size_t k = i; k < j; k++) if (isNL(cp[k])) last = k;
            if (last != SIZE_MAX) return last + 1 - i;
            // 6: \s+(?!\S)  7: \s+
            if (j > i) {
                if (j == n) return j - i;
                if (j - i >= 2) return j - i - 1;
                return j - i;
            }
        }
        return 1;
    }

    void bpe(const std::string &piece, std::vector<int> &out) const {
        // piece: GPT-2 unicode-mapped string; split into codepoint symbols
        std::vector<std::string> w;
        size_t i = 0;
        while (i < piece.size()) { size_t s = i; next_cp(piece, i); w.push_back(piece.substr(s, i - s)); }
        while (w.size() > 1) {
            int best = INT32_MAX; size_t bi = 0;
            for (size_t k = 0; k + 1 < w.size(); k++) {
                auto it = ranks.find(w[k] + " " + w[k + 1]);
                if (it != ranks.end() && it->second < best) { best = it->second; bi = k; }
            }
            if (best == INT32_MAX) break;
            w[bi] += w[bi + 1];
            w.erase(w.begin() + bi + 1);
        }
        for (auto &s : w) {
            auto it = vocab.find(s);
            if (it != vocab.end()) out.push_back(it->second);
            else for (unsigned char b : s) { std::string one; put_cp(one, byte2cp[b]); auto jt = vocab.find(one); if (jt != vocab.end()) out.push_back(jt->second); }
        }
    }

    void encode_plain(const std::string &text, std::vector<int> &out) const {
        if (text.empty()) return;
        std::vector<uint32_t> cps; std::vector<size_t> offs;
        size_t i = 0;
        while (i < text.size()) { offs.push_back(i); cps.push_back(next_cp(text, i)); }
        offs.push_back(text.size());
        size_t p = 0;
        while (p < cps.size()) {
            size_t len = match(cps, p);
            std::string bytes = text.substr(offs[p], offs[p + len] - offs[p]);
            std::string mapped;
            for (unsigned char b : bytes) put_cp(mapped, byte2cp[b]);
            bpe(mapped, out);
            p += len;
        }
    }
};
