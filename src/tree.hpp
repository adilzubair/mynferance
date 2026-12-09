// Draft trees for speculative decoding: the DFlash2 selector's candidates grown best-first into a token tree, merged with
// an n-gram lookup chain, with calibrated acceptance estimates and a cost-aware choice of how many rows to verify.
//
// The tree growth, its estimate calibration (a logistic fit on logit q per proposal position with a Gaussian prior) and
// the lookup chain's acceptance table follow Splash (https://github.com/incoai/splash, Apache-2.0):
// runtime/metal/kernels/decode/sampling.metal (draft_select_tree, tree_expand), runtime/model/VerifyBudget.*,
// runtime/model/LookupProposals.* (kPrior below is its table).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace tree {

constexpr int kPos = 7;        // draft proposal positions
constexpr int kCand = 16;      // candidates per position
constexpr int kChildren = 4;   // draft children per row
constexpr int kRows = 16;      // most rows a tree holds
constexpr int kChain = 15;     // most lookup tokens

struct Row {
    int token = 0, parent = -1, depth = 0;
    uint32_t anc = 1;
    float q = 1.f, est = 1.f, cap = 1.f;
    bool on_chain = true;
    int draw[kChildren] = {-1, -1, -1, -1};
    float left[kChildren] = {1, 1, 1, 1};
};

// ---------------------------------------------------------------------------------------------------- calibration
// estimate = sigmoid(slope * logit(q) + intercept[position]); refit online by MAP logistic regression on the verified
// outcomes of tree rows whose parent was accepted.
struct Calibration {
    float slope = 0.7f;
    std::array<float, kPos> icpt{0.f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f};
    static constexpr float kSlope0 = 0.7f;
    static constexpr std::array<float, kPos> kIcpt0{0.f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f};
    struct Label { float x; int pos; float cap; bool y; };
    std::vector<Label> ring; size_t head = 0; int since = 0;

    float est(float q, int p) const {
        q = std::clamp(q, 1e-6f, 1.f - 1e-6f);
        return 1.f / (1.f + std::exp(-(slope * std::log(q / (1.f - q)) + icpt[p])));
    }
    void add(float q, int p, float cap, bool y) {
        q = std::clamp(q, 1e-6f, 1.f - 1e-6f);
        Label l{std::log(q / (1.f - q)), p, cap, y};
        if (ring.size() < 4096) ring.push_back(l); else { ring[head] = l; head = (head + 1) % ring.size(); }
        if (++since >= 64) { since = 0; fit(); }
    }
    // Damped Newton on: sum of log-likelihoods (a capped label whose z exceeds logit(cap) counts as the cap's and adds no
    // gradient) - 0.5 * (50 (slope - s0)^2 + 4 sum (icpt - i0)^2).
    void fit() {
        const int P = 1 + kPos;
        auto objective = [&](const std::array<double, 8> &w) {
            double f = -0.5 * 50.0 * (w[0] - kSlope0) * (w[0] - kSlope0);
            for (int p = 0; p < kPos; p++) f -= 0.5 * 4.0 * (w[1 + p] - kIcpt0[p]) * (w[1 + p] - kIcpt0[p]);
            for (auto &l : ring) {
                double z = w[0] * l.x + w[1 + l.pos];
                if (l.cap < 1.f && l.cap > 0.f) z = std::min(z, std::log(l.cap / (1.0 - l.cap)));
                const double pr = 1.0 / (1.0 + std::exp(-z));
                f += l.y ? std::log(std::max(pr, 1e-12)) : std::log(std::max(1.0 - pr, 1e-12));
            }
            return f;
        };
        std::array<double, 8> w{slope, icpt[0], icpt[1], icpt[2], icpt[3], icpt[4], icpt[5], icpt[6]};
        double fw = objective(w);
        for (int it = 0; it < 16; it++) {
            double g[8] = {}, H[8][8] = {};
            g[0] = -50.0 * (w[0] - kSlope0); H[0][0] = -50.0;
            for (int p = 0; p < kPos; p++) { g[1 + p] = -4.0 * (w[1 + p] - kIcpt0[p]); H[1 + p][1 + p] = -4.0; }
            for (auto &l : ring) {
                const double z = w[0] * l.x + w[1 + l.pos];
                if (l.cap < 1.f && l.cap > 0.f && z > std::log(l.cap / (1.0 - l.cap))) continue;
                const double pr = 1.0 / (1.0 + std::exp(-z)), r = (l.y ? 1.0 : 0.0) - pr, v = pr * (1 - pr);
                const int j = 1 + l.pos;
                g[0] += r * l.x; g[j] += r;
                H[0][0] -= v * l.x * l.x; H[0][j] -= v * l.x; H[j][0] -= v * l.x; H[j][j] -= v;
            }
            // solve H d = -g (H negative definite) by Gaussian elimination
            double A[8][9];
            for (int i = 0; i < P; i++) { for (int k = 0; k < P; k++) A[i][k] = -H[i][k]; A[i][P] = g[i]; }
            for (int i = 0; i < P; i++) {
                int piv = i; for (int k = i + 1; k < P; k++) if (std::fabs(A[k][i]) > std::fabs(A[piv][i])) piv = k;
                for (int k = 0; k <= P; k++) std::swap(A[i][k], A[piv][k]);
                if (std::fabs(A[i][i]) < 1e-12) return;
                for (int k = i + 1; k < P; k++) { const double f = A[k][i] / A[i][i]; for (int c = i; c <= P; c++) A[k][c] -= f * A[i][c]; }
            }
            double d[8];
            for (int i = P - 1; i >= 0; i--) { double s = A[i][P]; for (int k = i + 1; k < P; k++) s -= A[i][k] * d[k]; d[i] = s / A[i][i]; }
            double step = 1.0; bool moved = false;
            for (int h = 0; h < 20; h++, step *= 0.5) {
                std::array<double, 8> wn = w; for (int i = 0; i < P; i++) wn[i] += step * d[i];
                const double fn = objective(wn);
                if (fn >= fw) { w = wn; fw = fn; moved = true; break; }
            }
            if (!moved) break;
        }
        slope = (float)w[0]; for (int p = 0; p < kPos; p++) icpt[p] = (float)w[1 + p];
    }
};

// ---------------------------------------------------------------------------------------------------- lookup chain
// The tokens that followed the most recent earlier occurrence of the longest suffix (3..64 tokens) of the sequence.
struct Lookup {
    static constexpr int kMin = 3, kMax = 64;
    std::unordered_map<uint64_t, std::vector<int>> at;   // hash of the 3 tokens ending at i -> those i, ascending
    size_t indexed = 0;
    static uint64_t key(const int *t) { return ((uint64_t)(uint32_t)t[0] * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)t[1] * 0xC2B2AE3D27D4EB4Full) ^ ((uint64_t)(uint32_t)t[2] * 0x165667B19E3779F9ull); }
    void reset() { at.clear(); indexed = 0; }
    // seq: all tokens so far (the last is the anchor). Returns the chain and the match length.
    int propose(const std::vector<int> &seq, int most, std::vector<int> &chain) {
        chain.clear();
        const int n = (int)seq.size();
        // index the 3-grams ending before the last position (the suffix itself is not a match of itself)
        for (int i = std::max<int>(kMin - 1, (int)indexed); i < n - 1; i++) at[key(&seq[i - 2])].push_back(i);
        indexed = std::max<size_t>(indexed, n - 1 >= 2 ? n - 1 : indexed);
        if (n < kMin + 1) return 0;
        auto it = at.find(key(&seq[n - 3]));
        if (it == at.end()) return 0;
        int best_len = 0, best_end = -1;
        const auto &v = it->second;
        int tried = 0;
        for (int k = (int)v.size() - 1; k >= 0 && tried < 64; k--, tried++) {
            const int e = v[k];
            if (e >= n - 1) continue;
            int len = 0;
            while (len < kMax && e - len >= 0 && seq[e - len] == seq[n - 1 - len]) len++;
            if (len > best_len) { best_len = len; best_end = e; if (len >= kMax) break; }
        }
        if (best_len < kMin) return 0;
        for (int j = best_end + 1; j < n && (int)chain.size() < most; j++) chain.push_back(seq[j]);
        return best_len;
    }
};

// [length bucket][depth bucket][agreement: top, candidate, absent, unknown] (Splash's LookupAcceptance::kPrior)
static constexpr float kLookupPrior[6][6][4] = {
    {{0.966f, 0.214f, 0.125f, 0.648f}, {0.973f, 0.307f, 0.232f, 0.709f}, {0.980f, 0.516f, 0.559f, 0.787f}, {0.979f, 0.652f, 0.732f, 0.830f}, {0.973f, 0.569f, 0.551f, 0.856f}, {0.979f, 0.634f, 0.617f, 0.911f}},
    {{0.975f, 0.249f, 0.153f, 0.749f}, {0.980f, 0.349f, 0.276f, 0.798f}, {0.985f, 0.564f, 0.614f, 0.857f}, {0.984f, 0.694f, 0.775f, 0.888f}, {0.980f, 0.616f, 0.607f, 0.906f}, {0.984f, 0.678f, 0.670f, 0.943f}},
    {{0.981f, 0.307f, 0.163f, 0.812f}, {0.985f, 0.419f, 0.292f, 0.851f}, {0.989f, 0.634f, 0.633f, 0.897f}, {0.988f, 0.753f, 0.789f, 0.920f}, {0.985f, 0.682f, 0.626f, 0.933f}, {0.989f, 0.738f, 0.688f, 0.960f}},
    {{0.987f, 0.327f, 0.220f, 0.867f}, {0.990f, 0.441f, 0.374f, 0.896f}, {0.992f, 0.655f, 0.714f, 0.929f}, {0.992f, 0.770f, 0.844f, 0.946f}, {0.990f, 0.702f, 0.708f, 0.955f}, {0.992f, 0.756f, 0.761f, 0.973f}},
    {{0.995f, 0.648f, 0.439f, 0.935f}, {0.996f, 0.750f, 0.624f, 0.950f}, {0.997f, 0.878f, 0.874f, 0.967f}, {0.997f, 0.927f, 0.937f, 0.975f}, {0.996f, 0.899f, 0.871f, 0.979f}, {0.997f, 0.921f, 0.898f, 0.988f}},
    {{0.999f, 0.955f, 0.859f, 0.993f}, {1.000f, 0.972f, 0.928f, 0.995f}, {1.000f, 0.988f, 0.982f, 0.997f}, {1.000f, 0.993f, 0.992f, 0.997f}, {1.000f, 0.990f, 0.981f, 0.998f}, {1.000f, 0.993f, 0.986f, 0.999f}},
};
// Rates learned online: (accepted + 4 prior) / (labels + 4), counts halving every 4096 labels.
struct LookupRates {
    float acc[6][6][4] = {}, lab[6][6][4] = {};
    static int lbucket(int len) { return len <= 3 ? 0 : len < 8 ? 1 : len < 16 ? 2 : len < 32 ? 3 : len < 64 ? 4 : 5; }
    static int dbucket(int d) { return d == 0 ? 0 : d == 1 ? 1 : d < 4 ? 2 : d < 8 ? 3 : d < 16 ? 4 : 5; }
    float rate(int len, int depth, int agree) const {
        const int l = lbucket(len), d = dbucket(depth);
        return (acc[l][d][agree] + 4.f * kLookupPrior[l][d][agree]) / (lab[l][d][agree] + 4.f);
    }
    void add(int len, int depth, int agree, bool y) {
        const float decay = std::pow(0.5f, 1.f / 4096.f);
        for (auto &a : acc) for (auto &b : a) for (auto &c : b) c *= decay;
        for (auto &a : lab) for (auto &b : a) for (auto &c : b) c *= decay;
        const int l = lbucket(len), d = dbucket(depth);
        acc[l][d][agree] += y; lab[l][d][agree] += 1;
        if (agree != 3) { acc[l][d][3] += y; lab[l][d][3] += 1; }
    }
};

// ---------------------------------------------------------------------------------------------------- tree growth
struct Builder {
    // inputs
    const int *cand = nullptr;      // [kPos][kCand], best first
    const float *score = nullptr;   // [kPos][kCand (predecessor)][kCand]; position 0 reads predecessor 0
    const Calibration *cal = nullptr;
    std::vector<int> chain; float rate[kChain][4] = {};   // lookup chain and its rates by depth and agreement
    int deepest = kPos;             // most depth of a row
    // the lattice
    float q[kPos][kCand][kCand];
    int likeliest[kPos][kCand][kChildren];
    std::vector<Row> rows;
    struct Entry { float score; bool from_chain; int parent, pos, index; int order; };
    std::vector<Entry> open;
    int pushes = 0;

    int agreement(int token, int d) const {
        if (d >= kPos) return 3;
        if (token == cand[d * kCand]) return 0;
        for (int i = 1; i < kCand; i++) if (token == cand[d * kCand + i]) return 1;
        return 2;
    }
    float chain_rate(int d) const { return rate[d][agreement(chain[d], d)]; }
    void push(float s, bool fc, int parent, int pos, int index) { open.push_back({s, fc, parent, pos, index, pushes++}); }

    void lattice() {
        for (int p = 0; p < kPos; p++)
            for (int j = 0; j < (p ? kCand : 1); j++) {
                const float *s = score + (p * kCand + j) * kCand;
                float m = s[0]; for (int i = 1; i < kCand; i++) m = std::max(m, s[i]);
                float z = 0; for (int i = 0; i < kCand; i++) z += std::exp(s[i] - m);
                for (int i = 0; i < kCand; i++) q[p][j][i] = std::exp(s[i] - m) / z;
                int idx[kCand]; for (int i = 0; i < kCand; i++) idx[i] = i;
                std::stable_sort(idx, idx + kCand, [&](int a, int b) { return s[a] > s[b]; });
                for (int c = 0; c < kChildren; c++) likeliest[p][j][c] = idx[c];
            }
    }
    void expand(int row, int pos, int pred, float sc, int ctok, float crate) {
        float bound = sc, left = 1.f - crate, reserved = crate;
        for (int c = 0; c < kChildren; c++) {
            const int i = likeliest[pos][pred][c];
            if (!(q[pos][pred][i] > 0.f)) return;
            const bool joins = cand[pos * kCand + i] == ctok;
            const float cap = joins ? left + reserved : left;
            const float own = std::min(cal->est(q[pos][pred][i], pos), cap);
            left = joins ? cap - std::max(own, reserved) : left - own;
            if (joins) reserved = 0.f;
            bound = std::min(bound, sc * own);
            rows[row].draw[c] = i; rows[row].left[c] = cap;
            push(bound, false, row, pos, i);
        }
    }
    float cap_of(int parent, int index) const {
        for (int c = 0; c < kChildren; c++) if (rows[parent].draw[c] == index) return rows[parent].left[c];
        return 1.f;
    }
    // Grows the tree of up to `most` rows from `anchor`.
    void grow(int anchor, int most) {
        lattice();
        rows.assign(1, Row{}); rows[0].token = anchor;
        reset_pred();
        open.clear(); pushes = 0;
        const int chained = (int)chain.size();
        most = std::min({most, kRows, deepest + 1});
        if (deepest > 0) {
            const float r0 = chained ? chain_rate(0) : 0.f;
            expand(0, 0, 0, 1.f, chained ? chain[0] : -1, r0);
            if (chained) push(r0, true, 0, 0, 0);
        }
        while (!open.empty() && (int)rows.size() < most) {
            size_t bi = 0;
            for (size_t k = 1; k < open.size(); k++)
                if (open[k].score > open[bi].score || (open[k].score == open[bi].score && open[k].order < open[bi].order)) bi = k;
            const Entry e = open[bi];
            open.erase(open.begin() + bi);
            const int token = e.from_chain ? chain[e.pos] : cand[e.pos * kCand + e.index];
            int row = 0;
            for (size_t r = 1; r < rows.size(); r++) if (rows[r].parent == e.parent && rows[r].token == token) { row = (int)r; break; }
            if (!row) {
                row = (int)rows.size();
                Row nr;
                nr.token = token; nr.parent = e.parent; nr.depth = e.pos + 1;
                nr.anc = rows[e.parent].anc | (1u << row);
                nr.on_chain = rows[e.parent].on_chain && e.pos < chained && token == chain[e.pos];
                nr.q = e.from_chain ? -1.f : q[e.pos][e.pos ? rows_pred(e.parent) : 0][e.index];
                nr.est = e.score;
                nr.cap = e.from_chain ? 1.f : cap_of(e.parent, e.index);
                rows.push_back(nr);
                pred_index.push_back(e.from_chain ? -1 : e.index);
            } else if (!e.from_chain && rows[row].q < 0.f) {
                rows[row].q = q[e.pos][e.pos ? rows_pred(e.parent) : 0][e.index];
                rows[row].cap = cap_of(e.parent, e.index);
                pred_index[row] = e.index;
            }
            if (e.pos + 1 >= deepest) continue;
            const bool chain_child = rows[row].on_chain && e.pos + 1 < chained;
            if (!e.from_chain && e.pos + 1 < kPos)
                expand(row, e.pos + 1, e.index, e.score, chain_child ? chain[e.pos + 1] : -1, chain_child ? chain_rate(e.pos + 1) : 0.f);
            else if (e.from_chain && e.pos + 1 < chained)
                push(e.score * chain_rate(e.pos + 1), true, row, e.pos + 1, 0);
        }
    }
    // the candidate index a draft row took at its position (its children's predecessor)
    std::vector<int> pred_index{-1};
    int rows_pred(int r) const { return pred_index[r]; }
    void reset_pred() { pred_index.assign(1, -1); }
};

}  // namespace tree
