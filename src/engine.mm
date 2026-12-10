// mynferance: a purpose-built Metal inference engine for Qwen4-35B-A3B (GGUF, arch qwen4exp) on Apple silicon.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "engine.hpp"
#include "tree.hpp"
#include "metal_source.inc"   // build/: the Metal sources (Makefile)
#include "repack.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

using gguf::Tensor;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Buf { id<MTLBuffer> b = nil; uint64_t off = 0; };
static Buf at(const Buf &b, uint64_t bytes) { Buf r = b; r.off += bytes; return r; }
template <typename T> static T *ptr(const Buf &b) { return (T *)((uint8_t *)b.b.contents + b.off); }

// a weight tensor as the GPU sees it
struct WT {
    Buf buf; uint32_t type = 0, K = 0, N = 0; uint64_t row_bytes = 0, mstride = 0;
    bool rp = false;   // repacked into 32-row tiles (repack.hpp)
    Buf rbuf;          // dense weights: a repacked copy for the matrix-unit kernels (2..8 rows), next to the GGUF one
    const Tensor *t = nullptr;
};

struct MVArgs {
    uint32_t K, N; uint64_t row_bytes, w_mstride;
    uint32_t use_idx, x_div, x_mstride, x_bstride, y_mstride, y_bstride, B; float scale;
};
struct GDNArgs { uint32_t B; float eps; uint32_t conv_in, conv_out; };
struct AttnArgs { uint32_t B, pos0; float eps, base; uint32_t n_rot, kv_stride; float scale; uint32_t n_kv_max; };
struct PLEArgs { uint32_t B; float eps; uint32_t st_in, st_out; };
struct MVSArgs {
    uint32_t K, nseg, B, mode; uint64_t row_bytes; float scale; uint32_t x_bstride;
    uint32_t seg_row[5], seg_yoff[4], seg_ystride[4]; uint64_t seg_woff[4];
};
struct GDNRArgs { uint32_t B; float eps; uint32_t conv_in, conv_out, n_rep, commit; };
struct PLERArgs { uint32_t B; float eps; uint32_t st_in, st_out, n_rep, commit; };
struct IdxArgs { uint32_t pos0, B, j0; float eps, base; uint32_t n_rot, top_pools, max_pools, sel_stride; };
struct AttnArgs2 { uint32_t B, pos0; float eps, base; uint32_t n_rot, kv_stride; float scale; uint32_t n_kv_max, sel_stride; };
static constexpr uint32_t SEL_STRIDE = 2048 + 8;
struct HCArgs { uint32_t N; uint64_t row_bytes; float eps; uint32_t B, li_stride; };
struct MoEArgs { uint64_t rb1, ms1, rb2; uint32_t B; };

static const char *tname(uint32_t t) {
    switch (t) {
    case gguf::Q8_0: return "TQ8_0"; case gguf::Q4_K: return "TQ4_K"; case gguf::Q5_K: return "TQ5_K"; case gguf::Q6_K: return "TQ6_K";
    default: throw std::runtime_error("no fused kernel for type " + std::to_string(t));
    }
}
static const char *rname(uint32_t t) {
    switch (t) {
    case gguf::Q8_0: return "RQ8_0"; case gguf::Q4_K: return "RQ4_K"; case gguf::Q5_K: return "RQ5_K"; case gguf::Q6_K: return "RQ6_K";
    default: throw std::runtime_error("no repacked kernel for type " + std::to_string(t));
    }
}
static const char *dname(uint32_t t) {
    switch (t) {
    case gguf::Q8_0: return "DQ8_0"; case gguf::Q4_K: return "DQ4_K"; case gguf::Q5_K: return "DQ5_K"; case gguf::Q6_K: return "DQ6_K";
    case gguf::F32: return "DF32"; case gguf::F16: return "DF16"; case gguf::BF16: return "DBF16";
    default: throw std::runtime_error("no GEMM kernel for type " + std::to_string(t));
    }
}
struct HCMArgs { uint32_t N; uint64_t row_bytes; uint32_t B, kslice, npad; };
struct DArgs { uint32_t n, pos0; float eps; uint32_t mode, win, nv, parts, anchor; };
struct AttnSArgs { uint32_t B, pos0, kv_stride, sel_stride, nsplit, sparse; float scale; };
struct MMArgs { uint32_t K, N, B, x_stride, y_stride, gather, x_div, pad; uint64_t row_bytes, mstride; float scale; };
static int nbi_of(int B) { return B <= 1 ? 1 : B <= 2 ? 2 : B <= 4 ? 4 : 8; }

struct Layer {
    bool recr = false, ple = false, rp = false;   // rp: experts repacked
    WT hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
    // gdn
    WT qkvz, ba, conv1d, dt, A, ssm_norm, ssm_out;
    // attn
    WT wq, wk, wv, wo, q_norm, k_norm;
    WT idx_k, idx_q, idx_kn, idx_qn;   // QSA indexer
    Buf kraw, kpool;                   // indexer caches: raw keys per cell, pooled keys per block of 4
    // moe
    WT router, gate_exps, up_exps, down_exps, sh_gate_inp, sh_gate, sh_up, sh_down;
    // ple
    WT ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;
};

struct Engine::Impl {
    gguf::Reader R;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso;
    std::vector<id<MTLBuffer>> wbufs;   // one per mmapped shard used on the GPU
    double pso_time = 0;
    bool own_dense = false;             // W() copies non-expert tensors (repacked experts) into `dense`
    Buf dense; uint64_t dense_used = 0; std::map<std::string, uint64_t> dense_at;
    id<MTLSharedEvent> ev;
    uint64_t ev_val = 0;

    // hparams
    int n_layer = 40, n_embd = 2048, hc = 4, n_vocab = 0;
    float eps = 1e-6f, rope_base = 1e7f; int n_rot = 64;
    int ple_layer = 1;
    std::vector<uint64_t> ple_mult, ple_off, ple_voc; int64_t ple_eos = 248044;
    int max_ctx = 2048, max_b = 8, max_pb = 2048, moe_pp_max = getenv("MYNF_PPMAX") ? atoi(getenv("MYNF_PPMAX")) : 4;   // max_pb: prefill chunk (GEMM path for B > 8)
    const Tensor *ple_table = nullptr;

    std::vector<Layer> L;
    // MTP (nextn) block
    bool has_mtp = false; int draft = 0;
    WT draft_head;   // the first draft_vocab rows of output.weight
    Layer M; WT m_eh, m_enorm, m_hnorm, m_hh_norm, m_hh_down, m_hh_up;
    Buf knew, qidx, qscore, qsel, qnsel;
    int qsa_top = 512, qsa_from = 2051;   // QSA: blocks kept per query; first position that needs selection
    Buf Kc_m, Vc_m, hbuf, gbuf, Xm, mtok, dtok, vamax, dprob, apart;
    WT tok_embd, out_hc_norm, out_hc_down, out_hc_up, output;

    // activations
    Buf tok, tok_ring, ple_emb, res, xn, li, lo, gate, cur, qkvz, ba, gdn_o, out, qf, kf, vf, qrot, attn_o,
        logits_r, ids, wts, sgate, xh, Hg, G, U, H, Gs, Us, Hs, D, Ds, ple_key, ple_val, ple_nrm, logits, amax_part, rs, H9;
    id<MTLBuffer> arena = nil; uint64_t arena_used = 0;
    std::vector<id<MTLBuffer>> owned;   // every buffer the engine allocates: one residency set holds them (make_resident)
    id<MTLResidencySet> resid = nil;
    bool fused = true, mma = true, xmoe = true; int fmask = 15, mma_nsg = getenv("NSG") ? atoi(getenv("NSG")) : 8, mma_nsg_d = getenv("NSGD") ? atoi(getenv("NSGD")) : 4, mma_nt = getenv("NT") ? atoi(getenv("NT")) : 2, mma_ntd = getenv("NTD") ? atoi(getenv("NTD")) : 4;
    static constexpr int RING = 8;
    // state
    std::vector<Buf> S, conv, Kc, Vc, rp;
    Buf ple_st, ple_rp, grp;
    // DFlash context capture: for target id t, the attention-input mix of layer t + 1, as rows [B][ncap][2048]
    int cap_slot[64]; int ncap = 0; Buf capbuf;
    int n_rep = 0, n_rep_next = 0;   // tokens of the previous forward still to be committed (replayed) by the next
    // the verify step's token tree and the previous step's accepted rows (see TreeArgs in kernels.metal)
    struct TreeArgs { uint32_t chain, pad[3]; uint32_t rep[16], anc[16], dep[16]; };
    TreeArgs targs = ident_tree();
    static TreeArgs ident_tree() { TreeArgs t{}; t.chain = 1; for (int i = 0; i < 16; i++) { t.rep[i] = i; t.anc[i] = (2u << i) - 1; t.dep[i] = i; } return t; }
    int pool_dirty = 1 << 30;   // first position whose QSA pool a tree step computed from rows off the accepted path
    int par = 0;          // ping-pong parity for conv / PLE histories (of the next step to encode)
    int n_past = 0;       // tokens already in the cache
    double enc_time = 0; int n_enc = 0;
    std::vector<int> history;

    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;

    // activations live in one arena so a multi-segment matvec can address several of them from one base pointer
    Buf act(size_t bytes) {
        Buf b; b.b = arena; b.off = arena_used;
        arena_used += (std::max<size_t>(bytes, 16) + 255) / 256 * 256;
        if (arena_used > arena.length) throw std::runtime_error("activation arena too small");
        return b;
    }
    Buf alloc(size_t bytes) {
        Buf b; b.b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        if (!b.b) throw std::runtime_error("alloc: out of memory");
        owned.push_back(b.b);
        memset(b.b.contents, 0, b.b.length);
        return b;
    }
    static bool is_expert(const std::string &name) {   // the tensors repack.hpp repacks
        static const char *exps[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                                     "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
        for (const char *e : exps)
            if (name.size() >= strlen(e) && name.compare(name.size() - strlen(e), strlen(e), e) == 0) return true;
        return false;
    }
    WT W(const std::string &name) {
        const Tensor &t = R.t(name);
        WT w; w.t = &t; w.buf.b = wbufs[t.file]; w.buf.off = t.offset; w.type = t.type;
        w.K = (uint32_t)t.ne[0]; w.N = (uint32_t)t.ne[1]; w.row_bytes = t.row_bytes(); w.mstride = w.row_bytes * t.ne[1];
        // with repacked experts the GPU must not use the shard buffers (they would pin the whole files): the experts are
        // repacked from them, every other tensor gets a copy of its own
        if (own_dense && !is_expert(name)) {   // one arena, so tensors a dispatch reads together share a buffer (mvs)
            auto it = dense_at.find(name);
            if (it == dense_at.end()) {
                if (dense_used + t.nbytes > dense.b.length) throw std::runtime_error("dense arena full at " + name);
                memcpy((uint8_t *)dense.b.contents + dense_used, ptr<uint8_t>(w.buf), t.nbytes);
                it = dense_at.emplace(name, dense_used).first;
                dense_used += (t.nbytes + 255) / 256 * 256;
            }
            w.buf = at(dense, it->second);
        }
        return w;
    }
    id<MTLComputePipelineState> P(const std::string &name) {
        auto it = pso.find(name);
        if (it != pso.end()) return it->second;
        NSError *e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (!f) throw std::runtime_error("missing kernel " + name);
        const double tc = now_s();
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
        pso_time += now_s() - tc;
        if (getenv("MYNF_PSOLOG")) fprintf(stderr, "pso %s %.0f ms\n", name.c_str(), (now_s() - tc) * 1e3);
        if (!p) throw std::runtime_error("pipeline " + name + ": " + e.localizedDescription.UTF8String);
        pso[name] = p;
        return p;
    }

    // ------------------------------------------------------------------ profiling (ablation by category)
    const char *cur_cat = "other";
    std::set<std::string> skip;
    std::string only;
    std::map<std::string, int> counts;

    // ------------------------------------------------------------------ encoding helpers
    void set(int i, const Buf &b) { [enc setBuffer:b.b offset:b.off atIndex:i]; }
    void setb(int i, const void *p, size_t n) { [enc setBytes:p length:n atIndex:i]; }
    void dispatch(id<MTLComputePipelineState> p, MTLSize grid, MTLSize tg) {
        counts[cur_cat]++;
        if (!skip.empty() && skip.count(cur_cat)) return;
        if (!only.empty() && only != cur_cat) return;
        [enc setComputePipelineState:p];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        if (conc == 1) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    int conc = getenv("MYNF_CONC") ? atoi(getenv("MYNF_CONC")) : 0;   // experiment: 1 = concurrent + barrier per dispatch, 2 = no barriers (wrong results)
    void dispatch(const char *k, MTLSize grid, MTLSize tg) { dispatch(P(k), grid, tg); }

    id<MTLComputePipelineState> mv_pso[32][4];
    int mv_rows[32], mv_nsg[32];
    void init_mv() {
        const struct { uint32_t t; const char *n; int rows, nsg; } tab[] = {
            {gguf::Q8_0, "mv_q8_0", 8, 4}, {gguf::Q4_K, "mv_q4_K", 4, 2}, {gguf::Q5_K, "mv_q5_K", 2, 2},
            {gguf::Q6_K, "mv_q6_K", 4, 2}, {gguf::F32, "mv_f32", 8, 4}, {gguf::BF16, "mv_bf16", 8, 4}};
        for (auto &e : tab) {
            const int nbs[4] = {1, 2, 4, 8};
            for (int i = 0; i < 4; i++) mv_pso[e.t][i] = P(std::string(e.n) + "_" + std::to_string(nbs[i]));
            mv_rows[e.t] = e.rows; mv_nsg[e.t] = e.nsg;
        }
    }

    // y = W x for B columns (dense) or M indexed matrices (MoE)
    void mv(const WT &w, const Buf &x, const Buf &y, int B, float scale = 1.0f,
            int M = 1, const Buf *idx = nullptr, int x_div = 1, int x_mstride = 0, int y_mstride = 0) {
        MVArgs a{};
        a.K = w.K; a.N = w.N; a.row_bytes = w.row_bytes; a.w_mstride = w.mstride;
        a.use_idx = idx ? 1 : 0; a.x_div = x_div; a.x_mstride = x_mstride; a.y_mstride = y_mstride;
        a.x_bstride = a.K; a.y_bstride = a.N; a.B = B; a.scale = scale;
        if (B > 8) {
            if (idx) throw std::runtime_error("mv: indexed B > 8");
            mm(w, x, w.K, y, w.N, B, scale);
            return;
        }
        if (w.rp) throw std::runtime_error("mv: repacked weight below 9 rows");
        const int nbi = B <= 1 ? 0 : B <= 2 ? 1 : B <= 4 ? 2 : 3;
        setb(0, &a, sizeof(a)); set(1, w.buf); set(2, x); set(3, y);
        set(4, idx ? *idx : x);
        dispatch(mv_pso[w.type][nbi], MTLSizeMake((a.N + mv_rows[w.type] - 1) / mv_rows[w.type], 1, M), MTLSizeMake(32 * mv_nsg[w.type], 1, 1));
    }

    // GEMM for B > 8 columns: y[col * ys + row] = scale * W[row] . x[col * xs]. With g (expert groups from k_moe_group2) the
    // columns of expert e are its routed pairs; w2 makes it the fused gate/up (silu(g) * u).
    void mm(const WT &w, const Buf &x, uint32_t xs, const Buf &y, uint32_t ys, int B, float scale = 1.0f,
            const WT *w2 = nullptr, const Buf *g = nullptr, uint32_t x_div = 1) {
        MMArgs a{w.K, w.N, (uint32_t)B, xs, ys, g ? 1u : 0u, x_div, 0, w.row_bytes, w.mstride, scale};
        if (w.K % 32) throw std::runtime_error("mm: K % 32");
        if (w2 && (w2->type != w.type || w2->row_bytes != w.row_bytes)) throw std::runtime_error("mm: gate/up mismatch");
        setb(0, &a, sizeof(a)); set(1, w.buf); set(2, w2 ? w2->buf : w.buf); set(3, x); set(4, y); set(5, g ? *g : x);
        dispatch(((w2 ? "k_mmgu_" : "k_mm_") + std::string(w.rp ? rname(w.type) : dname(w.type))).c_str(),
                 MTLSizeMake((w.N + 63) / 64, (B + 31) / 32, g ? 256 : 1), MTLSizeMake(128, 1, 1));
    }

    // hyper-connection pre-mix: res -> cur (and li = [lo | inject] scaled by 1/hc)
    void hc_mix(const WT &wn, const WT &wdi, const WT &wup, const Buf &res_in, const Buf &cur_out, int B) {
        cur_cat = "hc_elem";
        set(0, res_in); set(1, wn.buf); set(2, xn); setb(3, &eps, 4);
        dispatch("k_hc_norm", MTLSizeMake(4, B, 1), MTLSizeMake(256, 1, 1));
        cur_cat = "hc_mv";
        mv(wdi, xn, li, B, 0.25f);
        cur_cat = "hc_elem";
        const uint32_t li_stride = wdi.N;
        set(0, li); set(1, lo); setb(2, &li_stride, 4);
        dispatch("k_silu_lo", MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        cur_cat = "hc_mv";
        mv(wup, lo, gate, B);
        cur_cat = "hc_elem";
        set(0, xn); set(1, gate); set(2, cur_out);
        dispatch("k_hc_mix", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
    }
    // output-head projection; several columns go through the simdgroup-matrix kernel (y must be in the arena)
    void head_mv(const WT &w, const Buf &x, const Buf &y, int B) {
        if (B <= 8 && (w.rp || (B > 1 && mma)) && w.N % 32 == 0 && y.b == arena) mvs({{&w, y, w.N}}, x, B, 0);
        else mv(w, x, y, B);
    }
    void hc_combine(const Buf &o, int B, uint32_t li_stride) {
        cur_cat = "hc_elem";
        set(0, res); set(1, o); set(2, li); setb(3, &li_stride, 4);
        dispatch("k_hc_combine", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
    }

    // ---- fused paths
    struct Seg { const WT *w; Buf y; uint32_t ystride; };
    // mode 0: y_seg = W_seg x * scale; mode 1: res += (W x) * 2 sigmoid(inject)  (single segment)
    void mvs(std::initializer_list<Seg> segs, const Buf &x, int B, int mode, float scale = 1.0f) {
        if (B > 8) {
            for (auto &sg : segs) mm(*sg.w, x, sg.w->K, sg.y, mode == 0 ? sg.ystride : sg.w->N, B, scale);
            if (mode == 1) hc_combine(segs.begin()->y, B, 260);
            return;
        }
        MVSArgs a{};
        const WT &w0 = *segs.begin()->w;
        a.K = w0.K; a.B = B; a.mode = mode; a.row_bytes = w0.row_bytes; a.scale = scale; a.x_bstride = w0.K;
        uint32_t rows = 0; int i = 0;
        for (auto &sg : segs) {
            if (sg.w->type != w0.type || sg.w->K != w0.K || sg.w->buf.b != w0.buf.b) throw std::runtime_error("mvs: segment mismatch");
            a.seg_row[i] = rows; rows += sg.w->N;
            a.seg_woff[i] = sg.w->buf.off;
            a.seg_yoff[i] = mode == 0 ? (uint32_t)(sg.y.off / 4) : 0;
            a.seg_ystride[i] = sg.ystride;
            i++;
        }
        a.nseg = i; a.seg_row[i] = rows;
        const int nsub = 1, nsg = 4, rpt = 2 * nsub * nsg;
        setb(0, &a, sizeof(a));
        [enc setBuffer:w0.buf.b offset:0 atIndex:1];
        set(2, x);
        [enc setBuffer:arena offset:0 atIndex:3];
        set(4, res); set(5, li);
        bool rpk = (B > 1 || w0.rp) && w0.rbuf.b;
        for (auto &sg : segs) rpk = rpk && sg.w->rbuf.b == w0.rbuf.b && sg.w->rp == w0.rp;
        if (!rpk && w0.rp) throw std::runtime_error("mvs: repacked segments in more than one buffer");
        if (rpk) {   // matrix units over the repacked copy (moe_mpp.metal)
            for (int j = 0; j < i; j++) a.seg_woff[j] = (segs.begin() + j)->w->rbuf.off;
            const int ks = std::min<int>(dks, w0.K / 256);
            const uint32_t K = w0.K;   // the left operand in half
            set(0, x); set(1, xd); setb(2, &K, 4);
            dispatch("k_tohalf", MTLSizeMake(K / 256, B, 1), MTLSizeMake(256, 1, 1));
            setb(0, &a, sizeof(a));
            [enc setBuffer:w0.rbuf.b offset:0 atIndex:1];
            set(2, xd);
            dispatch((std::string("k_rmvs_") + rname(w0.type) + "_" + std::to_string(ks)).c_str(), MTLSizeMake(rows / 32, 1, 1), MTLSizeMake(32 * ks, 1, 1));
            return;
        }
        if (B > 1 && mma) {
            const std::string k = std::string("k_mma_mvs_D") + (tname(w0.type) + 1);
            dispatch(k.c_str(), MTLSizeMake(rows / 32, 1, 1), MTLSizeMake(32 * 4, 1, 1));
            return;
        }
        const std::string k = std::string("k_mvs_") + tname(w0.type) + "_" + std::to_string(nsub) + "_" + std::to_string(nbi_of(B));
        dispatch(k.c_str(), MTLSizeMake((rows + rpt - 1) / rpt, 1, 1), MTLSizeMake(32 * nsg, 1, 1));
    }
    Buf xd;   // half copy of a matrix-unit matvec's input (k_tohalf)
    int dks = getenv("MYNF_DKS") ? atoi(getenv("MYNF_DKS")) : 4;   // K splits of the dense matrix-unit matvec
    int hc_mma_min = getenv("MYNF_HCMMA") ? atoi(getenv("MYNF_HCMMA")) : 5;   // columns from which the hyper-connection mix uses MMA
    Buf hc_part;
    void hc_mix_f(const WT &wn, const WT &wdi, const WT &wup, const Buf &res_in, const Buf &cur_out, int B) {
        if (B > 8 || wdi.type != gguf::Q8_0 || wup.type != gguf::Q8_0) { hc_mix(wn, wdi, wup, res_in, cur_out, B); return; }
        if (B >= hc_mma_min && mma && wdi.N == 260 && wdi.K == 8192 && wup.K == 256) {
            cur_cat = "hc_elem";
            set(0, res_in); set(1, wn.buf); set(2, xn); setb(3, &eps, 4);
            dispatch("k_hc_norm", MTLSizeMake(4, B, 1), MTLSizeMake(256, 1, 1));
            cur_cat = "hc_mv";
            HCMArgs ha{wdi.N, wdi.row_bytes, (uint32_t)B, 1024, 264};
            setb(0, &ha, sizeof(ha)); set(1, wdi.buf); set(2, xn); set(3, hc_part);
            dispatch("k_hc_pre_mma", MTLSizeMake((wdi.N + 7) / 8, 8192 / 1024, 1), MTLSizeMake(128, 1, 1));
            const uint32_t kn[2] = {8, 264};
            set(0, hc_part); set(1, li); set(2, lo); setb(3, kn, 8);
            dispatch("k_hc_red", MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            mvs({{&wup, gate, 8192}}, lo, B, 0);
            cur_cat = "hc_elem";
            set(0, xn); set(1, gate); set(2, cur_out);
            dispatch("k_hc_mix", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
            return;
        }
        cur_cat = "hc_mv";
        const std::string nb = std::to_string(nbi_of(B));
        HCArgs a{wdi.N, wdi.row_bytes, eps, (uint32_t)B, wdi.N};
        setb(0, &a, sizeof(a)); set(1, wdi.buf); set(2, res_in); set(3, wn.buf); set(4, li); set(5, rs);
        dispatch(("k_hc_pre_" + nb).c_str(), MTLSizeMake(wdi.N / 4, 1, 1), MTLSizeMake(256, 1, 1));
        HCArgs b{wup.N, wup.row_bytes, eps, (uint32_t)B, wdi.N};
        setb(0, &b, sizeof(b)); set(1, wup.buf); set(2, res_in); set(3, wn.buf); set(4, li); set(5, rs); set(6, cur_out);
        dispatch(("k_hc_post_" + nb).c_str(), MTLSizeMake(n_embd / 8, 1, 1), MTLSizeMake(128, 1, 1));
    }
    void layer_gdn_f(int il, int B, int p) {
        const Layer &l = L[il];
        cur_cat = "gdn_mv";
        mvs({{&l.qkvz, qkvz, 12288}, {&l.ba, ba, 64}}, cur, B, 0);
        cur_cat = "gdn_core";
        GDNRArgs a{(uint32_t)B, eps, (uint32_t)p, (uint32_t)(p ^ 1), (uint32_t)n_rep, B > 8 ? 1u : 0u};
        setb(0, &a, sizeof(a)); set(1, qkvz); set(2, ba); set(3, conv[il]); set(4, S[il]);
        set(5, l.conv1d.buf); set(6, l.dt.buf); set(7, l.A.buf); set(8, l.ssm_norm.buf); set(9, gdn_o);
        set(10, at(rp[il], (uint64_t)p * 8 * 8256 * 4)); set(11, at(rp[il], (uint64_t)(p ^ 1) * 8 * 8256 * 4));
        setb(12, &targs, sizeof(targs));
        dispatch(targs.chain ? "k_gdn3" : "k_gdn3t", MTLSizeMake(32, 1, 1), MTLSizeMake(1024, 1, 1));
        cur_cat = "gdn_mv";
        mvs({{&l.ssm_out, out, 0}}, gdn_o, B, 1);
    }
    void layer_attn_f(int il, int B, int pos0) { layer_attn_f(L[il], Kc[il], Vc[il], B, pos0, false); }
    void layer_attn_f(const Layer &l, const Buf &kc, const Buf &vc, int B, int pos0, bool kv_only) {
        cur_cat = "attn_mv";
        mvs({{&l.wq, qf, 8192}, {&l.wk, kf, 512}, {&l.wv, vf, 512}}, cur, B, 0);
        cur_cat = "attn_core";
        AttnArgs a{(uint32_t)B, (uint32_t)pos0, eps, rope_base, (uint32_t)n_rot, 512, 1.0f / 16.0f, (uint32_t)max_ctx};
        setb(0, &a, sizeof(a)); set(1, qf); set(2, kf); set(3, vf); set(4, l.q_norm.buf); set(5, l.k_norm.buf);
        set(6, qrot); set(7, kc); set(8, vc); setb(9, &targs, sizeof(targs));
        dispatch("k_attn_prep", MTLSizeMake(20, B, 1), MTLSizeMake(256, 1, 1));
        bool sparse = false;
        if (l.idx_k.t) {
            const uint32_t max_pools = max_ctx / 4;
            IdxArgs ia{(uint32_t)pos0, (uint32_t)B, 0, eps, rope_base, (uint32_t)n_rot, (uint32_t)qsa_top, max_pools, SEL_STRIDE};
            mv(l.idx_k, cur, knew, B);
            setb(0, &ia, sizeof(ia)); set(1, knew); set(2, l.kraw);
            dispatch("k_idx_store", MTLSizeMake(B, 1, 1), MTLSizeMake(128, 1, 1));
            const int j0 = std::min(pos0, pool_dirty) / 4, j1 = (pos0 + B) / 4;
            if (j1 > j0) {
                ia.j0 = j0;
                setb(0, &ia, sizeof(ia)); set(1, l.kraw); set(2, l.idx_kn.buf); set(3, l.kpool);
                dispatch("k_idx_pool", MTLSizeMake(j1 - j0, 1, 1), MTLSizeMake(128, 1, 1));
            }
            if (!kv_only && pos0 + B - 1 >= qsa_from) {
                sparse = true;
                cur_cat = "attn_qsa";
                mv(l.idx_q, cur, qidx, B);
                setb(0, &ia, sizeof(ia)); set(1, qidx); set(2, l.idx_qn.buf); set(3, l.kpool); set(4, qscore); set(5, qsel); set(6, qnsel);
                dispatch("k_qsa_sel", MTLSizeMake(B, 1, 1), MTLSizeMake(1024, 1, 1));
            }
        }
        if (kv_only) return;
        cur_cat = "attn_core";
        if (B <= 8 && !getenv("MYNF_OLDATTN")) {   // decode / verify: split the visible cells across threadgroups
            const int nmax = sparse ? SEL_STRIDE : pos0 + B;
            const uint32_t nsplit = (uint32_t)std::min(64, std::max(1, (nmax + 63) / 64));
            AttnSArgs sa{(uint32_t)B, (uint32_t)pos0, 512, SEL_STRIDE, nsplit, sparse ? 1u : 0u, 1.0f / 16.0f};
            setb(0, &sa, sizeof(sa)); set(1, qrot); set(2, kc); set(3, vc); set(4, qsel); set(5, qnsel); set(6, apart);
            setb(7, &targs, sizeof(targs));
            dispatch("k_attn_split", MTLSizeMake(2, nsplit, B), MTLSizeMake(256, 1, 1));
            setb(0, &sa, sizeof(sa)); set(1, apart); set(2, qf); set(3, attn_o);
            dispatch("k_attn_comb", MTLSizeMake(16, B, 1), MTLSizeMake(32, 1, 1));
        } else if (sparse) {
            AttnArgs2 a2{(uint32_t)B, (uint32_t)pos0, eps, rope_base, (uint32_t)n_rot, 512, 1.0f / 16.0f, (uint32_t)max_ctx, SEL_STRIDE};
            setb(0, &a2, sizeof(a2)); set(1, qrot); set(2, kc); set(3, vc); set(4, qf); set(5, attn_o); set(6, qsel); set(7, qnsel);
            dispatch("k_attn_sel", MTLSizeMake(16, B, 1), MTLSizeMake(256, 1, 1));
        } else {
            setb(0, &a, sizeof(a)); set(1, qrot); set(2, kc); set(3, vc); set(4, qf); set(5, attn_o);
            dispatch("k_attn", MTLSizeMake(16, B, 1), MTLSizeMake(256, 1, 1));
        }
        cur_cat = "attn_mv";
        mvs({{&l.wo, out, 0}}, attn_o, B, 1);
    }
    void layer_moe_f(int il, int B) { layer_moe_f(L[il], B); }
    void layer_moe_f(const Layer &l, int B) {
        cur_cat = "moe_route";
        const uint32_t Bu = B;
        if (B > 8) mm(l.router, cur, n_embd, logits_r, 256, B);
        else {
            set(0, l.router.buf); set(1, cur); set(2, logits_r); setb(3, &Bu, 4);
            dispatch("k_router", MTLSizeMake(64, B, 1), MTLSizeMake(256, 1, 1));
        }
        set(0, logits_r); set(1, cur); set(2, l.sh_gate_inp.buf); set(3, ids); set(4, wts); set(5, sgate); set(6, xh);
        dispatch("k_moe_route", MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        cur_cat = "moe_exp";
        const std::string tg = tname(l.gate_exps.type), tsg = tname(l.sh_gate.type), td = tname(l.down_exps.type), tsd = tname(l.sh_down.type);
        MoEArgs ga{l.gate_exps.row_bytes, l.gate_exps.mstride, l.sh_gate.row_bytes, (uint32_t)B};
        MoEArgs da{l.down_exps.row_bytes, l.down_exps.mstride, l.sh_down.row_bytes, (uint32_t)B};
        if (l.rp && B <= 8) {   // repacked experts: grouped matrix-unit kernels (moe_mpp.metal) at every width up to 8
            cur_cat = "moe_elem";
            if (const char *fx = getenv("MYNF_GRPFIX")) {
                int *g = ptr<int>(grp), t = 0, k[16] = {}; const int ng = (int)strlen(fx);
                g[0] = ng;
                for (int u = 0; u < ng; u++) {
                    g[1 + u] = (u * 37 + 5) % 256; g[65 + u] = fx[u] - '0';
                    for (int c = 0; c < fx[u] - '0'; c++) { const int tk = t++ % B; g[129 + u * 8 + c] = tk * 8 + (k[tk]++ % 8); }
                }
            } else {
                set(0, ids); set(1, grp); setb(2, &Bu, 4);
                dispatch("k_moe_group", MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
            }
            cur_cat = "moe_exp";
            const int yks = getenv("MYNF_YKS") ? atoi(getenv("MYNF_YKS")) : 2;
            setb(0, &ga, sizeof(ga)); set(1, l.gate_exps.buf); set(2, l.up_exps.buf); set(3, l.sh_gate.buf); set(4, l.sh_up.buf);
            set(5, xh); set(6, grp); set(7, Hg);
            dispatch((std::string("k_rgu_") + (tname(l.gate_exps.type) + 1) + "_" + (tname(l.sh_gate.type) + 1) + "_" + std::to_string(yks)).c_str(),
                     MTLSizeMake(512 / 32, 8 * B + 1, 1), MTLSizeMake(64 * yks, 1, 1));
            cur_cat = "moe_shared";
            setb(0, &da, sizeof(da)); set(1, l.down_exps.buf); set(2, l.sh_down.buf); set(3, Hg); set(4, grp); set(5, D); set(6, Ds);
            dispatch((std::string("k_rdown_") + (tname(l.down_exps.type) + 1) + "_" + (tname(l.sh_down.type) + 1)).c_str(),
                     MTLSizeMake(2048 / 32, 8 * B + 1, 1), MTLSizeMake(32, 1, 1));
            cur_cat = "moe_elem";
            const uint32_t li_stride = 260;
            set(0, D); set(1, Ds); set(2, wts); set(3, sgate); set(4, res); set(5, li); setb(6, &li_stride, 4);
            dispatch("k_moe_combine", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
            return;
        }
        if (B <= moe_pp_max) {   // per token, no grouping: experts shared between tokens are re-read from cache
            setb(0, &ga, sizeof(ga)); set(1, l.gate_exps.buf); set(2, l.up_exps.buf); set(3, l.sh_gate.buf); set(4, l.sh_up.buf);
            set(5, cur); set(6, ids); set(7, H9);
            dispatch(("k_moe_gu_" + tg + "_" + tsg).c_str(), MTLSizeMake(512 / 8, 9, B), MTLSizeMake(64, 1, 1));
            cur_cat = "moe_shared";
            setb(0, &da, sizeof(da)); set(1, l.down_exps.buf); set(2, l.sh_down.buf); set(3, H9); set(4, ids); set(5, wts);
            set(6, sgate); set(7, res); set(8, li);
            dispatch(("k_moe_down2_" + td + "_" + tsd).c_str(), MTLSizeMake(2048 / 4, B, 1), MTLSizeMake(288, 1, 1));
            return;
        }
        if (B > 8) {
            cur_cat = "moe_elem";
            set(0, ids); set(1, grp); setb(2, &Bu, 4);
            dispatch("k_moe_group2", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            cur_cat = "moe_exp";
            mm(l.gate_exps, cur, n_embd, H, 512, B, 1.0f, &l.up_exps, &grp, 8);
            mm(l.down_exps, H, 512, D, n_embd, B, 1.0f, nullptr, &grp, 1);
            cur_cat = "moe_shared";
            mm(l.sh_gate, cur, n_embd, Hs, 512, B, 1.0f, &l.sh_up);
            mm(l.sh_down, Hs, 512, Ds, n_embd, B);
            cur_cat = "moe_elem";
            const uint32_t li_stride = 260;
            set(0, D); set(1, Ds); set(2, wts); set(3, sgate); set(4, res); set(5, li); setb(6, &li_stride, 4);
            dispatch("k_moe_combine", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
            return;
        }
        const std::string nb = std::to_string(nbi_of(B));
        cur_cat = "moe_elem";
        if (const char *fx = getenv("MYNF_GRPFIX")) {   // benchmark: a fixed expert grouping (counts per group), the same every layer
            int *g = ptr<int>(grp), t = 0, k[16] = {}; const int ng = (int)strlen(fx);
            g[0] = ng;
            for (int u = 0; u < ng; u++) {
                g[1 + u] = (u * 37 + 5) % 256; g[65 + u] = fx[u] - '0';
                for (int c = 0; c < fx[u] - '0'; c++) { const int tk = t++ % B; g[129 + u * 8 + c] = tk * 8 + (k[tk]++ % 8); }
            }
        } else {
        set(0, ids); set(1, grp); setb(2, &Bu, 4);
        dispatch("k_moe_group", MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
        }
        cur_cat = "moe_exp";
        setb(0, &ga, sizeof(ga)); set(1, l.gate_exps.buf); set(2, l.up_exps.buf); set(3, l.sh_gate.buf); set(4, l.sh_up.buf);
        set(5, cur); set(6, grp); set(7, H9);
        if (xmoe) {
            set(5, xh); set(7, Hg);
            const std::string sfx = std::string("_") + (tname(l.gate_exps.type) + 1) + "_" + (tname(l.sh_gate.type) + 1) + "_8";
            const int yks = getenv("MYNF_YKS") ? atoi(getenv("MYNF_YKS")) : 2;
            dispatch(("k_ygu" + sfx.substr(0, sfx.size() - 2) + "_" + std::to_string(yks)).c_str(), MTLSizeMake(512 / 32, 8 * B + 1, 1), MTLSizeMake(64 * yks, 1, 1));
            cur_cat = "moe_shared";
            setb(0, &da, sizeof(da)); set(1, l.down_exps.buf); set(2, l.sh_down.buf); set(3, Hg); set(4, grp); set(5, D); set(6, Ds);
            const std::string sfd = std::string("_") + (tname(l.down_exps.type) + 1) + "_" + (tname(l.sh_down.type) + 1) + "_8";
            dispatch(("k_ydown" + sfd.substr(0, sfd.size() - 2)).c_str(), MTLSizeMake(2048 / 32, 8 * B + 1, 1), MTLSizeMake(32, 1, 1));
        } else if (mma) {
            dispatch(("k_mma_gu_D" + tg.substr(1) + "_D" + tsg.substr(1) + "_" + std::to_string(mma_nt)).c_str(), MTLSizeMake(512 / (8 * mma_nt), 8 * B + 1, 1), MTLSizeMake(32 * mma_nsg, 1, 1));
            cur_cat = "moe_shared";
            setb(0, &da, sizeof(da)); set(1, l.down_exps.buf); set(2, l.sh_down.buf); set(3, H9); set(4, grp); set(5, D); set(6, Ds);
            dispatch(("k_mma_down_D" + td.substr(1) + "_D" + tsd.substr(1) + "_" + std::to_string(mma_ntd)).c_str(), MTLSizeMake(2048 / (8 * mma_ntd), 8 * B + 1, 1), MTLSizeMake(32 * mma_nsg_d, 1, 1));
        } else {
        dispatch(("k_moe_gu_g_" + tg + "_" + tsg + "_" + nb).c_str(), MTLSizeMake(512 / (B > 2 ? 2 : B > 1 ? 4 : 8), 8 * B + 1, 1), MTLSizeMake(64, 1, 1));
        cur_cat = "moe_shared";
        setb(0, &da, sizeof(da)); set(1, l.down_exps.buf); set(2, l.sh_down.buf); set(3, H9); set(4, grp); set(5, D); set(6, Ds);
        dispatch(("k_moe_down_g_" + td + "_" + tsd + "_" + nb).c_str(), MTLSizeMake(2048 / (B > 1 ? 4 : 8), 8 * B + 1, 1), MTLSizeMake(64, 1, 1));
        }
        cur_cat = "moe_elem";
        const uint32_t li_stride = 260;
        set(0, D); set(1, Ds); set(2, wts); set(3, sgate); set(4, res); set(5, li); setb(6, &li_stride, 4);
        dispatch("k_moe_combine", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
    }

    void layer_gdn(int il, int B, int p) {
        const Layer &l = L[il];
        cur_cat = "gdn_mv";
        mv(l.qkvz, cur, qkvz, B);
        mv(l.ba, cur, ba, B);
        cur_cat = "gdn_core";
        GDNArgs a{(uint32_t)B, eps, (uint32_t)p, (uint32_t)(p ^ 1)};
        setb(0, &a, sizeof(a)); set(1, qkvz); set(2, ba); set(3, conv[il]); set(4, S[il]);
        set(5, l.conv1d.buf); set(6, l.dt.buf); set(7, l.A.buf); set(8, l.ssm_norm.buf); set(9, gdn_o);
        dispatch("k_gdn", MTLSizeMake(32, 1, 1), MTLSizeMake(128, 1, 1));
        cur_cat = "gdn_mv";
        mv(l.ssm_out, gdn_o, out, B);
    }

    void layer_attn(int il, int B, int pos0) {
        const Layer &l = L[il];
        cur_cat = "attn_mv";
        mv(l.wq, cur, qf, B);
        mv(l.wk, cur, kf, B);
        mv(l.wv, cur, vf, B);
        cur_cat = "attn_core";
        AttnArgs a{(uint32_t)B, (uint32_t)pos0, eps, rope_base, (uint32_t)n_rot, 512, 1.0f / 16.0f, (uint32_t)max_ctx};
        setb(0, &a, sizeof(a)); set(1, qf); set(2, kf); set(3, vf); set(4, l.q_norm.buf); set(5, l.k_norm.buf);
        set(6, qrot); set(7, Kc[il]); set(8, Vc[il]); setb(9, &targs, sizeof(targs));
        dispatch("k_attn_prep", MTLSizeMake(20, B, 1), MTLSizeMake(256, 1, 1));
        setb(0, &a, sizeof(a)); set(1, qrot); set(2, Kc[il]); set(3, Vc[il]); set(4, qf); set(5, attn_o);
        dispatch("k_attn", MTLSizeMake(16, B, 1), MTLSizeMake(256, 1, 1));
        cur_cat = "attn_mv";
        mv(l.wo, attn_o, out, B);
    }

    void layer_moe(int il, int B) {
        const Layer &l = L[il];
        if (l.rp) { layer_moe_f(l, B); return; }   // the unfused kernels read the GGUF layout
        cur_cat = "moe_route";
        mv(l.router, cur, logits_r, B);
        set(0, logits_r); set(1, cur); set(2, l.sh_gate_inp.buf); set(3, ids); set(4, wts); set(5, sgate); set(6, xh);
        dispatch("k_moe_route", MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        const int M = B * 8, ff = 512;
        cur_cat = "moe_exp";
        mv(l.gate_exps, cur, G, 1, 1.0f, M, &ids, 8, n_embd, ff);
        mv(l.up_exps, cur, U, 1, 1.0f, M, &ids, 8, n_embd, ff);
        cur_cat = "moe_shared";
        mv(l.sh_gate, cur, Gs, B);
        mv(l.sh_up, cur, Us, B);
        cur_cat = "moe_elem";
        set(0, G); set(1, U); set(2, H);
        dispatch("k_swiglu", MTLSizeMake(M * ff / 256, 1, 1), MTLSizeMake(256, 1, 1));
        set(0, Gs); set(1, Us); set(2, Hs);
        dispatch("k_swiglu", MTLSizeMake(B * ff / 256, 1, 1), MTLSizeMake(256, 1, 1));
        cur_cat = "moe_exp";
        mv(l.down_exps, H, D, 1, 1.0f, M, &ids, 1, ff, n_embd);
        cur_cat = "moe_shared";
        mv(l.sh_down, Hs, Ds, B);
        cur_cat = "moe_elem";
        const uint32_t li_stride = 260;
        set(0, D); set(1, Ds); set(2, wts); set(3, sgate); set(4, res); set(5, li); setb(6, &li_stride, 4);
        dispatch("k_moe_combine", MTLSizeMake(n_embd / 256, B, 1), MTLSizeMake(256, 1, 1));
    }

    void layer_ple(int il, int B, int p) {
        const Layer &l = L[il];
        cur_cat = "ple";
        mv(l.ple_key, ple_emb, ple_key, B);
        mv(l.ple_value, ple_emb, ple_val, B);
        if (fused) {
            PLERArgs a{(uint32_t)B, eps, (uint32_t)p, (uint32_t)(p ^ 1), (uint32_t)n_rep, B > 8 ? 1u : 0u};
            setb(0, &a, sizeof(a)); set(1, ple_key); set(2, ple_val); set(3, res); set(4, l.ple_nk.buf);
            set(5, l.ple_nq.buf); set(6, l.ple_nc.buf); set(7, l.ple_conv.buf); set(8, ple_st);
            set(9, at(ple_rp, (uint64_t)p * 8 * 8192 * 4)); set(10, B > 8 ? ple_nrm : at(ple_rp, (uint64_t)(p ^ 1) * 8 * 8192 * 4));
            setb(11, &targs, sizeof(targs));
            dispatch("k_ple2", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            return;
        }
        PLEArgs a{(uint32_t)B, eps, (uint32_t)p, (uint32_t)(p ^ 1)};
        setb(0, &a, sizeof(a)); set(1, ple_key); set(2, ple_val); set(3, res); set(4, l.ple_nk.buf);
        set(5, l.ple_nq.buf); set(6, l.ple_nc.buf); set(7, l.ple_conv.buf); set(8, ple_st); set(9, ple_nrm);
        dispatch("k_ple", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    }

    // CPU: hash n-grams and gather the PLE rows for the last B tokens of history
    void fill_ple(int B, const TreeArgs *tr = nullptr) {
        float *dst = (float *)((uint8_t *)ple_emb.b.contents + ple_emb.off);
        const int h0 = (int)history.size() - B;   // history[h0 + r] is row r's token
        // rows in parallel: the table's rows are random reads of an 11.5 GB mapping
        dispatch_apply((size_t)B, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi_) {
            const int bi = (int)bi_;
            const int i = (int)history.size() - B + bi;
            // the token s steps before row bi: along its path inside the step, then the history before it
            auto back = [&](int s) -> int64_t {
                if (!tr || tr->chain) return i - s >= 0 ? history[i - s] : -1;
                const int D = (int)tr->dep[bi];
                if (s <= D) { uint32_t m = tr->anc[bi]; for (int k = 0; k < D - s; k++) m &= m - 1; return history[h0 + __builtin_ctz(m)]; }
                const int j = h0 - (s - D);
                return j >= 0 ? history[j] : -1;
            };
            int64_t ctx[3]; ctx[0] = history[i];
            bool cut = false;
            for (int s = 1; s < 3; s++) {
                const int64_t pt = back(s);
                cut = cut || pt < 0 || pt == ple_eos;
                ctx[s] = cut ? ple_eos : pt;
            }
            for (int n = 2; n <= 3; n++) {
                uint64_t mixed = (uint64_t)ctx[0] * ple_mult[0];
                for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * ple_mult[j];
                for (int g = 0; g < 8; g++) {
                    const int h = (n - 2) * 8 + g;
                    gguf::dequant_row(*ple_table, mixed % ple_voc[h] + ple_off[h], dst + bi * 2048 + h * 128);
                }
            }
        });
    }

    // Encode one forward pass of B tokens starting at pos0 into a new command buffer (not committed).
    // Input tokens are read from tok_src[0..B). If wait_value != 0 the GPU waits on the event (for the CPU's
    // PLE rows) before the PLE layer. The argmax of the last logits column goes to amax_dst.
    void copy(const Buf &src, const Buf &dst, uint32_t nfloats) {
        const uint32_t n4 = nfloats / 4;
        set(0, src); set(1, dst); setb(2, &n4, 4);
        dispatch("k_copy", MTLSizeMake((n4 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    void argmax(const Buf &lg, const Buf &dst) {
        const uint32_t nv = n_vocab, nparts = (nv + 4095) / 4096;
        set(0, lg); set(1, amax_part); setb(2, &nv, 4);
        dispatch("k_argmax1", MTLSizeMake(nparts, 1, 1), MTLSizeMake(256, 1, 1));
        set(0, amax_part); set(1, dst); setb(2, &nparts, 4);
        dispatch("k_argmax2", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    // optional extras of encode(): argmax of every column to amax_all, residual columns to h_out
    const Buf *amax_all = nullptr, *h_out = nullptr;

    id<MTLCommandBuffer> encode(int B, int pos0, const Buf &tok_src, uint64_t wait_value, bool logits_all, const Buf &amax_dst) {
        if (pos0 + B > max_ctx) throw std::runtime_error("context full");
        const int p = par;
        par ^= 1;
        n_rep = n_rep_next; n_rep_next = B > 8 ? 0 : B;   // B > 8 (prefill) commits recurrent state at once
        cb = [q commandBufferWithUnretainedReferences];
        enc = [cb computeCommandEncoderWithDispatchType:(conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial)];
        const uint32_t E = n_embd;
        cur_cat = "other";
        set(0, tok_embd.buf); set(1, tok_src); set(2, res); setb(3, &E, 4);
        dispatch("k_embed", MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        for (int il = 0; il < n_layer; il++) {
            const Layer &l = L[il];
            if (l.ple) {
                if (wait_value) {
                    [enc endEncoding];
                    [cb encodeWaitForEvent:ev value:wait_value];
                    enc = [cb computeCommandEncoderWithDispatchType:(conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial)];
                }
                layer_ple(il, B, p);
            }
            if (fused) {
                if (fmask & 1) hc_mix_f(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, res, cur, B);
                else hc_mix(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, res, cur, B);
                if (cap_slot[il] >= 0) {
                    cur_cat = "other";
                    const uint32_t st = ncap * E;
                    set(0, cur); set(1, at(capbuf, (uint64_t)cap_slot[il] * E * 4)); setb(2, &st, 4);
                    dispatch("k_copy_rows", MTLSizeMake(2, B, 1), MTLSizeMake(256, 1, 1));
                }
                if (l.recr) { if (fmask & 2) layer_gdn_f(il, B, p); else { layer_gdn(il, B, p); hc_combine(out, B, 260); } }
                else { if (fmask & 4) layer_attn_f(il, B, pos0); else { layer_attn(il, B, pos0); hc_combine(out, B, 260); } }
                if (fmask & 1) hc_mix_f(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, res, cur, B);
                else hc_mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, res, cur, B);
                if (fmask & 8) layer_moe_f(il, B); else layer_moe(il, B);
                continue;
            }
            hc_mix(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, res, cur, B);
            if (l.recr) layer_gdn(il, B, p); else layer_attn(il, B, pos0);
            hc_combine(out, B, 260);
            hc_mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, res, cur, B);
            layer_moe(il, B);
        }
        const int c0 = logits_all ? 0 : B - 1, nc = logits_all ? B : 1;
        if (h_out) { cur_cat = "other"; copy(res, *h_out, B * 4 * E); }
        if (fused) hc_mix_f(out_hc_norm, out_hc_down, out_hc_up, at(res, (uint64_t)c0 * 4 * E * 4), cur, nc);
        else hc_mix(out_hc_norm, out_hc_down, out_hc_up, at(res, (uint64_t)c0 * 4 * E * 4), cur, nc);
        cur_cat = "head";
        head_mv(output, cur, logits, nc);
        if (amax_all) for (int c = 0; c < nc; c++) argmax(at(logits, (uint64_t)c * n_vocab * 4), at(*amax_all, c * 4));
        else argmax(at(logits, (uint64_t)(nc - 1) * n_vocab * 4), amax_dst);
        [enc endEncoding];
        return cb;
    }

    // MTP block on m pairs (h[j], tok[j]) at positions pos0.. ; h rows are [4][2048] residuals.
    // kv_only: just fill the MTP KV cache. Otherwise the last column's draft token goes to amax_dst and its residual to g_out.
    void encode_mtp(int m, int pos0, const Buf &toks, const Buf &h, bool kv_only, const Buf &amax_dst, const Buf &g_out) {
        if (pos0 + m > max_ctx) throw std::runtime_error("context full");
        const uint32_t E = n_embd;
        cur_cat = "mtp";
        set(0, tok_embd.buf); set(1, toks); set(2, h); set(3, m_enorm.buf); set(4, m_hnorm.buf); set(5, Xm); setb(6, &eps, 4);
        dispatch("k_mtp_in", MTLSizeMake(4 * m, 1, 1), MTLSizeMake(256, 1, 1));
        for (int c0 = 0; c0 < 4 * m; c0 += 4 * m > 16 ? 4 * m : 8) {
            const int nc = 4 * m > 16 ? 4 * m : std::min(8, 4 * m - c0);
            mvs({{&m_eh, at(res, (uint64_t)c0 * E * 4), (uint32_t)E}}, at(Xm, (uint64_t)c0 * 4096 * 4), nc, 0);
        }
        hc_mix_f(M.hc_attn_norm, M.hc_attn_di, M.hc_attn_up, res, cur, m);
        layer_attn_f(M, Kc_m, Vc_m, m, pos0, kv_only);
        if (kv_only) return;
        hc_mix_f(M.hc_ffn_norm, M.hc_ffn_di, M.hc_ffn_up, res, cur, m);
        layer_moe_f(M, m);
        const Buf last = at(res, (uint64_t)(m - 1) * 4 * E * 4);
        copy(last, g_out, 4 * E);
        hc_mix_f(m_hh_norm, m_hh_down, m_hh_up, last, cur, 1);
        head_mv(draft_head, cur, logits, 1);
        const uint32_t nv = draft_head.N, nparts = (nv + 4095) / 4096;
        set(0, logits); set(1, amax_part); setb(2, &nv, 4);
        dispatch("k_amaxp1", MTLSizeMake(nparts, 1, 1), MTLSizeMake(256, 1, 1));
        set(0, amax_part); set(1, amax_dst); setb(2, &nparts, 4); set(3, at(dprob, amax_dst.off - dtok.off));
        dispatch("k_amaxp2", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }

    // MYNF_SPIN: poll the status instead of sleeping in waitUntilCompleted, which wakes a little after the GPU ends
    // (1-2% faster speculative cycles, one CPU core busy throughout). Sleeping through part of the wait loses 10-15%
    static void finish(id<MTLCommandBuffer> c) {
        static const bool spin = getenv("MYNF_SPIN");
        if (spin) while (c.status < MTLCommandBufferStatusCompleted) {}
        [c waitUntilCompleted];
        if (c.error) throw std::runtime_error(std::string("GPU error: ") + c.error.localizedDescription.UTF8String);
    }
    int ring_tok(int slot) const { return ptr<int>(tok_ring)[slot % RING]; }
    void set_ring_tok(int slot, int t) { ptr<int>(tok_ring)[slot % RING] = t; }

    double t_gpu_draft = 0, t_gpu_verify = 0, t_wall_draft = 0, t_wall_verify = 0;
    template <typename F> void run(F &&fn) {
        const double t0 = now_s();
        cb = [q commandBufferWithUnretainedReferences];
        enc = [cb computeCommandEncoderWithDispatchType:(conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial)];
        fn();
        [enc endEncoding];
        [cb commit];
        finish(cb);
        t_gpu_draft += cb.GPUEndTime - cb.GPUStartTime; t_wall_draft += now_s() - t0;
    }
    Buf hslot(int j) const { return at(hbuf, (uint64_t)j * 4 * n_embd * 4); }

    // synchronous forward of B CPU-known tokens (already appended to history)
    int forward_sync(int B, bool logits_all, std::vector<float> *logits_out) {
        int *tp = ptr<int>(tok);
        for (int i = 0; i < B; i++) tp[i] = history[history.size() - B + i];
        const double tf0 = now_s();
        fill_ple(B);
        if (getenv("MYNF_DBG")) fprintf(stderr, "  fill_ple %.1f ms\n", (now_s() - tf0) * 1e3);
        const int c = n_past;
        const Buf h1 = hslot(1);
        if (has_mtp && !dflash) h_out = &h1;
        id<MTLCommandBuffer> cbuf = encode(B, n_past, tok, 0, logits_all, at(tok_ring, 0));
        h_out = nullptr;
        const double tw0 = now_s();
        [cbuf commit];
        finish(cbuf);
        if (getenv("MYNF_DBG")) fprintf(stderr, "fwd B=%d pos=%d gpu %.1f ms wall %.1f ms\n", B, c, (cbuf.GPUEndTime - cbuf.GPUStartTime) * 1e3, (now_s() - tw0) * 1e3);
        if (const char *fn = getenv("MYNF_CAPDUMP"); fn && ncap) {
            FILE *f = fopen(fn, c == 0 ? "wb" : "ab"); fwrite(ptr<float>(capbuf), 4, (size_t)B * ncap * n_embd, f); fclose(f);
        }
        n_past += B;
        if (dflash) {
            run([&] { encode_dctx(B, c, capbuf); });
        } else if (has_mtp) {
            // MTP KV for pairs (h_{p-1}, x_p), p = c .. c+B-1 (p >= 1); then h_{c+B-1} becomes the pending h
            int *mt = ptr<int>(mtok);
            const int skip = c == 0 ? 1 : 0, m = B - skip;
            for (int j = 0; j < m; j++) mt[j] = tp[skip + j];
            const double tm0 = now_s();
            run([&] {
                if (m > 0) encode_mtp(m, c + skip, mtok, hslot(skip), true, dtok, gbuf);
                copy(hslot(B), hslot(0), 4 * n_embd);
            });
            if (getenv("MYNF_DBG")) fprintf(stderr, "  mtp kv wall %.1f ms\n", (now_s() - tm0) * 1e3);
        }
        if (logits_out) {
            const float *lp = ptr<float>(logits);
            logits_out->assign(lp, lp + (size_t)(logits_all ? B : 1) * n_vocab);
        }
        return ring_tok(0);
    }

    // pipelined greedy decode: GPU step i reads its token from ring slot i and writes the next one to slot i+1;
    // the CPU encodes step i+1 while step i runs and supplies PLE rows through the shared event.
    void generate(int first, int n, const std::function<bool(int)> &on_token) {
        if (n <= 0) return;
        set_ring_tok(0, first);
        history.push_back(first);
        fill_ple(1);
        auto enc_step = [&](int i) {
            struct T { double t0 = now_s(); double *acc; ~T() { *acc += now_s() - t0; } } tm{now_s(), &enc_time};
            n_enc++;
            return encode(1, n_past + i, at(tok_ring, (i % RING) * 4), ++ev_val, false, at(tok_ring, ((i + 1) % RING) * 4));
        };
        uint64_t wait0 = ev_val + 1;
        id<MTLCommandBuffer> cur_cb = enc_step(0);
        [cur_cb commit];
        ev.signaledValue = wait0;
        for (int i = 0;; i++) {
            const bool more = i + 1 < n;
            id<MTLCommandBuffer> next_cb = nil;
            uint64_t next_wait = 0;
            if (more) { next_wait = ev_val + 1; next_cb = enc_step(i + 1); [next_cb commit]; }
            finish(cur_cb);
            n_past++;
            const int t = ring_tok(i + 1);
            bool go = on_token(t) && more;
            history.push_back(t);
            if (more) { fill_ple(1); ev.signaledValue = next_wait; }
            if (!more) break;
            if (!go) { finish(next_cb); n_past++; break; }
            cur_cb = next_cb;
        }
    }

    // speculative greedy decode with the MTP head: k drafts per cycle, verified in one forward of k+1 tokens
    int spec_cycles = 0, spec_accepted = 0, spec_drafted = 0;
    float pthr = getenv("MYNF_PTHR") ? atof(getenv("MYNF_PTHR")) : 0.5f;   // verify only drafts whose chained confidence >= pthr
    void generate_spec(int first, int n, int k, const std::function<bool(int)> &on_token) {
        int x_cur = first, m = 1, pos0 = n_past, emitted = 0;
        t_gpu_draft = t_wall_draft = 0;
        ptr<int>(mtok)[0] = x_cur;           // pending pair (h_{n_past-1} in hbuf[0], x_cur)
        int *dt = ptr<int>(dtok), *tp = ptr<int>(tok), *va = ptr<int>(vamax);
        while (emitted < n) {
            const int kk = std::min(k, max_ctx - n_past - 2);
            if (kk > 0) run([&] {
                encode_mtp(m, pos0, mtok, hbuf, false, at(dtok, 4), gbuf);
                for (int i = 2; i <= kk; i++) encode_mtp(1, pos0 + m + i - 2, at(dtok, 4 * (i - 1)), gbuf, false, at(dtok, 4 * i), gbuf);
            });
            // keep the leading drafts whose chained confidence stays above the threshold
            int kv = kk;
            if (pthr > 0) { const float *dp = ptr<float>(dprob); float c = 1; kv = 0; while (kv < kk && (c *= dp[kv + 1]) >= pthr) kv++; }
            spec_drafted += kv;
            const int B = kv + 1;
            tp[0] = x_cur;
            for (int i = 1; i <= kv; i++) tp[i] = dt[i];
            const size_t hist0 = history.size();
            for (int i = 0; i < B; i++) history.push_back(tp[i]);
            fill_ple(B);
            const Buf h0 = hslot(0);
            const double tv = now_s();
            amax_all = &vamax; h_out = &h0;
            id<MTLCommandBuffer> c = encode(B, n_past, tok, 0, true, vamax);
            amax_all = nullptr; h_out = nullptr;
            [c commit];
            finish(c);
            t_gpu_verify += c.GPUEndTime - c.GPUStartTime; t_wall_verify += now_s() - tv;
            int a = 0;
            while (a < kv && dt[a + 1] == va[a]) a++;
            spec_cycles++; spec_accepted += a;
            history.resize(hist0 + 1 + a);
            n_rep_next = a + 1;
            pos0 = n_past + 1;
            n_past += a + 1;
            m = a + 1;
            int *mt = ptr<int>(mtok);
            bool go = true;
            for (int i = 1; i <= a + 1 && go; i++) {
                const int t = i <= a ? dt[i] : va[a];
                mt[i - 1] = t;
                emitted++;
                go = on_token(t) && emitted < n;
            }
            x_cur = va[a];
            if (!go) break;
        }
    }


    // ------------------------------------------------------------------ DFlash2 block draft (RadixArk's draft model)
    // Context: for every committed token, the attention-input mixes of target layers t + 1 (t in target_layer_ids) go
    // through fc and hidden_norm, then each draft layer's k/v projections (k RMS-normed and roped) into its K/V cache.
    // Block: the anchor token's embedding and 7 mask embeddings at the next 8 positions run through the 5 draft layers
    // (each sublayer wrapped in a learned 2-tap convolution along the block), causal attention over the context within
    // the sliding window and the block rows so far. Rows 1..7 go through the target's head for 16 candidates each, and
    // a low-rank codebook selector scores the transitions between neighbouring slots; the greedy walk is the draft.
    struct DLayer { WT qkv, kv, o, aproj, mproj, gu, down; Buf in_norm, post_norm, q_norm, k_norm, abase, mbase; };
    bool dflash = false; int dwin = 2048, dmask = 248077, dparts = 64;
    std::vector<DLayer> DL; std::vector<int> dtarget;
    WT d_fc, d_sel, d_head; Buf d_hnorm, d_norm, d_A, d_B, dwbuf;
    std::vector<Buf> d_K, d_V;
    std::vector<float> d_mask_emb;
    Buf d_res, d_hn, d_pr, d_ain, d_qkv, d_q, d_ao, d_out, d_gu, d_m, d_fin, d_ctxr, d_ctx, d_kv, d_proj, d_pv, d_pi,
        d_cand, d_un, d_sc, d_po, d_pml;

    static std::vector<double> json_nums(const std::string &js, const std::string &key) {
        size_t p = js.find("\"" + key + "\"");
        if (p == std::string::npos) return {};
        p = js.find(':', p) + 1;
        while (js[p] == ' ' || js[p] == '\n') p++;
        std::vector<double> v;
        const bool arr = js[p] == '[';
        if (arr) p++;
        while (p < js.size()) {
            while (js[p] == ' ' || js[p] == '\n' || js[p] == ',') p++;
            if (js[p] == ']' || js[p] == '}') break;
            char *e; const double x = strtod(js.c_str() + p, &e);
            if (e == js.c_str() + p) break;
            v.push_back(x); p = e - js.c_str();
            if (!arr) break;
        }
        return v;
    }

    void load_dflash(const std::string &dir) {
        auto slurp = [](const std::string &path) {
            std::ifstream f(path); if (!f) throw std::runtime_error("cannot read " + path);
            std::stringstream ss; ss << f.rdbuf(); return ss.str();
        };
        const std::string cfg = slurp(dir + "/config.json");
        auto num = [&](const char *k) { auto v = json_nums(cfg, k); if (v.empty()) throw std::runtime_error(std::string("dflash config: no ") + k); return v[0]; };
        for (double x : json_nums(cfg, "target_layer_ids")) dtarget.push_back((int)x);
        const int nl = (int)num("num_hidden_layers");
        dmask = (int)num("mask_token_id"); dwin = (int)num("sliding_window");
        if (num("hidden_size") != 2048 || num("intermediate_size") != 6144 || num("num_attention_heads") != 16 || num("num_key_value_heads") != 2 ||
            num("head_dim") != 128 || num("block_size") != 8 || num("conv_kernel_size") != 2 || num("conv_group_size") != 16 ||
            num("selector_rank") != 256 || num("selector_top_k") != 16 || dtarget.size() != 5 || num("rope_theta") != 1e7 || dwin > 2048)
            throw std::runtime_error("dflash: unexpected draft config");
        if (cfg.find("\"is_causal\": true") == std::string::npos) throw std::runtime_error("dflash: expected a causal draft");
        // safetensors: 8-byte header length, JSON header, data
        const std::string path = dir + "/model.safetensors";
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st; fstat(fd, &st);
        const uint8_t *map = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED) throw std::runtime_error("mmap " + path);
        uint64_t hl; memcpy(&hl, map, 8);
        const std::string hdr((const char *)map + 8, hl);
        const uint8_t *data = map + 8 + hl;
        struct TI { const uint16_t *p; std::vector<uint64_t> shape; };
        auto find = [&](const std::string &name) {
            const size_t k = hdr.find("\"" + name + "\"");
            if (k == std::string::npos) throw std::runtime_error("dflash: missing tensor " + name);
            const size_t e = hdr.find('}', k);
            const std::string ent = hdr.substr(k, e - k + 1);
            if (ent.find("\"BF16\"") == std::string::npos) throw std::runtime_error("dflash: " + name + " is not BF16");
            TI t; for (double x : json_nums(ent, "shape")) t.shape.push_back((uint64_t)x);
            t.p = (const uint16_t *)(data + (uint64_t)json_nums(ent, "data_offsets")[0]);
            return t;
        };
        dwbuf.b = [dev newBufferWithLength:(size_t)st.st_size + (1 << 20) options:MTLResourceStorageModeShared];
        uint64_t used = 0;
        // concatenate the rows of several [N_i][K] tensors into one weight
        // concatenate the rows of several [N_i][K] tensors into one weight, stored as Q8_0 (or BF16 with MYNF_DBF16)
        const bool q8 = !getenv("MYNF_DBF16");
        auto mat = [&](std::initializer_list<std::string> names) {
            WT w; w.type = q8 ? gguf::Q8_0 : gguf::BF16; w.buf = at(dwbuf, used);
            for (auto &n : names) {
                TI t = find(n);
                if (t.shape.size() != 2 || (w.K && w.K != t.shape[1]) || t.shape[1] % 32) throw std::runtime_error("dflash: bad shape " + n);
                w.K = (uint32_t)t.shape[1];
                uint8_t *dst = (uint8_t *)dwbuf.b.contents + used;
                if (!q8) {
                    const uint64_t bytes = t.shape[0] * t.shape[1] * 2;
                    memcpy(dst, t.p, bytes);
                    used += bytes;
                } else {
                    for (uint64_t i = 0; i < t.shape[0] * t.shape[1] / 32; i++) {
                        float x[32], amax = 0;
                        for (int j = 0; j < 32; j++) { uint32_t u = (uint32_t)t.p[i * 32 + j] << 16; memcpy(x + j, &u, 4); amax = std::max(amax, fabsf(x[j])); }
                        const float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
                        const __fp16 dh = (__fp16)d;
                        memcpy(dst + i * 34, &dh, 2);
                        for (int j = 0; j < 32; j++) dst[i * 34 + 2 + j] = (uint8_t)(int8_t)lrintf(x[j] * id);
                    }
                    used += t.shape[0] * t.shape[1] / 32 * 34;
                }
                w.N += (uint32_t)t.shape[0];
            }
            used = (used + 255) / 256 * 256;
            w.row_bytes = q8 ? (uint64_t)w.K / 32 * 34 : (uint64_t)w.K * 2; w.mstride = w.row_bytes * w.N;
            return w;
        };
        auto vec = [&](const std::string &n, size_t expect) {
            TI t = find(n);
            size_t cnt = 1; for (auto x : t.shape) cnt *= x;
            if (cnt != expect) throw std::runtime_error("dflash: bad size " + n);
            Buf b = alloc(cnt * 4);
            for (size_t i = 0; i < cnt; i++) { uint32_t u = (uint32_t)t.p[i] << 16; memcpy(ptr<float>(b) + i, &u, 4); }
            return b;
        };
        d_fc = mat({"fc.weight"});
        if (d_fc.K != 2048 * dtarget.size()) throw std::runtime_error("dflash: fc width");
        d_hnorm = vec("hidden_norm.weight", 2048); d_norm = vec("norm.weight", 2048);
        d_sel = mat({"candidate_selector.hidden_projection.weight"});
        for (auto *cb : {"predecessor_codebook", "successor_codebook"}) {
            TI t = find(std::string("candidate_selector.") + cb);
            if (t.shape.size() != 2 || t.shape[0] != (uint64_t)n_vocab || t.shape[1] != 256) throw std::runtime_error("dflash: codebook shape");
            Buf b = at(dwbuf, used);
            memcpy(ptr<uint8_t>(b), t.p, t.shape[0] * 512);
            used = (used + t.shape[0] * 512 + 255) / 256 * 256;
            (cb[0] == 'p' ? d_A : d_B) = b;
        }
        DL.resize(nl);
        for (int i = 0; i < nl; i++) {
            DLayer &l = DL[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            l.qkv = mat({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
            l.kv = l.qkv; l.kv.buf.off += 2048 * l.qkv.row_bytes; l.kv.N = 512; l.kv.mstride = l.kv.row_bytes * 512;
            l.o = mat({p + "self_attn.o_proj.weight"});
            l.aproj = mat({p + "attention_conv.kernel_projection.weight"});
            l.mproj = mat({p + "mlp_conv.kernel_projection.weight"});
            l.gu = mat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
            l.down = mat({p + "mlp.down_proj.weight"});
            l.in_norm = vec(p + "input_layernorm.weight", 2048); l.post_norm = vec(p + "post_attention_layernorm.weight", 2048);
            l.q_norm = vec(p + "self_attn.q_norm.weight", 128); l.k_norm = vec(p + "self_attn.k_norm.weight", 128);
            l.abase = vec(p + "attention_conv.base_kernel", 2 * 2 * 2048); l.mbase = vec(p + "mlp_conv.base_kernel", 2 * 2 * 2048);
            if (l.qkv.N != 2560 || l.gu.N != 12288 || l.aproj.N != 512 || l.down.K != 6144) throw std::runtime_error("dflash: layer shapes");
        }
        munmap((void *)map, st.st_size);
        {   // into a buffer of the size used (Q8_0 is about half the BF16 file the first one was sized for)
            id<MTLBuffer> nb = [dev newBufferWithLength:used options:MTLResourceStorageModeShared];
            if (!nb) throw std::runtime_error("dflash: alloc");
            memcpy(nb.contents, dwbuf.b.contents, used);
            id<MTLBuffer> old = dwbuf.b;
            auto fix = [&](Buf &b) { if (b.b == old) b.b = nb; };
            fix(dwbuf); fix(d_fc.buf); fix(d_sel.buf); fix(d_A); fix(d_B);
            for (DLayer &l : DL) for (WT *w : {&l.qkv, &l.kv, &l.o, &l.aproj, &l.mproj, &l.gu, &l.down}) fix(w->buf);
            owned.push_back(nb);
        }
        if (q8 && !getenv("MYNF_NODENSERP")) {   // draft projections in 32-row tiles for the matrix-unit matvec, in place
            std::vector<WT *> ws{&d_fc, &d_sel};
            for (DLayer &l : DL) for (WT *w : {&l.qkv, &l.o, &l.aproj, &l.mproj, &l.gu, &l.down}) ws.push_back(w);
            uint64_t mx = 0;
            for (WT *w : ws) mx = std::max<uint64_t>(mx, w->mstride);
            std::vector<uint8_t> tmp(mx);
            for (WT *w : ws) {
                if (w->N % 32 || w->K % 256) continue;
                uint8_t *p = ptr<uint8_t>(w->buf);
                repack::tensor(w->type, p, tmp.data(), 1, w->N, w->K, w->row_bytes, w->mstride);
                memcpy(p, tmp.data(), w->mstride);
                w->rp = true; w->rbuf = w->buf;
            }
            for (DLayer &l : DL) { l.kv.rp = l.qkv.rp; if (l.kv.rp) l.kv.rbuf = l.kv.buf; }   // rows 2048.. of qkv: whole tiles
        }
        d_mask_emb.resize(n_embd);
        gguf::dequant_row(*tok_embd.t, dmask, d_mask_emb.data());
        d_head = output;
        // the draft's candidates come from the first 131072 vocabulary rows: half the head's cost, the same acceptance
        d_head.N = std::min<uint32_t>(output.N, getenv("MYNF_DFVOCAB") ? atoi(getenv("MYNF_DFVOCAB")) : 131072);
        // buffers
        const int Bm = std::max(max_b, max_pb);
        for (int i = 0; i < nl; i++) { d_K.push_back(alloc((size_t)(max_ctx + 16) * 256 * 2)); d_V.push_back(alloc((size_t)(max_ctx + 16) * 256 * 2)); }
        d_po = alloc(8 * 16 * 40 * 128 * 4); d_pml = alloc(8 * 16 * 40 * 2 * 4);
        d_res = act(8 * 2048 * 4); d_hn = act(8 * 2048 * 4); d_pr = act(8 * 512 * 4); d_ain = act(8 * 2048 * 4);
        d_qkv = act(8 * 2560 * 4); d_q = act(8 * 2048 * 4);
        d_ao = act(8 * 2048 * 4); d_out = act(8 * 2048 * 4); d_gu = act(8 * 12288 * 4); d_m = act(8 * 6144 * 4);
        d_fin = act(8 * 2048 * 4); d_ctxr = act((size_t)Bm * 2048 * 4); d_ctx = act((size_t)Bm * 2048 * 4); d_kv = act((size_t)Bm * 512 * 4);
        d_proj = act(8 * 256 * 4); d_pv = alloc(8 * dparts * 16 * 4); d_pi = alloc(8 * dparts * 16 * 4);
        d_cand = alloc(8 * 16 * 4); d_un = alloc(8 * 16 * 4); d_sc = alloc(8 * 256 * 4);
        // capture the attention-input mix of layer t + 1 for each target id t
        for (int &c : cap_slot) c = -1;
        ncap = 0;
        for (int t : dtarget) { if (t + 1 >= n_layer) throw std::runtime_error("dflash: target layer out of range"); cap_slot[t + 1] = ncap++; }
        capbuf = alloc((size_t)Bm * ncap * n_embd * 4);
        dflash = true;
    }

    // draft matvec: several columns through the simdgroup-matrix kernel (y in the arena), more than 8 through the GEMM
    void dmv(const WT &w, const Buf &x, const Buf &y, int B) {
        if (B <= 8 && (w.rp || (B > 1 && mma && w.type == gguf::Q8_0))) mvs({{&w, y, w.N}}, x, B, 0);
        else mv(w, x, y, B);
    }
    void d_rms(const Buf &x, const Buf &w, const Buf &y, int n) {
        DArgs a{(uint32_t)n, 0, eps};
        setb(0, &a, sizeof(a)); set(1, x); set(2, w); set(3, y);
        dispatch("k_d_rms", MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    }
    void d_conv(const Buf &x, const Buf &base, const Buf &out, int side, bool add) {
        DArgs a{8, 0, eps, (uint32_t)((add ? 1 : 0) | (side ? 2 : 0))};
        setb(0, &a, sizeof(a)); set(1, x); set(2, d_pr); set(3, at(base, (uint64_t)side * 4096 * 4)); set(4, out);
        dispatch("k_d_conv", MTLSizeMake(8, 8, 1), MTLSizeMake(256, 1, 1));
    }
    // context rows for n committed tokens at positions pos0.. from their captures (src: [n][5 * 2048])
    void encode_dctx(int n, int pos0, const Buf &src) {
        cur_cat = "dflash";
        dmv(d_fc, src, d_ctxr, n);
        d_rms(d_ctxr, d_hnorm, d_ctx, n);
        for (size_t i = 0; i < DL.size(); i++) {
            dmv(DL[i].kv, d_ctx, d_kv, n);
            DArgs a{(uint32_t)n, (uint32_t)pos0, eps};
            setb(0, &a, sizeof(a)); set(1, d_kv); set(2, DL[i].k_norm); set(3, d_K[i]); set(4, d_V[i]);
            dispatch("k_d_ctxkv", MTLSizeMake(2, n, 1), MTLSizeMake(128, 1, 1));
        }
    }
    // the block anchored at position p0 (d_res rows already hold the anchor and mask embeddings)
    void encode_dblock(int p0, int anchor) {
        for (size_t i = 0; i < DL.size(); i++) {
            const DLayer &l = DL[i];
            cur_cat = "d_elem";
            d_rms(d_res, l.in_norm, d_hn, 8);
            cur_cat = "d_mv";
            dmv(l.aproj, d_hn, d_pr, 8);
            cur_cat = "d_elem";
            d_conv(d_hn, l.abase, d_ain, 0, false);
            cur_cat = "d_mv";
            dmv(l.qkv, d_ain, d_qkv, 8);
            cur_cat = "d_attn";
            const uint32_t lo0 = p0 + 1 > dwin ? p0 + 1 - dwin : 0, ns = (p0 + 8 - lo0 + 63) / 64;
            DArgs a{8, (uint32_t)p0, eps, 0, (uint32_t)dwin, 0, ns};
            setb(0, &a, sizeof(a)); set(1, d_qkv); set(2, l.q_norm); set(3, l.k_norm); set(4, d_q); set(5, d_K[i]); set(6, d_V[i]);
            dispatch("k_d_qk", MTLSizeMake(18, 8, 1), MTLSizeMake(128, 1, 1));
            setb(0, &a, sizeof(a)); set(1, d_q); set(2, d_K[i]); set(3, d_V[i]); set(4, d_po); set(5, d_pml);
            dispatch("k_d_attn", MTLSizeMake(2, ns, 1), MTLSizeMake(256, 1, 1));
            setb(0, &a, sizeof(a)); set(1, d_po); set(2, d_pml); set(3, d_ao);
            dispatch("k_d_attn_comb", MTLSizeMake(16, 8, 1), MTLSizeMake(128, 1, 1));
            cur_cat = "d_mv";
            dmv(l.o, d_ao, d_out, 8);
            cur_cat = "d_elem";
            d_conv(d_out, l.abase, d_res, 1, true);
            d_rms(d_res, l.post_norm, d_hn, 8);
            cur_cat = "d_mv";
            dmv(l.mproj, d_hn, d_pr, 8);
            cur_cat = "d_elem";
            d_conv(d_hn, l.mbase, d_ain, 0, false);
            cur_cat = "d_mv";
            dmv(l.gu, d_ain, d_gu, 8);
            cur_cat = "d_elem";
            set(0, d_gu); set(1, d_m);
            dispatch("k_d_silu_mul", MTLSizeMake(24, 8, 1), MTLSizeMake(256, 1, 1));
            cur_cat = "d_mv";
            dmv(l.down, d_m, d_out, 8);
            cur_cat = "d_elem";
            d_conv(d_out, l.mbase, d_res, 1, true);
        }
        cur_cat = "d_elem";
        d_rms(d_res, d_norm, d_fin, 8);
        const Buf hid = at(d_fin, 2048 * 4);
        cur_cat = "d_head";
        head_mv(d_head, hid, logits, 7);
        cur_cat = "d_topk";
        DArgs t{7, 0, eps, 0, 0, d_head.N, (uint32_t)dparts, (uint32_t)anchor};
        setb(0, &t, sizeof(t)); set(1, logits); set(2, d_pv); set(3, d_pi);
        dispatch("k_d_topk1", MTLSizeMake(dparts, 7, 1), MTLSizeMake(256, 1, 1));
        setb(0, &t, sizeof(t)); set(1, d_pv); set(2, d_pi); set(3, d_cand); set(4, d_un);
        dispatch("k_d_topk2", MTLSizeMake(7, 1, 1), MTLSizeMake(dparts * 16, 1, 1));
        cur_cat = "d_sel";
        dmv(d_sel, hid, d_proj, 7);
        setb(0, &t, sizeof(t)); set(1, d_A); set(2, d_B); set(3, d_proj); set(4, d_cand); set(5, d_un); set(6, d_sc);
        dispatch("k_d_sel", MTLSizeMake(7, 1, 1), MTLSizeMake(256, 1, 1));
    }
    void d_fill_block(int anchor) {
        float *r = ptr<float>(d_res);
        gguf::dequant_row(*tok_embd.t, anchor, r);
        for (int j = 1; j < 8; j++) memcpy(r + j * 2048, d_mask_emb.data(), 2048 * 4);
    }
    // greedy walk of the selector lattice: drafts[0..7), conf[i] = selector probability of draft i given draft i-1
    void d_walk(int *drafts, float *conf) {
        const int *cand = ptr<int>(d_cand);
        const float *sc = ptr<float>(d_sc);
        int prev = 0;
        for (int e = 0; e < 7; e++) {
            const float *row = sc + e * 256 + (e == 0 ? 0 : prev) * 16;
            int best = 0; float m = row[0];
            for (int c = 1; c < 16; c++) if (row[c] > m) { m = row[c]; best = c; }
            float z = 0; for (int c = 0; c < 16; c++) z += expf(row[c] - m);
            drafts[e] = cand[e * 16 + best]; conf[e] = 1.0f / z;
            prev = best;
        }
    }

    // ------------------------------------------------------------------ DFlash2 tree speculative decoding
    tree::Calibration tcal;
    tree::Lookup tlook;
    tree::LookupRates trates;
    // estimated wall ms of a verify of T rows (T = 1..16) at short context, scaled online by what cycles take
    double vcost0[17] = {0, 14.4, 16.6, 18.8, 20.3, 21.4, 22.8, 24.0, 26.9, 28.5, 30.1, 31.7, 33.3, 34.9, 36.5, 38.1, 39.7};   // GPU ms by rows (--profile, repacked MoE)
    double vscale = 1.0, dwall = 3.1;
    int vrows_max = getenv("MYNF_VROWS") ? atoi(getenv("MYNF_VROWS")) : 8;
    double tt[8] = {};   // debug timers: draft run, lookup, grow+select, fill_ple, encode, verify wait, accept+labels, commit+emit

    void generate_dflash(int first, int n, const std::function<bool(int)> &on_token) {
        int x_cur = first, emitted = 0, pend = 0, pend_pos = 0;   // pend: verified rows of capbuf still to append to the draft context
        t_gpu_draft = t_wall_draft = 0;
        int *tp = ptr<int>(tok), *va = ptr<int>(vamax);
        std::vector<int> force;   // debug (MYNF_FORCE=token file): follow a fixed continuation, e.g. another engine's output, in place of the target's choices
        if (const char *fn = getenv("MYNF_FORCE")) {
            if (FILE *f = fopen(fn, "rb")) { int t; while (fread(&t, 4, 1, f) == 1) force.push_back(t); fclose(f); }
            if (!force.empty()) { x_cur = force[0]; n = std::min<int>(n, (int)force.size() - 1); }
        }
        const bool use_tree = !getenv("MYNF_NOTREE"), use_look = !getenv("MYNF_NOLOOKUP");
        const int fixed_rows = getenv("MYNF_DK") ? atoi(getenv("MYNF_DK")) + 1 : 0;
        tlook.reset();
        tree::Builder tb;
        std::vector<int> seq, chain;
        double t_loop0 = now_s();
        while (emitted < n) {
            const int room = max_ctx - n_past - 1;
            // ---- draft: block, lattice, tree
            std::vector<tree::Row> full;   // the grown tree (creation order)
            std::vector<int> sel;          // rows verified, in the new (preorder) numbering: sel[new] = full index
            int match_len = 0;
            const double td = now_s();
            if (room > 17) {
                d_fill_block(x_cur);
                run([&] {
                    if (pend) encode_dctx(pend, pend_pos, capbuf);
                    encode_dblock(n_past, x_cur);
                });
                double t1 = now_s(); tt[0] += t1 - td;
                tb.cand = ptr<int>(d_cand); tb.score = ptr<float>(d_sc); tb.cal = &tcal;
                tb.chain.clear();
                if (use_look) {
                    seq = history; seq.push_back(x_cur);
                    match_len = tlook.propose(seq, tree::kChain, chain);
                    tb.chain = chain;
                    for (int d = 0; d < (int)chain.size(); d++)
                        for (int g = 0; g < 4; g++) tb.rate[d][g] = trates.rate(match_len, d, g);
                }
                double t2 = now_s(); tt[1] += t2 - t1;
                tb.deepest = std::min(n - emitted, 16) - 1;
                // QSA steps (long context) verify a chain: tree rows would need per-path block pools
                const bool chain_only = !use_tree || n_past + 17 >= qsa_from;
                tb.grow(x_cur, tree::kRows);
                full = tb.rows;
                // children in creation order (likelier first)
                std::vector<std::vector<int>> kids(full.size());
                for (int r = 1; r < (int)full.size(); r++) kids[full[r].parent].push_back(r);
                std::vector<int> pool;   // candidate rows in estimate order (creation order), parents before children
                if (chain_only) { int r = 0; pool.push_back(0); while (!kids[r].empty()) { r = kids[r][0]; pool.push_back(r); } }
                else for (int r = 0; r < (int)full.size(); r++) pool.push_back(r);
                // rows to verify: the most expected tokens per ms
                const int Tmax = std::min<int>({(int)pool.size(), vrows_max, 16});
                int T = 1; double best = -1, expect = 1;
                for (int t = 1; t <= Tmax; t++) {
                    if (t > 1) expect += std::clamp(full[pool[t - 1]].est, 0.f, 1.f);
                    const double rate = expect / (dwall + vcost0[t] * vscale);
                    if (rate > best) { best = rate; T = t; }
                }
                if (fixed_rows) T = std::min(fixed_rows, Tmax);
                std::vector<char> in(full.size(), 0);
                for (int t = 0; t < T; t++) in[pool[t]] = 1;
                // preorder, likelier child first
                std::vector<int> stack{0};
                while (!stack.empty()) {
                    const int r = stack.back(); stack.pop_back(); sel.push_back(r);
                    for (int k = (int)kids[r].size() - 1; k >= 0; k--) if (in[kids[r][k]]) stack.push_back(kids[r][k]);
                }
                tt[2] += now_s() - t2;
            } else { full.assign(1, tree::Row{}); full[0].token = x_cur; sel.assign(1, 0); }
            dwall = 0.9 * dwall + 0.1 * (now_s() - td) * 1e3;
            const int B = (int)sel.size();
            std::vector<int> nidx(full.size(), -1);
            for (int i = 0; i < B; i++) nidx[sel[i]] = i;
            TreeArgs tr = ident_tree();
            for (int i = 0; i < B; i++) {
                const tree::Row &r = full[sel[i]];
                tp[i] = r.token;
                tr.dep[i] = r.depth;
                tr.anc[i] = i ? tr.anc[nidx[r.parent]] | (1u << i) : 1u;
            }
            for (int i = 0; i < B; i++) if (tr.anc[i] != (2u << i) - 1) tr.chain = 0;
            for (int i = 0; i < 16; i++) tr.rep[i] = targs.rep[i];
            spec_drafted += B - 1;
            // ---- verify
            const size_t hist0 = history.size();
            for (int i = 0; i < B; i++) history.push_back(tp[i]);
            // the GPU starts on the embedding and the layers before the PLE layer while the CPU reads the PLE rows
            const double tv = now_s();
            amax_all = &vamax;
            targs = tr;
            const uint64_t pw = ++ev_val;
            id<MTLCommandBuffer> c = encode(B, n_past, tok, pw, true, vamax);
            targs = ident_tree();
            pool_dirty = 1 << 30;   // this step's pools started from it
            amax_all = nullptr;
            [c commit];
            const double tf = now_s(); tt[4] += tf - tv;
            fill_ple(B, &tr);
            ev.signaledValue = pw;
            const double te = now_s(); tt[3] += te - tf;
            finish(c);
            const double vms = (now_s() - tv) * 1e3; tt[5] += now_s() - te;
            const double ta0 = now_s();
            vscale = 0.95 * vscale + 0.05 * (vms / vcost0[B]);
            t_gpu_verify += c.GPUEndTime - c.GPUStartTime; t_wall_verify += vms * 1e-3;
            if (!force.empty()) for (int i = 0; i < B; i++) if (1 + emitted + (int)tr.dep[i] < (int)force.size()) va[i] = force[1 + emitted + tr.dep[i]];
            if (getenv("MYNF_EXPSTAT") && B > 1) {   // debug: distinct routed experts of the last MoE layer
                const int *id = ptr<int>(ids); std::set<int> u; for (int i = 0; i < B * 8; i++) u.insert(id[i]);
                static double su = 0, sr = 0; static int nc = 0; su += u.size(); sr += B * 8; nc++;
                if (nc % 50 == 0) fprintf(stderr, "expstat: %d cycles, distinct/routed %.3f\n", nc, su / sr);
            }
            // ---- accept: follow the target's choices down the tree
            std::vector<int> path{0};
            for (;;) {
                const int r = path.back(), want = va[r];
                int next = -1;
                for (int ci = r + 1; ci < B; ci++) if (nidx[full[sel[ci]].parent] == r && tp[ci] == want) { next = ci; break; }
                if (next < 0) break;
                path.push_back(next);
            }
            const int a = (int)path.size() - 1;
            spec_cycles++; spec_accepted += a;
            // calibration labels: draft rows of the grown tree whose parent lies on the accepted path
            {
                std::vector<char> onp(full.size(), 0);
                for (int pr : path) onp[sel[pr]] = 1;
                for (int r = 1; r < (int)full.size(); r++) {
                    const tree::Row &row = full[r];
                    if (row.q < 0 || !onp[row.parent] || row.depth - 1 >= tree::kPos) continue;
                    tcal.add(row.q, row.depth - 1, row.cap, row.token == va[nidx[row.parent]]);
                }
                for (int d = 0; d < (int)tb.chain.size() && d <= a; d++) {
                    const int got = va[path[d]];
                    trates.add(match_len, d, tb.agreement(tb.chain[d], d), tb.chain[d] == got);
                    if (tb.chain[d] != got) break;
                }
            }
            if (const char *fn = getenv("MYNF_CYCLOG")) {   // debug: rows verified, accepted, tree depth, lookup length
                FILE *f = fopen(fn, spec_cycles == 1 ? "w" : "a");
                int maxd = 0; for (int i = 0; i < B; i++) maxd = std::max<int>(maxd, tr.dep[i]);
                fprintf(f, "%d %d %d %d %d %.3f\n", B, a, maxd, (int)tr.chain, match_len, vms); fclose(f);
            }
            const double tc0 = now_s(); tt[6] += tc0 - ta0;
            // ---- commit: move the accepted rows' cache slots, captures and tokens into depth order
            if (!tr.chain) {
                for (int d = 1; d <= a; d++) {
                    const int src = path[d];
                    if (src == d) continue;
                    for (int il = 0; il < n_layer; il++) {
                        if (L[il].recr) continue;
                        for (const Buf *kv : {&Kc[il], &Vc[il]}) {
                            uint8_t *base = (uint8_t *)kv->b.contents + kv->off;
                            memcpy(base + (size_t)(n_past + d) * 1024, base + (size_t)(n_past + src) * 1024, 1024);
                        }
                        if (L[il].idx_k.t) {
                            float *kr = (float *)((uint8_t *)L[il].kraw.b.contents + L[il].kraw.off);
                            memcpy(kr + (size_t)(n_past + d) * 128, kr + (size_t)(n_past + src) * 128, 512);
                        }
                    }
                    if (ncap) {
                        float *cb0 = ptr<float>(capbuf);
                        memcpy(cb0 + (size_t)d * ncap * n_embd, cb0 + (size_t)src * ncap * n_embd, (size_t)ncap * n_embd * 4);
                    }
                }
                pool_dirty = std::min(pool_dirty, n_past);
            }
            history.resize(hist0);
            for (int d = 0; d <= a; d++) history.push_back(tp[path[d]]);
            for (int d = 0; d <= a; d++) targs.rep[d] = path[d];
            n_rep_next = a + 1;
            pend = a + 1; pend_pos = n_past;
            n_past += a + 1;
            bool go = true;
            for (int i = 1; i <= a + 1 && go; i++) {
                const int t = i <= a ? tp[path[i]] : va[path[a]];
                emitted++;
                go = on_token(t) && emitted < n;
            }
            x_cur = va[path[a]];
            tt[7] += now_s() - tc0;
            if (!go) break;
        }
        if (getenv("MYNF_STATS") && spec_cycles) {
            fprintf(stderr, "cycle ms: draft %.2f lookup %.2f tree %.2f ple %.2f encode %.2f wait %.2f accept %.2f commit+emit %.2f\n",
                    tt[0] / spec_cycles * 1e3, tt[1] / spec_cycles * 1e3, tt[2] / spec_cycles * 1e3, tt[3] / spec_cycles * 1e3,
                    tt[4] / spec_cycles * 1e3, tt[5] / spec_cycles * 1e3, tt[6] / spec_cycles * 1e3, tt[7] / spec_cycles * 1e3);
        }
        for (int i = 0; i < 16; i++) targs.rep[i] = i;
        if (getenv("MYNF_STATS") && spec_cycles) fprintf(stderr, "dflash loop wall %.2f ms per cycle | calibration slope %.2f\n", (now_s() - t_loop0) / spec_cycles * 1e3, tcal.slope);
    }

    void load_idx(Layer &l, const std::string &p) {
        if (!R.find(p + "indexer.k_proj.weight")) return;
        l.idx_k = W(p + "indexer.k_proj.weight"); l.idx_q = W(p + "indexer.q_proj.weight");
        l.idx_kn = W(p + "indexer.k_norm.weight"); l.idx_qn = W(p + "indexer.q_norm.weight");
    }

    void init(const Options &o) {
        max_ctx = o.ctx; draft = o.draft;
        R.open(o.model_files);
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        ev = [dev newSharedEvent];
        n_layer = (int)(R.u("qwen4exp.block_count") - R.u("qwen4exp.nextn_predict_layers"));
        eps = (float)R.f("qwen4exp.attention.layer_norm_rms_epsilon");
        rope_base = (float)R.f("qwen4exp.rope.freq_base");
        n_rot = (int)R.u("qwen4exp.rope.dimension_count");
        auto rl = R.arr_u("qwen4exp.attention.recurrent_layers");
        ple_layer = (int)R.arr_u("qwen4exp.ple.layers")[0];
        ple_mult = R.arr_u("qwen4exp.ple.layer_multipliers");
        ple_off = R.arr_u("qwen4exp.ple.head_offsets");
        ple_voc = R.arr_u("qwen4exp.ple.head_vocab_sizes");
        ple_eos = (int64_t)R.u("qwen4exp.ple.eos_token_id");
        ple_table = &R.t("per_layer_token_embd.weight");

        // wrap the shard(s) the GPU reads (the PLE table shard stays CPU-only)
        for (size_t fi = 0; fi < R.files.size(); fi++) {
            if ((int)fi == ple_table->file && R.files.size() > 1) { wbufs.push_back(nil); continue; }
            size_t page = getpagesize(), len = (R.files[fi].size + page - 1) / page * page;
            if (len > dev.maxBufferLength) throw std::runtime_error("shard larger than maxBufferLength");
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:R.files[fi].map length:len options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) throw std::runtime_error("newBufferWithBytesNoCopy failed");
            wbufs.push_back(b);
        }

        own_dense = !getenv("MYNF_NOREPACK");
        if (own_dense) {
            uint64_t need = 0;
            for (auto &kv : R.tensors)
                if (kv.second.file < (int)wbufs.size() && wbufs[kv.second.file] && !is_expert(kv.first))
                    need += (kv.second.nbytes + 255) / 256 * 256;
            dense.b = [dev newBufferWithLength:need + 4096 options:MTLResourceStorageModeShared];
            owned.push_back(dense.b);
            if (!dense.b) throw std::runtime_error("dense arena alloc");
        }
        L.resize(n_layer);
        for (int il = 0; il < n_layer; il++) {
            Layer &l = L[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            l.recr = rl[il]; l.ple = il == ple_layer;
            l.hc_attn_norm = W(p + "hc_attn_norm.weight"); l.hc_attn_di = W(p + "hc_attn_down_inject.weight"); l.hc_attn_up = W(p + "hc_attn_up.weight");
            l.hc_ffn_norm = W(p + "hc_ffn_norm.weight"); l.hc_ffn_di = W(p + "hc_ffn_down_inject.weight"); l.hc_ffn_up = W(p + "hc_ffn_up.weight");
            if (l.recr) {
                l.qkvz = W(p + "attn_qkv_gate.weight"); l.ba = W(p + "ssm_beta_alpha.weight"); l.conv1d = W(p + "ssm_conv1d.weight");
                l.dt = W(p + "ssm_dt.bias"); l.A = W(p + "ssm_a"); l.ssm_norm = W(p + "ssm_norm.weight"); l.ssm_out = W(p + "ssm_out.weight");
            } else {
                l.wq = W(p + "attn_q.weight"); l.wk = W(p + "attn_k.weight"); l.wv = W(p + "attn_v.weight"); l.wo = W(p + "attn_output.weight");
                l.q_norm = W(p + "attn_q_norm.weight"); l.k_norm = W(p + "attn_k_norm.weight");
                load_idx(l, p);
            }
            l.router = W(p + "ffn_gate_inp.weight"); l.gate_exps = W(p + "ffn_gate_exps.weight"); l.up_exps = W(p + "ffn_up_exps.weight");
            l.down_exps = W(p + "ffn_down_exps.weight"); l.sh_gate_inp = W(p + "ffn_gate_inp_shexp.weight");
            l.sh_gate = W(p + "ffn_gate_shexp.weight"); l.sh_up = W(p + "ffn_up_shexp.weight"); l.sh_down = W(p + "ffn_down_shexp.weight");
            if (l.ple) {
                l.ple_key = W(p + "ple_key.weight"); l.ple_value = W(p + "ple_value.weight"); l.ple_nk = W(p + "ple_norm_key.weight");
                l.ple_nq = W(p + "ple_norm_query.weight"); l.ple_nc = W(p + "ple_norm_conv.weight"); l.ple_conv = W(p + "ple_conv1d.weight");
            }
        }
        if (R.u("qwen4exp.nextn_predict_layers") > 0 && !getenv("MYNF_NOMTP")) {
            has_mtp = true;
            const std::string p = "blk." + std::to_string(n_layer) + ".";
            Layer &l = M;
            l.hc_attn_norm = W(p + "hc_attn_norm.weight"); l.hc_attn_di = W(p + "hc_attn_down_inject.weight"); l.hc_attn_up = W(p + "hc_attn_up.weight");
            l.hc_ffn_norm = W(p + "hc_ffn_norm.weight"); l.hc_ffn_di = W(p + "hc_ffn_down_inject.weight"); l.hc_ffn_up = W(p + "hc_ffn_up.weight");
            l.wq = W(p + "attn_q.weight"); l.wk = W(p + "attn_k.weight"); l.wv = W(p + "attn_v.weight"); l.wo = W(p + "attn_output.weight");
            l.q_norm = W(p + "attn_q_norm.weight"); l.k_norm = W(p + "attn_k_norm.weight");
            load_idx(l, p);
            l.router = W(p + "ffn_gate_inp.weight"); l.gate_exps = W(p + "ffn_gate_exps.weight"); l.up_exps = W(p + "ffn_up_exps.weight");
            l.down_exps = W(p + "ffn_down_exps.weight"); l.sh_gate_inp = W(p + "ffn_gate_inp_shexp.weight");
            l.sh_gate = W(p + "ffn_gate_shexp.weight"); l.sh_up = W(p + "ffn_up_shexp.weight"); l.sh_down = W(p + "ffn_down_shexp.weight");
            m_eh = W(p + "nextn.eh_proj.weight"); m_enorm = W(p + "nextn.enorm.weight"); m_hnorm = W(p + "nextn.hnorm.weight");
            m_hh_norm = W(p + "nextn.hc_head_norm.weight"); m_hh_down = W(p + "nextn.hc_head_down.weight"); m_hh_up = W(p + "nextn.hc_head_up.weight");
        }
        if (!getenv("MYNF_NOREPACK")) {   // experts into 32-row tiles (repack.hpp): contiguous reads for the MoE kernels
            const double t0 = now_s(); size_t total = 0;
            // The experts are read past the page cache (F_NOCACHE): read through the mapping, the 22 GB of file pages
            // plus the 22 GB of repacked copies overfill memory, and macOS compresses the fresh copies, then
            // decompresses them during the first prompts and evicts the PLE table
            std::vector<int> ncfd(R.files.size(), -1);
            uint8_t *stage = nullptr; size_t stage_cap = 0;
            const bool nocache = !getenv("MYNF_CACHEDLOAD");
            auto src_of = [&](const WT &w, size_t bytes) -> const uint8_t * {
                if (!nocache || !w.t) return ptr<uint8_t>(w.buf);
                const gguf::Tensor &t = *w.t;
                if (ncfd[t.file] < 0) {
                    ncfd[t.file] = ::open(R.files[t.file].path.c_str(), O_RDONLY);
                    if (ncfd[t.file] < 0) throw std::runtime_error("repack: reopen " + R.files[t.file].path);
                    fcntl(ncfd[t.file], F_NOCACHE, 1);
                }
                const uint64_t o0 = t.offset & ~(uint64_t)16383, lead = t.offset - o0, len = (lead + bytes + 16383) & ~(uint64_t)16383;
                if (len > stage_cap) {
                    free(stage); stage_cap = len;
                    if (posix_memalign((void **)&stage, 16384, stage_cap)) throw std::runtime_error("repack: stage alloc");
                }
                const int fd = ncfd[t.file]; uint8_t *st = stage;
                const uint64_t piece = 4ull << 20, np = (len + piece - 1) / piece;
                __block bool bad = false;
                dispatch_apply((size_t)np, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
                    uint64_t o = k * piece; const uint64_t e = std::min(len, o + piece);
                    while (o < e) {
                        const ssize_t r = pread(fd, st + o, e - o, (off_t)(o0 + o));
                        if (r <= 0) { if (o0 + o < R.files[t.file].size) bad = true; break; }
                        o += (uint64_t)r;
                    }
                });
                if (bad) throw std::runtime_error("repack: read " + t.name);
                return stage + lead;
            };
            auto rp = [&](WT &w, size_t nmat) {
                const size_t bytes = nmat * w.mstride;
                id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                if (!b) throw std::runtime_error("repack: out of memory");
                pin(b);
                repack::tensor(w.type, src_of(w, bytes), (uint8_t *)b.contents, nmat, w.N, w.K, w.row_bytes, w.mstride);
                {   // the GGUF copy is not read again: let the OS drop its pages (the PLE table, read by the CPU, needs the room)
                    const uintptr_t pg = getpagesize(), s0 = (uintptr_t)ptr<uint8_t>(w.buf), e0 = s0 + bytes;
                    const uintptr_t s1 = (s0 + pg - 1) / pg * pg, e1 = e0 / pg * pg;
                    if (e1 > s1) madvise((void *)s1, e1 - s1, MADV_DONTNEED);
                }
                w.buf = Buf{b, 0}; w.rp = true; total += bytes;
            };
            std::vector<Layer *> all; for (Layer &l : L) all.push_back(&l);
            if (has_mtp) all.push_back(&M);
            for (Layer *lp : all) {
                Layer &l = *lp;
                for (WT *w : {&l.gate_exps, &l.up_exps, &l.down_exps, &l.sh_gate, &l.sh_up, &l.sh_down})
                    if (!repack::block_bytes(w->type)) goto skip;
                rp(l.gate_exps, l.gate_exps.t->ne[2]); rp(l.up_exps, l.up_exps.t->ne[2]); rp(l.down_exps, l.down_exps.t->ne[2]);
                rp(l.sh_gate, 1); rp(l.sh_up, 1); rp(l.sh_down, 1);
                l.rp = true;
                pin_commit();   // this layer's experts wired now, before the next layer's 550 MB are written
            skip:;
            }
            free(stage);
            for (int fd : ncfd) if (fd >= 0) ::close(fd);
            if (getenv("MYNF_STATS")) fprintf(stderr, "repacked experts: %.1f GB in %.1f s\n", total / 1e9, now_s() - t0);
        }
        tok_embd = W("token_embd.weight"); out_hc_norm = W("output_hc_norm.weight"); out_hc_down = W("output_hc_down.weight");
        out_hc_up = W("output_hc_up.weight"); output = W("output.weight");
        if (own_dense && !getenv("MYNF_NODENSERP")) {
            // dense projections into 32-row tiles for the matrix-unit matvec (moe_mpp.metal), in place in the dense arena.
            // The hyper-connection up-projections keep their GGUF layout (k_hc_post reads it below 5 rows) and get a
            // repacked copy beside it (180 MB) for the wider batches
            std::vector<Layer *> all; for (Layer &l : L) all.push_back(&l);
            if (has_mtp) all.push_back(&M);
            auto ok = [](const WT &w) { return w.buf.b && !w.rp && repack::block_bytes(w.type) && w.N % 32 == 0 && w.K % 256 == 0; };
            std::vector<WT *> inplace, copies;
            for (Layer *l : all) {
                for (WT *w : {&l->qkvz, &l->ba, &l->ssm_out, &l->wq, &l->wk, &l->wv, &l->wo}) if (ok(*w)) inplace.push_back(w);
                for (WT *w : {&l->hc_attn_up, &l->hc_ffn_up}) if (ok(*w)) copies.push_back(w);
            }
            if (ok(output) && !getenv("MYNF_NOHEADRP")) inplace.push_back(&output);
            uint64_t need = 0, tmpmax = 0;
            for (WT *w : copies) need += (w->mstride + 255) / 256 * 256;
            for (WT *w : inplace) tmpmax = std::max<uint64_t>(tmpmax, w->mstride);
            id<MTLBuffer> b = need ? [dev newBufferWithLength:need options:MTLResourceStorageModeShared] : nil;
            if (need && !b) throw std::runtime_error("dense repack alloc");
            if (b) owned.push_back(b);
            uint64_t off = 0;
            for (WT *w : copies) {
                repack::tensor(w->type, ptr<uint8_t>(w->buf), (uint8_t *)b.contents + off, 1, w->N, w->K, w->row_bytes, w->mstride);
                w->rbuf = Buf{b, off}; off += (w->mstride + 255) / 256 * 256;
            }
            std::vector<uint8_t> tmp(tmpmax);
            for (WT *w : inplace) {
                uint8_t *p = ptr<uint8_t>(w->buf);
                repack::tensor(w->type, p, tmp.data(), 1, w->N, w->K, w->row_bytes, w->mstride);
                memcpy(p, tmp.data(), w->mstride);
                w->rp = true; w->rbuf = w->buf;
            }
            if (getenv("MYNF_STATS")) fprintf(stderr, "repacked dense: %zu in place, %.2f GB of copies\n", inplace.size(), need / 1e9);
        }
        if (own_dense) for (auto &b : wbufs) b = nil;   // nothing on the GPU reads the shards now
        n_vocab = (int)output.N;
        draft_head = output;
        // drafts only propose the first 65536 tokens (the common ones): a quarter of the head's cost, nearly the same acceptance
        draft_head.N = std::min<uint32_t>(output.N, getenv("MYNF_DVOCAB") ? atoi(getenv("MYNF_DVOCAB")) : 65536);

        std::string src;
        {
            auto slurp = [](const std::string &path) {
                std::ifstream f(path); if (!f) throw std::runtime_error("cannot read " + path);
                std::stringstream ss; ss << f.rdbuf(); return ss.str();
            };
            if (o.kernel_path.empty()) src.assign((const char *)mynf_metal, mynf_metal_len);   // embedded at build time
            else {   // development: read the sources from disk (--kernels path/to/kernels.metal), no rebuild needed
                const std::string dir = o.kernel_path.find('/') != std::string::npos ? o.kernel_path.substr(0, o.kernel_path.rfind('/') + 1) : "";
                for (const char *f : {"kernels.metal", "fused.metal", "moe_mpp.metal", "dflash.metal"})
                    src += slurp(dir + f) + "\n";
            }
        }
        if (getenv("MYNF_NOFUSE")) fused = false;
        if (const char *m = getenv("MYNF_FMASK")) fmask = atoi(m);
        if (getenv("MYNF_NOMMA")) mma = false;
        if (getenv("MYNF_NOXMOE")) xmoe = false;
        NSError *e = nil;
        MTLCompileOptions *co = [MTLCompileOptions new];
        co.mathMode = MTLMathModeFast;
        co.languageVersion = MTLLanguageVersion4_0;   // MetalPerformancePrimitives matmul2d (M5 matrix units)
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:co error:&e];
        if (!lib) throw std::runtime_error(std::string("metal compile: ") + e.localizedDescription.UTF8String);
        init_mv();

        if (getenv("MYNF_CHUNK")) max_pb = std::max(9, atoi(getenv("MYNF_CHUNK")));
        const int Bm = std::max(max_b, max_pb), E = n_embd;
        arena = [dev newBufferWithLength:(size_t)Bm * 200000 * 4 + (size_t)max_b * n_vocab * 4 + (64 << 20) options:MTLResourceStorageModeShared];
        // not pinned: 1.6 GB sized for 2,048-token prefill chunks, of which decoding touches a few MB
#define alloc act
        tok = alloc(Bm * 4); tok_ring = alloc(RING * 4); ple_emb = alloc(Bm * 2048 * 4);
        res = alloc(Bm * 4 * E * 4); xn = alloc(Bm * 4 * E * 4); li = alloc(Bm * 260 * 4); lo = alloc(Bm * 256 * 4);
        gate = alloc(Bm * 4 * E * 4); cur = alloc(Bm * E * 4); qkvz = alloc(Bm * 12288 * 4); ba = alloc(Bm * 64 * 4);
        gdn_o = alloc(Bm * 4096 * 4); out = alloc(Bm * E * 4); qf = alloc(Bm * 8192 * 4); kf = alloc(Bm * 512 * 4);
        vf = alloc(Bm * 512 * 4); qrot = alloc(Bm * 16 * 256 * 4); attn_o = alloc(Bm * 4096 * 4);
        logits_r = alloc(Bm * 256 * 4); ids = alloc(Bm * 8 * 4); wts = alloc(Bm * 8 * 4); sgate = alloc(Bm * 4);
        G = alloc(Bm * 8 * 512 * 4); U = alloc(Bm * 8 * 512 * 4); H = alloc(Bm * 8 * 512 * 4);
        Gs = alloc(Bm * 512 * 4); Us = alloc(Bm * 512 * 4); Hs = alloc(Bm * 512 * 4);
        D = alloc(Bm * 8 * E * 4); Ds = alloc(Bm * E * 4);
        ple_key = alloc(Bm * 8192 * 4); ple_val = alloc(Bm * E * 4); ple_nrm = alloc(Bm * 8192 * 4);
        logits = alloc((size_t)max_b * n_vocab * 4); amax_part = alloc(((n_vocab + 4095) / 4096) * 16);
        rs = alloc(Bm * 4 * 4); H9 = alloc(Bm * 9 * 512 * 4);
        xh = alloc((size_t)std::max(Bm, 16) * 2048 * 2); xd = alloc(16 * 10240 * 2); Hg = alloc((8 * 16 + 1) * 16 * 512 * 2);
        hbuf = alloc((Bm + 1) * 4 * E * 4); gbuf = alloc(4 * E * 4); Xm = alloc(Bm * 4 * 4096 * 4);
        mtok = alloc((Bm + 16) * 4); dtok = alloc(16 * 4); vamax = alloc(16 * 4); dprob = alloc(16 * 4);
#undef alloc
        S.resize(n_layer); rp.resize(n_layer); conv.resize(n_layer); Kc.resize(n_layer); Vc.resize(n_layer);
        for (int il = 0; il < n_layer; il++) {
            if (L[il].recr) { S[il] = alloc(32 * 128 * 128 * 4); conv[il] = alloc(2 * 3 * 8192 * 4); rp[il] = alloc(2 * 8 * 8256 * 4); }
            else { Kc[il] = alloc((size_t)max_ctx * 512 * 2); Vc[il] = alloc((size_t)max_ctx * 512 * 2); }
        }
        if (has_mtp) { Kc_m = alloc((size_t)max_ctx * 512 * 2); Vc_m = alloc((size_t)max_ctx * 512 * 2); }
        auto idx_bufs = [&](Layer &l) { if (l.idx_k.t) { l.kraw = alloc((size_t)max_ctx * 128 * 4); l.kpool = alloc((size_t)(max_ctx / 4 + 1) * 128 * 4); } };
        for (auto &l : L) idx_bufs(l);
        if (has_mtp) idx_bufs(M);
        knew = alloc(Bm * 128 * 4); qidx = alloc(Bm * 512 * 4); qscore = alloc((size_t)Bm * (max_ctx / 4 + 1) * 4);
        qsel = alloc((size_t)Bm * SEL_STRIDE * 4); qnsel = alloc(Bm * 4); apart = alloc((size_t)8 * 16 * 64 * 264 * 4);
        if (getenv("MYNF_QSA_TOP")) qsa_top = atoi(getenv("MYNF_QSA_TOP"));
        qsa_from = 4 * qsa_top + 3;
        if (getenv("MYNF_QSA_FROM")) qsa_from = atoi(getenv("MYNF_QSA_FROM"));
        for (int &c : cap_slot) c = -1;
        if (const char *cl = getenv("MYNF_CAPLAYERS")) {   // comma-separated target ids; captured at the next layer's attention input
            for (const char *p = cl; *p;) { const int id = atoi(p); cap_slot[id + 1] = ncap++; while (*p && *p != ',') p++; if (*p) p++; }
        }
        if (ncap) capbuf = alloc((size_t)Bm * ncap * E * 4);
        if (!o.dflash.empty()) load_dflash(o.dflash);
        hc_part = alloc(8 * 8 * 264 * 4);
        ple_st = alloc(2 * 9 * 8192 * 4); ple_rp = alloc(2 * 8 * 8192 * 4); grp = alloc((512 + (size_t)Bm * 16) * 4);
        make_resident();
        if (resid && getenv("MYNF_UNPIN")) {
            // Let go after load: the buffers stay mapped and uncompressed, and under memory pressure macOS can compress
            // their cold pages (rarely routed experts) instead of evicting the PLE table. The same warm speed here,
            // but the first prompt takes 5-6 s instead of 0.5 s
            [q removeResidencySet:resid];
            [resid endResidency];
        }
        warm_ple();
    }
    // All engine buffers in one residency set: wired and mapped for the GPU now. Freshly written, never-used buffers are
    // otherwise the first thing macOS compresses when the page cache fills (it compressed up to 28 GB of repacked
    // experts during load), and every later first touch pays to decompress them
    bool pin_ok() {
        if (resid) return true;
        if (getenv("MYNF_NORESIDENT")) return false;
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 512;
        NSError *err = nil;
        resid = [dev newResidencySetWithDescriptor:rd error:&err];
        if (!resid) fprintf(stderr, "residency set: %s\n", err.localizedDescription.UTF8String);
        return resid != nil;
    }
    void pin(id<MTLBuffer> b) { if (pin_ok()) [resid addAllocation:b]; else owned.push_back(b); }
    void pin_commit() { if (resid) { [resid commit]; [resid requestResidency]; } }
    void make_resident() {
        const double t0 = now_s();
        if (!pin_ok()) return;
        for (id<MTLBuffer> b : owned) [resid addAllocation:b];
        owned.clear();
        pin_commit();
        [q addResidencySet:resid];
        if (getenv("MYNF_STATS")) fprintf(stderr, "resident: %zu buffers, %.1f GB in %.1f s\n", owned.size(), resid.allocatedSize / 1e9, now_s() - t0);
    }
    void warm_ple() {
        if (!getenv("MYNF_NOPLEWARM")) {   // read the PLE table (random CPU reads every token) into memory in the background
            const uint8_t *p0 = R.files[ple_table->file].map + ple_table->offset; const uint64_t n = ple_table->nbytes;
            const double tw0 = now_s(); const bool st = getenv("MYNF_STATS");
            // 16 threads touching 8 MB pieces with read-ahead asked for: about 2 s from the SSD (one thread: over 30 s)
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                const uint64_t piece = 8ull << 20, np = (n + piece - 1) / piece, pg = getpagesize();
                dispatch_apply((size_t)16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
                    volatile uint8_t sink = 0;
                    for (uint64_t k = t; k < np; k += 16) {
                        const uint64_t o0 = k * piece, o1 = std::min(n, o0 + piece);
                        const uintptr_t a0 = (uintptr_t)(p0 + o0) & ~(uintptr_t)(pg - 1);
                        madvise((void *)a0, (uintptr_t)(p0 + o1) - a0, MADV_WILLNEED);
                        for (uint64_t o = o0; o < o1; o += pg) sink += p0[o];
                    }
                    (void)sink;
                });
                if (st) fprintf(stderr, "[PLE table in memory after %.1f s]\n", now_s() - tw0);
            });
        }
    }

    void reset() {
        n_past = 0; history.clear(); par = 0; n_rep = n_rep_next = 0;
        for (int il = 0; il < n_layer; il++)
            if (L[il].recr) { memset(S[il].b.contents, 0, S[il].b.length); memset(conv[il].b.contents, 0, conv[il].b.length); }
        memset(ple_st.b.contents, 0, ple_st.b.length);
    }
};

Engine::Engine(const Options &o) : d(new Impl) { d->init(o); tok.load(d->R); }
Engine::~Engine() { delete d; }
void Engine::reset() { d->reset(); }
int Engine::n_past() const { return d->n_past; }

int Engine::prefill(const std::vector<int> &toks, std::vector<float> *all_logits) {
    int last = -1;
    size_t i = 0;
    std::vector<float> lg;
    while (i < toks.size()) {
        int chunk = getenv("MYNF_MAXB") ? atoi(getenv("MYNF_MAXB")) : d->max_pb;
        if (all_logits) chunk = std::min(chunk, d->max_b);
        const int B = (int)std::min<size_t>(chunk, toks.size() - i);
        for (int k = 0; k < B; k++) d->history.push_back(toks[i + k]);
        last = d->forward_sync(B, all_logits != nullptr, all_logits ? &lg : nullptr);
        if (all_logits) all_logits->insert(all_logits->end(), lg.begin(), lg.end());
        i += B;
    }
    if (const char *fn = getenv("MYNF_LASTLOG")) {   // debug: logits of the last prompt position
        FILE *f = fopen(fn, "wb"); fwrite((uint8_t *)d->logits.b.contents + d->logits.off, 4, d->n_vocab, f); fclose(f);
    }
    return last;
}

int Engine::step(int token) {
    d->history.push_back(token);
    return d->forward_sync(1, false, nullptr);
}

void Engine::generate(int first, int n, const std::function<bool(int)> &on_token) {
    if (d->dflash) d->generate_dflash(first, n, on_token);
    else if (d->draft > 0 && d->has_mtp) d->generate_spec(first, n, d->draft, on_token);
    else d->generate(first, n, on_token);
}
void Engine::spec_stats(int &cycles, int &accepted) const {
    cycles = d->spec_cycles; accepted = d->spec_accepted;
    if (cycles && getenv("MYNF_STATS"))
        fprintf(stderr, "per cycle: draft gpu %.2f wall %.2f ms | verify gpu %.2f wall %.2f ms | %.2f drafts verified\n", d->t_gpu_draft / cycles * 1e3,
                d->t_wall_draft / cycles * 1e3, d->t_gpu_verify / cycles * 1e3, d->t_wall_verify / cycles * 1e3, (double)d->spec_drafted / cycles);
}

void Engine::profile(int token, int iters) {
    if (getenv("MYNF_PDRAFT") && d->dflash) {   // debug: GPU time of one DFlash2 block draft, by part
        auto dms = [&](const std::string &only) {
            d->only = only; double tot = 0;
            for (int i = 0; i < iters + 3; i++) {
                d->d_fill_block(token);
                d->cb = [d->q commandBufferWithUnretainedReferences];
                d->enc = [d->cb computeCommandEncoderWithDispatchType:(d->conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial)];
                d->encode_dblock(std::max(0, d->n_past - 1), token);
                [d->enc endEncoding]; [d->cb commit]; [d->cb waitUntilCompleted];
                if (i >= 3) tot += d->cb.GPUEndTime - d->cb.GPUStartTime;
            }
            d->only.clear(); return tot / iters * 1000.0;
        };
        fprintf(stderr, "draft block GPU time %.3f ms\n", dms(""));
        for (const char *c : {"d_mv", "d_attn", "d_elem", "d_head", "d_topk", "d_sel"}) fprintf(stderr, "  %-7s %7.3f ms\n", c, dms(c));
        return;
    }
    static const char *cats[] = {"hc_elem", "hc_mv", "gdn_mv", "gdn_core", "attn_mv", "attn_core", "moe_route", "moe_exp",
                                 "moe_shared", "moe_elem", "ple", "head", "other", "attn_qsa"};
    auto gpu_ms = [&](const std::string &only) {
        d->only = only;
        double tot = 0;
        for (int i = 0; i < iters + 3; i++) {
            d->history.push_back(token);
            d->fill_ple(1);
            const int PB = getenv("MYNF_PB") ? atoi(getenv("MYNF_PB")) : 1;
            std::vector<int> pbt;
            if (const char *f = getenv("MYNF_PBTOK")) { std::ifstream in(f, std::ios::binary); int v; while (in.read((char *)&v, 4)) pbt.push_back(v); }
            for (int k = 0; k < PB; k++)
                ptr<int>(d->tok)[k] = (int)pbt.size() > 100 + k ? pbt[100 + k] : getenv("MYNF_PBSAME") ? token : (token + 977 * k) % 200000;
            id<MTLCommandBuffer> c = d->encode(PB, std::min(d->n_past, d->max_ctx - 10), d->tok, 0, false, at(d->tok_ring, 0));
            [c commit];
            [c waitUntilCompleted];
            if (i >= 3) tot += c.GPUEndTime - c.GPUStartTime;
        }
        d->only.clear();
        return tot / iters * 1000.0;
    };
    d->counts.clear();
    const double full = gpu_ms("");
    std::map<std::string, int> counts = d->counts;
    int total = 0; for (auto &kv : counts) total += kv.second;
    fprintf(stderr, "full forward GPU time %.3f ms (%.1f tok/s), %d dispatches\n", full, 1000.0 / full, total / (iters + 3));
    if (getenv("MYNF_EXPSTAT")) {
        const int *g = ptr<int>(d->grp); int mx = 0; std::string h;
        for (int u = 0; u < g[0]; u++) { mx = std::max(mx, g[65 + u]); h += std::to_string(g[65 + u]); }
        fprintf(stderr, "last layer groups: %d, largest %d [%s]\n", g[0], mx, h.c_str());
    }
    double sum = 0;
    for (const char *c : cats) {
        const double t = gpu_ms(c);
        sum += t;
        fprintf(stderr, "  %-11s %4d disp  %7.3f ms  (%4.1f%%)\n", c, counts[c] / (iters + 3), t, 100.0 * t / full);
    }
    fprintf(stderr, "  sum of parts %.3f ms\n", sum);
}
