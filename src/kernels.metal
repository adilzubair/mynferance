// mynferance Metal kernels for qwen4exp decode.
// The quantized dot-product inner loops (Q8_0 / Q4_K / Q5_K / Q6_K) are adapted from ggml-metal
// (llama.cpp, MIT license, Copyright (c) 2023-2026 The ggml authors).
#include <metal_stdlib>
using namespace metal;

#define QK_K 256
#define FOR_UNROLL _Pragma("clang loop unroll(full)") for

typedef struct { half d; int8_t qs[32]; } block_q8_0;
typedef struct { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct { half d; half dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } block_q5_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; } block_q6_K;
typedef struct { half d; uint8_t qs[16]; } block_iq4_nl;

constant float kvalues_iq4nl_f[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

static inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// A verify step's token tree (speculative decoding). Row 0 is the anchor; rows are in topological order, so the rows of a
// path read in ascending order are its rows by depth. anc[r]: bit j set for every row on the path from the anchor to r
// (r included); dep[r]: its depth. rep[t]: the previous step's accepted rows, in path order, that this step replays
// (commits). A chain has anc[r] = (2 << r) - 1, dep[r] = r, rep[t] = t.
struct TreeArgs { uint chain; uint pad0, pad1, pad2; uint rep[16]; uint anc[16]; uint dep[16]; };
static inline uint path_row(uint anc, uint d) { for (uint i = 0; i < d; i++) anc &= anc - 1; return ctz(anc); }

// ============================================================================ matvec
// Y[m][b][r] = scale * dot(W_m[r, :], X[m / x_div][b, :])
// grid: x = ceil(N / (NR*NSG)), y = 1, z = number of matrices m. threadgroup = 32*NSG threads.
struct MVArgs {
    uint  K;          // input length
    uint  N;          // rows
    ulong row_bytes;  // bytes per weight row
    ulong w_mstride;  // bytes between matrices (experts)
    uint  use_idx;    // W matrix index = idx[m] instead of m
    uint  x_div;      // X matrix index = m / x_div
    uint  x_mstride;  // floats between X matrices
    uint  x_bstride;  // floats between columns of X
    uint  y_mstride;  // floats between Y matrices
    uint  y_bstride;  // floats between columns of Y
    uint  B;          // active columns (<= NB)
    float scale;
};

template <int NR, int NB>
static inline void mv_write(constant MVArgs &a, device float *y, int first_row, thread float (&sumf)[NR][NB], ushort tiisg) {
    for (int b = 0; b < NB; b++) {
        if (b >= (int)a.B) break;
        for (int r = 0; r < NR; r++) {
            float s = simd_sum(sumf[r][b]);
            if (tiisg == 0 && first_row + r < (int)a.N) y[b * a.y_bstride + first_row + r] = s * a.scale;
        }
    }
}

#define MV_PROLOGUE(NSG, NR)                                                                             \
    const uint m = tgpig.z;                                                                              \
    const int first_row = (tgpig.x * NSG + sgitg) * NR;                                                  \
    if (first_row >= (int)a.N) return;                                                                   \
    const uint wi = a.use_idx ? (uint)idx[m] : m;                                                        \
    device const char *wbase = W + (ulong)wi * a.w_mstride + (ulong)first_row * a.row_bytes;            \
    device const float *xb = X + (ulong)(m / a.x_div) * a.x_mstride;                                     \
    device float *yb = Y + (ulong)m * a.y_mstride;

#define MV_PARAMS                                                                                        \
    constant MVArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const float *X [[buffer(2)]], \
    device float *Y [[buffer(3)]], device const int *idx [[buffer(4)]],                                   \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],            \
    ushort sgitg [[simdgroup_index_in_threadgroup]]

// ---------------------------------------------------------------- Q8_0
template <int NB>
kernel void mv_q8_0(MV_PARAMS) {
    constexpr int NSG = 4, NR = 2, NQ = 8;
    MV_PROLOGUE(NSG, NR)
    const int nb = a.K / 32;
    const short ix = tiisg / 4, il = tiisg % 4;
    float sumf[NR][NB] = {{0.f}};
    for (int ib = ix; ib < nb; ib += 8) {
        float w[NR][NQ]; float d[NR];
        FOR_UNROLL (int r = 0; r < NR; r++) {
            device const block_q8_0 *blk = (device const block_q8_0 *)(wbase + r * a.row_bytes) + ib;
            device const int8_t *qs = blk->qs + il * NQ;
            d[r] = blk->d;
            FOR_UNROLL (int i = 0; i < NQ; i++) w[r][i] = qs[i];
        }
        for (int b = 0; b < NB; b++) {
            if (b >= (int)a.B) break;
            device const float *yp = xb + b * a.x_bstride + ib * 32 + il * NQ;
            float4 y0 = *(device const float4 *)yp, y1 = *(device const float4 *)(yp + 4);
            FOR_UNROLL (int r = 0; r < NR; r++) {
                float s = w[r][0] * y0[0] + w[r][1] * y0[1] + w[r][2] * y0[2] + w[r][3] * y0[3] +
                          w[r][4] * y1[0] + w[r][5] * y1[1] + w[r][6] * y1[2] + w[r][7] * y1[3];
                sumf[r][b] += s * d[r];
            }
        }
    }
    mv_write<NR, NB>(a, yb, first_row, sumf, tiisg);
}

// ---------------------------------------------------------------- Q4_K
template <int NB>
kernel void mv_q4_K(MV_PARAMS) {
    constexpr int NSG = 2, NR = 2;
    MV_PROLOGUE(NSG, NR)
    constexpr uint16_t kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const short ix = tiisg / 8, it = tiisg % 8, iq = it / 4, ir = it % 4;
    const int nb = a.K / QK_K;
    float sumf[NR][NB] = {{0.f}};
    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;
    for (int ib = ix; ib < nb; ib += 4) {
        for (int b = 0; b < NB; b++) {
            if (b >= (int)a.B) break;
            device const float *y4 = xb + b * a.x_bstride + ib * QK_K + 64 * iq + 8 * ir;
            float yl[16], yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
                yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
                yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
            }
            FOR_UNROLL (int r = 0; r < NR; r++) {
                device const block_q4_K *blk = (device const block_q4_K *)(wbase + r * a.row_bytes) + ib;
                device const uint16_t *sc = (device const uint16_t *)blk->scales + iq;
                device const uint16_t *q1 = (device const uint16_t *)blk->qs + 16 * iq + 4 * ir;
                device const uint16_t *q2 = q1 + 32;
                sc16[0] = sc[0] & kmask1;
                sc16[1] = sc[2] & kmask1;
                sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                float4 acc1 = {0.f}, acc2 = {0.f};
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                    acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                    acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                    acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                    acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                    acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                    acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                    acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
                }
                sumf[r][b] += (float)blk->d * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                               (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                               (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                               (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                              (float)blk->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            }
        }
    }
    mv_write<NR, NB>(a, yb, first_row, sumf, tiisg);
}

// ---------------------------------------------------------------- Q5_K
template <int NB>
kernel void mv_q5_K(MV_PARAMS) {
    constexpr int NSG = 2, NR = 1;
    MV_PROLOGUE(NSG, NR)
    constexpr uint16_t kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const int nb = a.K / QK_K;
    const short tid = tiisg / 4, ix = tiisg % 4, iq = tid / 4, ir = tid % 4;
    const short l0 = 8 * ir, q_offset = 32 * iq + l0, y_offset = 64 * iq + l0;
    const uint8_t hm1 = 1u << (2 * iq), hm2 = hm1 << 1, hm3 = hm1 << 4, hm4 = hm2 << 4;
    float sumf[NR][NB] = {{0.f}};
    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;
    for (int i = ix; i < nb; i += 4) {
        for (int b = 0; b < NB; b++) {
            if (b >= (int)a.B) break;
            device const float *y1 = xb + b * a.x_bstride + i * QK_K + y_offset;
            device const float *y2 = y1 + 128;
            float yl[16], yh[16];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short l = 0; l < 8; ++l) {
                yl[l + 0] = y1[l + 0];  sumy[0] += yl[l + 0];
                yl[l + 8] = y1[l + 32]; sumy[1] += yl[l + 8];
                yh[l + 0] = y2[l + 0];  sumy[2] += yh[l + 0];
                yh[l + 8] = y2[l + 32]; sumy[3] += yh[l + 8];
            }
            FOR_UNROLL (int r = 0; r < NR; r++) {
                device const block_q5_K *blk = (device const block_q5_K *)(wbase + r * a.row_bytes) + i;
                device const uint8_t *q1 = blk->qs + q_offset;
                device const uint8_t *q2 = q1 + 64;
                device const uint8_t *qh = blk->qh + l0;
                device const uint16_t *sa = (device const uint16_t *)blk->scales + iq;
                sc16[0] = sa[0] & kmask1;
                sc16[1] = sa[2] & kmask1;
                sc16[2] = ((sa[4] >> 0) & kmask2) | ((sa[0] & kmask3) >> 2);
                sc16[3] = ((sa[4] >> 4) & kmask2) | ((sa[2] & kmask3) >> 2);
                float4 acc1 = {0.f}, acc2 = {0.f};
                FOR_UNROLL (short l = 0; l < 8; ++l) {
                    uint8_t h = qh[l];
                    acc1[0] += yl[l + 0] * (q1[l] & 0x0F);
                    acc1[1] += yl[l + 8] * (q1[l] & 0xF0);
                    acc1[2] += yh[l + 0] * (q2[l] & 0x0F);
                    acc1[3] += yh[l + 8] * (q2[l] & 0xF0);
                    acc2[0] += h & hm1 ? yl[l + 0] : 0.f;
                    acc2[1] += h & hm2 ? yl[l + 8] : 0.f;
                    acc2[2] += h & hm3 ? yh[l + 0] : 0.f;
                    acc2[3] += h & hm4 ? yh[l + 8] : 0.f;
                }
                sumf[r][b] += (float)blk->d * (sc8[0] * (acc1[0] + 16.f * acc2[0]) + sc8[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                                               sc8[4] * (acc1[2] + 16.f * acc2[2]) + sc8[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
                              (float)blk->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            }
        }
    }
    mv_write<NR, NB>(a, yb, first_row, sumf, tiisg);
}

// ---------------------------------------------------------------- Q6_K
template <int NB>
kernel void mv_q6_K(MV_PARAMS) {
    constexpr int NSG = 2, NR = 2;
    MV_PROLOGUE(NSG, NR)
    constexpr uint8_t kmask1 = 0x03, kmask2 = 0x0C, kmask3 = 0x30, kmask4 = 0xC0;
    const int nb = a.K / QK_K;
    const short tid = tiisg / 2, ix = tiisg % 2, ip = tid / 8, il = tid % 8;
    const short l0 = 4 * il, is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    float sumf[NR][NB] = {{0.f}};
    for (int i = ix; i < nb; i += 2) {
        for (int b = 0; b < NB; b++) {
            if (b >= (int)a.B) break;
            device const float *y = xb + b * a.x_bstride + i * QK_K + y_offset;
            float yl[16];
            for (short l = 0; l < 4; ++l) {
                yl[4 * l + 0] = y[l + 0];
                yl[4 * l + 1] = y[l + 32];
                yl[4 * l + 2] = y[l + 64];
                yl[4 * l + 3] = y[l + 96];
            }
            FOR_UNROLL (int r = 0; r < NR; r++) {
                device const block_q6_K *blk = (device const block_q6_K *)(wbase + r * a.row_bytes) + i;
                device const uint8_t *q1 = blk->ql + q_offset_l;
                device const uint8_t *q2 = q1 + 32;
                device const uint8_t *qh = blk->qh + q_offset_h;
                device const int8_t *sc = blk->scales + is;
                float4 sums = {0.f, 0.f, 0.f, 0.f};
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    sums[0] += yl[4 * l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                    sums[1] += yl[4 * l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                    sums[2] += yl[4 * l + 2] * ((int8_t)((q1[l] >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                    sums[3] += yl[4 * l + 3] * ((int8_t)((q2[l] >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
                }
                sumf[r][b] += (float)blk->d * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
            }
        }
    }
    mv_write<NR, NB>(a, yb, first_row, sumf, tiisg);
}

// ---------------------------------------------------------------- F32 / BF16 (K multiple of 128)
template <typename T4, int NB>
static inline void mv_float_impl(MV_PARAMS) {
    constexpr int NSG = 4, NR = 2;
    MV_PROLOGUE(NSG, NR)
    float sumf[NR][NB] = {{0.f}};
    for (uint k = tiisg * 4; k < a.K; k += 128) {
        float4 w[NR];
        FOR_UNROLL (int r = 0; r < NR; r++) w[r] = float4(*(device const T4 *)(wbase + r * a.row_bytes + k * sizeof(T4) / 4));
        for (int b = 0; b < NB; b++) {
            if (b >= (int)a.B) break;
            float4 y = *(device const float4 *)(xb + b * a.x_bstride + k);
            FOR_UNROLL (int r = 0; r < NR; r++) sumf[r][b] += dot(w[r], y);
        }
    }
    mv_write<NR, NB>(a, yb, first_row, sumf, tiisg);
}
template <int NB> kernel void mv_f32(MV_PARAMS) { mv_float_impl<float4, NB>(a, W, X, Y, idx, tgpig, tiisg, sgitg); }
template <int NB> kernel void mv_bf16(MV_PARAMS) { mv_float_impl<bfloat4, NB>(a, W, X, Y, idx, tgpig, tiisg, sgitg); }

#define INST_MV(name, NB) template [[host_name(#name "_" #NB)]] kernel void name<NB>(MV_PARAMS);
#define INST_MV_ALL(name) INST_MV(name, 1) INST_MV(name, 2) INST_MV(name, 4) INST_MV(name, 8)
INST_MV_ALL(mv_q8_0)
INST_MV_ALL(mv_q4_K)
INST_MV_ALL(mv_q5_K)
INST_MV_ALL(mv_q6_K)
INST_MV_ALL(mv_f32)
INST_MV_ALL(mv_bf16)

// ============================================================================ helpers
// threadgroup-wide sum for up to 1024 threads (32 simdgroups). shm needs 32 floats.
static inline float tg_sum(float v, threadgroup float *shm, ushort tid, ushort ntg) {
    v = simd_sum(v);
    const ushort sg = tid / 32, ln = tid % 32, nsg = (ntg + 31) / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) shm[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = ln < nsg ? shm[ln] : 0.f;
    return simd_sum(r);
}
static inline float tg_max(float v, threadgroup float *shm, ushort tid, ushort ntg) {
    v = simd_max(v);
    const ushort sg = tid / 32, ln = tid % 32, nsg = (ntg + 31) / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) shm[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = ln < nsg ? shm[ln] : -INFINITY;
    return simd_max(r);
}

// ============================================================================ embedding
// res[b][s][i] = tok_embd[tok[b]][i] for s in 0..3 ; one threadgroup per token, 256 threads
kernel void k_embed(device const block_iq4_nl *E [[buffer(0)]], device const int *tok [[buffer(1)]],
                    device float *res [[buffer(2)]], constant uint &n_embd [[buffer(3)]],
                    uint b [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint nblk = n_embd / 32;
    device const block_iq4_nl *row = E + (ulong)tok[b] * nblk;
    for (uint j = tid; j < n_embd; j += 256) {
        const block_iq4_nl blk = row[j / 32];
        const uint e = j % 32;
        const uint8_t q = e < 16 ? (blk.qs[e] & 0xF) : (blk.qs[e - 16] >> 4);
        const float v = (float)blk.d * kvalues_iq4nl_f[q];
        for (uint s = 0; s < 4; s++) res[(b * 4 + s) * n_embd + j] = v;
    }
}

// ============================================================================ hyper-connections
// xn[b][s*E + i] = res[b][s][i] * rsqrt(mean_i res[b][s][i]^2 + eps) * w[s*E + i]
// grid (4, B), 256 threads
kernel void k_hc_norm(device const float *res [[buffer(0)]], device const float *w [[buffer(1)]],
                      device float *xn [[buffer(2)]], constant float &eps [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    const uint E = 2048, s = tg.x, b = tg.y;
    device const float *x = res + (b * 4 + s) * E;
    float ss = 0.f;
    for (uint i = tid; i < E; i += 256) ss += x[i] * x[i];
    ss = tg_sum(ss, shm, tid, 256);
    const float r = rsqrt(ss / E + eps);
    for (uint i = tid; i < E; i += 256) xn[b * 4 * E + s * E + i] = x[i] * r * w[s * E + i];
}

// lo_act[b][j] = silu(li[b][j]), j < 256 (li already scaled by 1/hc). grid B, 256 threads
kernel void k_silu_lo(device const float *li [[buffer(0)]], device float *lo [[buffer(1)]], constant uint &li_stride [[buffer(2)]],
                      uint b [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    lo[b * 256 + tid] = silu_f(li[b * li_stride + tid]);
}

// mixed[b][i] = 1/4 * sum_s xn[b][s*E+i] * sigmoid(gate[b][s*E+i]); grid ceil(E/256), B
kernel void k_hc_mix(device const float *xn [[buffer(0)]], device const float *gate [[buffer(1)]], device float *mixed [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint E = 2048, i = tg.x * 256 + tid, b = tg.y;
    float acc = 0.f;
    for (uint s = 0; s < 4; s++) acc += xn[b * 4 * E + s * E + i] * sigmoid_f(gate[b * 4 * E + s * E + i]);
    mixed[b * E + i] = acc * 0.25f;
}

// res[b][s][i] += out[b][i] * 2*sigmoid(inj[b][s]); grid ceil(E/256), B
kernel void k_hc_combine(device float *res [[buffer(0)]], device const float *out [[buffer(1)]], device const float *li [[buffer(2)]],
                         constant uint &li_stride [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint E = 2048, i = tg.x * 256 + tid, b = tg.y;
    const float o = out[b * E + i];
    for (uint s = 0; s < 4; s++) res[(b * 4 + s) * E + i] += o * 2.0f * sigmoid_f(li[b * li_stride + 256 + s]);
}

// ============================================================================ Gated DeltaNet (one layer, B tokens)
// grid: 32 threadgroups (one per value head), 128 threads (one per value row j)
struct GDNArgs { uint B; float eps; uint conv_in; uint conv_out; };
kernel void k_gdn(constant GDNArgs &a [[buffer(0)]],
                  device const float *qkvz [[buffer(1)]],   // [B][12288]
                  device const float *ba [[buffer(2)]],     // [B][64]
                  device float *conv_st [[buffer(3)]],      // [2][3][8192] ping-pong
                  device float *S [[buffer(4)]],            // [32][128][128]
                  device const float *cw [[buffer(5)]],     // [8192][4]
                  device const float *dt [[buffer(6)]], device const float *A [[buffer(7)]],
                  device const float *nw [[buffer(8)]],     // [128]
                  device float *out [[buffer(9)]],          // [B][4096]
                  uint h [[threadgroup_position_in_grid]], ushort j [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float qs[128], ks[128];
    const uint kh = h % 16;
    const uint cq = kh * 128 + j, ck = 2048 + kh * 128 + j, cv = 4096 + h * 128 + j;
    device const float *st_in = conv_st + a.conv_in * 3 * 8192;
    device float *st_out = conv_st + a.conv_out * 3 * 8192;
    // history (3 previous conv inputs) for my three channels
    float hq[3], hk[3], hv[3];
    for (int t = 0; t < 3; t++) { hq[t] = st_in[t * 8192 + cq]; hk[t] = st_in[t * 8192 + ck]; hv[t] = st_in[t * 8192 + cv]; }
    const float4 wq = *(device const float4 *)(cw + cq * 4), wk = *(device const float4 *)(cw + ck * 4), wv = *(device const float4 *)(cw + cv * 4);
    device float *Srow = S + ((ulong)h * 128 + j) * 128;
    float srow[128];
    for (int i = 0; i < 128; i++) srow[i] = Srow[i];
    const float dtb = dt[h], Ah = A[h], nwj = nw[j];
    for (uint b = 0; b < a.B; b++) {
        device const float *x = qkvz + b * 12288;
        const float xq = x[cq], xk = x[ck], xv = x[cv];
        float q = silu_f(wq[0] * hq[0] + wq[1] * hq[1] + wq[2] * hq[2] + wq[3] * xq);
        float k = silu_f(wk[0] * hk[0] + wk[1] * hk[1] + wk[2] * hk[2] + wk[3] * xk);
        float v = silu_f(wv[0] * hv[0] + wv[1] * hv[1] + wv[2] * hv[2] + wv[3] * xv);
        hq[0] = hq[1]; hq[1] = hq[2]; hq[2] = xq;
        hk[0] = hk[1]; hk[1] = hk[2]; hk[2] = xk;
        hv[0] = hv[1]; hv[1] = hv[2]; hv[2] = xv;
        const float qn = tg_sum(q * q, shm, j, 128);
        const float kn = tg_sum(k * k, shm, j, 128);
        q = q * rsqrt(qn + a.eps) * rsqrt(128.0f);
        k = k * rsqrt(kn + a.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qs[j] = q; ks[j] = k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float beta = sigmoid_f(ba[b * 64 + h]);
        const float decay = exp(softplus_f(ba[b * 64 + 32 + h] + dtb) * Ah);
        float sk = 0.f;
        for (int i = 0; i < 128; i++) { srow[i] *= decay; sk += srow[i] * ks[i]; }
        const float d = (v - sk) * beta;
        float o = 0.f;
        for (int i = 0; i < 128; i++) { srow[i] += ks[i] * d; o += srow[i] * qs[i]; }
        const float on = tg_sum(o * o, shm, j, 128);
        const float z = x[8192 + h * 128 + j];
        out[b * 4096 + h * 128 + j] = o * rsqrt(on / 128.0f + a.eps) * nwj * sigmoid_f(z);
    }
    for (int i = 0; i < 128; i++) Srow[i] = srow[i];
    // write conv history: v channels by every head, q/k channels by heads 0..15
    for (int t = 0; t < 3; t++) {
        st_out[t * 8192 + cv] = hv[t];
        if (h < 16) { st_out[t * 8192 + cq] = hq[t]; st_out[t * 8192 + ck] = hk[t]; }
    }
}

// ============================================================================ full attention
// prep: q/k rmsnorm + neox rope on first n_rot dims, write K/V to cache (half). grid (16 + 2 + 2, B), 256 threads
struct AttnArgs { uint B; uint pos0; float eps; float base; uint n_rot; uint kv_stride; float scale; uint n_kv_max; };
kernel void k_attn_prep(constant AttnArgs &a [[buffer(0)]], device const float *qf [[buffer(1)]], device const float *kf [[buffer(2)]],
                        device const float *vf [[buffer(3)]], device const float *qn [[buffer(4)]], device const float *kn [[buffer(5)]],
                        device float *q_out [[buffer(6)]], device half *Kc [[buffer(7)]], device half *Vc [[buffer(8)]],
                        constant TreeArgs &ta [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float row[256];
    const uint hh = tg.x, b = tg.y, pos = a.pos0 + b, rpos = a.pos0 + (b < 16 ? ta.dep[b] : b);   // cache slot, RoPE position
    float x; device const float *w;
    if (hh < 16) { x = qf[b * 8192 + hh * 512 + d]; w = qn; }
    else if (hh < 18) { x = kf[b * 512 + (hh - 16) * 256 + d]; w = kn; }
    else { Vc[(ulong)pos * a.kv_stride + (hh - 18) * 256 + d] = (half)vf[b * 512 + (hh - 18) * 256 + d]; return; }
    const float ss = tg_sum(x * x, shm, d, 256);
    x = x * rsqrt(ss / 256.0f + a.eps) * w[d];
    row[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_rot = a.n_rot / 2;
    if (d < a.n_rot) {
        const uint i = d % half_rot;
        const float theta = (float)rpos * pow(a.base, -2.0f * (float)i / (float)a.n_rot);
        const float c = cos(theta), s = sin(theta);
        x = d < half_rot ? row[d] * c - row[d + half_rot] * s : row[d - half_rot] * s + row[d] * c;
    }
    if (hh < 16) q_out[(b * 16 + hh) * 256 + d] = x;
    else Kc[(ulong)pos * a.kv_stride + (hh - 16) * 256 + d] = (half)x;
}

// decode attention (dense, causal): one threadgroup per (q head, token), 8 simdgroups; each simdgroup walks cells.
// out[b][h*256 + d] = softmax(q.k*scale) v * sigmoid(gate)
kernel void k_attn(constant AttnArgs &a [[buffer(0)]], device const float *q [[buffer(1)]], device const half *Kc [[buffer(2)]],
                   device const half *Vc [[buffer(3)]], device const float *qf [[buffer(4)]], device float *out [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 8;
    threadgroup float sm_m[NSG], sm_l[NSG];
    threadgroup float sm_o[NSG][256];
    const uint h = tg.x, b = tg.y, kvh = h / 8;
    const uint n_kv = a.pos0 + b + 1;
    float qv[8];
    for (int i = 0; i < 8; i++) qv[i] = q[(b * 16 + h) * 256 + tiisg * 8 + i] * a.scale;
    float m = -INFINITY, l = 0.f, o[8] = {0.f};
    for (uint c = sgitg; c < n_kv; c += NSG) {
        device const half *kr = Kc + (ulong)c * a.kv_stride + kvh * 256 + tiisg * 8;
        float s = 0.f;
        for (int i = 0; i < 8; i++) s += qv[i] * (float)kr[i];
        s = simd_sum(s);
        const float mn = max(m, s);
        const float f = exp(m - mn), p = exp(s - mn);
        l = l * f + p;
        device const half *vr = Vc + (ulong)c * a.kv_stride + kvh * 256 + tiisg * 8;
        for (int i = 0; i < 8; i++) o[i] = o[i] * f + p * (float)vr[i];
        m = mn;
    }
    if (tiisg == 0) { sm_m[sgitg] = m; sm_l[sgitg] = l; }
    for (int i = 0; i < 8; i++) sm_o[sgitg][tiisg * 8 + i] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float M = -INFINITY;
        for (int g = 0; g < NSG; g++) M = max(M, sm_m[g]);
        float L = 0.f;
        for (int g = 0; g < NSG; g++) L += sm_l[g] * (sm_m[g] == -INFINITY ? 0.f : exp(sm_m[g] - M));
        for (int i = 0; i < 8; i++) {
            const int dd = tiisg * 8 + i;
            float acc = 0.f;
            for (int g = 0; g < NSG; g++) acc += sm_o[g][dd] * (sm_m[g] == -INFINITY ? 0.f : exp(sm_m[g] - M));
            const float gate = qf[b * 8192 + h * 512 + 256 + dd];
            out[b * 4096 + h * 256 + dd] = acc / L * sigmoid_f(gate);
        }
    }
}

// ============================================================================ MoE
// router: softmax over 256 logits, top-8, normalized weights; shared-expert gate. grid B, 256 threads
kernel void k_moe_route(device const float *logits [[buffer(0)]], device const float *x [[buffer(1)]], device const float *wsg [[buffer(2)]],
                        device int *ids [[buffer(3)]], device float *wts [[buffer(4)]], device float *sgate [[buffer(5)]],
                        device half *xh [[buffer(6)]],
                        uint b [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    for (uint i = tid; i < 2048; i += 256) xh[b * 2048 + i] = half(x[b * 2048 + i]);   // for the matrix-unit MoE (moe_mpp.metal)
    const float lg = logits[b * 256 + tid];
    const float mx = tg_max(lg, shm, tid, 256);
    const float e = exp(lg - mx);
    const float se = tg_sum(e, shm, tid, 256);
    float p = e / se;
    float cur = p;
    float sel_w[8]; int sel_i[8]; float wsum = 0.f;
    for (int k = 0; k < 8; k++) {
        const float best = tg_max(cur, shm, tid, 256);
        // lowest index among ties
        const float cand = (cur == best) ? (float)tid : 1e9f;
        const float bi = -tg_max(-cand, shm, tid, 256);
        sel_i[k] = (int)bi; sel_w[k] = best; wsum += best;
        if ((float)tid == bi) cur = -1.0f;
    }
    // shared expert gate
    float acc = 0.f;
    for (uint i = tid; i < 2048; i += 256) acc += x[b * 2048 + i] * wsg[i];
    acc = tg_sum(acc, shm, tid, 256);
    if (tid == 0) {
        wsum = max(wsum, 6.103515625e-5f);
        for (int k = 0; k < 8; k++) { ids[b * 8 + k] = sel_i[k]; wts[b * 8 + k] = sel_w[k] / wsum; }
        sgate[b] = sigmoid_f(acc);
    }
}

// h[i] = silu(g[i]) * u[i]
kernel void k_swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]], device float *h [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    h[i] = silu_f(g[i]) * u[i];
}

// out[b][i] = sum_k wts[b][k] * D[b*8+k][i] + sgate[b] * Ds[b][i]; then hc combine into res. grid (E/256, B)
kernel void k_moe_combine(device const float *D [[buffer(0)]], device const float *Ds [[buffer(1)]], device const float *wts [[buffer(2)]],
                          device const float *sgate [[buffer(3)]], device float *res [[buffer(4)]], device const float *li [[buffer(5)]],
                          constant uint &li_stride [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint E = 2048, i = tg.x * 256 + tid, b = tg.y;
    float o = sgate[b] * Ds[b * E + i];
    for (int k = 0; k < 8; k++) o += wts[b * 8 + k] * D[(b * 8 + k) * E + i];
    for (uint s = 0; s < 4; s++) res[(b * 4 + s) * E + i] += o * 2.0f * sigmoid_f(li[b * li_stride + 256 + s]);
}

// ============================================================================ PLE (per-layer n-gram embedding), one layer
// key [B][8192], val [B][2048]; conv state ping-pong [2][9][8192]; grid B (sequential conv within one TG), 1024 threads
struct PLEArgs { uint B; float eps; uint st_in; uint st_out; };
kernel void k_ple(constant PLEArgs &a [[buffer(0)]], device const float *key [[buffer(1)]], device const float *val [[buffer(2)]],
                  device float *res [[buffer(3)]], device const float *wk [[buffer(4)]], device const float *wq [[buffer(5)]],
                  device const float *wc [[buffer(6)]], device const half *cw [[buffer(7)]], device float *st [[buffer(8)]],
                  device float *nrm_buf [[buffer(9)]],  // scratch [B][8192]
                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float gate_s[4];
    const uint E = 2048;
    device const float *st_in = st + a.st_in * 9 * 8192;
    device float *st_out = st + a.st_out * 9 * 8192;
    for (uint b = 0; b < a.B; b++) {
        // per-stream gate
        for (uint s = 0; s < 4; s++) {
            float kk = 0.f, qq = 0.f, kq = 0.f;
            for (uint i = tid; i < E; i += 1024) {
                const float k = key[b * 8192 + s * E + i], q = res[(b * 4 + s) * E + i];
                kk += k * k; qq += q * q; kq += k * q * wk[s * E + i] * wq[s * E + i];
            }
            kk = tg_sum(kk, shm, tid, 1024); qq = tg_sum(qq, shm, tid, 1024); kq = tg_sum(kq, shm, tid, 1024);
            const float sc = kq * rsqrt(kk / E + a.eps) * rsqrt(qq / E + a.eps) / sqrt((float)E);
            if (tid == 0) gate_s[s] = sigmoid_f(sign(sc) * sqrt(max(fabs(sc), 1e-6f)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // gated value per stream, then grouped rms norm * wc
        for (uint s = 0; s < 4; s++) {
            const float g = gate_s[s];
            float ss = 0.f;
            for (uint i = tid; i < E; i += 1024) { const float v = val[b * E + i] * g; ss += v * v; }
            ss = tg_sum(ss, shm, tid, 1024);
            const float r = rsqrt(ss / E + a.eps);
            for (uint i = tid; i < E; i += 1024) nrm_buf[b * 8192 + s * E + i] = val[b * E + i] * g * r * wc[s * E + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        // dilated causal depthwise conv: taps at t-9, t-6, t-3, t
        for (uint c = tid; c < 8192; c += 1024) {
            float xs[4];
            for (int k = 0; k < 4; k++) {
                const int back = (3 - k) * 3;           // positions back
                const int tb = (int)b - back;            // index within this batch
                xs[k] = tb >= 0 ? nrm_buf[tb * 8192 + c] : st_in[(9 + tb) * 8192 + c];
            }
            float acc = 0.f;
            for (int k = 0; k < 4; k++) acc += (float)cw[c * 4 + k] * xs[k];
            const uint s = c / E, i = c % E;
            res[(b * 4 + s) * E + i] += val[b * E + i] * gate_s[s] + silu_f(acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    // new history: last 9 normalized inputs
    for (uint c = tid; c < 8192; c += 1024) {
        for (int t = 0; t < 9; t++) {
            const int tb = (int)a.B - 9 + t;
            st_out[t * 8192 + c] = tb >= 0 ? nrm_buf[tb * 8192 + c] : st_in[(9 + tb) * 8192 + c];
        }
    }
}

// ============================================================================ argmax over vocab
// stage 1: grid nchunks, 256 threads, each chunk of 4096 logits -> (max, idx)
kernel void k_argmax1(device const float *x [[buffer(0)]], device float2 *part [[buffer(1)]], constant uint &n [[buffer(2)]],
                      uint g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    float best = -INFINITY; float bi = 1e30f;
    for (uint i = g * 4096 + tid; i < min(n, (g + 1) * 4096); i += 256) {
        if (x[i] > best) { best = x[i]; bi = (float)i; }
    }
    const float m = tg_max(best, shm, tid, 256);
    const float cand = best == m ? bi : 1e30f;
    const float mi = -tg_max(-cand, shm, tid, 256);
    if (tid == 0) part[g] = float2(m, mi);
}
kernel void k_argmax2(device const float2 *part [[buffer(0)]], device int *out [[buffer(1)]], constant uint &np [[buffer(2)]],
                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    float best = -INFINITY, bi = 1e30f;
    for (uint i = tid; i < np; i += 256) { const float2 p = part[i]; if (p.x > best || (p.x == best && p.y < bi)) { best = p.x; bi = p.y; } }
    const float m = tg_max(best, shm, tid, 256);
    const float cand = best == m ? bi : 1e30f;
    const float mi = -tg_max(-cand, shm, tid, 256);
    if (tid == 0) out[0] = (int)mi;
}
