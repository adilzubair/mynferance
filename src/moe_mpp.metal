// ============================================================================ MoE on the M5 matrix units
// Verify batches (1..8 rows) route their tokens to overlapping experts. k_moe_group lists each distinct expert once with
// the tokens routed to it; one simdgroup takes 32 output columns of one expert (or of the shared expert) and runs
// MetalPerformancePrimitives matmul2d(16, 32, 16) with the weights as the right operand: each lane decodes the weights
// its cooperative-tensor elements hold straight into registers (half, via the 0x6400 trick), with no threadgroup stage
// and no barrier in the K loop, so many simdgroups stay resident. Each expert's weights are read and decoded once for
// all of its tokens. The lane layout, the register-decoded operand and the 0x6400 trick follow Splash
// (gguf_matrix_tile.h, gguf_staged.h; Apache-2.0). Gate and up run in separate simdgroups that split K, summed at the
// end. k_ygu / k_ydown read the GGUF layout (MYNF_NOREPACK); k_rgu / k_rdown read repack.hpp's tiles, ~30% faster.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// matmul2d(16, 32, 16) with the right operand a cooperative tensor each lane fills by decoding its own weights: no
// threadgroup stage and no barrier in the K loop, so many simdgroups stay resident to hide DRAM latency. The left
// operand (16 rows: the batch padded) is read by MPP from device memory. Lane layout from Splash's gguf_matrix_tile.h
// (Apache-2.0): x = 8 bit 3 + 4 bit 0 of the lane, y = 4 bit 4 + bits 1-2; right element 4j + i is column y + 8j, input
// x + i of the 16-input step; destination element e is row y + 8 ((e >> 2) & 1), column x + 16 (e >> 3) + (e & 3).
static inline ushort2 ycoord(ushort lane) { return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3)); }
// 4 byte codes of v (each < 1024) to half4, exactly: or-ing a code into half 1024's mantissa makes 1024 + code
static inline half4 ycodes(uint v) {
    const half2 a = as_type<half2>((v & 0x00FF00FFu) | 0x64006400u) - half2(1024.h), b = as_type<half2>(((v >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.h);
    return half4(a.x, b.x, a.y, b.y);
}
static inline void yscale(uint4 h, uint j, thread half &S, thread half &M) {
    const uint bj = (j & 3) * 8;
    uint sc, m;
    if (j < 4) { sc = (h.y >> bj) & 63; m = (h.z >> bj) & 63; }
    else { sc = ((h.w >> bj) & 0xF) | (((h.y >> bj) >> 6 & 3) << 4); m = ((h.w >> bj) >> 4 & 0xF) | (((h.z >> bj) >> 6 & 3) << 4); }
    const half2 dd = as_type<half2>(h.x);
    S = dd.x * half(sc); M = dd.y * half(m);
}
static inline uint yld32(device const uchar *p) { device const ushort *q = (device const ushort *)p; return uint(q[0]) | (uint(q[1]) << 16); }
// chunk of column row `w`, group g: inputs x..x+3 (lo) and 16+x..19+x (hi), to half
struct YQ4_K {
    typedef uint4 Hdr;
    static inline Hdr hdr(device const uchar *w, uint blk) { return *(device const uint4 *)(w + blk * 144); }
    static inline void chunk_h(thread const Hdr &h, device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) {
        const uint j = g % 8;
        const uint s0 = h.y, s1 = h.z, s2 = h.w;   // scale bytes 0-3, 4-7, 8-11
        const uint bj = (j & 3) * 8;
        uint sc, m;
        if (j < 4) { sc = (s0 >> bj) & 63; m = (s1 >> bj) & 63; }
        else { sc = ((s2 >> bj) & 0xF) | (((s0 >> bj) >> 6 & 3) << 4); m = ((s2 >> bj) >> 4 & 0xF) | (((s1 >> bj) >> 6 & 3) << 4); }
        const half2 dd = as_type<half2>(h.x);
        const half S = dd.x * half(sc), M = dd.y * half(m);
        device const uint *q = (device const uint *)(w + (g / 8) * 144 + 16 + (j / 2) * 32 + x);
        const uint sh = (j & 1) * 4;
        lo = ycodes((q[0] >> sh) & 0x0F0F0F0Fu) * S - M;
        hi = ycodes((q[4] >> sh) & 0x0F0F0F0Fu) * S - M;
    }
    static inline void chunk(device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) {
        device const uchar *b = w + (g / 8) * 144;
        const uint j = g % 8; device const uchar *s = b + 4;
        uint sc, m;
        if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; } else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
        const float2 dd = float2(*(device const half2 *)b);
        const float S = dd.x * sc, M = dd.y * m;
        device const uint *q = (device const uint *)(b + 16 + (j / 2) * 32 + x);
        const uint sh = (j & 1) * 4;
        lo = half4(float4(as_type<uchar4>((q[0] >> sh) & 0x0F0F0F0Fu)) * S - M);
        hi = half4(float4(as_type<uchar4>((q[4] >> sh) & 0x0F0F0F0Fu)) * S - M);
    }
};
struct YQ5_K {
    typedef uint4 Hdr;
    static inline Hdr hdr(device const uchar *w, uint blk) { return *(device const uint4 *)(w + blk * 176); }
    static inline void chunk_h(thread const Hdr &h, device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) {
        const uint j = g % 8;
        const uint s0 = h.y, s1 = h.z, s2 = h.w;
        const uint bj = (j & 3) * 8;
        uint sc, m;
        if (j < 4) { sc = (s0 >> bj) & 63; m = (s1 >> bj) & 63; }
        else { sc = ((s2 >> bj) & 0xF) | (((s0 >> bj) >> 6 & 3) << 4); m = ((s2 >> bj) >> 4 & 0xF) | (((s1 >> bj) >> 6 & 3) << 4); }
        const half2 dd = as_type<half2>(h.x);
        const half S = dd.x * half(sc), M = dd.y * half(m);
        device const uchar *b = w + (g / 8) * 176;
        device const uint *q = (device const uint *)(b + 48 + (j / 2) * 32 + x), *hb = (device const uint *)(b + 16 + x);
        const uint sh = (j & 1) * 4;
        lo = ycodes(((q[0] >> sh) & 0x0F0F0F0Fu) | (((hb[0] >> j) & 0x01010101u) << 4)) * S - M;
        hi = ycodes(((q[4] >> sh) & 0x0F0F0F0Fu) | (((hb[4] >> j) & 0x01010101u) << 4)) * S - M;
    }
    static inline void chunk(device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) {
        device const uchar *b = w + (g / 8) * 176;
        const uint j = g % 8; device const uchar *s = b + 4;
        uint sc, m;
        if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; } else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
        const float2 dd = float2(*(device const half2 *)b);
        const float S = dd.x * sc, M = dd.y * m;
        device const uint *q = (device const uint *)(b + 48 + (j / 2) * 32 + x), *h = (device const uint *)(b + 16 + x);
        const uint sh = (j & 1) * 4;
        lo = half4(float4(as_type<uchar4>(((q[0] >> sh) & 0x0F0F0F0Fu) | (((h[0] >> j) & 0x01010101u) << 4))) * S - M);
        hi = half4(float4(as_type<uchar4>(((q[4] >> sh) & 0x0F0F0F0Fu) | (((h[4] >> j) & 0x01010101u) << 4))) * S - M);
    }
};
struct YQ6_K {
    typedef uint Hdr;
    static inline Hdr hdr(device const uchar *, uint) { return 0; }
    static inline void chunk_h(thread const Hdr &, device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) { chunk(w, g, x, lo, hi); }
    static inline void chunk(device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) {
        device const uchar *b = w + (g / 8) * 210;
        const uint j = g % 8, hh = j / 4, sub = j % 4;
        device const uchar *ql = b + hh * 64 + (sub & 1) * 32 + x, *qh = b + 128 + hh * 32 + x;
        const char2 sc = *(device const char2 *)(b + 192 + hh * 8 + sub * 2);
        const float d = float(*(device const half *)(b + 208));
        const uint ns = (sub >> 1) * 4, hs = 2 * sub;
        const uint l0 = yld32(ql), l1 = yld32(ql + 16), h0 = yld32(qh), h1 = yld32(qh + 16);
        lo = (ycodes(((l0 >> ns) & 0x0F0F0F0Fu) | (((h0 >> hs) & 0x03030303u) << 4)) - 32.h) * half(d * sc.x);
        hi = (ycodes(((l1 >> ns) & 0x0F0F0F0Fu) | (((h1 >> hs) & 0x03030303u) << 4)) - 32.h) * half(d * sc.y);
    }
};
struct YQ8_0 {
    typedef uint Hdr;
    static inline Hdr hdr(device const uchar *, uint) { return 0; }
    static inline void chunk_h(thread const Hdr &, device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) { chunk(w, g, x, lo, hi); }
    static inline void chunk(device const uchar *w, uint g, ushort x, thread half4 &lo, thread half4 &hi) {
        device const uchar *b = w + g * 34;
        const float d = float(*(device const half *)b);
        lo = half4(float4(as_type<char4>(yld32(b + 2 + x))) * d);
        hi = half4(float4(as_type<char4>(yld32(b + 18 + x))) * d);
    }
};
#define YDESC matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate)
// sums over groups [0, K/32) of 32 columns (rows w + c*rb of the weight) for the 16 rows of `xa` (K inputs a row)
template <typename D, uint K, class Op, class RT, class Acc>
static inline void ywalk(device const uchar *w, ulong rb, device half *xa, ushort lane, thread Op &op, thread RT &first,
                         thread RT &second, thread Acc &acc, uint b0 = 0, uint bs = 1) {
    // blocks of 256 inputs [b0, b0 + bs, ...): the 4 columns' block headers once a block, then its 8 groups
    const ushort2 co = ycoord(lane);
    const array<int, 2> st{1, int(K)};
    device const uchar *wc[4];
    FOR_UNROLL (ushort j = 0; j < 4; ++j) wc[j] = w + (co.y + 8 * j) * rb;
    for (uint bk = b0; bk < K / 256; bk += bs) {
        typename D::Hdr h[4];
        FOR_UNROLL (ushort j = 0; j < 4; ++j) h[j] = D::hdr(wc[j], bk);
        for (uint g = bk * 8; g < bk * 8 + 8; g++) {
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                half4 lo, hi;
                D::chunk_h(h[j], wc[j], g, co.x, lo, hi);
                FOR_UNROLL (ushort i = 0; i < 4; ++i) { first[4 * j + i] = lo[i]; second[4 * j + i] = hi[i]; }
            }
            auto t0 = tensor(xa + g * 32, extents<int, 16, 16>(), st);
            op.run(t0, first, acc);
            auto t1 = tensor(xa + g * 32 + 16, extents<int, 16, 16>(), st);
            op.run(t1, second, acc);
        }
    }
}
// gate/up, grid (512 / 32, 8 * B + 1), 64 * KS threads: simdgroup sg runs the gate (sg even) or the up (odd) over groups
// sg / 2, sg / 2 + KS, ...; simdgroup 0 sums the parts. xh: 16 rows of 2048 halves (rows past B unused).
template <typename DG, typename DS, ushort KS>
kernel void k_ygu(constant MoEArgs &a [[buffer(0)]], device const uchar *Wg [[buffer(1)]], device const uchar *Wu [[buffer(2)]],
                  device const uchar *Wsg [[buffer(3)]], device const uchar *Wsu [[buffer(4)]], device half *xh [[buffer(5)]],
                  device const int *grp [[buffer(6)]], device half *Hg [[buffer(7)]],
                  uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[2 * KS - 1][16][32];
    const uint slot = tg.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    const ushort2 co = ycoord(lane);
    const uint col0 = tg.x * 32;
    matmul2d<YDESC, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto a0 = tensor(xh, extents<int, 16, 16>(), array<int, 2>{1, 2048});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(first), float>();
    FOR_UNROLL (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.f;
    const bool up = sg & 1;
    if (!shared) {
        const ulong o = (ulong)grp[1 + slot] * a.ms1 + (ulong)col0 * a.rb1;
        ywalk<DG, 2048>((up ? Wu : Wg) + o, a.rb1, xh, lane, op, first, second, acc, sg / 2, KS);
    } else {
        const ulong o = (ulong)col0 * a.rb2;
        ywalk<DS, 2048>((up ? Wsu : Wsg) + o, a.rb2, xh, lane, op, first, second, acc, sg / 2, KS);
    }
    if (sg) FOR_UNROLL (ushort e = 0; e < 16; ++e) red[sg - 1][e][lane] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    short tp0 = -1, tp1 = -1;   // the group index of the lane's destination rows y and y + 8, or -1
    if (shared) { tp0 = co.y < a.B ? short(co.y) : short(-1); tp1 = co.y + 8 < a.B ? short(co.y + 8) : short(-1); }
    else for (uint i = 0; i < n; i++) { const uint t = grp[129 + slot * 8 + i] / 8; if (t == co.y) tp0 = short(i); if (t == co.y + 8u) tp1 = short(i); }
    device half *out = Hg + (ulong)slot * 16 * 512 + col0;
    FOR_UNROLL (ushort e = 0; e < 16; ++e) {
        float g = acc[e], u = red[0][e][lane];
        for (ushort k = 1; k < KS; k++) { g += red[2 * k - 1][e][lane]; u += red[2 * k][e][lane]; }
        const short p = (e >> 2) & 1 ? tp1 : tp0;
        if (p >= 0) out[p * 512 + co.x + 16 * (e >> 3) + (e & 3)] = half(silu_f(g) * u);
    }
}
// down, grid (2048 / 32, 8 * B + 1), 32 threads; A = Hg[slot] (16 rows of 512)
template <typename DD, typename DS>
kernel void k_ydown(constant MoEArgs &a [[buffer(0)]], device const uchar *Wd [[buffer(1)]], device const uchar *Wsd [[buffer(2)]],
                    device half *Hg [[buffer(3)]], device const int *grp [[buffer(4)]], device float *Dout [[buffer(5)]],
                    device float *Ds [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    const ushort2 co = ycoord(lane);
    const int o0 = co.y < n ? (shared ? int(co.y) : grp[129 + slot * 8 + co.y]) : -1;
    const int o1 = co.y + 8 < n ? (shared ? int(co.y + 8) : grp[129 + slot * 8 + co.y + 8]) : -1;
    const uint col0 = tg.x * 32;
    matmul2d<YDESC, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    device half *hg = Hg + (ulong)slot * 16 * 512;
    auto a0 = tensor(hg, extents<int, 16, 16>(), array<int, 2>{1, 512});
    auto cd = op.template get_destination_cooperative_tensor<decltype(a0), decltype(first), float>();
    FOR_UNROLL (ushort e = 0; e < cd.get_capacity(); ++e) cd[e] = 0.f;
    if (!shared) ywalk<DD, 512>(Wd + (ulong)grp[1 + slot] * a.ms1 + (ulong)col0 * a.rb1, a.rb1, hg, lane, op, first, second, cd);
    else ywalk<DS, 512>(Wsd + (ulong)col0 * a.rb2, a.rb2, hg, lane, op, first, second, cd);
    device float *Y = shared ? Ds : Dout;
    FOR_UNROLL (ushort e = 0; e < 16; ++e) {
        const int p = (e >> 2) & 1 ? o1 : o0;
        if (p >= 0) Y[p * 2048 + col0 + co.x + 16 * (e >> 3) + (e & 3)] = cd[e];
    }
}
#define YGU_SIG constant MoEArgs &, device const uchar *, device const uchar *, device const uchar *, device const uchar *, device half *, device const int *, device half *, uint2, ushort, ushort
#define YDN_SIG constant MoEArgs &, device const uchar *, device const uchar *, device half *, device const int *, device float *, device float *, uint2, ushort
#define INST_YGU(A, B) template [[host_name("k_ygu_" #A "_" #B "_1")]] kernel void k_ygu<Y##A, Y##B, 1>(YGU_SIG); \
    template [[host_name("k_ygu_" #A "_" #B "_2")]] kernel void k_ygu<Y##A, Y##B, 2>(YGU_SIG); \
    template [[host_name("k_ygu_" #A "_" #B "_4")]] kernel void k_ygu<Y##A, Y##B, 4>(YGU_SIG);
#define INST_YDN(A, B) template [[host_name("k_ydown_" #A "_" #B)]] kernel void k_ydown<Y##A, Y##B>(YDN_SIG);
INST_YGU(Q4_K, Q8_0) INST_YGU(Q5_K, Q8_0) INST_YGU(Q4_K, Q5_K) INST_YGU(Q5_K, Q5_K)
INST_YDN(Q5_K, Q8_0) INST_YDN(Q6_K, Q8_0) INST_YDN(Q5_K, Q5_K) INST_YDN(Q6_K, Q5_K) INST_YDN(Q4_K, Q8_0)

// ============================================================================ repacked expert layout (repack.hpp)
// Same kernels, weights read from 32-row tiles: a block's headers once per column, then per group one 4-byte (Q8_0:
// 8-byte) load a column, the tile's 32 columns contiguous. `bb` is a tile block's base: tile + block * 32 * BB.
static inline uint yspread2(uint h8) {   // 4 two-bit fields of h8 into the low bits of 4 bytes
    uint x = (h8 | (h8 << 12)) & 0x000F000Fu;
    return (x | (x << 6)) & 0x03030303u;
}
struct RQ4_K {
    static constant constexpr uint BB = 144;
    typedef uint4 Hdr;
    static inline Hdr hdr(device const uchar *bb, uint c, ushort = 0) { return *(device const uint4 *)(bb + c * 16); }
    static inline void dec(thread const Hdr &h, device const uchar *bb, uint c, uint j, ushort x, thread half4 &lo, thread half4 &hi) {
        half S, M; yscale(h, j, S, M);
        const uint q = *(device const uint *)(bb + 512 + j * 512 + c * 16 + x);
        lo = ycodes(q & 0x0F0F0F0Fu) * S - M; hi = ycodes((q >> 4) & 0x0F0F0F0Fu) * S - M;
    }
    static inline void deq16(device const uchar *bb, uint c, uint j, uint hf, thread float4x4 &r) {
        const uint4 hd = *(device const uint4 *)(bb + c * 16);
        half S, M; yscale(hd, j, S, M);
        const uint4 q = *(device const uint4 *)(bb + 512 + j * 512 + c * 16);
        const uint s = hf * 4, w[4] = {q.x, q.y, q.z, q.w};
        FOR_UNROLL (int i = 0; i < 4; i++) r[i] = float4(ycodes((w[i] >> s) & 0x0F0F0F0Fu) * S - M);
    }
};
struct RQ5_K {
    static constant constexpr uint BB = 176;
    struct Hdr { uint4 h; uint q0, q1; };
    static inline Hdr hdr(device const uchar *bb, uint c) {
        Hdr r; r.h = *(device const uint4 *)(bb + c * 16); r.q0 = 0; r.q1 = 0; return r;
    }
    static inline Hdr hdr(device const uchar *bb, uint c, ushort x) {
        Hdr r; r.h = *(device const uint4 *)(bb + c * 16);
        r.q0 = *(device const uint *)(bb + 512 + c * 32 + x); r.q1 = *(device const uint *)(bb + 512 + c * 32 + 16 + x); return r;
    }
    static inline void dec(thread const Hdr &h, device const uchar *bb, uint c, uint j, ushort x, thread half4 &lo, thread half4 &hi) {
        half S, M; yscale(h.h, j, S, M);
        const uint q = *(device const uint *)(bb + 1536 + j * 512 + c * 16 + x);
        lo = ycodes((q & 0x0F0F0F0Fu) | (((h.q0 >> j) & 0x01010101u) << 4)) * S - M;
        hi = ycodes(((q >> 4) & 0x0F0F0F0Fu) | (((h.q1 >> j) & 0x01010101u) << 4)) * S - M;
    }
    static inline void deq16(device const uchar *bb, uint c, uint j, uint hf, thread float4x4 &r) {
        const uint4 hd = *(device const uint4 *)(bb + c * 16);
        half S, M; yscale(hd, j, S, M);
        const uint4 q = *(device const uint4 *)(bb + 1536 + j * 512 + c * 16), qh = *(device const uint4 *)(bb + 512 + c * 32 + hf * 16);
        const uint s = hf * 4, w[4] = {q.x, q.y, q.z, q.w}, hw[4] = {qh.x, qh.y, qh.z, qh.w};
        FOR_UNROLL (int i = 0; i < 4; i++) r[i] = float4(ycodes(((w[i] >> s) & 0x0F0F0F0Fu) | (((hw[i] >> j) & 0x01010101u) << 4)) * S - M);
    }
};
struct RQ6_K {
    static constant constexpr uint BB = 210;
    struct Hdr { half d; uint4 sc; };
    static inline Hdr hdr(device const uchar *bb, uint c) { Hdr r; r.d = *(device const half *)(bb + c * 2); r.sc = *(device const uint4 *)(bb + 64 + c * 16); return r; }
    static inline Hdr hdr(device const uchar *bb, uint c, ushort) { return hdr(bb, c); }
    static inline half scale(thread const Hdr &h, uint k) {   // int8 scale k (0..15)
        const uint w = k < 8 ? (k < 4 ? h.sc.x : h.sc.y) : (k < 12 ? h.sc.z : h.sc.w);
        return half(char((w >> ((k & 3) * 8)) & 0xFF)) * h.d;
    }
    static inline void dec(thread const Hdr &h, device const uchar *bb, uint c, uint j, ushort x, thread half4 &lo, thread half4 &hi) {
        device const uchar *gb = bb + 576 + j * 768;
        const uint q = *(device const uint *)(gb + c * 16 + x), hb = *(device const ushort *)(gb + 512 + c * 8 + (x / 4) * 2);
        lo = (ycodes((q & 0x0F0F0F0Fu) | (yspread2(hb & 0xFF) << 4)) - 32.h) * scale(h, 2 * j);
        hi = (ycodes(((q >> 4) & 0x0F0F0F0Fu) | (yspread2(hb >> 8) << 4)) - 32.h) * scale(h, 2 * j + 1);
    }
    static inline void deq16(device const uchar *bb, uint c, uint j, uint hf, thread float4x4 &r) {
        const Hdr h = hdr(bb, c);
        device const uchar *gb = bb + 576 + j * 768;
        const uint4 q = *(device const uint4 *)(gb + c * 16);
        const uint2 hb2 = *(device const uint2 *)(gb + 512 + c * 8);
        const uint s = hf * 4, w[4] = {q.x, q.y, q.z, q.w};
        const uint hw[4] = {hb2.x & 0xFFFF, hb2.x >> 16, hb2.y & 0xFFFF, hb2.y >> 16};
        const half sc = scale(h, 2 * j + hf);
        FOR_UNROLL (int i = 0; i < 4; i++) r[i] = float4((ycodes(((w[i] >> s) & 0x0F0F0F0Fu) | (yspread2(hf ? hw[i] >> 8 : hw[i] & 0xFF) << 4)) - 32.h) * sc);
    }
};
struct RQ8_0 {
    static constant constexpr uint BB = 272;
    typedef uint Hdr;
    static inline Hdr hdr(device const uchar *, uint) { return 0; }
    static inline Hdr hdr(device const uchar *, uint, ushort) { return 0; }
    static inline void dec(thread const Hdr &, device const uchar *bb, uint c, uint j, ushort x, thread half4 &lo, thread half4 &hi) {
        const half d = *(device const half *)(bb + (j * 32 + c) * 2);
        const uint2 u = *(device const uint2 *)(bb + 512 + j * 1024 + c * 32 + 2 * x);
        lo = half4(as_type<char4>(u.x)) * d; hi = half4(as_type<char4>(u.y)) * d;
    }
    static inline void deq16(device const uchar *bb, uint c, uint j, uint hf, thread float4x4 &r) {
        const float d = float(*(device const half *)(bb + (j * 32 + c) * 2));
        device const uint2 *u = (device const uint2 *)(bb + 512 + j * 1024 + c * 32);
        FOR_UNROLL (int i = 0; i < 4; i++) { const uint2 v = u[i]; r[i] = float4(as_type<char4>(hf ? v.y : v.x)) * d; }
    }
};
// sums over a repacked tile `w` (blocks [b0, b0 + bs, ...)) for the 16 rows of xa
template <typename D, uint K, class Op, class RT, class Acc>
static inline void rwalk(device const uchar *w, device half *xa, ushort lane, thread Op &op, thread RT &first,
                         thread RT &second, thread Acc &acc, uint b0 = 0, uint bs = 1) {
    const ushort2 co = ycoord(lane);
    const array<int, 2> st{1, int(K)};
    for (uint bk = b0; bk < K / 256; bk += bs) {
        device const uchar *bb = w + bk * 32 * D::BB;
        typename D::Hdr h[4];
        FOR_UNROLL (ushort j = 0; j < 4; ++j) h[j] = D::hdr(bb, co.y + 8 * j, co.x);
        for (uint jj = 0; jj < 8; jj++) {
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                half4 lo, hi;
                D::dec(h[j], bb, co.y + 8 * j, jj, co.x, lo, hi);
                FOR_UNROLL (ushort i = 0; i < 4; ++i) { first[4 * j + i] = lo[i]; second[4 * j + i] = hi[i]; }
            }
            const uint g = bk * 8 + jj;
            auto t0 = tensor(xa + g * 32, extents<int, 16, 16>(), st);
            op.run(t0, first, acc);
            auto t1 = tensor(xa + g * 32 + 16, extents<int, 16, 16>(), st);
            op.run(t1, second, acc);
        }
    }
}
template <typename DG, typename DS, ushort KS>
kernel void k_rgu(constant MoEArgs &a [[buffer(0)]], device const uchar *Wg [[buffer(1)]], device const uchar *Wu [[buffer(2)]],
                  device const uchar *Wsg [[buffer(3)]], device const uchar *Wsu [[buffer(4)]], device half *xh [[buffer(5)]],
                  device const int *grp [[buffer(6)]], device half *Hg [[buffer(7)]],
                  uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[2 * KS - 1][16][32];
    const uint slot = tg.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    const ushort2 co = ycoord(lane);
    const uint col0 = tg.x * 32;
    matmul2d<YDESC, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto a0 = tensor(xh, extents<int, 16, 16>(), array<int, 2>{1, 2048});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(first), float>();
    FOR_UNROLL (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.f;
    const bool up = sg & 1;
    if (!shared) rwalk<DG, 2048>((up ? Wu : Wg) + (ulong)grp[1 + slot] * a.ms1 + (ulong)col0 * a.rb1, xh, lane, op, first, second, acc, sg / 2, KS);
    else rwalk<DS, 2048>((up ? Wsu : Wsg) + (ulong)col0 * a.rb2, xh, lane, op, first, second, acc, sg / 2, KS);
    if (sg) FOR_UNROLL (ushort e = 0; e < 16; ++e) red[sg - 1][e][lane] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    short tp0 = -1, tp1 = -1;
    if (shared) { tp0 = co.y < a.B ? short(co.y) : short(-1); tp1 = co.y + 8 < a.B ? short(co.y + 8) : short(-1); }
    else for (uint i = 0; i < n; i++) { const uint t = grp[129 + slot * 8 + i] / 8; if (t == co.y) tp0 = short(i); if (t == co.y + 8u) tp1 = short(i); }
    device half *out = Hg + (ulong)slot * 16 * 512 + col0;
    FOR_UNROLL (ushort e = 0; e < 16; ++e) {
        float g = acc[e], u = red[0][e][lane];
        for (ushort k = 1; k < KS; k++) { g += red[2 * k - 1][e][lane]; u += red[2 * k][e][lane]; }
        const short p = (e >> 2) & 1 ? tp1 : tp0;
        if (p >= 0) out[p * 512 + co.x + 16 * (e >> 3) + (e & 3)] = half(silu_f(g) * u);
    }
}
template <typename DD, typename DS>
kernel void k_rdown(constant MoEArgs &a [[buffer(0)]], device const uchar *Wd [[buffer(1)]], device const uchar *Wsd [[buffer(2)]],
                    device half *Hg [[buffer(3)]], device const int *grp [[buffer(4)]], device float *Dout [[buffer(5)]],
                    device float *Ds [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    const ushort2 co = ycoord(lane);
    const int o0 = co.y < n ? (shared ? int(co.y) : grp[129 + slot * 8 + co.y]) : -1;
    const int o1 = co.y + 8 < n ? (shared ? int(co.y + 8) : grp[129 + slot * 8 + co.y + 8]) : -1;
    const uint col0 = tg.x * 32;
    matmul2d<YDESC, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    device half *hg = Hg + (ulong)slot * 16 * 512;
    auto a0 = tensor(hg, extents<int, 16, 16>(), array<int, 2>{1, 512});
    auto cd = op.template get_destination_cooperative_tensor<decltype(a0), decltype(first), float>();
    FOR_UNROLL (ushort e = 0; e < cd.get_capacity(); ++e) cd[e] = 0.f;
    if (!shared) rwalk<DD, 512>(Wd + (ulong)grp[1 + slot] * a.ms1 + (ulong)col0 * a.rb1, hg, lane, op, first, second, cd);
    else rwalk<DS, 512>(Wsd + (ulong)col0 * a.rb2, hg, lane, op, first, second, cd);
    device float *Y = shared ? Ds : Dout;
    FOR_UNROLL (ushort e = 0; e < 16; ++e) {
        const int p = (e >> 2) & 1 ? o1 : o0;
        if (p >= 0) Y[p * 2048 + col0 + co.x + 16 * (e >> 3) + (e & 3)] = cd[e];
    }
}
#define INST_RGU(A, B) template [[host_name("k_rgu_" #A "_" #B "_1")]] kernel void k_rgu<R##A, R##B, 1>(YGU_SIG); \
    template [[host_name("k_rgu_" #A "_" #B "_2")]] kernel void k_rgu<R##A, R##B, 2>(YGU_SIG); \
    template [[host_name("k_rgu_" #A "_" #B "_4")]] kernel void k_rgu<R##A, R##B, 4>(YGU_SIG);
#define INST_RDN(A, B) template [[host_name("k_rdown_" #A "_" #B)]] kernel void k_rdown<R##A, R##B>(YDN_SIG);
INST_RGU(Q4_K, Q8_0) INST_RGU(Q5_K, Q8_0) INST_RGU(Q4_K, Q5_K) INST_RGU(Q5_K, Q5_K)
INST_RDN(Q5_K, Q8_0) INST_RDN(Q6_K, Q8_0) INST_RDN(Q5_K, Q5_K) INST_RDN(Q6_K, Q5_K) INST_RDN(Q4_K, Q8_0)

// prefill GEMM over repacked experts: k_mm (fused.metal) with the tile layout's 16-input chunks
template <typename D, bool GU, typename ST>
kernel void k_mm_r(constant MMArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const char *W2 [[buffer(2)]],
                 device const float *X [[buffer(3)]], device float *Y [[buffer(4)]], device const int *grp [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NW = GU ? 2 : 1;
    threadgroup float scm[NW * 64 * 32];   // the weight tile during the K loop, then the output tile
    threadgroup ST *sa = (threadgroup ST *)scm;
    threadgroup float *sc = scm;
    threadgroup ST sb[32 * 32];
    const uint e = tg.z;
    const uint ncol = a.gather ? (uint)grp[e] : a.B, cbase = a.gather ? (uint)grp[256 + e] : 0;
    const uint n0 = tg.y * 32;
    if (n0 >= ncol) return;
    const uint r0 = tg.x * 64;
    const uint lr = min(r0 + tid / 2, a.N - 1);
    const ulong wo = (ulong)e * a.mstride + (ulong)(lr / 32) * 32 * a.row_bytes;   // the row's tile
    device const uchar *w1 = (device const uchar *)(W + wo), *w2 = (device const uchar *)(W2 + wo);
    const uint lc = lr % 32;
    const uint ln = n0 + tid / 4;
    const bool xv = ln < ncol;
    const uint xr = xv ? (a.gather ? (uint)grp[512 + cbase + ln] / a.x_div : ln) : 0;
    device const float *xrow = X + (ulong)xr * a.x_stride + (tid % 4) * 8;
    simdgroup_float8x8 acc[NW][8];
    for (int w = 0; w < NW; w++) for (int i = 0; i < 8; i++) acc[w][i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    threadgroup ST *sad = sa + (tid / 2) * 32 + (tid % 2) * 16;
    threadgroup ST *sbd = sb + (tid / 4) * 32 + (tid % 4) * 8;
    const ushort rb = (sg % 2) * 32, cb = (sg / 2) * 16;
    for (uint k0 = 0; k0 < a.K; k0 += 32) {
        const uint gk = k0 / 32, bo = (gk / 8) * 32 * D::BB;
        float4x4 wv;
        D::deq16(w1 + bo, lc, gk % 8, tid % 2, wv);
        FOR_UNROLL (int i = 0; i < 4; i++) *(threadgroup vec<ST, 4> *)(sad + 4 * i) = vec<ST, 4>(wv[i]);
        if (GU) {
            D::deq16(w2 + bo, lc, gk % 8, tid % 2, wv);
            FOR_UNROLL (int i = 0; i < 4; i++) *(threadgroup vec<ST, 4> *)(sad + 64 * 32 + 4 * i) = vec<ST, 4>(wv[i]);
        }
        const float4 x0 = xv ? *(device const float4 *)(xrow + k0) : 0.f, x1 = xv ? *(device const float4 *)(xrow + k0 + 4) : 0.f;
        *(threadgroup vec<ST, 4> *)(sbd) = vec<ST, 4>(x0);
        *(threadgroup vec<ST, 4> *)(sbd + 4) = vec<ST, 4>(x1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<ST, 8, 8> mb[2];
            FOR_UNROLL (int j = 0; j < 2; j++) simdgroup_load(mb[j], sb + (cb + 8 * j) * 32 + kk, 32, 0, true);
            FOR_UNROLL (int w = 0; w < NW; w++)
                FOR_UNROLL (int i = 0; i < 4; i++) {
                    simdgroup_matrix<ST, 8, 8> ma;
                    simdgroup_load(ma, sa + w * 64 * 32 + (rb + 8 * i) * 32 + kk, 32);
                    simdgroup_multiply_accumulate(acc[w][2 * i], ma, mb[0], acc[w][2 * i]);
                    simdgroup_multiply_accumulate(acc[w][2 * i + 1], ma, mb[1], acc[w][2 * i + 1]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // sc[row][col] (64 x 32), then column-major guarded stores
    FOR_UNROLL (int w = 0; w < NW; w++)
        FOR_UNROLL (int i = 0; i < 4; i++)
            FOR_UNROLL (int j = 0; j < 2; j++) simdgroup_store(acc[w][2 * i + j], sc + w * 64 * 32 + (rb + 8 * i) * 32 + cb + 8 * j, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64 * 32; idx += 128) {
        const uint c = idx / 64, r = idx % 64, n = n0 + c, row = r0 + r;
        if (n >= ncol || row >= a.N) continue;
        const uint orow = a.gather ? (uint)grp[512 + cbase + n] : n;
        float v = sc[r * 32 + c];
        if (GU) v = silu_f(v) * sc[64 * 32 + r * 32 + c];
        Y[(ulong)orow * a.y_stride + row] = v * a.scale;
    }
}
#define INST_MMR(R) template [[host_name("k_mm_" #R)]] kernel void k_mm_r<R, false, float>(MM_SIG); \
                    template [[host_name("k_mmgu_" #R)]] kernel void k_mm_r<R, true, float>(MM_SIG);
INST_MMR(RQ4_K) INST_MMR(RQ5_K) INST_MMR(RQ6_K) INST_MMR(RQ8_0)

// ============================================================================ dense multi-segment matvec on the matrix units
// k_mma_mvs (fused.metal) over repacked tiles for 2..8 rows: one threadgroup a 32-row tile of the concatenated segments,
// its KS simdgroups splitting K by blocks of 256, the activations (float, up to 16 rows of which B are live) read by MPP
// from device memory as half (k_tohalf). Same arguments and epilogues: mode 0 stores into Y (the arena), mode 1 adds into the residual
// streams with the hyper-connection weights.
template <typename D, ushort KS>
kernel void k_rmvs(constant MVSArgs &a [[buffer(0)]], device const uchar *W [[buffer(1)]], device half *XH [[buffer(2)]],
                   device float *Y [[buffer(3)]], device float *res [[buffer(4)]], device const float *li [[buffer(5)]],
                   uint tgx [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[KS > 1 ? KS - 1 : 1][16][32];
    const uint row0 = tgx * 32;
    uint seg = 0;
    while (row0 >= a.seg_row[seg + 1]) seg++;
    const uint lrow0 = row0 - a.seg_row[seg];
    const ushort2 co = ycoord(lane);
    matmul2d<YDESC, execution_simdgroup> op;
    auto first = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<half, half, float>();
    const array<int, 2> st{1, int(a.x_bstride)};
        auto a0 = tensor(XH, extents<int, 16, 16>(), st);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(first), float>();
    FOR_UNROLL (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.f;
    device const uchar *w = W + a.seg_woff[seg] + (ulong)lrow0 * a.row_bytes;
    for (uint bk = sg; bk < a.K / 256; bk += KS) {
        device const uchar *bb = w + bk * 32 * D::BB;
        typename D::Hdr h[4];
        FOR_UNROLL (ushort j = 0; j < 4; ++j) h[j] = D::hdr(bb, co.y + 8 * j, co.x);
        for (uint jj = 0; jj < 8; jj++) {
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                half4 lo, hi;
                D::dec(h[j], bb, co.y + 8 * j, jj, co.x, lo, hi);
                FOR_UNROLL (ushort i = 0; i < 4; ++i) { first[4 * j + i] = lo[i]; second[4 * j + i] = hi[i]; }
            }
            const uint g = bk * 8 + jj;
            auto t0 = tensor(XH + g * 32, extents<int, 16, 16>(), st);
            op.run(t0, first, acc);
            auto t1 = tensor(XH + g * 32 + 16, extents<int, 16, 16>(), st);
            op.run(t1, second, acc);
        }
    }
    if (KS > 1) {
        if (sg) FOR_UNROLL (ushort e = 0; e < 16; ++e) red[sg - 1][e][lane] = acc[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
    }
    FOR_UNROLL (ushort e = 0; e < 16; ++e) {
        float v = acc[e];
        for (ushort k = 1; k < KS; k++) v += red[k - 1][e][lane];
        const uint r = co.y + 8 * ((e >> 2) & 1), lrow = lrow0 + co.x + 16 * (e >> 3) + (e & 3);
        if (r >= a.B) continue;
        v *= a.scale;
        if (a.mode == 0) Y[a.seg_yoff[seg] + r * a.seg_ystride[seg] + lrow] = v;
        else for (uint s = 0; s < 4; s++) res[(r * 4 + s) * 2048 + lrow] += v * hc_w(li + r * 260, s);
    }
}
#define RMVS_SIG constant MVSArgs &, device const uchar *, device half *, device float *, device float *, device const float *, uint, ushort, ushort
#define INST_RMVS(R) template [[host_name("k_rmvs_" #R "_1")]] kernel void k_rmvs<R, 1>(RMVS_SIG); \
    template [[host_name("k_rmvs_" #R "_2")]] kernel void k_rmvs<R, 2>(RMVS_SIG); \
    template [[host_name("k_rmvs_" #R "_4")]] kernel void k_rmvs<R, 4>(RMVS_SIG); \
    template [[host_name("k_rmvs_" #R "_8")]] kernel void k_rmvs<R, 8>(RMVS_SIG);
INST_RMVS(RQ8_0) INST_RMVS(RQ4_K) INST_RMVS(RQ5_K) INST_RMVS(RQ6_K)
// x (B rows of K floats) to half, for the matrix-unit matvec's left operand. grid (K / 256, B), 256 threads
kernel void k_tohalf(device const float *x [[buffer(0)]], device half *y [[buffer(1)]], constant uint &K [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.y * K + tg.x * 256 + tid;
    y[i] = half(x[i]);
}
