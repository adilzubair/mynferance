// mynferance fused decode kernels (appended to kernels.metal at load time).
//
// Building block: dot_<type><RPS, NSUB>(w, rb, xl, nb, lane, s) accumulates, for the RPS consecutive rows starting at w,
// this lane's partial dot products into s[0..RPS). Rows a lane does not own receive 0, so a plain simd_sum per row
// gives the result. NSUB > 1 splits the 32 lanes over NSUB rows at once when a row has too few blocks to occupy them.
// The per-block arithmetic follows ggml-metal (llama.cpp, MIT).

// ---------------------------------------------------------------- x loaders: ld(b, k), b < NB (clamped to n-1)
struct XPlain {
    device const float *x; uint bs; uint n;
    float4 ld(uint b, uint k) const { return *(device const float4 *)(x + min(b, n - 1) * bs + k); }
};
struct XRows {   // column b is row row[b] of x
    device const float *x; uint bs; threadgroup const ushort *row; uint n;
    float4 ld(uint b, uint k) const { return *(device const float4 *)(x + row[min(b, n - 1)] * bs + k); }
};
// hyper-connection input: res * rsqrt(ms) * w, k in [0, 8192), stream = k / 2048
struct XHC {
    device const float *res; threadgroup const float *rs; device const float *w; uint n;
    float4 ld(uint b, uint k) const {
        const uint bb = min(b, n - 1);
        return *(device const float4 *)(res + bb * 8192 + k) * rs[bb * 4 + (k >> 11)] * *(device const float4 *)(w + k);
    }
};
struct XSilu {
    device const float *x; uint bs; uint n;
    float4 ld(uint b, uint k) const { const float4 v = *(device const float4 *)(x + min(b, n - 1) * bs + k); return v / (1.0f + exp(-v)); }
};

template <int RPS, int NSUB>
static inline void acc_sub(thread float *s, int rl, short sub, float v) {
    FOR_UNROLL (short j = 0; j < NSUB; j++) s[rl * NSUB + j] += (sub == j) ? v : 0.f;
}

// s[b * RPS + r] accumulates this lane's part of row r . column b. Weights are read once for all NB columns.
// ---------------------------------------------------------------- Q8_0 (block range [ib0, ib1))
template <int RPS, int NB, typename XL>
static inline void dot_q8_0_range(device const char *w, ulong rb, XL xl, int ib0, int ib1, ushort lane, thread float *s) {
    const short ix = lane >> 2, il = lane & 3;
    for (int ib = ib0 + ix; ib < ib1; ib += 8) {
        const uint k = ib * 32 + il * 8;
        float4 q0[RPS], q1[RPS];
        FOR_UNROLL (int r = 0; r < RPS; r++) {
            device const block_q8_0 *blk = (device const block_q8_0 *)(w + r * rb) + ib;
            device const int8_t *qs = blk->qs + il * 8;
            const float d = (float)blk->d;
            q0[r] = float4(char4(*(device const packed_char4 *)qs)) * d;
            q1[r] = float4(char4(*(device const packed_char4 *)(qs + 4))) * d;
        }
        FOR_UNROLL (int b = 0; b < NB; b++) {
            const float4 y0 = xl.ld(b, k), y1 = xl.ld(b, k + 4);
            FOR_UNROLL (int r = 0; r < RPS; r++) s[b * RPS + r] += dot(q0[r], y0) + dot(q1[r], y1);
        }
    }
}
template <int RPS, int NSUB, int NB, typename XL>
static inline void dot_q8_0(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    dot_q8_0_range<RPS, NB>(w, rb, xl, 0, nb, lane, s);
}

static inline void kq_scales(device const uint16_t *sc, thread uint16_t *sc16) {
    constexpr uint16_t kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    sc16[0] = sc[0] & kmask1;
    sc16[1] = sc[2] & kmask1;
    sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
    sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
}
template <typename XL>
static inline void kq_load_y(XL xl, uint b, uint k0, thread float *yl, thread float *yh, thread float4 &sumy) {
    const float4 a0 = xl.ld(b, k0), a1 = xl.ld(b, k0 + 4), b0 = xl.ld(b, k0 + 32), b1 = xl.ld(b, k0 + 36);
    const float4 c0 = xl.ld(b, k0 + 128), c1 = xl.ld(b, k0 + 132), d0 = xl.ld(b, k0 + 160), d1 = xl.ld(b, k0 + 164);
    FOR_UNROLL (short i = 0; i < 4; i++) {
        yl[i] = a0[i]; yl[i + 4] = a1[i]; yl[i + 8] = b0[i]; yl[i + 12] = b1[i];
        yh[i] = c0[i]; yh[i + 4] = c1[i]; yh[i + 8] = d0[i]; yh[i + 12] = d1[i];
    }
    sumy = float4(0.f);
    FOR_UNROLL (short i = 0; i < 8; i++) { sumy[0] += yl[i]; sumy[1] += yl[i + 8]; sumy[2] += yh[i]; sumy[3] += yh[i + 8]; }
}

// ---------------------------------------------------------------- Q4_K  (nb = blocks per row)
template <int RPS, int NSUB, int NB, typename XL>
static inline void dot1_q4_K(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    constexpr short PB = 4 / NSUB, NR = RPS / NSUB;
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    const short sub = ix / PB, bix = ix % PB;
    for (int ib = bix; ib < nb; ib += PB) {
        uint16_t sc16[NR][4];
        FOR_UNROLL (int rl = 0; rl < NR; rl++) {
            device const block_q4_K *blk = (device const block_q4_K *)(w + (rl * NSUB + sub) * rb) + ib;
            kq_scales((device const uint16_t *)blk->scales + iq, sc16[rl]);
        }
        const uint k0 = ib * QK_K + 64 * iq + 8 * ir;
        for (int b = 0; b < NB; b++) {
            float yl[16], yh[16]; float4 sumy;
            kq_load_y(xl, b, k0, yl, yh, sumy);
            FOR_UNROLL (int rl = 0; rl < NR; rl++) {
                device const block_q4_K *blk = (device const block_q4_K *)(w + (rl * NSUB + sub) * rb) + ib;
                device const uint16_t *q1 = (device const uint16_t *)blk->qs + 16 * iq + 4 * ir;
                device const uint16_t *q2 = q1 + 32;
                thread const uint8_t *sc8 = (thread const uint8_t *)sc16[rl];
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
                const float v = (float)blk->d * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] + (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                                 (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] + (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                                (float)blk->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
                acc_sub<RPS, NSUB>(s + b * RPS, rl, sub, v);
            }
        }
    }
}

// ---------------------------------------------------------------- Q5_K
template <int RPS, int NSUB, int NB, typename XL>
static inline void dot1_q5_K(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    constexpr short PB = 4 / NSUB, NR = RPS / NSUB;
    const short tid = lane / 4, ix = lane % 4, iq = tid / 4, ir = tid % 4;
    const short sub = ix / PB, bix = ix % PB;
    const short l0 = 8 * ir, q_offset = 32 * iq + l0, y_offset = 64 * iq + l0;
    const uint8_t hm1 = 1u << (2 * iq), hm2 = hm1 << 1, hm3 = hm1 << 4, hm4 = hm2 << 4;
    for (int i = bix; i < nb; i += PB) {
        uint16_t sc16[NR][4];
        FOR_UNROLL (int rl = 0; rl < NR; rl++) {
            device const block_q5_K *blk = (device const block_q5_K *)(w + (rl * NSUB + sub) * rb) + i;
            kq_scales((device const uint16_t *)blk->scales + iq, sc16[rl]);
        }
        const uint k0 = i * QK_K + y_offset;
        for (int b = 0; b < NB; b++) {
            float yl[16], yh[16]; float4 sumy;
            kq_load_y(xl, b, k0, yl, yh, sumy);
            FOR_UNROLL (int rl = 0; rl < NR; rl++) {
                device const block_q5_K *blk = (device const block_q5_K *)(w + (rl * NSUB + sub) * rb) + i;
                device const uint8_t *q1 = blk->qs + q_offset;
                device const uint8_t *q2 = q1 + 64;
                device const uint8_t *qh = blk->qh + l0;
                thread const uint8_t *sc8 = (thread const uint8_t *)sc16[rl];
                float4 acc1 = {0.f}, acc2 = {0.f};
                FOR_UNROLL (short l = 0; l < 8; ++l) {
                    const uint8_t h = qh[l];
                    acc1[0] += yl[l + 0] * (q1[l] & 0x0F);
                    acc1[1] += yl[l + 8] * (q1[l] & 0xF0);
                    acc1[2] += yh[l + 0] * (q2[l] & 0x0F);
                    acc1[3] += yh[l + 8] * (q2[l] & 0xF0);
                    acc2[0] += h & hm1 ? yl[l + 0] : 0.f;
                    acc2[1] += h & hm2 ? yl[l + 8] : 0.f;
                    acc2[2] += h & hm3 ? yh[l + 0] : 0.f;
                    acc2[3] += h & hm4 ? yh[l + 8] : 0.f;
                }
                const float v = (float)blk->d * (sc8[0] * (acc1[0] + 16.f * acc2[0]) + sc8[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                                                 sc8[4] * (acc1[2] + 16.f * acc2[2]) + sc8[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
                                (float)blk->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
                acc_sub<RPS, NSUB>(s + b * RPS, rl, sub, v);
            }
        }
    }
}

// ---------------------------------------------------------------- Q6_K
template <int RPS, int NSUB, int NB, typename XL>
static inline void dot1_q6_K(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    constexpr uint8_t kmask1 = 0x03, kmask2 = 0x0C, kmask3 = 0x30, kmask4 = 0xC0;
    constexpr short PB = 2 / NSUB, NR = RPS / NSUB;
    const short tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8;
    const short sub = ix / PB, bix = ix % PB;
    const short l0 = 4 * il, is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    for (int i = bix; i < nb; i += PB) {
        const uint k0 = i * QK_K + y_offset;
        for (int b = 0; b < NB; b++) {
            const float4 a = xl.ld(b, k0), bb = xl.ld(b, k0 + 32), c = xl.ld(b, k0 + 64), d = xl.ld(b, k0 + 96);
            FOR_UNROLL (int rl = 0; rl < NR; rl++) {
                device const block_q6_K *blk = (device const block_q6_K *)(w + (rl * NSUB + sub) * rb) + i;
                device const uint8_t *q1 = blk->ql + q_offset_l;
                device const uint8_t *q2 = q1 + 32;
                device const uint8_t *qh = blk->qh + q_offset_h;
                device const int8_t *sc = blk->scales + is;
                float4 sums = {0.f, 0.f, 0.f, 0.f};
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    sums[0] += a[l] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                    sums[1] += bb[l] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                    sums[2] += c[l] * ((int8_t)((q1[l] >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                    sums[3] += d[l] * ((int8_t)((q2[l] >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
                }
                const float v = (float)blk->d * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
                acc_sub<RPS, NSUB>(s + b * RPS, rl, sub, v);
            }
        }
    }
}

// ---------------------------------------------------------------- multi-column K-quant dots: each lane dequantizes its slice of a
// row into registers once, then takes the dot product with every column.
template <typename XL>
static inline float dot8(thread const float4 *w, XL xl, uint b, uint k0, uint o1, uint o2, uint o3) {
    return dot(w[0], xl.ld(b, k0)) + dot(w[1], xl.ld(b, k0 + 4)) + dot(w[2], xl.ld(b, k0 + o1)) + dot(w[3], xl.ld(b, k0 + o1 + 4)) +
           dot(w[4], xl.ld(b, k0 + o2)) + dot(w[5], xl.ld(b, k0 + o2 + 4)) + dot(w[6], xl.ld(b, k0 + o3)) + dot(w[7], xl.ld(b, k0 + o3 + 4));
}
struct Y8 { float4 v[8]; };
template <typename XL>
static inline Y8 load_y8(XL xl, uint b, uint k0, uint o1, uint o2, uint o3) {
    Y8 y;
    y.v[0] = xl.ld(b, k0); y.v[1] = xl.ld(b, k0 + 4); y.v[2] = xl.ld(b, k0 + o1); y.v[3] = xl.ld(b, k0 + o1 + 4);
    y.v[4] = xl.ld(b, k0 + o2); y.v[5] = xl.ld(b, k0 + o2 + 4); y.v[6] = xl.ld(b, k0 + o3); y.v[7] = xl.ld(b, k0 + o3 + 4);
    return y;
}
template <int RPS, int NSUB, int NB, typename XL>
static inline void dotn_q4_K(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    constexpr short PB = 4 / NSUB, NR = RPS / NSUB;
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    const short sub = ix / PB, bix = ix % PB;
    for (int ib = bix; ib < nb; ib += PB) {
        const uint k0 = ib * QK_K + 64 * iq + 8 * ir;
        FOR_UNROLL (int b = 0; b < NB; b++) {
            const Y8 y = load_y8(xl, b, k0, 32, 128, 160);
            FOR_UNROLL (int rl = 0; rl < NR; rl++) {
                device const block_q4_K *blk = (device const block_q4_K *)(w + (rl * NSUB + sub) * rb) + ib;
                uint16_t sc16[4]; kq_scales((device const uint16_t *)blk->scales + iq, sc16);
                thread const uint8_t *sc8 = (thread const uint8_t *)sc16;
                device const uchar4 *q1 = (device const uchar4 *)(blk->qs + 32 * iq + 8 * ir);
                device const uchar4 *q2 = q1 + 16;
                float4 a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                FOR_UNROLL (int h = 0; h < 2; h++) {
                    const uchar4 qa = q1[h], qc = q2[h];
                    a0 += float4(qa & 15) * y.v[h]; a1 += float4(qa >> 4) * y.v[2 + h];
                    a2 += float4(qc & 15) * y.v[4 + h]; a3 += float4(qc >> 4) * y.v[6 + h];
                }
                const float4 sy0 = y.v[0] + y.v[1], sy1 = y.v[2] + y.v[3], sy2 = y.v[4] + y.v[5], sy3 = y.v[6] + y.v[7];
                const float v = (float)blk->d * (sc8[0] * (a0.x + a0.y + a0.z + a0.w) + sc8[1] * (a1.x + a1.y + a1.z + a1.w) +
                                                 sc8[4] * (a2.x + a2.y + a2.z + a2.w) + sc8[5] * (a3.x + a3.y + a3.z + a3.w)) -
                                (float)blk->dmin * (sc8[2] * (sy0.x + sy0.y + sy0.z + sy0.w) + sc8[3] * (sy1.x + sy1.y + sy1.z + sy1.w) +
                                                    sc8[6] * (sy2.x + sy2.y + sy2.z + sy2.w) + sc8[7] * (sy3.x + sy3.y + sy3.z + sy3.w));
                acc_sub<RPS, NSUB>(s + b * RPS, rl, sub, v);
            }
        }
    }
}
template <int RPS, int NSUB, int NB, typename XL>
static inline void dotn_q5_K(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    constexpr short PB = 4 / NSUB, NR = RPS / NSUB;
    const short tid = lane / 4, ix = lane % 4, iq = tid / 4, ir = tid % 4;
    const short sub = ix / PB, bix = ix % PB;
    const short l0 = 8 * ir, q_offset = 32 * iq + l0, y_offset = 64 * iq + l0;
    const uint8_t hm1 = 1u << (2 * iq), hm2 = hm1 << 1, hm3 = hm1 << 4, hm4 = hm2 << 4;
    for (int i = bix; i < nb; i += PB) {
        const uint k0 = i * QK_K + y_offset;
        FOR_UNROLL (int rl = 0; rl < NR; rl++) {
            device const block_q5_K *blk = (device const block_q5_K *)(w + (rl * NSUB + sub) * rb) + i;
            uint16_t sc16[4]; kq_scales((device const uint16_t *)blk->scales + iq, sc16);
            thread const uint8_t *sc8 = (thread const uint8_t *)sc16;
            const float d = (float)blk->d, m = (float)blk->dmin;
            const float s0 = d * sc8[0], s1 = d * sc8[1], s2 = d * sc8[4], s3 = d * sc8[5];
            const float m0 = m * sc8[2], m1 = m * sc8[3], m2 = m * sc8[6], m3 = m * sc8[7];
            device const uint8_t *q1 = blk->qs + q_offset, *q2 = q1 + 64, *qh = blk->qh + l0;
            float wv[32];
            FOR_UNROLL (int l = 0; l < 8; l++) {
                const uint8_t h = qh[l];
                wv[l]      = ((q1[l] & 15) + (h & hm1 ? 16 : 0)) * s0 - m0;
                wv[8 + l]  = ((q1[l] >> 4) + (h & hm2 ? 16 : 0)) * s1 - m1;
                wv[16 + l] = ((q2[l] & 15) + (h & hm3 ? 16 : 0)) * s2 - m2;
                wv[24 + l] = ((q2[l] >> 4) + (h & hm4 ? 16 : 0)) * s3 - m3;
            }
            FOR_UNROLL (int b = 0; b < NB; b++) acc_sub<RPS, NSUB>(s + b * RPS, rl, sub, dot8((thread const float4 *)wv, xl, b, k0, 32, 128, 160));
        }
    }
}
template <int RPS, int NSUB, int NB, typename XL>
static inline void dotn_q6_K(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) {
    constexpr short PB = 2 / NSUB, NR = RPS / NSUB;
    const short tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8;
    const short sub = ix / PB, bix = ix % PB;
    const short l0 = 4 * il, is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    for (int i = bix; i < nb; i += PB) {
        const uint k0 = i * QK_K + y_offset;
        FOR_UNROLL (int rl = 0; rl < NR; rl++) {
            device const block_q6_K *blk = (device const block_q6_K *)(w + (rl * NSUB + sub) * rb) + i;
            device const uint8_t *q1 = blk->ql + q_offset_l, *q2 = q1 + 32, *qh = blk->qh + q_offset_h;
            device const int8_t *sc = blk->scales + is;
            const float d = (float)blk->d;
            const float s0 = d * sc[0], s1 = d * sc[2], s2 = d * sc[4], s3 = d * sc[6];
            float4 wv[4];
            FOR_UNROLL (int l = 0; l < 4; l++) {
                wv[0][l] = s0 * ((int8_t)((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
                wv[1][l] = s1 * ((int8_t)((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
                wv[2][l] = s2 * ((int8_t)((q1[l] >> 4) | ((qh[l] & 0x30) << 0)) - 32);
                wv[3][l] = s3 * ((int8_t)((q2[l] >> 4) | ((qh[l] & 0xC0) >> 2)) - 32);
            }
            FOR_UNROLL (int b = 0; b < NB; b++)
                acc_sub<RPS, NSUB>(s + b * RPS, rl, sub, dot(wv[0], xl.ld(b, k0)) + dot(wv[1], xl.ld(b, k0 + 32)) + dot(wv[2], xl.ld(b, k0 + 64)) + dot(wv[3], xl.ld(b, k0 + 96)));
        }
    }
}
#define KDISP(T) template <int RPS, int NSUB, int NB, typename XL> \
static inline void dot_##T(device const char *w, ulong rb, XL xl, int nb, ushort lane, thread float *s) { \
    if (NB == 1) dot1_##T<RPS, NSUB, 1>(w, rb, xl, nb, lane, s); else dotn_##T<RPS, NSUB, NB>(w, rb, xl, nb, lane, s); }
KDISP(q4_K) KDISP(q5_K) KDISP(q6_K)

// type tags so kernels can be templated on the weight format
#define TTAG(NAME, FN, B) struct NAME { static constant constexpr int BLK = B; \
    template <int R, int S, int NB, typename X> static void dot(device const char *w, ulong rb, X x, int nb, ushort l, thread float *s) { FN<R, S, NB>(w, rb, x, nb, l, s); } };
TTAG(TQ8_0, dot_q8_0, 32) TTAG(TQ4_K, dot_q4_K, 256) TTAG(TQ5_K, dot_q5_K, 256) TTAG(TQ6_K, dot_q6_K, 256)

static inline float hc_w(device const float *li, uint s) { return 2.0f * sigmoid_f(li[256 + s]); }

// ============================================================================ multi-segment matvec
// Rows [seg_row[i], seg_row[i+1]) come from W + seg_woff[i] and go to Y + seg_yoff[i] (column stride seg_ystride[i]).
// mode 0: store y*scale.  mode 1: hc combine into res: res[b][s][row] += y * 2*sigmoid(li[b][256+s]).
struct MVSArgs {
    uint K; uint nseg; uint B; uint mode;
    ulong row_bytes; float scale; uint x_bstride;
    uint seg_row[5]; uint seg_yoff[4]; uint seg_ystride[4]; ulong seg_woff[4];
};
template <typename T, int NSUB, int NB>
kernel void k_mvs(constant MVSArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const float *X [[buffer(2)]],
                  device float *Y [[buffer(3)]], device float *res [[buffer(4)]], device const float *li [[buffer(5)]],
                  uint3 tgpig [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr int RPS = 2 * NSUB;
    const uint row0 = (tgpig.x * nsg + sg) * RPS;
    if (row0 >= a.seg_row[a.nseg]) return;
    uint seg = 0;
    while (row0 >= a.seg_row[seg + 1]) seg++;
    const uint lrow = row0 - a.seg_row[seg];
    device const char *w = W + a.seg_woff[seg] + (ulong)lrow * a.row_bytes;
    float s[NB * RPS] = {0.f};
    T::template dot<RPS, NSUB, NB>(w, a.row_bytes, XPlain{X, a.x_bstride, a.B}, a.K / T::BLK, lane, s);
    FOR_UNROLL (int b = 0; b < NB; b++) {
        FOR_UNROLL (int r = 0; r < RPS; r++) {
            const float v = simd_sum(s[b * RPS + r]) * a.scale;
            if (lane == 0 && b < (int)a.B) {
                if (a.mode == 0) Y[a.seg_yoff[seg] + b * a.seg_ystride[seg] + lrow + r] = v;
                else {
                    device const float *lb = li + b * 260;
                    for (uint st = 0; st < 4; st++) res[(b * 4 + st) * 2048 + lrow + r] += v * hc_w(lb, st);
                }
            }
        }
    }
}
#define INST_MVS(T, S, NB) template [[host_name("k_mvs_" #T "_" #S "_" #NB)]] kernel void k_mvs<T, S, NB>( \
    constant MVSArgs &, device const char *, device const float *, device float *, device float *, device const float *, uint3, ushort, ushort, ushort);
#define INST_MVS_B(T, S) INST_MVS(T, S, 1) INST_MVS(T, S, 2) INST_MVS(T, S, 4) INST_MVS(T, S, 8)
INST_MVS_B(TQ8_0, 1) INST_MVS_B(TQ5_K, 1) INST_MVS_B(TQ6_K, 1)

// ============================================================================ hyper-connection pre (Q8_0 trunk weights)
// rs[b][s] = rsqrt(mean(res[b][s]^2) + eps); li[b][r] = 0.25 * W[r] . (res*rs*w).   K = 8192, rows N (260 or 256).
// threadgroup: 8 simdgroups, R rows, each simdgroup a 1024-wide K slice.
struct HCArgs { uint N; ulong row_bytes; float eps; uint B; uint li_stride; };
template <int NB>
kernel void k_hc_pre(constant HCArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const float *res [[buffer(2)]],
                     device const float *wn [[buffer(3)]], device float *li [[buffer(4)]], device float *rs_out [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int R = 4;
    threadgroup float rs[NB * 4];
    threadgroup float part[8][NB * R];
    for (int b = 0; b < NB; b++) {
        if (b >= (int)a.B) break;
        device const float4 *x = (device const float4 *)(res + b * 8192 + tid * 32);
        float ss = 0.f;
        for (int i = 0; i < 8; i++) { const float4 v = x[i]; ss += dot(v, v); }
        ss = simd_sum(ss);
        if (lane == 0) part[sg][b] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4 * NB) {
        const int b = tid / 4, st = tid % 4;
        if (b < (int)a.B) {
            const float r = rsqrt((part[2 * st][b] + part[2 * st + 1][b]) / 2048.0f + a.eps);
            rs[b * 4 + st] = r;
            if (tg == 0) rs_out[b * 4 + st] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = tg * R;
    float s[NB * R] = {0.f};
    dot_q8_0_range<R, NB>(W + (ulong)row0 * a.row_bytes, a.row_bytes, XHC{res, rs, wn, a.B}, sg * 32, sg * 32 + 32, lane, s);
    FOR_UNROLL (int i = 0; i < NB * R; i++) { const float v = simd_sum(s[i]); if (lane == 0) part[sg][i] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R * NB) {
        const int b = tid / R, r = tid % R;
        if (b < (int)a.B && row0 + r < a.N) {
            float t = 0.f;
            for (int g = 0; g < 8; g++) t += part[g][tid];
            li[b * a.li_stride + row0 + r] = t * 0.25f;
        }
    }
}
// cur[b][i] = 0.25 * sum_s xn[b][s][i] * sigmoid(W_up[s*2048+i] . silu(lo[b]))
// each simdgroup: 2 outputs i (8 rows), 4 simdgroups per threadgroup. K = 256 (one Q8_0 pass).
template <int NB>
kernel void k_hc_post(constant HCArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const float *res [[buffer(2)]],
                      device const float *wn [[buffer(3)]], device const float *li [[buffer(4)]], device const float *rs [[buffer(5)]],
                      device float *cur [[buffer(6)]],
                      uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint i0 = (tg * 4 + sg) * 2;
    float g[NB * 8];
    FOR_UNROLL (int st = 0; st < 4; st++) {
        float t[NB * 2] = {0.f};
        dot_q8_0_range<2, NB>(W + (ulong)(st * 2048 + i0) * a.row_bytes, a.row_bytes, XSilu{li, a.li_stride, a.B}, 0, 8, lane, t);
        FOR_UNROLL (int b = 0; b < NB; b++) { g[b * 8 + st * 2] = simd_sum(t[b * 2]); g[b * 8 + st * 2 + 1] = simd_sum(t[b * 2 + 1]); }
    }
    if (lane < 2) {
        const uint i = i0 + lane;
        for (int b = 0; b < NB; b++) {
            if (b >= (int)a.B) break;
            float acc = 0.f;
            FOR_UNROLL (int st = 0; st < 4; st++) {
                const float gg = lane == 0 ? g[b * 8 + st * 2] : g[b * 8 + st * 2 + 1];
                acc += res[(b * 4 + st) * 2048 + i] * rs[b * 4 + st] * wn[st * 2048 + i] * sigmoid_f(gg);
            }
            cur[b * 2048 + i] = acc * 0.25f;
        }
    }
}
#define INST_HC(NB) \
template [[host_name("k_hc_pre_" #NB)]] kernel void k_hc_pre<NB>(constant HCArgs &, device const char *, device const float *, device const float *, device float *, device float *, uint, ushort, ushort, ushort); \
template [[host_name("k_hc_post_" #NB)]] kernel void k_hc_post<NB>(constant HCArgs &, device const char *, device const float *, device const float *, device const float *, device const float *, device float *, uint, ushort, ushort);
INST_HC(1) INST_HC(2) INST_HC(4) INST_HC(8)

// ============================================================================ MoE
// router logits with K split: threadgroup of 8 simdgroups handles 4 rows; F32 weights [256][2048]. grid (64, B)
kernel void k_router(device const float *Wr [[buffer(0)]], device const float *x [[buffer(1)]], device float *logits [[buffer(2)]],
                     constant uint &B [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][4];
    const uint row0 = tg.x * 4, b = tg.y;
    const uint k = sg * 256 + lane * 4;
    float4 xv[2] = {*(device const float4 *)(x + b * 2048 + k), *(device const float4 *)(x + b * 2048 + k + 128)};
    for (int r = 0; r < 4; r++) {
        device const float *w = Wr + (row0 + r) * 2048 + k;
        float s = dot(*(device const float4 *)w, xv[0]) + dot(*(device const float4 *)(w + 128), xv[1]);
        s = simd_sum(s);
        if (lane == 0) part[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        float t = 0.f;
        for (int g = 0; g < 8; g++) t += part[g][tid];
        logits[b * 256 + row0 + tid] = t;
    }
}

struct MoEArgs { ulong rb1, ms1, rb2; uint B; };
// ---- single token: gate+up for 8 routed experts (T1) and the shared expert (slot 8, T2): H[slot][r] = silu(g) * u.
// grid (512 / (4*nsg), 9)
template <typename T1, int S1, typename T2, int S2>
kernel void k_moe_gu(constant MoEArgs &a [[buffer(0)]], device const char *Wg [[buffer(1)]], device const char *Wu [[buffer(2)]],
                     device const char *Wsg [[buffer(3)]], device const char *Wsu [[buffer(4)]], device const float *x [[buffer(5)]],
                     device const int *ids [[buffer(6)]], device float *H [[buffer(7)]],
                     uint3 tgpig [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr int RPS = 4;
    const uint slot = tgpig.y, b = tgpig.z;   // grid z: token (few-token verify without expert grouping)
    const uint row0 = (tgpig.x * nsg + sg) * RPS;
    float g[RPS] = {0.f}, u[RPS] = {0.f};
    XPlain xl{x + b * 2048, 2048, 1};
    if (slot < 8) {
        const ulong off = (ulong)ids[b * 8 + slot] * a.ms1 + (ulong)row0 * a.rb1;
        T1::template dot<RPS, S1, 1>(Wg + off, a.rb1, xl, 2048 / T1::BLK, lane, g);
        T1::template dot<RPS, S1, 1>(Wu + off, a.rb1, xl, 2048 / T1::BLK, lane, u);
    } else {
        const ulong off = (ulong)row0 * a.rb2;
        T2::template dot<RPS, S2, 1>(Wsg + off, a.rb2, xl, 2048 / T2::BLK, lane, g);
        T2::template dot<RPS, S2, 1>(Wsu + off, a.rb2, xl, 2048 / T2::BLK, lane, u);
    }
    FOR_UNROLL (int r = 0; r < RPS; r++) {
        const float gg = simd_sum(g[r]), uu = simd_sum(u[r]);
        if (lane == 0) H[(b * 9 + slot) * 512 + row0 + r] = silu_f(gg) * uu;
    }
}
// ---- single token down: one simdgroup per slot (8 routed + shared), weighted sum, hc combine. grid (2048 / 4), 288 threads
template <typename T1, int S1, typename T2, int S2>
kernel void k_moe_down2(constant MoEArgs &a [[buffer(0)]], device const char *Wd [[buffer(1)]], device const char *Wsd [[buffer(2)]],
                        device const float *H [[buffer(3)]], device const int *ids [[buffer(4)]], device const float *wts [[buffer(5)]],
                        device const float *sgate [[buffer(6)]], device float *res [[buffer(7)]], device const float *li [[buffer(8)]],
                        uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int RPS = 4;
    threadgroup float part[9][RPS];
    const uint row0 = tgpig.x * RPS, b = tgpig.y;   // grid y: token
    float s[RPS] = {0.f};
    float wk;
    H += b * 9 * 512;
    if (sg < 8) {
        const ulong off = (ulong)ids[b * 8 + sg] * a.ms1 + (ulong)row0 * a.rb1;
        T1::template dot<RPS, S1, 1>(Wd + off, a.rb1, XPlain{H + sg * 512, 512, 1}, 512 / T1::BLK, lane, s);
        wk = wts[b * 8 + sg];
    } else {
        T2::template dot<RPS, S2, 1>(Wsd + (ulong)row0 * a.rb2, a.rb2, XPlain{H + 8 * 512, 512, 1}, 512 / T2::BLK, lane, s);
        wk = sgate[b];
    }
    FOR_UNROLL (int r = 0; r < RPS; r++) { const float v = simd_sum(s[r]); if (lane == 0) part[sg][r] = v * wk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RPS * 4) {
        const uint r = tid / 4, st = tid % 4;
        float v = 0.f;
        for (int k = 0; k < 9; k++) v += part[k][r];
        res[(b * 4 + st) * 2048 + row0 + r] += v * hc_w(li + b * 260, st);
    }
}

// ---- several tokens: experts grouped so each selected expert's weights are read once.
// group table: [0] = n_unique, then expert[64], cnt[64], pair[64][8] (pair = b*8 + k)
kernel void k_moe_group(device const int *ids [[buffer(0)]], device int *grp [[buffer(1)]], constant uint &B [[buffer(2)]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    // grp: [0] groups, [1 + u] expert of group u, [65 + u] its pair count, [129 + 8u + i] its i-th pair. Groups in order
    // of first occurrence, pairs in order: the same lists as the serial version, one thread a pair (B <= 8)
    threadgroup int e[64]; threadgroup short first[64], rank[64];
    const uint n = B * 8;
    if (tid < n) e[tid] = ids[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    short f = -1, before = 0;
    if (tid < n) {
        for (uint q = 0; q < tid; q++) if (e[q] == e[tid]) { if (f < 0) f = short(q); before++; }
        first[tid] = f < 0 ? short(tid) : f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) {   // rank of a first occurrence: first occurrences before it
        short r = 0;
        for (uint q = 0; q < tid; q++) r += first[q] == short(q);
        rank[tid] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n) {
        const uint u = rank[first[tid]];
        grp[129 + u * 8 + before] = tid;
        if (first[tid] == short(tid)) {
            grp[1 + u] = e[tid];
            uint c = 0; for (uint q = tid; q < n; q++) c += e[q] == e[tid];
            grp[65 + u] = c;
        }
        if (tid == n - 1) { uint g = 0; for (uint q = 0; q < n; q++) g += first[q] == short(q); grp[0] = g; }
    }
}
// grid (512 / (4*nsg), 8*B + 1): slot u < n_unique = routed expert, slot 8*B = shared. H[(b*9+k)*512 + r]
template <typename T1, int S1, typename T2, int S2, int NB>
kernel void k_moe_gu_g(constant MoEArgs &a [[buffer(0)]], device const char *Wg [[buffer(1)]], device const char *Wu [[buffer(2)]],
                       device const char *Wsg [[buffer(3)]], device const char *Wsu [[buffer(4)]], device const float *x [[buffer(5)]],
                       device const int *grp [[buffer(6)]], device float *H [[buffer(7)]],
                       uint3 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr int RPS = NB > 2 ? 1 : NB > 1 ? 2 : 4;
    threadgroup ushort rows[8], outs[8];
    const uint slot = tgpig.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    if (tid < n) {
        const uint p = shared ? tid * 8 : grp[129 + slot * 8 + tid];
        rows[tid] = p / 8;
        outs[tid] = shared ? tid * 9 + 8 : (p / 8) * 9 + p % 8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tgpig.x * nsg + sg) * RPS;
    float g[NB * RPS] = {0.f}, u[NB * RPS] = {0.f};
    XRows xl{x, 2048, rows, n};
    if (!shared) {
        const ulong off = (ulong)grp[1 + slot] * a.ms1 + (ulong)row0 * a.rb1;
        T1::template dot<RPS, S1, NB>(Wg + off, a.rb1, xl, 2048 / T1::BLK, lane, g);
        T1::template dot<RPS, S1, NB>(Wu + off, a.rb1, xl, 2048 / T1::BLK, lane, u);
    } else {
        const ulong off = (ulong)row0 * a.rb2;
        T2::template dot<RPS, S2, NB>(Wsg + off, a.rb2, xl, 2048 / T2::BLK, lane, g);
        T2::template dot<RPS, S2, NB>(Wsu + off, a.rb2, xl, 2048 / T2::BLK, lane, u);
    }
    FOR_UNROLL (int j = 0; j < NB; j++) {
        FOR_UNROLL (int r = 0; r < RPS; r++) {
            const float gg = simd_sum(g[j * RPS + r]), uu = simd_sum(u[j * RPS + r]);
            if (lane == 0 && j < (int)n) H[outs[j] * 512 + row0 + r] = silu_f(gg) * uu;
        }
    }
}
// grid (2048 / (4*nsg), 8*B + 1): routed pair p -> D[p][2048], shared -> Ds[b][2048]
template <typename T1, int S1, typename T2, int S2, int NB>
kernel void k_moe_down_g(constant MoEArgs &a [[buffer(0)]], device const char *Wd [[buffer(1)]], device const char *Wsd [[buffer(2)]],
                         device const float *H [[buffer(3)]], device const int *grp [[buffer(4)]], device float *D [[buffer(5)]],
                         device float *Ds [[buffer(6)]],
                         uint3 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    constexpr int RPS = NB > 1 ? 2 : 4;
    threadgroup ushort rows[8], outs[8];
    const uint slot = tgpig.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    if (tid < n) {
        const uint p = shared ? tid * 8 : grp[129 + slot * 8 + tid];
        rows[tid] = shared ? tid * 9 + 8 : (p / 8) * 9 + p % 8;
        outs[tid] = shared ? tid : p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tgpig.x * nsg + sg) * RPS;
    float s[NB * RPS] = {0.f};
    XRows xl{H, 512, rows, n};
    if (!shared) T1::template dot<RPS, S1, NB>(Wd + (ulong)grp[1 + slot] * a.ms1 + (ulong)row0 * a.rb1, a.rb1, xl, 512 / T1::BLK, lane, s);
    else T2::template dot<RPS, S2, NB>(Wsd + (ulong)row0 * a.rb2, a.rb2, xl, 512 / T2::BLK, lane, s);
    device float *Y = shared ? Ds : D;
    FOR_UNROLL (int j = 0; j < NB; j++) {
        FOR_UNROLL (int r = 0; r < RPS; r++) {
            const float v = simd_sum(s[j * RPS + r]);
            if (lane == 0 && j < (int)n) Y[outs[j] * 2048 + row0 + r] = v;
        }
    }
}

#define GU_SIG constant MoEArgs &, device const char *, device const char *, device const char *, device const char *, device const float *, device const int *, device float *, uint3
#define INST_GU(TG, TS) \
template [[host_name("k_moe_gu_" #TG "_" #TS)]] kernel void k_moe_gu<TG, 1, TS, 1>(GU_SIG, ushort, ushort, ushort); \
template [[host_name("k_moe_gu_g_" #TG "_" #TS "_1")]] kernel void k_moe_gu_g<TG, 1, TS, 1, 1>(GU_SIG, ushort, ushort, ushort, ushort); \
template [[host_name("k_moe_gu_g_" #TG "_" #TS "_2")]] kernel void k_moe_gu_g<TG, 1, TS, 1, 2>(GU_SIG, ushort, ushort, ushort, ushort); \
template [[host_name("k_moe_gu_g_" #TG "_" #TS "_4")]] kernel void k_moe_gu_g<TG, 1, TS, 1, 4>(GU_SIG, ushort, ushort, ushort, ushort); \
template [[host_name("k_moe_gu_g_" #TG "_" #TS "_8")]] kernel void k_moe_gu_g<TG, 1, TS, 1, 8>(GU_SIG, ushort, ushort, ushort, ushort);
#define DN2_SIG constant MoEArgs &, device const char *, device const char *, device const float *, device const int *, device const float *, device const float *, device float *, device const float *, uint2, ushort, ushort, ushort
#define DNG_SIG constant MoEArgs &, device const char *, device const char *, device const float *, device const int *, device float *, device float *, uint3, ushort, ushort, ushort, ushort
#define INST_DN(TD, SD, TS, SS) \
template [[host_name("k_moe_down2_" #TD "_" #TS)]] kernel void k_moe_down2<TD, SD, TS, SS>(DN2_SIG); \
template [[host_name("k_moe_down_g_" #TD "_" #TS "_1")]] kernel void k_moe_down_g<TD, SD, TS, SS, 1>(DNG_SIG); \
template [[host_name("k_moe_down_g_" #TD "_" #TS "_2")]] kernel void k_moe_down_g<TD, SD, TS, SS, 2>(DNG_SIG); \
template [[host_name("k_moe_down_g_" #TD "_" #TS "_4")]] kernel void k_moe_down_g<TD, SD, TS, SS, 4>(DNG_SIG); \
template [[host_name("k_moe_down_g_" #TD "_" #TS "_8")]] kernel void k_moe_down_g<TD, SD, TS, SS, 8>(DNG_SIG);
// gate/up K = 2048: one row per lane group. down K = 512: Q4_K/Q5_K have 2 blocks per row, so two rows at once
INST_GU(TQ4_K, TQ8_0) INST_GU(TQ5_K, TQ8_0) INST_GU(TQ4_K, TQ5_K) INST_GU(TQ5_K, TQ5_K)
INST_DN(TQ5_K, 2, TQ8_0, 1) INST_DN(TQ6_K, 1, TQ8_0, 1) INST_DN(TQ5_K, 2, TQ5_K, 2) INST_DN(TQ6_K, 1, TQ5_K, 2) INST_DN(TQ4_K, 2, TQ8_0, 1)

// ============================================================================ Gated DeltaNet with deferred commit
// One threadgroup per value head (1024 threads, 32 simdgroups); simdgroup g owns state rows 4g..4g+3, lane owns columns 4*lane..+3.
// The state in S / conv_in is "committed" up to the previous step's accepted tokens, which are first replayed from rp_in
// (their raw qkv + beta/alpha, saved by the previous step), then committed. The B new tokens produce outputs and are saved to
// rp_out; they are committed by the next step's replay, once it is known how many were accepted.
struct GDNRArgs { uint B; float eps; uint conv_in; uint conv_out; uint n_rep; uint commit; };
#define RPW 8256
template <bool TREE>
kernel void k_gdn3(constant GDNRArgs &a [[buffer(0)]],
                   device const float *qkvz [[buffer(1)]], device const float *ba [[buffer(2)]], device float *conv_st [[buffer(3)]],
                   device float *S [[buffer(4)]], device const float *cw [[buffer(5)]], device const float *dt [[buffer(6)]],
                   device const float *A [[buffer(7)]], device const float *nw [[buffer(8)]], device float *out [[buffer(9)]],
                   device const float *rp_in [[buffer(10)]], device float *rp_out [[buffer(11)]], constant TreeArgs &ta [[buffer(12)]],
                   uint h [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[128], ks[128], vs[128], os[128];
    threadgroup float nrm[4];
    const uint kh = h % 16;
    uint ch = 0;
    if (tid < 128) ch = kh * 128 + tid; else if (tid < 256) ch = 2048 + kh * 128 + (tid - 128); else if (tid < 384) ch = 4096 + h * 128 + (tid - 256);
    const bool own = tid < 384 && (tid >= 256 || h < 16);   // this thread is the one that stores channel ch
    device const float *st_in = conv_st + a.conv_in * 3 * 8192;
    device float *st_out = conv_st + a.conv_out * 3 * 8192;
    float hist[3] = {0.f, 0.f, 0.f}; float4 wc = 0.f;
    if (tid < 384) { for (int t = 0; t < 3; t++) hist[t] = st_in[t * 8192 + ch]; wc = *(device const float4 *)(cw + ch * 4); }
    device float4 *Sh = (device float4 *)(S + (ulong)h * 128 * 128);
    float4 st[4];
    FOR_UNROLL (int r = 0; r < 4; r++) st[r] = Sh[(sg * 4 + r) * 32 + lane];
    const float dtb = dt[h], Ah = A[h];
    const uint T = TREE ? a.n_rep : a.n_rep + a.B, tc = a.commit ? T : a.n_rep;   // commit: new tokens are final (prefill), nothing saved
    for (uint t = 0; t <= T; t++) {
        if (t == tc) {   // commit
            if (tc > 0) FOR_UNROLL (int r = 0; r < 4; r++) Sh[(sg * 4 + r) * 32 + lane] = st[r];
            if (own) for (int i = 0; i < 3; i++) st_out[i * 8192 + ch] = hist[i];
        }
        if (t == T) break;
        const bool rep = t < a.n_rep;
        const uint b = t - a.n_rep, tr = rep ? ta.rep[t] : 0;   // tr: the replayed row of the previous step
        float bet, alp;
        if (rep) { bet = rp_in[tr * RPW + 8192 + h]; alp = rp_in[tr * RPW + 8224 + h]; }
        else {
            bet = ba[b * 64 + h]; alp = ba[b * 64 + 32 + h];
            if (tid == 0 && !a.commit) { rp_out[b * RPW + 8192 + h] = bet; rp_out[b * RPW + 8224 + h] = alp; }
        }
        if (tid < 384) {
            const float xc = rep ? rp_in[tr * RPW + ch] : qkvz[b * 12288 + ch];
            if (!rep && own && !a.commit) rp_out[b * RPW + ch] = xc;
            const float c = silu_f(wc[0] * hist[0] + wc[1] * hist[1] + wc[2] * hist[2] + wc[3] * xc);
            hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = xc;
            if (tid < 128) qs[tid] = c; else if (tid < 256) ks[tid - 128] = c; else vs[tid - 256] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            threadgroup float *v = sg == 0 ? qs : ks;
            const float4 q = *(threadgroup float4 *)(v + lane * 4);
            const float n = simd_sum(dot(q, q));
            if (lane == 0) nrm[sg] = rsqrt(n + a.eps) * (sg == 0 ? rsqrt(128.0f) : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 q4 = *(threadgroup float4 *)(qs + lane * 4) * nrm[0];
        const float4 k4 = *(threadgroup float4 *)(ks + lane * 4) * nrm[1];
        const float beta = sigmoid_f(bet);
        const float decay = exp(softplus_f(alp + dtb) * Ah);
        FOR_UNROLL (int r = 0; r < 4; r++) {
            const uint j = sg * 4 + r;
            float4 s4 = st[r] * decay;
            const float sk = simd_sum(dot(s4, k4));
            s4 += k4 * ((vs[j] - sk) * beta);
            st[r] = s4;
            if (!rep) { const float o = simd_sum(dot(s4, q4)); if (lane == 0) os[j] = o; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rep) continue;
        if (sg == 0) {
            const float4 o4 = *(threadgroup float4 *)(os + lane * 4);
            const float n = simd_sum(dot(o4, o4));
            if (lane == 0) nrm[2] = rsqrt(n / 128.0f + a.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) out[b * 4096 + h * 128 + tid] = os[tid] * nrm[2] * nw[tid] * sigmoid_f(qkvz[b * 12288 + 8192 + h * 128 + tid]);
    }
    if (!TREE) return;
    // Tree rows. The state S_c committed above stays put; a row's output is S_path q, where S_path is S_c run through the
    // row's path. With S_j = d_j S_{j-1} (I - b_j k_j k_j^T) + b_j v_j k_j^T, walking the path from the row up to the
    // anchor turns the query into z (c_j = b_j k_j.z, z = d_j (z - c_j k_j)), and S_path q = S_c z + sum_j c_j v_j.
    threadgroup float kt[16][128], vt[16][128], bt[16], dc[16];
    float xs[16];   // this thread's conv inputs (channel ch) of the step's rows
    for (uint b = 0; b < a.B; b++) {
        const uint m = ta.anc[b], D = ta.dep[b];
        const float bet = ba[b * 64 + h], alp = ba[b * 64 + 32 + h];
        if (tid == 0) { rp_out[b * RPW + 8192 + h] = bet; rp_out[b * RPW + 8224 + h] = alp; }
        if (tid < 384) {
            const float xc = qkvz[b * 12288 + ch];
            xs[b] = xc;
            if (own) rp_out[b * RPW + ch] = xc;
            float acc = wc[3] * xc;
            for (int t = 0; t < 3; t++) { const int dd = (int)D - 3 + t; acc += wc[t] * (dd >= 0 ? xs[path_row(m, dd)] : hist[3 + dd]); }
            const float c = silu_f(acc);
            if (tid < 128) qs[tid] = c; else if (tid < 256) kt[b][tid - 128] = c; else vt[b][tid - 256] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            threadgroup float *v = sg == 0 ? qs : kt[b];
            const float4 q = *(threadgroup float4 *)(v + lane * 4);
            const float n = simd_sum(dot(q, q));
            if (lane == 0) nrm[sg] = rsqrt(n + a.eps) * (sg == 0 ? rsqrt(128.0f) : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) kt[b][tid] *= nrm[1];
        if (tid == 0) { bt[b] = sigmoid_f(bet); dc[b] = exp(softplus_f(alp + dtb) * Ah); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 z = *(threadgroup float4 *)(qs + lane * 4) * nrm[0];
        float4 vacc = 0.f;
        uint mm = m;
        for (uint d = 0; d <= D; d++) {
            const uint j = 31 - clz(mm);   // deepest remaining row of the path
            mm &= ~(1u << j);
            const float4 k4 = *(threadgroup float4 *)(&kt[j][lane * 4]);
            const float c = bt[j] * simd_sum(dot(k4, z));
            z = dc[j] * (z - c * k4);
            vacc += c * *(threadgroup float4 *)(&vt[j][sg * 4]);
        }
        FOR_UNROLL (int r = 0; r < 4; r++) {
            const float o = simd_sum(dot(st[r], z)) + vacc[r];
            if (lane == 0) os[sg * 4 + r] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float4 o4 = *(threadgroup float4 *)(os + lane * 4);
            const float n = simd_sum(dot(o4, o4));
            if (lane == 0) nrm[2] = rsqrt(n / 128.0f + a.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) out[b * 4096 + h * 128 + tid] = os[tid] * nrm[2] * nw[tid] * sigmoid_f(qkvz[b * 12288 + 8192 + h * 128 + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define GDN3_SIG constant GDNRArgs &, device const float *, device const float *, device float *, device float *, device const float *, \
    device const float *, device const float *, device const float *, device float *, device const float *, device float *, constant TreeArgs &, \
    uint, ushort, ushort, ushort
template [[host_name("k_gdn3")]] kernel void k_gdn3<false>(GDN3_SIG);
template [[host_name("k_gdn3t")]] kernel void k_gdn3<true>(GDN3_SIG);

// ============================================================================ PLE with deferred commit (see k_gdn3)
// conv input sequence X(j): j >= 0 new tokens (pr_out[j]), -n_rep <= j < 0 replayed (pr_in[n_rep + j]), older from st_in.
struct PLERArgs { uint B; float eps; uint st_in; uint st_out; uint n_rep; uint commit; };
kernel void k_ple2(constant PLERArgs &a [[buffer(0)]], device const float *key [[buffer(1)]], device const float *val [[buffer(2)]],
                   device float *res [[buffer(3)]], device const float *wk [[buffer(4)]], device const float *wq [[buffer(5)]],
                   device const float *wc [[buffer(6)]], device const half *cw [[buffer(7)]], device float *st [[buffer(8)]],
                   device const float *pr_in [[buffer(9)]], device float *pr_out [[buffer(10)]], constant TreeArgs &ta [[buffer(11)]],
                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float gate_s[4];
    const uint E = 2048;
    device const float *st_in = st + a.st_in * 9 * 8192;
    device float *st_out = st + a.st_out * 9 * 8192;
    const int nr = a.n_rep;
    if (!a.commit)
        for (uint c = tid; c < 8192; c += 1024)
            for (int t = 0; t < 9; t++) {
                const int j = t - 9;
                st_out[t * 8192 + c] = j >= -nr ? pr_in[ta.rep[nr + j] * 8192 + c] : st_in[(9 + j + nr) * 8192 + c];
            }
    for (uint b = 0; b < a.B; b++) {
        const int D = a.commit ? (int)b : (int)ta.dep[b];
        const uint m = a.commit ? 0u : ta.anc[b];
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
        for (uint s = 0; s < 4; s++) {
            const float g = gate_s[s];
            float ss = 0.f;
            for (uint i = tid; i < E; i += 1024) { const float v = val[b * E + i] * g; ss += v * v; }
            ss = tg_sum(ss, shm, tid, 1024);
            const float r = rsqrt(ss / E + a.eps);
            for (uint i = tid; i < E; i += 1024) pr_out[b * 8192 + s * E + i] = val[b * E + i] * g * r * wc[s * E + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        for (uint c = tid; c < 8192; c += 1024) {
            float acc = 0.f;
            for (int k = 0; k < 4; k++) {
                const int j = D - (3 - k) * 3;
                const float x = j >= 0 ? pr_out[(a.commit ? (uint)j : path_row(m, j)) * 8192 + c]
                              : j >= -nr ? pr_in[ta.rep[nr + j] * 8192 + c] : st_in[(9 + j + nr) * 8192 + c];
                acc += (float)cw[c * 4 + k] * x;
            }
            const uint s = c / E, i = c % E;
            res[(b * 4 + s) * E + i] += val[b * E + i] * gate_s[s] + silu_f(acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (a.commit)   // prefill: the last 9 conv inputs become the committed history (pr_out is a B-row scratch here)
        for (uint c = tid; c < 8192; c += 1024)
            for (int t = 0; t < 9; t++) {
                const int j = (int)a.B - 9 + t;
                st_out[t * 8192 + c] = j >= 0 ? pr_out[j * 8192 + c] : j >= -nr ? pr_in[ta.rep[nr + j] * 8192 + c] : st_in[(9 + j + nr) * 8192 + c];
            }
}

// ============================================================================ few-token matmul on 8x8 simdgroup matrices
// For 2..8 tokens (speculative verify, prefill chunks). A threadgroup computes an (8*NT rows) x (8 tokens) tile; its simdgroups
// split K in 64-wide chunks. Each lane dequantizes 16 weights per chunk and row tile, so every weight is read and dequantized
// once for all tokens. Layout and dequantizers follow ggml-metal's mul_mv_mma / dequantize.h (llama.cpp, MIT).
static inline short frag_m(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
static inline short frag_n(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

static inline uchar2 kscale(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2)), uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}
struct DQ8_0 {
    static constant constexpr int NL = 2, BB = 34;
    static void deq(device const char *p, short il, thread float4x4 &reg) {
        device const block_q8_0 *xb = (device const block_q8_0 *)p;
        device const packed_char4 *qs = (device const packed_char4 *)xb->qs;
        const float d = xb->d;
        for (int i = 0; i < 4; ++i) reg[i] = float4(char4(qs[4 * il + i])) * d;
    }
};
struct DQ4_K {
    static constant constexpr int NL = 16, BB = 144;
    static void deq(device const char *p, short il, thread float4x4 &reg) {
        device const block_q4_K *xb = (device const block_q4_K *)p;
        device const uchar *q = xb->qs;
        const short is = (il / 4) * 2;
        q = q + (il / 4) * 32 + 16 * (il & 1);
        il = il & 3;
        const uchar2 sc = kscale(is, il / 2, xb->scales);
        const float dl = (float)xb->d * sc[0], ml = (float)xb->dmin * sc[1];
        device const uchar4 *q4 = (device const uchar4 *)q;
        FOR_UNROLL (int i = 0; i < 4; ++i) { const uchar4 v = q4[i]; reg[i] = float4(il < 2 ? (v & 15) : (v >> 4)) * dl - ml; }
    }
};
struct DQ5_K {
    static constant constexpr int NL = 16, BB = 176;
    static void deq(device const char *p, short il, thread float4x4 &reg) {
        device const block_q5_K *xb = (device const block_q5_K *)p;
        device const uint8_t *q = xb->qs;
        device const uint8_t *qh = xb->qh;
        const short is = (il / 4) * 2;
        q = q + 32 * (il / 4) + 16 * (il & 1);
        qh = qh + 16 * (il & 1);
        const uint8_t ul = 1 << (il / 2);
        il = il & 3;
        const uchar2 sc = kscale(is, il / 2, xb->scales);
        const float dl = (float)xb->d * sc[0], ml = (float)xb->dmin * sc[1];
        device const uchar4 *q4 = (device const uchar4 *)q, *h4 = (device const uchar4 *)qh;
        FOR_UNROLL (int i = 0; i < 4; ++i) {
            const uchar4 v = q4[i], h = h4[i];
            reg[i] = (float4(il < 2 ? (v & 15) : (v >> 4)) + select(float4(0.f), float4(16.f), (h & ul) != 0)) * dl - ml;
        }
    }
};
struct DQ6_K {
    static constant constexpr int NL = 16, BB = 210;
    static void deq(device const char *p, short il, thread float4x4 &reg) {
        device const block_q6_K *xb = (device const block_q6_K *)p;
        const float d_all = xb->d;
        device const uint16_t *ql = (device const uint16_t *)xb->ql;
        device const uint16_t *qh = (device const uint16_t *)xb->qh;
        device const int8_t *scales = (device const int8_t *)xb->scales;
        ql = ql + 32 * (il / 8) + 16 * ((il / 2) & 1) + 8 * (il & 1);
        qh = qh + 16 * (il / 8) + 8 * (il & 1);
        const float sc = scales[(il % 2) + 2 * ((il / 2))];
        il = (il / 2) & 3;
        const uint32_t kmask1 = il > 1 ? (il > 2 ? 0xC0C0C0C0 : 0x30303030) : (il > 0 ? 0x0C0C0C0C : 0x03030303);
        const uint32_t kmask2 = il > 1 ? 0xF0F0F0F0 : 0x0F0F0F0F;
        const float ml = d_all * sc * 32.f;
        const float dl0 = d_all * sc, dl1 = dl0 / 256.f, dl2 = dl0 / (256.f * 256.f), dl3 = dl0 / (256.f * 256.f * 256.f);
        const uint8_t shr_h = il > 2 ? 2 : 0;
        const uint8_t shl_h = il > 1 ? 0 : (il > 0 ? 2 : 4);
        const uint8_t shr_l = il > 1 ? 4 : 0;
        for (int i = 0; i < 4; ++i) {
            const uint32_t low = (ql[2 * i] | (uint32_t)(ql[2 * i + 1] << 16)) & kmask2;
            const uint32_t high = (qh[2 * i] | (uint32_t)(qh[2 * i + 1] << 16)) & kmask1;
            const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
            reg[i][0] = dl0 * ((float)(q & 0xFF)) - ml;
            reg[i][1] = dl1 * ((float)(q & 0xFF00)) - ml;
            reg[i][2] = dl2 * ((float)(q & 0xFF0000)) - ml;
            reg[i][3] = dl3 * ((float)(q & 0xFF000000)) - ml;
        }
    }
};

// accumulate mc[t] += W_tile_t (8 rows starting at the row of rowp[t] minus fm) . X (K x 8 tokens)
// rowp[t]: this lane's W row (tile row fm); y0 / y1: this lane's token columns fn, fn+1, already offset by 16*(fm/2)+8*(fm%2)
template <typename D, int NT>
static inline void mma_acc(thread const ulong *rowp, device const float *y0, device const float *y1, int K, short fn,
                           ushort sg, ushort nsg, thread simdgroup_float8x8 *mc) {
    const int nch = K / 64;
    for (int g = sg; g < nch; g += nsg) {
        simdgroup_float8x8 mb[8];
        const float4 a0 = *(device const float4 *)(y0 + 64 * g), a1 = *(device const float4 *)(y0 + 64 * g + 4);
        const float4 b0 = *(device const float4 *)(y1 + 64 * g), b1 = *(device const float4 *)(y1 + 64 * g + 4);
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            mb[s].thread_elements()[0] = a0[s]; mb[s].thread_elements()[1] = b0[s];
            mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
        }
        const int ci = 4 * g + fn / 2;
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            D::deq((device const char *)rowp[t] + (ci / D::NL) * D::BB, ci % D::NL, w);
            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s / 4][s % 4];
                ma.thread_elements()[1] = w[s / 4 + 2][s % 4];
                simdgroup_multiply_accumulate(mc[t], ma, mb[s], mc[t]);
            }
        }
    }
}
template <int NT>
static inline void mma_spill(thread simdgroup_float8x8 *mc, threadgroup float *red, ushort sg, ushort lane) {
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[(sg * NT + t) * 64 + 2 * lane + 0] = mc[t].thread_elements()[0];
        red[(sg * NT + t) * 64 + 2 * lane + 1] = mc[t].thread_elements()[1];
    }
}

// dense multi-segment version of k_mvs (same args). grid: total_rows / (8*NT), 32*nsg threads
template <typename D, int NT>
kernel void k_mma_mvs(constant MVSArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const float *X [[buffer(2)]],
                      device float *Y [[buffer(3)]], device float *res [[buffer(4)]], device const float *li [[buffer(5)]],
                      uint tgx [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[8 * NT * 64];
    const uint row0 = tgx * 8 * NT;
    uint seg = 0;
    while (row0 >= a.seg_row[seg + 1]) seg++;
    const uint lrow0 = row0 - a.seg_row[seg];
    const short fm = frag_m(lane), fn = frag_n(lane);
    ulong rowp[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) rowp[t] = (ulong)(W + a.seg_woff[seg] + (ulong)(lrow0 + 8 * t + fm) * a.row_bytes);
    const uint yo = 16 * (fm / 2) + 8 * (fm % 2);
    device const float *y0 = X + min((uint)fn, a.B - 1) * a.x_bstride + yo, *y1 = X + min((uint)fn + 1, a.B - 1) * a.x_bstride + yo;
    simdgroup_float8x8 mc[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    mma_acc<D, NT>(rowp, y0, y1, a.K, fn, sg, nsg, mc);
    mma_spill<NT>(mc, red, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < NT * 64; idx += nsg * 32) {
        float v = 0.f;
        for (ushort g = 0; g < nsg; g++) v += red[g * NT * 64 + idx];
        const uint t = idx / 64, l = (idx % 64) / 2, col = frag_n(l) + idx % 2;
        const uint lrow = lrow0 + 8 * t + frag_m(l);
        if (col >= a.B) continue;
        v *= a.scale;
        if (a.mode == 0) Y[a.seg_yoff[seg] + col * a.seg_ystride[seg] + lrow] = v;
        else for (uint st = 0; st < 4; st++) res[(col * 4 + st) * 2048 + lrow] += v * hc_w(li + col * 260, st);
    }
}
// hyper-connection down-projection for 2..8 columns, split over K: part[ks][b][row] = W[row] . xn[b] over slice ks.
// grid (ceil(N / 8), K / kslice), 32 * nsg threads
struct HCMArgs { uint N; ulong row_bytes; uint B, kslice, npad; };
kernel void k_hc_pre_mma(constant HCMArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const float *xn [[buffer(2)]],
                         device float *part [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[8 * 64];
    const uint row0 = tg.x * 8, ks = tg.y, k0 = ks * a.kslice;
    const short fm = frag_m(lane), fn = frag_n(lane);
    ulong rowp[1] = {(ulong)(W + (ulong)min(row0 + fm, a.N - 1) * a.row_bytes + (k0 / 32) * 34)};
    const uint yo = 16 * (fm / 2) + 8 * (fm % 2);
    device const float *y0 = xn + min((uint)fn, a.B - 1) * 8192 + k0 + yo, *y1 = xn + min((uint)fn + 1, a.B - 1) * 8192 + k0 + yo;
    simdgroup_float8x8 mc[1];
    mc[0] = make_filled_simdgroup_matrix<float, 8>(0.f);
    mma_acc<DQ8_0, 1>(rowp, y0, y1, a.kslice, fn, sg, nsg, mc);
    mma_spill<1>(mc, red, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64; idx += nsg * 32) {
        float v = 0.f;
        for (ushort g = 0; g < nsg; g++) v += red[g * 64 + idx];
        const uint l = idx / 2, col = frag_n(l) + idx % 2, row = row0 + frag_m(l);
        if (col < a.B && row < a.N) part[(ks * 8 + col) * a.npad + row] = v;
    }
}
// li[b][r] = 0.25 * sum_ks part[ks][b][r] (r < 260), lo[b][r] = silu(li[b][r]) (r < 256). grid (B), 256 threads
kernel void k_hc_red(device const float *part [[buffer(0)]], device float *li [[buffer(1)]], device float *lo [[buffer(2)]],
                     constant uint2 &ks_npad [[buffer(3)]], uint b [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint nks = ks_npad.x, npad = ks_npad.y;
    float v = 0.f;
    for (uint k = 0; k < nks; k++) v += part[(k * 8 + b) * npad + tid];
    v *= 0.25f;
    li[b * 260 + tid] = v;
    lo[b * 256 + tid] = v / (1.f + exp(-v));
    if (tid < 4) {
        float w = 0.f;
        for (uint k = 0; k < nks; k++) w += part[(k * 8 + b) * npad + 256 + tid];
        li[b * 260 + 256 + tid] = w * 0.25f;
    }
}

#define INST_MMA_MVS(D) \
template [[host_name("k_mma_mvs_" #D)]] kernel void k_mma_mvs<D, 4>(constant MVSArgs &, device const char *, device const float *, device float *, device float *, device const float *, uint, ushort, ushort, ushort, ushort);
INST_MMA_MVS(DQ8_0) INST_MMA_MVS(DQ5_K) INST_MMA_MVS(DQ6_K)

// MoE, grouped by expert (group table from k_moe_group). grid (512 / (8*NT), 8*B + 1). H[(b*9+k)*512 + r] = silu(g) * u
template <typename D1, typename D2, int NT>
kernel void k_mma_gu(constant MoEArgs &a [[buffer(0)]], device const char *Wg [[buffer(1)]], device const char *Wu [[buffer(2)]],
                     device const char *Wsg [[buffer(3)]], device const char *Wsu [[buffer(4)]], device const float *x [[buffer(5)]],
                     device const int *grp [[buffer(6)]], device float *H [[buffer(7)]],
                     uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[2][8 * NT * 64];
    threadgroup ushort rows[8], outs[8];
    const uint slot = tgpig.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    if (tid < n) {
        const uint p = shared ? tid * 8 : grp[129 + slot * 8 + tid];
        rows[tid] = p / 8;
        outs[tid] = shared ? tid * 9 + 8 : (p / 8) * 9 + p % 8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = tgpig.x * 8 * NT;
    const short fm = frag_m(lane), fn = frag_n(lane);
    const uint yo = 16 * (fm / 2) + 8 * (fm % 2);
    device const float *y0 = x + rows[min((uint)fn, n - 1)] * 2048 + yo, *y1 = x + rows[min((uint)fn + 1, n - 1)] * 2048 + yo;
    simdgroup_float8x8 mg[NT], mu[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) { mg[t] = make_filled_simdgroup_matrix<float, 8>(0.f); mu[t] = mg[t]; }
    ulong rg[NT], ru[NT];
    if (!shared) {
        const ulong base = (ulong)grp[1 + slot] * a.ms1;
        FOR_UNROLL (short t = 0; t < NT; ++t) { const ulong o = base + (ulong)(row0 + 8 * t + fm) * a.rb1; rg[t] = (ulong)(Wg + o); ru[t] = (ulong)(Wu + o); }
        mma_acc<D1, NT>(rg, y0, y1, 2048, fn, sg, nsg, mg);
        mma_acc<D1, NT>(ru, y0, y1, 2048, fn, sg, nsg, mu);
    } else {
        FOR_UNROLL (short t = 0; t < NT; ++t) { const ulong o = (ulong)(row0 + 8 * t + fm) * a.rb2; rg[t] = (ulong)(Wsg + o); ru[t] = (ulong)(Wsu + o); }
        mma_acc<D2, NT>(rg, y0, y1, 2048, fn, sg, nsg, mg);
        mma_acc<D2, NT>(ru, y0, y1, 2048, fn, sg, nsg, mu);
    }
    mma_spill<NT>(mg, red[0], sg, lane);
    mma_spill<NT>(mu, red[1], sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < NT * 64; idx += nsg * 32) {
        float g = 0.f, u = 0.f;
        for (ushort k = 0; k < nsg; k++) { g += red[0][k * NT * 64 + idx]; u += red[1][k * NT * 64 + idx]; }
        const uint t = idx / 64, l = (idx % 64) / 2, col = frag_n(l) + idx % 2;
        if (col < n) H[outs[col] * 512 + row0 + 8 * t + frag_m(l)] = silu_f(g) * u;
    }
}
// grid (2048 / (8*NT), 8*B + 1): routed pair p -> D[p][2048], shared -> Ds[b][2048]
template <typename D1, typename D2, int NT>
kernel void k_mma_down(constant MoEArgs &a [[buffer(0)]], device const char *Wd [[buffer(1)]], device const char *Wsd [[buffer(2)]],
                       device const float *H [[buffer(3)]], device const int *grp [[buffer(4)]], device float *Dout [[buffer(5)]],
                       device float *Ds [[buffer(6)]],
                       uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[8 * NT * 64];
    threadgroup ushort rows[8], outs[8];
    const uint slot = tgpig.y;
    const bool shared = slot == 8 * a.B;
    if (!shared && (int)slot >= grp[0]) return;
    const uint n = shared ? a.B : grp[65 + slot];
    if (tid < n) {
        const uint p = shared ? tid * 8 : grp[129 + slot * 8 + tid];
        rows[tid] = shared ? tid * 9 + 8 : (p / 8) * 9 + p % 8;
        outs[tid] = shared ? tid : p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = tgpig.x * 8 * NT;
    const short fm = frag_m(lane), fn = frag_n(lane);
    const uint yo = 16 * (fm / 2) + 8 * (fm % 2);
    device const float *y0 = H + rows[min((uint)fn, n - 1)] * 512 + yo, *y1 = H + rows[min((uint)fn + 1, n - 1)] * 512 + yo;
    simdgroup_float8x8 mc[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    ulong rp[NT];
    if (!shared) {
        const ulong base = (ulong)grp[1 + slot] * a.ms1;
        FOR_UNROLL (short t = 0; t < NT; ++t) rp[t] = (ulong)(Wd + base + (ulong)(row0 + 8 * t + fm) * a.rb1);
        mma_acc<D1, NT>(rp, y0, y1, 512, fn, sg, nsg, mc);
    } else {
        FOR_UNROLL (short t = 0; t < NT; ++t) rp[t] = (ulong)(Wsd + (ulong)(row0 + 8 * t + fm) * a.rb2);
        mma_acc<D2, NT>(rp, y0, y1, 512, fn, sg, nsg, mc);
    }
    mma_spill<NT>(mc, red, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *Y = shared ? Ds : Dout;
    for (uint idx = tid; idx < NT * 64; idx += nsg * 32) {
        float v = 0.f;
        for (ushort k = 0; k < nsg; k++) v += red[k * NT * 64 + idx];
        const uint t = idx / 64, l = (idx % 64) / 2, col = frag_n(l) + idx % 2;
        if (col < n) Y[outs[col] * 2048 + row0 + 8 * t + frag_m(l)] = v;
    }
}
#define MMA_MOE_SIG constant MoEArgs &, device const char *, device const char *, device const char *, device const char *, device const float *, device const int *, device float *, uint2, ushort, ushort, ushort, ushort
#define MMA_DN_SIG constant MoEArgs &, device const char *, device const char *, device const float *, device const int *, device float *, device float *, uint2, ushort, ushort, ushort, ushort
#define INST_MMA_GU(A, B) template [[host_name("k_mma_gu_" #A "_" #B "_2")]] kernel void k_mma_gu<A, B, 2>(MMA_MOE_SIG); \
    template [[host_name("k_mma_gu_" #A "_" #B "_4")]] kernel void k_mma_gu<A, B, 4>(MMA_MOE_SIG); \
    template [[host_name("k_mma_gu_" #A "_" #B "_8")]] kernel void k_mma_gu<A, B, 8>(MMA_MOE_SIG);
#define INST_MMA_DN(A, B) template [[host_name("k_mma_down_" #A "_" #B "_2")]] kernel void k_mma_down<A, B, 2>(MMA_DN_SIG); \
    template [[host_name("k_mma_down_" #A "_" #B "_4")]] kernel void k_mma_down<A, B, 4>(MMA_DN_SIG); \
    template [[host_name("k_mma_down_" #A "_" #B "_8")]] kernel void k_mma_down<A, B, 8>(MMA_DN_SIG);
INST_MMA_GU(DQ4_K, DQ8_0) INST_MMA_GU(DQ5_K, DQ8_0) INST_MMA_GU(DQ4_K, DQ5_K) INST_MMA_GU(DQ5_K, DQ5_K)
INST_MMA_DN(DQ5_K, DQ8_0) INST_MMA_DN(DQ6_K, DQ8_0) INST_MMA_DN(DQ5_K, DQ5_K) INST_MMA_DN(DQ6_K, DQ5_K) INST_MMA_DN(DQ4_K, DQ8_0)

// ============================================================================ MTP input: X[b*4+s] = [rmsnorm(embed(tok[b])) * enorm | rmsnorm(h[b][s]) * hnorm[s]]
kernel void k_mtp_in(device const block_iq4_nl *E [[buffer(0)]], device const int *tok [[buffer(1)]], device const float *h [[buffer(2)]],
                     device const float *enorm [[buffer(3)]], device const float *hnorm [[buffer(4)]], device float *X [[buffer(5)]],
                     constant float &eps [[buffer(6)]],
                     uint c [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    const uint b = c / 4, s = c % 4;
    device const block_iq4_nl *row = E + (ulong)tok[b] * 64;
    float ev[8], hv[8], se = 0.f, sh = 0.f;
    for (int i = 0; i < 8; i++) {
        const uint j = tid + i * 256;
        const block_iq4_nl blk = row[j / 32];
        const uint e = j % 32;
        const uint8_t q = e < 16 ? (blk.qs[e] & 0xF) : (blk.qs[e - 16] >> 4);
        ev[i] = (float)blk.d * kvalues_iq4nl_f[q];
        hv[i] = h[(b * 4 + s) * 2048 + j];
        se += ev[i] * ev[i]; sh += hv[i] * hv[i];
    }
    se = tg_sum(se, shm, tid, 256);
    sh = tg_sum(sh, shm, tid, 256);
    const float re = rsqrt(se / 2048.f + eps), rh = rsqrt(sh / 2048.f + eps);
    for (int i = 0; i < 8; i++) {
        const uint j = tid + i * 256;
        X[c * 4096 + j] = ev[i] * re * enorm[j];
        X[c * 4096 + 2048 + j] = hv[i] * rh * hnorm[s * 2048 + j];
    }
}
kernel void k_copy(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]], constant uint &n4 [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}
// rows of 2048 floats: dst[r * dst_stride + j] = src[r * 2048 + j] (strides in floats); grid (2, rows) x 256 threads
kernel void k_copy_rows(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]], constant uint &dst_stride [[buffer(2)]],
                        uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
    const uint j = g.x * 256 + t.x;
    dst[g.y * (dst_stride / 4) + j] = src[g.y * 512 + j];
}

// ============================================================================ QSA (sparse attention for contexts beyond the indexer budget)
// Every full-attention layer keeps raw indexer keys per cell and one pooled key per block of 4 cells: the mean of the
// block's raw keys, RMS-normed and rotated to the block's first position. A query at position r sees the (r+1)/4 complete
// blocks; it keeps the top_pools by score sum_h relu(q_h . k) / sqrt(128) plus the (r+1)%4 tail cells, and attends to those.
static inline float rope_val(threadgroup const float *row, uint d, uint pos, float base, uint n_rot) {
    const uint hr = n_rot / 2;
    if (d >= n_rot) return row[d];
    const uint i = d % hr;
    const float theta = (float)pos * pow(base, -2.0f * (float)i / (float)n_rot);
    const float c = cos(theta), s = sin(theta);
    return d < hr ? row[d] * c - row[d + hr] * s : row[d - hr] * s + row[d] * c;
}
struct IdxArgs { uint pos0; uint B; uint j0; float eps; float base; uint n_rot; uint top_pools; uint max_pools; uint sel_stride; };
// raw keys of the B new cells -> cache. grid B, 128 threads
kernel void k_idx_store(constant IdxArgs &a [[buffer(0)]], device const float *knew [[buffer(1)]], device float *kraw [[buffer(2)]],
                        uint b [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    kraw[(ulong)(a.pos0 + b) * 128 + d] = knew[b * 128 + d];
}
// pooled keys of the blocks j0 + tg completed by this batch. grid n, 128 threads
kernel void k_idx_pool(constant IdxArgs &a [[buffer(0)]], device const float *kraw [[buffer(1)]], device const float *kn [[buffer(2)]],
                       device float *kpool [[buffer(3)]],
                       uint t [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float row[128];
    const uint j = a.j0 + t;
    float x = 0.f;
    for (int m = 0; m < 4; m++) x += kraw[(ulong)(4 * j + m) * 128 + d];
    x *= 0.25f;
    const float ss = tg_sum(x * x, shm, d, 128);
    row[d] = x * rsqrt(ss / 128.f + a.eps) * kn[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kpool[(ulong)j * 128 + d] = rope_val(row, d, 4 * j, a.base, a.n_rot);
}
// per query token: indexer q (4 heads x 128) normed + rotated, block scores, top selection -> cell list. grid B, 1024 threads
// exclusive prefix sum over a 1024-thread threadgroup (32 simdgroups); total of all values to `total`
static inline uint tg_excl_scan(uint v, threadgroup uint *ws, ushort lane, ushort sg, thread uint &total) {
    const uint ex = simd_prefix_exclusive_sum(v);
    const uint ssum = simd_sum(v);
    if (lane == 0) ws[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint w = ws[lane];
    const uint wex = simd_prefix_exclusive_sum(w);
    total = simd_sum(w);
    const uint before = simd_shuffle(wex, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before + ex;
}
kernel void k_qsa_sel(constant IdxArgs &a [[buffer(0)]], device const float *qin [[buffer(1)]], device const float *qn [[buffer(2)]],
                      device const float *kpool [[buffer(3)]], device float *score [[buffer(4)]], device uint *sel [[buffer(5)]],
                      device uint *nsel [[buffer(6)]],
                      uint b [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[4][128];
    threadgroup float hsum[16];
    threadgroup atomic_uint hist[256];
    threadgroup uint tsel[2], ws[32];
    const uint pos = a.pos0 + b;
    // q: 512 values, threads 0..511; head = tid / 128 spans 4 simdgroups
    float x = 0.f;
    if (tid < 512) { x = qin[b * 512 + tid]; const float s2 = simd_sum(x * x); if (lane == 0) hsum[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 512) {
        const uint h = tid / 128, d = tid % 128;
        const float ss = hsum[h * 4] + hsum[h * 4 + 1] + hsum[h * 4 + 2] + hsum[h * 4 + 3];
        qs[h][d] = x * rsqrt(ss / 128.f + a.eps) * qn[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.f;
    if (tid < 512) r = rope_val(qs[tid / 128], tid % 128, pos, a.base, a.n_rot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 512) qs[tid / 128][tid % 128] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nvis = (pos + 1) / 4, ntail = (pos + 1) % 4;
    device float *sc = score + (ulong)b * a.max_pools;
    for (uint j = tid; j < nvis; j += 1024) {
        device const float4 *k4 = (device const float4 *)(kpool + (ulong)j * 128);
        float s = 0.f;
        for (int h = 0; h < 4; h++) {
            float t = 0.f;
            threadgroup const float4 *q4 = (threadgroup const float4 *)qs[h];
            for (int i = 0; i < 32; i++) t += dot(q4[i], k4[i]);
            s += max(t, 0.f);
        }
        sc[j] = s * rsqrt(128.f);
    }
    threadgroup_barrier(mem_flags::mem_device);
    // threshold T = bits of the top_pools-th largest score (scores are >= 0, so their bits order like the values):
    // radix select, 8 bits per pass, histograms in threadgroup memory
    uint T = 0;
    const bool all = nvis <= a.top_pools;
    if (!all) {
        uint prefix = 0, mask = 0, k = a.top_pools;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < nvis; j += 1024) {
                const uint v = as_type<uint>(sc[j]);
                if ((v & mask) == prefix) atomic_fetch_add_explicit(&hist[(v >> shift) & 255], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {   // lane l owns bins 255-8l .. 248-8l, scanned from the top
                uint c[8], sum = 0;
                for (int i = 0; i < 8; i++) { c[i] = atomic_load_explicit(&hist[255 - 8 * lane - i], memory_order_relaxed); sum += c[i]; }
                uint acc = simd_prefix_exclusive_sum(sum);
                if (acc < k && k <= acc + sum)
                    for (int i = 0; i < 8; i++) { if (acc + c[i] >= k) { tsel[0] = 255 - 8 * lane - i; tsel[1] = k - acc; break; } acc += c[i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= tsel[0] << shift; mask |= 255u << shift; k = tsel[1];
        }
        T = prefix;
    }
    // ordered compaction: each thread owns a contiguous range of blocks; ties at T are taken lowest index first
    const uint per = (nvis + 1023) / 1024, j0 = tid * per, j1 = min(nvis, j0 + per);
    uint ngt = 0, neq = 0;
    for (uint j = j0; j < j1; j++) { const uint v = as_type<uint>(sc[j]); ngt += (all || v > T) ? 1 : 0; neq += (!all && v == T) ? 1 : 0; }
    uint gt_total, eq_total;
    const uint gt_before = tg_excl_scan(ngt, ws, lane, sg, gt_total);
    const uint eq_before = tg_excl_scan(neq, ws, lane, sg, eq_total);
    const uint eq_take = all ? 0 : a.top_pools - gt_total;   // how many tied blocks are kept
    // position of block j in the output: blocks kept before it = gt before + min(eq before, eq_take)
    uint ogt = gt_before, oeq = eq_before;
    device uint *out = sel + (ulong)b * a.sel_stride;
    for (uint j = j0; j < j1; j++) {
        const uint v = as_type<uint>(sc[j]);
        bool keep; uint slot;
        if (all || v > T) { keep = true; slot = ogt + min(oeq, eq_take); ogt++; }
        else if (v == T) { keep = oeq < eq_take; slot = ogt + oeq; oeq++; }
        else keep = false;
        if (keep) for (uint m = 0; m < 4; m++) out[slot * 4 + m] = 4 * j + m;
    }
    const uint nkept = all ? nvis : a.top_pools;
    if (tid < ntail) out[nkept * 4 + tid] = 4 * nvis + tid;
    if (tid == 0) nsel[b] = nkept * 4 + ntail;
}

// attention over a cell list (QSA): as k_attn, cells sel[b][0..nsel[b])
struct AttnArgs2 { uint B; uint pos0; float eps; float base; uint n_rot; uint kv_stride; float scale; uint n_kv_max; uint sel_stride; };
kernel void k_attn_sel(constant AttnArgs2 &a [[buffer(0)]], device const float *q [[buffer(1)]], device const half *Kc [[buffer(2)]],
                       device const half *Vc [[buffer(3)]], device const float *qf [[buffer(4)]], device float *out [[buffer(5)]],
                       device const uint *sel [[buffer(6)]], device const uint *nsel [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 8;
    threadgroup float sm_m[NSG], sm_l[NSG];
    threadgroup float sm_o[NSG][256];
    const uint h = tg.x, b = tg.y, kvh = h / 8;
    const uint n = nsel[b];
    device const uint *list = sel + (ulong)b * a.sel_stride;
    float qv[8];
    for (int i = 0; i < 8; i++) qv[i] = q[(b * 16 + h) * 256 + tiisg * 8 + i] * a.scale;
    float m = -INFINITY, l = 0.f, o[8] = {0.f};
    for (uint ci = sgitg; ci < n; ci += NSG) {
        const uint c = list[ci];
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

// ============================================================================ argmax with probability
// part[g] = (max, argmax, sum exp(x - max)) over a 4096 slice; then the global argmax and its softmax probability
static inline float tg_sum256(float v, threadgroup float *shm, ushort tid) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid % 32 == 0) shm[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tid % 32 < 8 ? shm[tid % 32] : 0.0f);
}
kernel void k_amaxp1(device const float *x [[buffer(0)]], device float4 *part [[buffer(1)]], constant uint &n [[buffer(2)]],
                     uint g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    float best = -INFINITY, bi = 1e30f;
    const uint e = min(n, (g + 1) * 4096);
    for (uint i = g * 4096 + tid; i < e; i += 256) if (x[i] > best) { best = x[i]; bi = (float)i; }
    const float m = tg_max(best, shm, tid, 256);
    const float mi = -tg_max(-(best == m ? bi : 1e30f), shm, tid, 256);
    float s = 0;
    for (uint i = g * 4096 + tid; i < e; i += 256) s += exp(x[i] - m);
    s = tg_sum256(s, shm, tid);
    if (tid == 0) part[g] = float4(m, mi, s, 0);
}
kernel void k_amaxp2(device const float4 *part [[buffer(0)]], device int *out [[buffer(1)]], constant uint &np [[buffer(2)]],
                     device float *prob [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    float best = -INFINITY, bi = 1e30f;
    for (uint i = tid; i < np; i += 256) { const float4 p = part[i]; if (p.x > best || (p.x == best && p.y < bi)) { best = p.x; bi = p.y; } }
    const float m = tg_max(best, shm, tid, 256);
    const float mi = -tg_max(-(best == m ? bi : 1e30f), shm, tid, 256);
    float s = 0;
    for (uint i = tid; i < np; i += 256) s += part[i].z * exp(part[i].x - m);
    s = tg_sum256(s, shm, tid);
    if (tid == 0) { out[0] = (int)mi; prob[0] = 1.0f / s; }
}

// ============================================================================ prefill GEMM (B > 8 tokens)
// Y[col][row] = scale * W[row] . X[col]. A threadgroup of 128 threads computes a 64-row x 32-column tile: per 32-wide K step each
// thread dequantizes 16 weights (half) and converts 8 activations into threadgroup memory, then every simdgroup multiplies a
// 32x16 sub-tile with 8x8 simdgroup matrices. Same tiling idea as ggml-metal's kernel_mul_mm (llama.cpp, MIT).
// MoE (gather): grid.z = expert; its columns are the routed pairs list[off[e] ..], read from X row pair / x_div, written to row pair.
// GU: two weight matrices (gate, up) sharing the activations; writes silu(g) * u.
struct DF32 { static constant constexpr int NL = 1, BB = 64;
    static void deq(device const char *p, short, thread float4x4 &r) { device const float4 *v = (device const float4 *)p; for (int i = 0; i < 4; i++) r[i] = v[i]; } };
struct DF16 { static constant constexpr int NL = 1, BB = 32;
    static void deq(device const char *p, short, thread float4x4 &r) { device const half4 *v = (device const half4 *)p; for (int i = 0; i < 4; i++) r[i] = float4(v[i]); } };
struct DBF16 { static constant constexpr int NL = 1, BB = 32;
    static void deq(device const char *p, short, thread float4x4 &r) { device const bfloat4 *v = (device const bfloat4 *)p; for (int i = 0; i < 4; i++) r[i] = float4(v[i]); } };

struct MMArgs { uint K, N, B, x_stride, y_stride, gather, x_div, pad; ulong row_bytes, mstride; float scale; };

template <typename D, bool GU, typename ST>
kernel void k_mm(constant MMArgs &a [[buffer(0)]], device const char *W [[buffer(1)]], device const char *W2 [[buffer(2)]],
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
    const ulong wo = (ulong)e * a.mstride + (ulong)lr * a.row_bytes;
    device const char *w1 = W + wo, *w2 = W2 + wo;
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
        const uint ci = k0 / 16 + tid % 2;
        float4x4 wv;
        D::deq(w1 + (ci / D::NL) * D::BB, ci % D::NL, wv);
        FOR_UNROLL (int i = 0; i < 4; i++) *(threadgroup vec<ST, 4> *)(sad + 4 * i) = vec<ST, 4>(wv[i]);
        if (GU) {
            D::deq(w2 + (ci / D::NL) * D::BB, ci % D::NL, wv);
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
#define MM_SIG constant MMArgs &, device const char *, device const char *, device const float *, device float *, device const int *, uint3, ushort, ushort
#define INST_MM(D) template [[host_name("k_mm_" #D)]] kernel void k_mm<D, false, float>(MM_SIG); \
                   template [[host_name("k_mmgu_" #D)]] kernel void k_mm<D, true, float>(MM_SIG);

INST_MM(DQ8_0) INST_MM(DQ4_K) INST_MM(DQ5_K) INST_MM(DQ6_K) INST_MM(DF32) INST_MM(DF16) INST_MM(DBF16)

// per-expert lists of routed pairs p = b*8 + k: grp = [cnt[256] | off[256] | list[B*8]]. One threadgroup of 256.
kernel void k_moe_group2(device const int *ids [[buffer(0)]], device int *grp [[buffer(1)]], constant uint &B [[buffer(2)]],
                         ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint cnt[256];
    const uint np = B * 8;
    uint c = 0;
    for (uint p = 0; p < np; p++) c += ids[p] == (int)tid;
    cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0;
    for (uint i = 0; i < tid; i++) off += cnt[i];
    grp[tid] = c; grp[256 + tid] = off;
    for (uint p = 0; p < np; p++) if (ids[p] == (int)tid) grp[512 + off++] = p;
}


// ============================================================================ split-context decode attention (B <= 8)
// grid (2 kv heads, nsplit, B), 256 threads: simdgroup g is q head kvh*8+g, so the 8 heads sharing a kv head read its K/V rows
// together; each threadgroup covers one slice of the visible cells (all cells up to the token, or its QSA list) and writes a
// partial (max, sum, acc[256]); k_attn_comb merges the slices, applies the output gate.
struct AttnSArgs { uint B, pos0, kv_stride, sel_stride, nsplit, sparse; float scale; };
#define APW 264
kernel void k_attn_split(constant AttnSArgs &a [[buffer(0)]], device const float *q [[buffer(1)]], device const half *Kc [[buffer(2)]],
                         device const half *Vc [[buffer(3)]], device const uint *sel [[buffer(4)]], device const uint *nsel [[buffer(5)]],
                         device float *part [[buffer(6)]], constant TreeArgs &ta [[buffer(7)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint kvh = tg.x, sp = tg.y, b = tg.z, h = kvh * 8 + sg;
    const uint anc = ta.chain ? 0xffffffffu : ta.anc[b];   // a tree row sees the step's rows on its own path only
    const uint n = a.sparse ? nsel[b] : a.pos0 + b + 1;
    const uint per = (n + a.nsplit - 1) / a.nsplit, c0 = sp * per, c1 = min(n, c0 + per);
    device const uint *list = sel + (ulong)b * a.sel_stride;
    device const float4 *qp = (device const float4 *)(q + (b * 16 + h) * 256 + lane * 8);
    const float4 q0 = qp[0] * a.scale, q1 = qp[1] * a.scale;
    float m = -INFINITY, l = 0.f;
    float4 o0 = 0.f, o1 = 0.f;
    for (uint ci = c0; ci < c1; ci++) {
        const uint c = a.sparse ? list[ci] : ci;
        if (c >= a.pos0 && !((anc >> (c - a.pos0)) & 1)) continue;
        const ulong off = (ulong)c * a.kv_stride + kvh * 256 + lane * 8;
        device const half4 *kr = (device const half4 *)(Kc + off);
        const float s = simd_sum(dot(q0, float4(kr[0])) + dot(q1, float4(kr[1])));
        const float mn = max(m, s), f = exp(m - mn), p = exp(s - mn);
        l = l * f + p;
        device const half4 *vr = (device const half4 *)(Vc + off);
        o0 = o0 * f + p * float4(vr[0]);
        o1 = o1 * f + p * float4(vr[1]);
        m = mn;
    }
    device float *pp = part + ((ulong)(b * 16 + h) * a.nsplit + sp) * APW;
    if (lane == 0) { pp[0] = m; pp[1] = l; }
    *(device float4 *)(pp + 8 + lane * 8) = o0;
    *(device float4 *)(pp + 12 + lane * 8) = o1;
}
// grid (16 heads, B), 32 threads
kernel void k_attn_comb(constant AttnSArgs &a [[buffer(0)]], device const float *part [[buffer(1)]], device const float *qf [[buffer(2)]],
                        device float *out [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, b = tg.y;
    device const float *pp = part + (ulong)(b * 16 + h) * a.nsplit * APW;
    float M = -INFINITY;
    for (uint s = 0; s < a.nsplit; s++) M = max(M, pp[s * APW]);
    float L = 0.f;
    float4 acc0 = 0.f, acc1 = 0.f;
    for (uint s = 0; s < a.nsplit; s++) {
        const float ms = pp[s * APW];
        const float w = ms == -INFINITY ? 0.f : exp(ms - M);
        L += pp[s * APW + 1] * w;
        acc0 += *(device const float4 *)(pp + s * APW + 8 + lane * 8) * w;
        acc1 += *(device const float4 *)(pp + s * APW + 12 + lane * 8) * w;
    }
    device const float4 *gp = (device const float4 *)(qf + b * 8192 + h * 512 + 256 + lane * 8);
    const float4 g0 = gp[0], g1 = gp[1];
    device float4 *op = (device float4 *)(out + b * 4096 + h * 256 + lane * 8);
    op[0] = acc0 / L / (1.0f + exp(-g0));
    op[1] = acc1 / L / (1.0f + exp(-g1));
}
