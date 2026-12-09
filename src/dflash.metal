// ============================================================================ DFlash2 block draft (RadixArk Qwen4-35B-A3B draft)
// Rows are 2048 floats. A block is 8 rows (the anchor token, then 7 mask rows) at positions pos0 .. pos0 + 7.
struct DArgs { uint n; uint pos0; float eps; uint mode; uint win; uint nv; uint parts; uint anchor; };

// y[r] = rms(x[r]) * w ; grid (rows), 256 threads
kernel void k_d_rms(constant DArgs &a [[buffer(0)]], device const float *x [[buffer(1)]], device const float *w [[buffer(2)]],
                    device float *y [[buffer(3)]], uint r [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    float v[8], ss = 0.f;
    for (int i = 0; i < 8; i++) { v[i] = x[r * 2048 + tid + i * 256]; ss += v[i] * v[i]; }
    ss = tg_sum(ss, shm, tid, 256);
    const float s = rsqrt(ss / 2048.f + a.eps);
    for (int i = 0; i < 8; i++) { const uint j = tid + i * 256; y[r * 2048 + j] = v[i] * s * w[j]; }
}

// Grouped dynamic 2-tap convolution along the block: k_t[c] = base[t][c] + pr[r][side*256 + t*128 + c/16],
// out[r] = k_0 * x[r] + k_1 * x[r-1] (the second term only inside the block). mode bit 0: add into out; bit 1: side 1.
// grid (8, rows), 256 threads
kernel void k_d_conv(constant DArgs &a [[buffer(0)]], device const float *x [[buffer(1)]], device const float *pr [[buffer(2)]],
                     device const float *base [[buffer(3)]], device float *out [[buffer(4)]],
                     uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = g.x * 256 + tid, r = g.y;
    const uint off = r * 512 + ((a.mode & 2) ? 256 : 0) + c / 16;
    const float k0 = base[c] + pr[off], k1 = base[2048 + c] + pr[off + 128];
    float v = k0 * x[r * 2048 + c];
    if (r % 8) v += k1 * x[(r - 1) * 2048 + c];
    if (a.mode & 1) out[r * 2048 + c] += v;
    else out[r * 2048 + c] = v;
}

static inline float d_rope(threadgroup const float *row, uint d, uint pos) {
    const uint i = d % 64;
    const float theta = (float)pos * exp2(-(float)(2 * i) / 128.f * log2(1e7f));
    const float c = precise::cos(theta), s = precise::sin(theta);
    return d < 64 ? row[d] * c - row[d + 64] * s : row[d] * c + row[d - 64] * s;
}

// Block q/k: qkv [r][2560] (q 16 heads | k 2 | v 2). RMS-norm each head, neox rope at pos0 + r.
// q -> q[r][16][128]; k, v -> the K/V cache at pos0 + r. grid (18, rows), 128 threads
kernel void k_d_qk(constant DArgs &a [[buffer(0)]], device const float *qkv [[buffer(1)]], device const float *qn [[buffer(2)]],
                   device const float *kn [[buffer(3)]], device float *q [[buffer(4)]], device half *Kc [[buffer(5)]],
                   device half *Vc [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float row[128];
    const uint h = g.x, r = g.y;
    float v = qkv[r * 2560 + h * 128 + tid];
    const float ss = tg_sum(v * v, shm, tid, 128);
    v = v * rsqrt(ss / 128.f + a.eps) * (h < 16 ? qn : kn)[tid];
    row[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float o = d_rope(row, tid, a.pos0 + r);
    if (h < 16) q[(r * 16 + h) * 128 + tid] = o;
    else {
        const uint kh = h - 16, pos = a.pos0 + r;   // the block's own K/V go to the cache (later overwritten by the context)
        Kc[((ulong)pos * 2 + kh) * 128 + tid] = (half)o;
        Vc[((ulong)pos * 2 + kh) * 128 + tid] = (half)qkv[r * 2560 + 2304 + kh * 128 + tid];
    }
}

// Context K/V: kv [i][512] (k 256 | v 256) of positions pos0 + i -> Kc / Vc [pos][2][128], k RMS-normed and roped.
// grid (2, n), 128 threads
kernel void k_d_ctxkv(constant DArgs &a [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kn [[buffer(2)]],
                      device half *Kc [[buffer(3)]], device half *Vc [[buffer(4)]],
                      uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[32];
    threadgroup float row[128];
    const uint h = g.x, i = g.y, pos = a.pos0 + i;
    float v = kv[i * 512 + h * 128 + tid];
    const float ss = tg_sum(v * v, shm, tid, 128);
    row[tid] = v * rsqrt(ss / 128.f + a.eps) * kn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Kc[((ulong)pos * 2 + h) * 128 + tid] = (half)d_rope(row, tid, pos);
    Vc[((ulong)pos * 2 + h) * 128 + tid] = (half)kv[i * 512 + 256 + h * 128 + tid];
}

// Attention of the block rows (row r at position pos0 + r sees cache positions [lo_r, pos0 + r], lo_r the sliding
// window's start) with simdgroup matrices: grid (2 kv heads, NS chunks of DCH keys from row 0's first key), 8 simdgroups
// = the 8 rows, each an 8-head x 128 query tile. Partials po [r][16][NS][128], pml [r][16][NS][2]; k_d_attn_comb merges.
constant constexpr uint DCH = 64;
kernel void k_d_attn(constant DArgs &a [[buffer(0)]], device const float *q [[buffer(1)]], device const half *Kc [[buffer(2)]],
                     device const half *Vc [[buffer(3)]], device float *po [[buffer(4)]], device float *pml [[buffer(5)]],
                     uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[8][8][DCH];
    const uint kh = g.x, ch = g.y, r = sg, NS = a.parts, p0 = a.pos0, qpos = p0 + r;
    const uint lo0 = p0 + 1 > a.win ? p0 + 1 - a.win : 0, lo = qpos + 1 > a.win ? qpos + 1 - a.win : 0;
    const uint k0 = lo0 + ch * DCH;
    simdgroup_float8x8 qm[16];
    device const float *qb = q + (r * 16 + kh * 8) * 128;
    for (short c = 0; c < 16; c++) simdgroup_load(qm[c], qb + c * 8, 128);
    for (uint t = 0; t < DCH / 8; t++) {
        const uint kt = k0 + t * 8;
        simdgroup_float8x8 sm = make_filled_simdgroup_matrix<float, 8>(0.f);
        if (kt <= qpos && kt + 8 > lo) {
            for (short c = 0; c < 16; c++) {
                simdgroup_half8x8 km;
                simdgroup_load(km, Kc + ((ulong)kt * 2 + kh) * 128 + c * 8, 256, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sm, qm[c], km, sm);
            }
        }
        simdgroup_store(sm, &sc[r][0][t * 8], DCH);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint hh = lane / 4, sub = lane % 4;
    float m = -INFINITY;
    for (uint k = sub; k < DCH; k += 4) {
        const uint pos = k0 + k;
        const float v = (pos >= lo && pos <= qpos) ? sc[r][hh][k] * 0.08838834764831845f : -INFINITY;
        sc[r][hh][k] = v;
        m = max(m, v);
    }
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    float l = 0.f;
    for (uint k = sub; k < DCH; k += 4) {
        const float e = m == -INFINITY ? 0.f : exp(sc[r][hh][k] - m);
        sc[r][hh][k] = e;
        l += e;
    }
    l += simd_shuffle_xor(l, 1);
    l += simd_shuffle_xor(l, 2);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 om[16];
    for (short c = 0; c < 16; c++) om[c] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint t = 0; t < DCH / 8; t++) {
        const uint kt = k0 + t * 8;
        if (!(kt <= qpos && kt + 8 > lo)) continue;
        simdgroup_float8x8 pm;
        simdgroup_load(pm, &sc[r][0][t * 8], DCH);
        for (short c = 0; c < 16; c++) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, Vc + ((ulong)kt * 2 + kh) * 128 + c * 8, 256);
            simdgroup_multiply_accumulate(om[c], pm, vm, om[c]);
        }
    }
    device float *pb = po + ((r * 16 + kh * 8) * NS + ch) * 128;
    for (short c = 0; c < 16; c++) simdgroup_store(om[c], pb + c * 8, NS * 128);
    if (sub == 0) { const uint pi = (r * 16 + kh * 8 + hh) * NS + ch; pml[pi * 2] = m; pml[pi * 2 + 1] = l; }
}
// o[r][h * 128 + d] = sum_s e^(m_s - M) o_s / sum_s e^(m_s - M) l_s. grid (16, rows), 128 threads
kernel void k_d_attn_comb(constant DArgs &a [[buffer(0)]], device const float *po [[buffer(1)]], device const float *pml [[buffer(2)]],
                          device float *o [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = g.x, r = g.y, NS = a.parts, base = (r * 16 + h) * NS;
    float M = -INFINITY;
    for (uint s = 0; s < NS; s++) M = max(M, pml[(base + s) * 2]);
    float num = 0.f, den = 0.f;
    for (uint s = 0; s < NS; s++) {
        const float ms = pml[(base + s) * 2];
        if (ms == -INFINITY) continue;
        const float w = exp(ms - M);
        num += w * po[(base + s) * 128 + tid];
        den += w * pml[(base + s) * 2 + 1];
    }
    o[r * 2048 + h * 128 + tid] = num / den;
}

// m[r][i] = silu(gu[r][i]) * gu[r][6144 + i]; grid (24, rows), 256 threads
kernel void k_d_silu_mul(device const float *gu [[buffer(0)]], device float *m [[buffer(1)]],
                         uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint i = g.x * 256 + tid, r = g.y;
    const float x = gu[r * 12288 + i];
    m[r * 6144 + i] = x / (1.f + exp(-x)) * gu[r * 12288 + 6144 + i];
}

// ---- top 16 of each logits row
// (value, index) argmax over the threadgroup, ties to the lower index. shv / shi need 32 entries.
static inline void tg_argmax(thread float &v, thread uint &ix, threadgroup float *shv, threadgroup uint *shi, ushort tid, ushort ntg) {
    float mv = simd_max(v);
    uint mi = simd_min(v == mv ? ix : 0xffffffffu);
    const ushort sg = tid / 32, ln = tid % 32, nsg = (ntg + 31) / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) { shv[sg] = mv; shi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v2 = ln < nsg ? shv[ln] : -INFINITY;
    uint i2 = ln < nsg ? shi[ln] : 0xffffffffu;
    mv = simd_max(v2);
    mi = simd_min(v2 == mv ? i2 : 0xffffffffu);
    v = mv; ix = mi;
}

// stage 1: grid (parts, rows), 256 threads; part p of row r covers [p * chunk, (p + 1) * chunk) -> 16 best (value, index)
kernel void k_d_topk1(constant DArgs &a [[buffer(0)]], device const float *lg [[buffer(1)]], device float *pv [[buffer(2)]],
                      device uint *pi [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float shv[32];
    threadgroup uint shi[32];
    const uint p = g.x, r = g.y, chunk = (a.nv + a.parts - 1) / a.parts;
    const uint j0 = p * chunk, j1 = min(a.nv, j0 + chunk);
    float bv[16];
    uint bi[16];
    for (int k = 0; k < 16; k++) { bv[k] = -INFINITY; bi[k] = 0xffffffffu; }
    for (uint j = j0 + tid; j < j1; j += 256) {
        const float v = lg[(ulong)r * a.nv + j];
        if (v > bv[15]) {
            int k = 15;
            while (k > 0 && bv[k - 1] < v) { bv[k] = bv[k - 1]; bi[k] = bi[k - 1]; k--; }
            bv[k] = v; bi[k] = j;
        }
    }
    int head = 0;
    for (int k = 0; k < 16; k++) {
        float v = head < 16 ? bv[head] : -INFINITY;
        uint ix = head < 16 ? bi[head] : 0xffffffffu;
        const uint mine = ix;
        tg_argmax(v, ix, shv, shi, tid, 256);
        if (ix == mine && head < 16) head++;
        if (tid == 0) { pv[(r * a.parts + p) * 16 + k] = v; pi[(r * a.parts + p) * 16 + k] = ix; }
    }
}
// stage 2: grid (rows), parts * 16 threads (1024 at most) -> cand[r][16], unary[r][16], best first
kernel void k_d_topk2(constant DArgs &a [[buffer(0)]], device const float *pv [[buffer(1)]], device const uint *pi [[buffer(2)]],
                      device int *cand [[buffer(3)]], device float *unary [[buffer(4)]],
                      uint r [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float shv[32];
    threadgroup uint shi[32];
    float myv = pv[r * a.parts * 16 + tid];
    const uint myi = pi[r * a.parts * 16 + tid];
    for (int k = 0; k < 16; k++) {
        float v = myv;
        uint ix = myi;
        tg_argmax(v, ix, shv, shi, tid, ntg);
        if (ix == myi) myv = -INFINITY;
        if (tid == 0) { cand[r * 16 + k] = (int)ix; unary[r * 16 + k] = v; }
    }
}

// Selector lattice: scores[e][p][c] = unary[e][c] + sum_k A[pred][k] * proj[e][k] * B[cand[e][c]][k], pred = the anchor
// for slot 0, else cand[e-1][p]. grid (slots), 256 threads (p = tid / 16, c = tid % 16)
kernel void k_d_sel(constant DArgs &a [[buffer(0)]], device const bfloat *A [[buffer(1)]], device const bfloat *Bc [[buffer(2)]],
                    device const float *proj [[buffer(3)]], device const int *cand [[buffer(4)]], device const float *unary [[buffer(5)]],
                    device float *scores [[buffer(6)]], uint e [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint p = tid / 16, c = tid % 16;
    const uint pred = e == 0 ? a.anchor : (uint)cand[(e - 1) * 16 + p];
    const uint cid = (uint)cand[e * 16 + c];
    device const bfloat4 *ar = (device const bfloat4 *)(A + (ulong)pred * 256);
    device const bfloat4 *br = (device const bfloat4 *)(Bc + (ulong)cid * 256);
    device const float4 *pr = (device const float4 *)(proj + e * 256);
    float s = 0.f;
    for (int k = 0; k < 64; k++) s += dot(float4(ar[k]) * pr[k], float4(br[k]));
    scores[e * 256 + tid] = unary[e * 16 + c] + s;
}
