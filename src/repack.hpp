// Expert weights repacked into 32-row tiles, so that a simdgroup's weight reads are contiguous (the GGUF layout puts the
// 32 rows a tile reads 1-2 KB apart, and MoE kernels then reach ~180 GB/s instead of ~260). Same bytes per tile as the
// GGUF blocks, so expert and tile offsets are unchanged: tile t of matrix m starts at m * mstride + t * 32 * row_bytes,
// and its 256-input block b at + b * 32 * BB (BB the format's block bytes a row: Q4_K 144, Q5_K 176, Q6_K 210, Q8_0 272
// for 8 blocks of 34). Inside a tile block, for column c (row of the tile) and group j (32 inputs):
//   Q4_K: [c][16] block headers (d, dmin, scales) @0; @512 + j * 512 + c * 16: 16 bytes, byte p = q[p] | q[16 + p] << 4
//   Q5_K: headers @0; [c][32] qh bytes as in the block @512; @1536 + j * 512 + c * 16: low nibbles as Q4_K
//   Q6_K: [c] d (half) @0; [c][16] scales @64; @576 + j * 768: [c][16] low nibbles as Q4_K, then [c][8] high bits: ushort
//         x / 4 (x = 0, 4, 8, 12) holds bits 2i of q[x + i] >> 4 in its low byte and of q[16 + x + i] >> 4 in its high byte
//   Q8_0: [j][c] d (half) @0; @512 + j * 1024 + c * 32: for x = 0, 4, 8, 12: bytes 2x..2x+3 = q[x..x+3], 2x+4.. = q[16+x..]
// The matrix-unit lane that holds inputs x..x+3 and 16+x..16+x+3 of a column so reads 4 (Q8_0: 8) contiguous bytes, and
// the tile's 32 columns a group are one contiguous run. The layout follows the idea of Splash's repacked planes
// (QuantFormat.h, Apache-2.0); the byte layout here is mynf's own.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <dispatch/dispatch.h>
#include "gguf.hpp"

namespace repack {

inline uint32_t block_bytes(uint32_t type) {
    switch (type) {
    case gguf::Q4_K: return 144; case gguf::Q5_K: return 176; case gguf::Q6_K: return 210; case gguf::Q8_0: return 272;
    default: return 0;
    }
}

// one tile block: 32 rows, src row r at src + r * rb (the block's start in that row), into dst (32 * BB bytes)
inline void tile_block(uint32_t type, const uint8_t *src, size_t rb, uint8_t *dst) {
    if (type == gguf::Q4_K || type == gguf::Q5_K) {
        const bool q5 = type == gguf::Q5_K;
        const size_t qs_off = q5 ? 48 : 16, g_off = q5 ? 1536 : 512;
        for (int c = 0; c < 32; c++) {
            const uint8_t *b = src + c * rb;
            memcpy(dst + c * 16, b, 16);
            if (q5) memcpy(dst + 512 + c * 32, b + 16, 32);
            for (int j = 0; j < 8; j++) {
                const uint8_t *qs = b + qs_off + (j / 2) * 32;
                const int sh = 4 * (j & 1);
                uint8_t *o = dst + g_off + j * 512 + c * 16;
                for (int p = 0; p < 16; p++) o[p] = (uint8_t)(((qs[p] >> sh) & 0xF) | (((qs[16 + p] >> sh) & 0xF) << 4));
            }
        }
    } else if (type == gguf::Q6_K) {
        for (int c = 0; c < 32; c++) {
            const uint8_t *b = src + c * rb, *ql = b, *qh = b + 128;
            memcpy(dst + c * 2, b + 208, 2);
            memcpy(dst + 64 + c * 16, b + 192, 16);
            uint8_t q6[256];
            for (int i = 0; i < 256; i++) {
                const int hh = i / 128, ii = i % 128, l = ii % 32, w = ii / 32;
                const int lo = (ql[hh * 64 + l + (w & 1) * 32] >> ((w >> 1) * 4)) & 0xF, hi = (qh[hh * 32 + l] >> (2 * w)) & 3;
                q6[i] = (uint8_t)(lo | (hi << 4));
            }
            for (int j = 0; j < 8; j++) {
                const uint8_t *q = q6 + j * 32;
                uint8_t *o = dst + 576 + j * 768 + c * 16, *oh = dst + 576 + j * 768 + 512 + c * 8;
                for (int p = 0; p < 16; p++) o[p] = (uint8_t)((q[p] & 0xF) | ((q[16 + p] & 0xF) << 4));
                for (int x = 0; x < 16; x += 4) {
                    uint8_t l8 = 0, h8 = 0;
                    for (int i = 0; i < 4; i++) { l8 |= (uint8_t)((q[x + i] >> 4) << (2 * i)); h8 |= (uint8_t)((q[16 + x + i] >> 4) << (2 * i)); }
                    oh[(x / 4) * 2] = l8; oh[(x / 4) * 2 + 1] = h8;
                }
            }
        }
    } else if (type == gguf::Q8_0) {
        for (int c = 0; c < 32; c++)
            for (int j = 0; j < 8; j++) {
                const uint8_t *b = src + c * rb + j * 34, *q = b + 2;
                memcpy(dst + (j * 32 + c) * 2, b, 2);
                uint8_t *o = dst + 512 + j * 1024 + c * 32;
                for (int x = 0; x < 16; x += 4) { memcpy(o + 2 * x, q + x, 4); memcpy(o + 2 * x + 4, q + 16 + x, 4); }
            }
    } else {
        throw std::runtime_error("repack: unsupported type");
    }
}

// n_mat matrices of N rows x K inputs (row_bytes rb, matrix stride ms) from src into dst (same size)
inline void tensor(uint32_t type, const uint8_t *src, uint8_t *dst, size_t n_mat, uint32_t N, uint32_t K, size_t rb, size_t ms) {
    if (N % 32 || K % 256) throw std::runtime_error("repack: shape");
    const size_t BB = block_bytes(type), tiles = N / 32, blocks = K / 256;
    if (BB * blocks != rb) throw std::runtime_error("repack: row bytes");
    dispatch_apply(n_mat * tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t it) {
        const size_t m = it / tiles, t = it % tiles;
        const uint8_t *s = src + m * ms + t * 32 * rb;
        uint8_t *d = dst + m * ms + t * 32 * rb;
        for (size_t b = 0; b < blocks; b++) tile_block(type, s + b * BB, rb, d + b * 32 * BB);
    });
}

}  // namespace repack
