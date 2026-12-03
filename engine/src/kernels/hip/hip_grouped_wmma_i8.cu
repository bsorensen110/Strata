// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/hip/hip_grouped_wmma_i8.cu - Opt-in (STRATA_HIP_GROUPED_WMMA_I8=1, default-off)
// RDNA4 (gfx1200/gfx1201) Wave32 INT8 WMMA grouped expert verify kernels for Q4_K (12), Q5_1 (7),
// and Q8_0 (8) when token count per expert group T >= 8 (verify windows).
//
// Uses `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` (8-element non-duplicated Wave32
// fragments) when a 16-entry token tile has >= 8 entries, and Wave32 DP4A over the same
// LDS-staged q8_1 activations when a tile has < 8 entries.
//
// Compiles cleanly across --offload-arch=gfx1030, gfx1100, gfx1151, gfx1200, gfx1201.

#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#include "strata/kernels/native_wmma_gfx12.hpp"

#define GGML_COMMON_DECL_HIP
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cstdlib>

namespace strata::kernels::hip_unsloth {
namespace {

constexpr int kMaxGridY = 65535;
constexpr int kTileT = 16;

#if STRATA_HIP_UNSLOTH_WMMA_GFX12

constexpr int kStageBlks = 8;  // 8 x 32 = 256 elements per K-stage (one Q4_K super-block)

__device__ __forceinline__ int pack_q5_word(uint32_t nibs, uint32_t qh4) {
    uint32_t v = nibs & 0x0F0F0F0Fu;
    v |= (qh4 << 4)  & 0x00000010u;
    v |= (qh4 << 11) & 0x00001000u;
    v |= (qh4 << 18) & 0x00100000u;
    v |= (qh4 << 25) & 0x10000000u;
    return static_cast<int>(v);
}

__device__ __forceinline__ void q4k_scale_min(
    uint32_t sc0, uint32_t sc1, uint32_t sc2, int j, uint32_t& sc, uint32_t& m) {
    auto sb = [&](int idx) -> uint32_t {
        const int jw = idx >> 2;
        return ((jw == 0 ? sc0 : jw == 1 ? sc1 : sc2) >> (8 * (idx & 3))) & 0xFFu;
    };
    if (j < 4) {
        sc = sb(j) & 63u;
        m  = sb(j + 4) & 63u;
    } else {
        sc = (sb(j + 4) & 15u) | ((sb(j - 4) >> 6) << 4);
        m  = (sb(j + 4) >> 4)  | ((sb(j) >> 6) << 4);
    }
}

template <int M0, int M1>
__device__ __forceinline__ int dot_s_x_range(
    const int wq[8], const int2 s_x_blk[4][17], int col) {
    int sumi = 0;
#pragma unroll
    for (int m = M0; m < M1; ++m) {
        const int2 xv = s_x_blk[m][col];
        sumi = hip_dp4a(wq[2 * m + 0], xv.x, sumi);
        sumi = hip_dp4a(wq[2 * m + 1], xv.y, sumi);
    }
    return sumi;
}

__device__ __forceinline__ int dot_s_x_8(const int wq[8], const int2 s_x_blk[4][17], int col) {
    return dot_s_x_range<0, 4>(wq, s_x_blk, col);
}

__device__ __forceinline__ void unpack_q6k_8(
    const block_q6_K* wb, int qb, int slot8, int& w0, int& w1) {
    const int half = qb >> 2;
    const int ni = (qb >> 1) & 1;
    const int quad = qb & 1;
    const int ql_shift = 4 * ni;
    const int qh_shift = 2 * quad + 4 * ni;
    const int idx32 = 8 * slot8;
    const uint8_t* qlp = wb->ql + 64 * half + 32 * quad + idx32;
    const uint8_t* qhp = wb->qh + 32 * half + idx32;
    const uint32_t ql0 = static_cast<uint32_t>(hip_ld_b2(qlp, 0));
    const uint32_t ql1 = static_cast<uint32_t>(hip_ld_b2(qlp, 1));
    const uint32_t qh0 = static_cast<uint32_t>(hip_ld_b2(qhp, 0));
    const uint32_t qh1 = static_cast<uint32_t>(hip_ld_b2(qhp, 1));
    w0 = q6k_unpack_word_i8(ql0, qh0, ql_shift, qh_shift);
    w1 = q6k_unpack_word_i8(ql1, qh1, ql_shift, qh_shift);
}

template <bool USE_ENT_TOK>
__device__ __forceinline__ void stage_q8_1_tile(
    const block_q8_1* __restrict__ xq, const int32_t* __restrict__ ent_tok,
    int t0, int nt, int n_blocks, int k_blk0, int stage_blks,
    int tid, int2 s_x[kStageBlks][4][17], float s_dx[kStageBlks][17], int s_sumu[kStageBlks][17]) {
    const int c = tid >> 3;   // 0..15 entry in tile
    const int qb = tid & 7;   // 0..7 block in stage
    if (qb < stage_blks) {
        if (c < nt) {
            const int row_idx = USE_ENT_TOK ? ent_tok[t0 + c] : (t0 + c);
            const block_q8_1* xb = xq + static_cast<std::size_t>(row_idx) * n_blocks + (k_blk0 + qb);
            const float dx = __low2float(xb->ds);
            const int* q8 = reinterpret_cast<const int*>(xb->qs);
            int sumu = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int w0 = q8[2 * m + 0];
                const int w1 = q8[2 * m + 1];
                sumu = hip_dp4a(0x01010101, w0, sumu);
                sumu = hip_dp4a(0x01010101, w1, sumu);
                s_x[qb][m][c] = make_int2(w0, w1);
            }
            s_dx[qb][c] = dx;
            s_sumu[qb][c] = sumu;
        } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) s_x[qb][m][c] = make_int2(0, 0);
            s_dx[qb][c] = 0.0f;
            s_sumu[qb][c] = 0;
        }
    }
}

template <int TY>
__device__ __forceinline__ void wmma_stage_step(
    const uint8_t* __restrict__ w_row_ptr, int k_blk0, int stage_blks, int l16, int hi,
    const int2 s_x[kStageBlks][4][17], const float s_dx[kStageBlks][17], const int s_sumu[kStageBlks][17],
    float acc[8]) {
    using Traits = WmmaWave32<int8_t>;
    using frag_t = typename Traits::frag_t;

    if constexpr (TY == 8) {
        // Q8_0 (34 B / 32 elems)
        for (int qb = 0; qb < stage_blks; ++qb) {
            float my_dw = 0.0f;
            frag_t a0 = {0, 0}, a1 = {0, 0};
            if (w_row_ptr != nullptr) {
                const auto* wb = reinterpret_cast<const block_q8_0*>(w_row_ptr) + (k_blk0 + qb);
                my_dw = __half2float(wb->d);
                a0[0] = hip_ld_b2(wb->qs, 2 * hi + 0);
                a0[1] = hip_ld_b2(wb->qs, 2 * hi + 1);
                a1[0] = hip_ld_b2(wb->qs, 4 + 2 * hi + 0);
                a1[1] = hip_ld_b2(wb->qs, 4 + 2 * hi + 1);
            }
            const int2 x0 = s_x[qb][0 + hi][l16];
            const int2 x1 = s_x[qb][2 + hi][l16];
            const frag_t b0 = {x0.x, x0.y};
            const frag_t b1 = {x1.x, x1.y};
            i32x8_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = Traits::mma(a0, b0, ci);
            ci = Traits::mma(a1, b1, ci);
            const float dx_col = s_dx[qb][l16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dw = __shfl(my_dw, 8 * hi + i, 32);
                acc[i] = fmaf(dw * dx_col, static_cast<float>(ci[i]), acc[i]);
            }
        }
        (void) s_sumu;
    } else if constexpr (TY == 7) {
        // Q5_1 (24 B / 32 elems): w[k] = d * q[k] + m
        for (int qb = 0; qb < stage_blks; ++qb) {
            float my_d = 0.0f, my_m = 0.0f;
            frag_t a0 = {0, 0}, a1 = {0, 0};
            if (w_row_ptr != nullptr) {
                const auto* wb = reinterpret_cast<const block_q5_1*>(w_row_ptr) + (k_blk0 + qb);
                const float2 dm = __half22float2(wb->dm);
                my_d = dm.x;
                my_m = dm.y;
                const uint32_t qh = static_cast<uint32_t>(hip_ld_b2(wb->qh, 0));
                const uint32_t q_lo = static_cast<uint32_t>(hip_ld_b2(wb->qs, 2 * hi + 0));
                const uint32_t q_hi = static_cast<uint32_t>(hip_ld_b2(wb->qs, 2 * hi + 1));
                a0[0] = pack_q5_word(q_lo, qh >> (8 * hi + 0));
                a0[1] = pack_q5_word(q_hi, qh >> (8 * hi + 4));
                a1[0] = pack_q5_word(q_lo >> 4, qh >> (16 + 8 * hi + 0));
                a1[1] = pack_q5_word(q_hi >> 4, qh >> (16 + 8 * hi + 4));
            }
            const int2 x0 = s_x[qb][0 + hi][l16];
            const int2 x1 = s_x[qb][2 + hi][l16];
            const frag_t b0 = {x0.x, x0.y};
            const frag_t b1 = {x1.x, x1.y};
            i32x8_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = Traits::mma(a0, b0, ci);
            ci = Traits::mma(a1, b1, ci);
            const float dx_col = s_dx[qb][l16];
            const float sumu_col = static_cast<float>(s_sumu[qb][l16]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int src_lane = 8 * hi + i;
                const float dw = __shfl(my_d, src_lane, 32);
                const float mw = __shfl(my_m, src_lane, 32);
                acc[i] = fmaf(dx_col, fmaf(dw, static_cast<float>(ci[i]), mw * sumu_col), acc[i]);
            }
        }
    } else if constexpr (TY == 12 || TY == 13) {
        // Q4_K (144 B / 256 elems) & Q5_K (176 B / 256 elems): stage_blks == 8
        (void) stage_blks;
        const int kbx = k_blk0 >> 3;
        float my_d = 0.0f, my_m = 0.0f;
        uint32_t sc0 = 0, sc1 = 0, sc2 = 0;
        const block_q4_K* wb4 = nullptr;
        const block_q5_K* wb5 = nullptr;
        uint32_t qh00 = 0, qh01 = 0, qh10 = 0, qh11 = 0;
        if (w_row_ptr != nullptr) {
            if constexpr (TY == 13) {
                wb5 = reinterpret_cast<const block_q5_K*>(w_row_ptr) + kbx;
                const float2 dm = __half22float2(wb5->dm);
                my_d = dm.x;
                my_m = dm.y;
                sc0 = static_cast<uint32_t>(hip_ld_b2(wb5->scales, 0));
                sc1 = static_cast<uint32_t>(hip_ld_b2(wb5->scales, 1));
                sc2 = static_cast<uint32_t>(hip_ld_b2(wb5->scales, 2));
                qh00 = static_cast<uint32_t>(hip_ld_b2(wb5->qh, 2 * hi + 0));
                qh01 = static_cast<uint32_t>(hip_ld_b2(wb5->qh, 2 * hi + 1));
                qh10 = static_cast<uint32_t>(hip_ld_b2(wb5->qh, 4 + 2 * hi + 0));
                qh11 = static_cast<uint32_t>(hip_ld_b2(wb5->qh, 4 + 2 * hi + 1));
            } else {
                wb4 = reinterpret_cast<const block_q4_K*>(w_row_ptr) + kbx;
                const float2 dm = __half22float2(wb4->dm);
                my_d = dm.x;
                my_m = dm.y;
                sc0 = static_cast<uint32_t>(hip_ld_b2(wb4->scales, 0));
                sc1 = static_cast<uint32_t>(hip_ld_b2(wb4->scales, 1));
                sc2 = static_cast<uint32_t>(hip_ld_b2(wb4->scales, 2));
            }
        }
        (void) qh00; (void) qh01; (void) qh10; (void) qh11;
        const bool has_wb = (w_row_ptr != nullptr);
        const uint8_t* qs_base = has_wb ? (TY == 13 ? wb5->qs : wb4->qs) : nullptr;
        float sumf_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float sumf_m[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int il = 0; il < 4; ++il) {
            uint32_t q00 = 0, q01 = 0, q10 = 0, q11 = 0;
            if (has_wb) {
                const uint8_t* qs = qs_base + 32 * il;
                q00 = static_cast<uint32_t>(hip_ld_b2(qs, 2 * hi + 0));
                q01 = static_cast<uint32_t>(hip_ld_b2(qs, 2 * hi + 1));
                q10 = static_cast<uint32_t>(hip_ld_b2(qs, 4 + 2 * hi + 0));
                q11 = static_cast<uint32_t>(hip_ld_b2(qs, 4 + 2 * hi + 1));
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int qb = 2 * il + p;
                const int shift = p * 4;
                frag_t a0, a1;
                if constexpr (TY == 13) {
                    a0 = {q5k_unpack_word_i8(q00, qh00, shift, qb),
                          q5k_unpack_word_i8(q01, qh01, shift, qb)};
                    a1 = {q5k_unpack_word_i8(q10, qh10, shift, qb),
                          q5k_unpack_word_i8(q11, qh11, shift, qb)};
                } else {
                    a0 = {static_cast<int>((q00 >> shift) & 0x0F0F0F0Fu),
                          static_cast<int>((q01 >> shift) & 0x0F0F0F0Fu)};
                    a1 = {static_cast<int>((q10 >> shift) & 0x0F0F0F0Fu),
                          static_cast<int>((q11 >> shift) & 0x0F0F0F0Fu)};
                }
                const int2 x0 = s_x[qb][0 + hi][l16];
                const int2 x1 = s_x[qb][2 + hi][l16];
                const frag_t b0 = {x0.x, x0.y};
                const frag_t b1 = {x1.x, x1.y};
                i32x8_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
                ci = Traits::mma(a0, b0, ci);
                ci = Traits::mma(a1, b1, ci);

                uint32_t sc_j = 0, m_j = 0;
                if (has_wb) q4k_scale_min(sc0, sc1, sc2, qb, sc_j, m_j);
                const int scm_packed = static_cast<int>(sc_j | (m_j << 8));
                const float dx_col = s_dx[qb][l16];
                const int sumu_col = s_sumu[qb][l16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int scm_i = __shfl(scm_packed, 8 * hi + i, 32);
                    const int sc_i = scm_i & 0xFF;
                    const int m_i = scm_i >> 8;
                    sumf_d[i] = fmaf(dx_col, static_cast<float>(ci[i] * sc_i), sumf_d[i]);
                    sumf_m[i] = fmaf(dx_col, static_cast<float>(sumu_col * m_i), sumf_m[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src_lane = 8 * hi + i;
            const float dw = __shfl(my_d, src_lane, 32);
            const float mw = __shfl(my_m, src_lane, 32);
            acc[i] = fmaf(dw, sumf_d[i], fmaf(-mw, sumf_m[i], acc[i]));
        }
    } else if constexpr (TY == 14) {
        // Q6_K (210 B / 256 elems): stage_blks == 8; centered int8 (q6 - 32) needs no s_sumu offset.
        (void) stage_blks;
        (void) s_sumu;
        const int kbx = k_blk0 >> 3;
        float my_d = 0.0f;
        const block_q6_K* wb = nullptr;
        if (w_row_ptr != nullptr) {
            wb = reinterpret_cast<const block_q6_K*>(w_row_ptr) + kbx;
            my_d = __half2float(wb->d);
        }
        float sumf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int qb = 0; qb < 8; ++qb) {
            const float dx_col = s_dx[qb][l16];
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                frag_t a = {0, 0};
                int my_sc = 0;
                if (wb != nullptr) {
                    int w0 = 0, w1 = 0;
                    unpack_q6k_8(wb, qb, 2 * half16 + hi, w0, w1);
                    a = frag_t{w0, w1};
                    my_sc = static_cast<int>(wb->scales[2 * qb + half16]);
                }
                const int2 x = s_x[qb][2 * half16 + hi][l16];
                const frag_t b = {x.x, x.y};
                i32x8_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
                ci = Traits::mma(a, b, ci);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int sc_i = __shfl(my_sc, 8 * hi + i, 32);
                    sumf[i] = fmaf(dx_col, static_cast<float>(ci[i] * sc_i), sumf[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dw = __shfl(my_d, 8 * hi + i, 32);
            acc[i] = fmaf(dw, sumf[i], acc[i]);
        }
    }
}

template <int TY>
__device__ __forceinline__ void dp4a_stage_step(
    const uint8_t* __restrict__ w_base, std::size_t row_bytes, int row0, int n_rows,
    int k_blk0, int stage_blks, int nt, int sr, int sl,
    const int2 s_x[kStageBlks][4][17], const float s_dx[kStageBlks][17], const int s_sumu[kStageBlks][17],
    float acc_dp[4][7]) {
    if (sl >= stage_blks) return;

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = row0 + sr + 4 * p;
        if (r >= n_rows) continue;
        const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
        int wq[8];

        if constexpr (TY == 8) {
            const auto* wb = reinterpret_cast<const block_q8_0*>(w_row) + (k_blk0 + sl);
            const float dw = __half2float(wb->d);
#pragma unroll
            for (int j = 0; j < 8; ++j) wq[j] = hip_ld_b2(wb->qs, j);
            for (int c = 0; c < nt; ++c) {
                const int sumi = dot_s_x_8(wq, s_x[sl], c);
                acc_dp[p][c] = fmaf(dw * s_dx[sl][c], static_cast<float>(sumi), acc_dp[p][c]);
            }
        } else if constexpr (TY == 7) {
            const auto* wb = reinterpret_cast<const block_q5_1*>(w_row) + (k_blk0 + sl);
            const float2 dm = __half22float2(wb->dm);
            const uint32_t qh = static_cast<uint32_t>(hip_ld_b2(wb->qh, 0));
            const uint32_t q0 = static_cast<uint32_t>(hip_ld_b2(wb->qs, 0));
            const uint32_t q1 = static_cast<uint32_t>(hip_ld_b2(wb->qs, 1));
            const uint32_t q2 = static_cast<uint32_t>(hip_ld_b2(wb->qs, 2));
            const uint32_t q3 = static_cast<uint32_t>(hip_ld_b2(wb->qs, 3));
            wq[0] = pack_q5_word(q0, qh >> 0);
            wq[1] = pack_q5_word(q1, qh >> 4);
            wq[2] = pack_q5_word(q2, qh >> 8);
            wq[3] = pack_q5_word(q3, qh >> 12);
            wq[4] = pack_q5_word(q0 >> 4, qh >> 16);
            wq[5] = pack_q5_word(q1 >> 4, qh >> 20);
            wq[6] = pack_q5_word(q2 >> 4, qh >> 24);
            wq[7] = pack_q5_word(q3 >> 4, qh >> 28);
            for (int c = 0; c < nt; ++c) {
                const int sumi = dot_s_x_8(wq, s_x[sl], c);
                acc_dp[p][c] = fmaf(s_dx[sl][c],
                                    fmaf(dm.x, static_cast<float>(sumi), dm.y * static_cast<float>(s_sumu[sl][c])),
                                    acc_dp[p][c]);
            }
        } else if constexpr (TY == 12 || TY == 13) {
            const auto* wb4 = reinterpret_cast<const block_q4_K*>(w_row) + (k_blk0 >> 3);
            const auto* wb5 = reinterpret_cast<const block_q5_K*>(w_row) + (k_blk0 >> 3);
            const float2 dm = __half22float2(TY == 13 ? wb5->dm : wb4->dm);
            const uint8_t* scales = (TY == 13) ? wb5->scales : wb4->scales;
            const uint32_t sc0 = static_cast<uint32_t>(hip_ld_b2(scales, 0));
            const uint32_t sc1 = static_cast<uint32_t>(hip_ld_b2(scales, 1));
            const uint32_t sc2 = static_cast<uint32_t>(hip_ld_b2(scales, 2));
            uint32_t sc_j = 0, m_j = 0;
            q4k_scale_min(sc0, sc1, sc2, sl, sc_j, m_j);
            const float d_sc = dm.x * static_cast<float>(sc_j);
            const float m_sc = dm.y * static_cast<float>(m_j);
            const uint8_t* qs = ((TY == 13) ? wb5->qs : wb4->qs) + (sl >> 1) * 32;
            const int shift = (sl & 1) * 4;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t raw = static_cast<uint32_t>(hip_ld_b2(qs, j));
                if constexpr (TY == 13) {
                    const uint32_t qh4 = static_cast<uint32_t>(hip_ld_b2(wb5->qh, j));
                    wq[j] = q5k_unpack_word_i8(raw, qh4, shift, sl);
                } else {
                    wq[j] = static_cast<int>((raw >> shift) & 0x0F0F0F0Fu);
                }
            }
            for (int c = 0; c < nt; ++c) {
                const int sumi = dot_s_x_8(wq, s_x[sl], c);
                acc_dp[p][c] = fmaf(s_dx[sl][c],
                                    fmaf(d_sc, static_cast<float>(sumi), -m_sc * static_cast<float>(s_sumu[sl][c])),
                                    acc_dp[p][c]);
            }
        } else if constexpr (TY == 14) {
            const auto* wb = reinterpret_cast<const block_q6_K*>(w_row) + (k_blk0 >> 3);
            const float dw = __half2float(wb->d);
            unpack_q6k_8(wb, sl, 0, wq[0], wq[1]);
            unpack_q6k_8(wb, sl, 1, wq[2], wq[3]);
            unpack_q6k_8(wb, sl, 2, wq[4], wq[5]);
            unpack_q6k_8(wb, sl, 3, wq[6], wq[7]);
            const int sc0 = static_cast<int>(wb->scales[2 * sl + 0]);
            const int sc1 = static_cast<int>(wb->scales[2 * sl + 1]);
            for (int c = 0; c < nt; ++c) {
                const int sumi0 = dot_s_x_range<0, 2>(wq, s_x[sl], c);
                const int sumi1 = dot_s_x_range<2, 4>(wq, s_x[sl], c);
                acc_dp[p][c] = fmaf(dw * s_dx[sl][c],
                                    static_cast<float>(sumi0 * sc0 + sumi1 * sc1),
                                    acc_dp[p][c]);
            }
        }
    }
}

__device__ __forceinline__ void swiglu_q8_1_warp_store(
    float g, float u, block_q8_1* __restrict__ y, int lane) {
#pragma clang fp contract(off)
    const float xi = (g / (1.0f + __expf(-g))) * u;
    const float amax = hip_wmax32(fabsf(xi));
    const float sum = hip_wsum32(xi);
    const float d = hip_q8_1_finite(amax / 127.0f);
    const int8_t q = hip_q8_1_quant(xi, d, amax);
    y->qs[lane] = q;
    if (lane == 0) y->ds = hip_q8_1_ds(d, sum);
}

#endif  // STRATA_HIP_UNSLOTH_WMMA_GFX12

// ===========================================================================
// 1. Fused Gate/Up + SwiGLU + q8_1 Grouped Kernel
//    Block: 4 waves (128 threads), owns 32 gate + 32 up rows at ff0 = blockIdx.x * 32.
//      Wave 0: Gate [0..15], Wave 1: Gate [16..31], Wave 2: Up [0..15], Wave 3: Up [16..31]
//    Tiles group entries in 16-entry chunks: WMMA when nt >= 8, DP4A when nt < 8.
// ===========================================================================
template <int TG>
__global__ void __launch_bounds__(128) hip_grouped_wmma_i8_gu_swiglu_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    int64_t n_embd, int64_t n_ff, std::size_t gu_row, std::size_t up_off,
    block_q8_1* __restrict__ hq) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX12
    __shared__ int2 s_x[kStageBlks][4][17];
    __shared__ float s_dx[kStageBlks][17];
    __shared__ int s_sumu[kStageBlks][17];
    __shared__ float s_gu[2][kTileT][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int sr = lane >> 3;
    const int sl = lane & 7;

    const int ng = *n_groups;
    const int n_blocks = static_cast<int>(n_embd / 32);
    const int hb = static_cast<int>(n_ff / 32);
    const int ff0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = wave >> 1;
    const int row_in_32 = (wave & 1) * 16;
    const int n_rows = static_cast<int>(n_ff);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 >= e1) continue;

        const auto* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* w_base = blob + (is_up ? up_off : 0u);
        const int global_wrow = ff0 + row_in_32 + l16;
        const uint8_t* w_row_ptr = (global_wrow < n_rows)
            ? (w_base + static_cast<std::size_t>(global_wrow) * gu_row)
            : nullptr;

        for (int t0 = e0; t0 < e1; t0 += kTileT) {
            const int rem = e1 - t0;
            const int nt = rem < kTileT ? rem : kTileT;

            if (nt >= 8) {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
                    const int rem_b = n_blocks - k_blk0;
                    const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
                    stage_q8_1_tile<true>(xq, ent_tok, t0, nt, n_blocks, k_blk0, stage_blks,
                                          tid, s_x, s_dx, s_sumu);
                    hip_lds_barrier();
                    wmma_stage_step<TG>(w_row_ptr, k_blk0, stage_blks, l16, hi,
                                        s_x, s_dx, s_sumu, acc);
                    hip_lds_barrier();
                }
                if (l16 < nt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int local_r = row_in_32 + 8 * hi + i;
                        if (ff0 + local_r < n_rows) s_gu[is_up][l16][local_r] = acc[i];
                    }
                }
            } else {
                float acc_dp[4][7];
#pragma unroll
                for (int p = 0; p < 4; ++p)
#pragma unroll
                    for (int c = 0; c < 7; ++c) acc_dp[p][c] = 0.0f;

                for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
                    const int rem_b = n_blocks - k_blk0;
                    const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
                    stage_q8_1_tile<true>(xq, ent_tok, t0, nt, n_blocks, k_blk0, stage_blks,
                                          tid, s_x, s_dx, s_sumu);
                    hip_lds_barrier();
                    dp4a_stage_step<TG>(w_base, gu_row, ff0 + row_in_32, n_rows,
                                        k_blk0, stage_blks, nt, sr, sl,
                                        s_x, s_dx, s_sumu, acc_dp);
                    hip_lds_barrier();
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int local_r = row_in_32 + sr + 4 * p;
                    if (ff0 + local_r >= n_rows) continue;
                    for (int c = 0; c < nt; ++c) {
                        float v = acc_dp[p][c];
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 8);
                        if (sl == 0) s_gu[is_up][c][local_r] = v;
                    }
                }
            }

            hip_lds_barrier();
            for (int e = wave; e < nt; e += 4) {
                swiglu_q8_1_warp_store(s_gu[0][e][lane], s_gu[1][e][lane],
                                       hq + static_cast<std::size_t>(t0 + e) * hb + blockIdx.x, lane);
            }
            hip_lds_barrier();
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok;
    (void) xq; (void) n_embd; (void) n_ff; (void) gu_row; (void) up_off; (void) hq;
#endif
}

// ===========================================================================
// 2. Down Projection Grouped Kernel
//    Block: 4 waves (128 threads), owns 64 output rows at row0 = blockIdx.x * 64.
//      Wave w computes 16 rows [row0 + w*16 .. row0 + w*16 + 15].
//    Tiles group entries in 16-entry chunks: WMMA when nt >= 8, DP4A when nt < 8.
// ===========================================================================
template <int TD>
__global__ void __launch_bounds__(128) hip_grouped_wmma_i8_down_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    int64_t n_embd, int64_t n_ff, std::size_t d_row, std::size_t down_off,
    float* __restrict__ out) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX12
    __shared__ int2 s_x[kStageBlks][4][17];
    __shared__ float s_dx[kStageBlks][17];
    __shared__ int s_sumu[kStageBlks][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int sr = lane >> 3;
    const int sl = lane & 7;

    const int ng = *n_groups;
    const int n_blocks = static_cast<int>(n_ff / 32);
    const int n_rows = static_cast<int>(n_embd);
    if (static_cast<int>(blockIdx.x) * 64 >= n_rows) return;
    const int wave_row0 = static_cast<int>(blockIdx.x) * 64 + wave * 16;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 >= e1) continue;

        const auto* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* w_base = blob + down_off;
        const int global_wrow = wave_row0 + l16;
        const uint8_t* w_row_ptr = (global_wrow < n_rows)
            ? (w_base + static_cast<std::size_t>(global_wrow) * d_row)
            : nullptr;

        for (int t0 = e0; t0 < e1; t0 += kTileT) {
            const int rem = e1 - t0;
            const int nt = rem < kTileT ? rem : kTileT;

            if (nt >= 8) {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
                    const int rem_b = n_blocks - k_blk0;
                    const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
                    stage_q8_1_tile<false>(hq, nullptr, t0, nt, n_blocks, k_blk0, stage_blks,
                                           tid, s_x, s_dx, s_sumu);
                    hip_lds_barrier();
                    wmma_stage_step<TD>(w_row_ptr, k_blk0, stage_blks, l16, hi,
                                        s_x, s_dx, s_sumu, acc);
                    hip_lds_barrier();
                }
                if (l16 < nt) {
                    const std::size_t dst_row = static_cast<std::size_t>(ent_dst[t0 + l16]) * n_rows;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = wave_row0 + 8 * hi + i;
                        if (r < n_rows) out[dst_row + r] = acc[i];
                    }
                }
            } else {
                float acc_dp[4][7];
#pragma unroll
                for (int p = 0; p < 4; ++p)
#pragma unroll
                    for (int c = 0; c < 7; ++c) acc_dp[p][c] = 0.0f;

                for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
                    const int rem_b = n_blocks - k_blk0;
                    const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
                    stage_q8_1_tile<false>(hq, nullptr, t0, nt, n_blocks, k_blk0, stage_blks,
                                           tid, s_x, s_dx, s_sumu);
                    hip_lds_barrier();
                    dp4a_stage_step<TD>(w_base, d_row, wave_row0, n_rows,
                                        k_blk0, stage_blks, nt, sr, sl,
                                        s_x, s_dx, s_sumu, acc_dp);
                    hip_lds_barrier();
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r = wave_row0 + sr + 4 * p;
                    if (r >= n_rows) continue;
                    for (int c = 0; c < nt; ++c) {
                        float v = acc_dp[p][c];
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 8);
                        if (sl == 0) out[static_cast<std::size_t>(ent_dst[t0 + c]) * n_rows + r] = v;
                    }
                }
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst;
    (void) hq; (void) n_embd; (void) n_ff; (void) d_row; (void) down_off; (void) out;
#endif
}

// ===========================================================================
// 3. Dense Shared-Expert Q8_0 Fused Gate/Up+SwiGLU+q8_1 & Down Kernels (`STRATA_VERIFY_WMMA_SHARED`)
//    Reuses `stage_q8_1_tile<false>`, `wmma_stage_step<8>`, `dp4a_stage_step<8>`, and
//    `swiglu_q8_1_warp_store` across independent gate/up/down matrices without indirection tables.
// ===========================================================================
__global__ void __launch_bounds__(128) hip_shared_wmma_i8_gu_swiglu_q80_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const block_q8_1* __restrict__ xq,
    int n_tok, int64_t n_embd, int64_t n_ff, std::size_t gu_row,
    block_q8_1* __restrict__ hq) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX12
    __shared__ int2 s_x[kStageBlks][4][17];
    __shared__ float s_dx[kStageBlks][17];
    __shared__ int s_sumu[kStageBlks][17];
    __shared__ float s_gu[2][kTileT][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int sr = lane >> 3;
    const int sl = lane & 7;

    const int t0 = static_cast<int>(blockIdx.y) * kTileT;
    if (t0 >= n_tok) return;
    const int rem = n_tok - t0;
    const int nt = rem < kTileT ? rem : kTileT;

    const int n_blocks = static_cast<int>(n_embd / 32);
    const int hb = static_cast<int>(n_ff / 32);
    const int ff0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = wave >> 1;
    const int row_in_32 = (wave & 1) * 16;
    const int n_rows = static_cast<int>(n_ff);

    const uint8_t* w_base = is_up ? w_up : w_gate;
    const int global_wrow = ff0 + row_in_32 + l16;
    const uint8_t* w_row_ptr = (global_wrow < n_rows)
        ? (w_base + static_cast<std::size_t>(global_wrow) * gu_row)
        : nullptr;

    if (nt >= 8) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
            const int rem_b = n_blocks - k_blk0;
            const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
            stage_q8_1_tile<false>(xq, nullptr, t0, nt, n_blocks, k_blk0, stage_blks,
                                   tid, s_x, s_dx, s_sumu);
            hip_lds_barrier();
            wmma_stage_step<8>(w_row_ptr, k_blk0, stage_blks, l16, hi,
                               s_x, s_dx, s_sumu, acc);
            hip_lds_barrier();
        }
        if (l16 < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int local_r = row_in_32 + 8 * hi + i;
                if (ff0 + local_r < n_rows) s_gu[is_up][l16][local_r] = acc[i];
            }
        }
    } else {
        float acc_dp[4][7];
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
            for (int c = 0; c < 7; ++c) acc_dp[p][c] = 0.0f;

        for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
            const int rem_b = n_blocks - k_blk0;
            const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
            stage_q8_1_tile<false>(xq, nullptr, t0, nt, n_blocks, k_blk0, stage_blks,
                                   tid, s_x, s_dx, s_sumu);
            hip_lds_barrier();
            dp4a_stage_step<8>(w_base, gu_row, ff0 + row_in_32, n_rows,
                               k_blk0, stage_blks, nt, sr, sl,
                               s_x, s_dx, s_sumu, acc_dp);
            hip_lds_barrier();
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int local_r = row_in_32 + sr + 4 * p;
            if (ff0 + local_r >= n_rows) continue;
            for (int c = 0; c < nt; ++c) {
                float v = acc_dp[p][c];
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 8);
                if (sl == 0) s_gu[is_up][c][local_r] = v;
            }
        }
    }

    hip_lds_barrier();
    for (int e = wave; e < nt; e += 4) {
        swiglu_q8_1_warp_store(s_gu[0][e][lane], s_gu[1][e][lane],
                               hq + static_cast<std::size_t>(t0 + e) * hb + blockIdx.x, lane);
    }
#else
    (void) w_gate; (void) w_up; (void) xq; (void) n_tok;
    (void) n_embd; (void) n_ff; (void) gu_row; (void) hq;
#endif
}

__global__ void __launch_bounds__(128) hip_shared_wmma_i8_down_q80_kernel(
    const uint8_t* __restrict__ w_down,
    const block_q8_1* __restrict__ hq,
    int n_tok, int64_t n_embd, int64_t n_ff, std::size_t d_row,
    float* __restrict__ out) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX12
    __shared__ int2 s_x[kStageBlks][4][17];
    __shared__ float s_dx[kStageBlks][17];
    __shared__ int s_sumu[kStageBlks][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int sr = lane >> 3;
    const int sl = lane & 7;

    const int n_blocks = static_cast<int>(n_ff / 32);
    const int n_rows = static_cast<int>(n_embd);
    if (static_cast<int>(blockIdx.x) * 64 >= n_rows) return;
    const int wave_row0 = static_cast<int>(blockIdx.x) * 64 + wave * 16;

    const int t0 = static_cast<int>(blockIdx.y) * kTileT;
    if (t0 >= n_tok) return;
    const int rem = n_tok - t0;
    const int nt = rem < kTileT ? rem : kTileT;

    const int global_wrow = wave_row0 + l16;
    const uint8_t* w_row_ptr = (global_wrow < n_rows)
        ? (w_down + static_cast<std::size_t>(global_wrow) * d_row)
        : nullptr;

    if (nt >= 8) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
            const int rem_b = n_blocks - k_blk0;
            const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
            stage_q8_1_tile<false>(hq, nullptr, t0, nt, n_blocks, k_blk0, stage_blks,
                                   tid, s_x, s_dx, s_sumu);
            hip_lds_barrier();
            wmma_stage_step<8>(w_row_ptr, k_blk0, stage_blks, l16, hi,
                               s_x, s_dx, s_sumu, acc);
            hip_lds_barrier();
        }
        if (l16 < nt) {
            const std::size_t dst_row = static_cast<std::size_t>(t0 + l16) * n_rows;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wave_row0 + 8 * hi + i;
                if (r < n_rows) out[dst_row + r] = acc[i];
            }
        }
    } else {
        float acc_dp[4][7];
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
            for (int c = 0; c < 7; ++c) acc_dp[p][c] = 0.0f;

        for (int k_blk0 = 0; k_blk0 < n_blocks; k_blk0 += kStageBlks) {
            const int rem_b = n_blocks - k_blk0;
            const int stage_blks = rem_b < kStageBlks ? rem_b : kStageBlks;
            stage_q8_1_tile<false>(hq, nullptr, t0, nt, n_blocks, k_blk0, stage_blks,
                                   tid, s_x, s_dx, s_sumu);
            hip_lds_barrier();
            dp4a_stage_step<8>(w_down, d_row, wave_row0, n_rows,
                               k_blk0, stage_blks, nt, sr, sl,
                               s_x, s_dx, s_sumu, acc_dp);
            hip_lds_barrier();
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = wave_row0 + sr + 4 * p;
            if (r >= n_rows) continue;
            for (int c = 0; c < nt; ++c) {
                float v = acc_dp[p][c];
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 8);
                if (sl == 0) out[static_cast<std::size_t>(t0 + c) * n_rows + r] = v;
            }
        }
    }
#else
    (void) w_down; (void) hq; (void) n_tok;
    (void) n_embd; (void) n_ff; (void) d_row; (void) out;
#endif
}

bool hip_device_is_gfx12_wmma() {
    static std::atomic<int> cache[64];  // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void) hipGetLastError();
        return false;
    }
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t prop{};
        const bool ok = (hipGetDeviceProperties(&prop, dev) == hipSuccess) && gcn_is_gfx12_wmma(prop.gcnArchName);
        (void) hipGetLastError();
        c = ok ? 1 : 2;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 1;
}

unsigned compute_grid_y(int64_t cap_groups, int64_t grid_groups) {
    int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    if (gy > kMaxGridY) gy = kMaxGridY;
    return static_cast<unsigned>(gy);
}

bool type_shape_ok(int ggml_type, int64_t k_dim) noexcept {
    return verify_wmma_moe_type_shape_ok(ggml_type, k_dim);
}

bool launch_gu_swiglu_i8(int gu_type, int64_t n_embd, int64_t n_ff,
                         std::size_t gu_row, std::size_t up_off,
                         const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_tok,
                         int64_t cap_groups, int64_t cap_entries,
                         const void* x_q8_1, void* h_q8_1, void* stream,
                         int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries < 8 || n_ff <= 0 || (n_ff % 32) != 0) return false;
    if (!type_shape_ok(gu_type, n_embd) || gu_row == 0u || up_off == 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_tok || !x_q8_1 || !h_q8_1) return false;

    const unsigned gy = compute_grid_y(cap_groups, grid_groups);
    const dim3 grid(static_cast<unsigned>(n_ff / 32), gy, 1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    auto* hq = static_cast<block_q8_1*>(h_q8_1);

    switch (gu_type) {
        case 7:
            hip_grouped_wmma_i8_gu_swiglu_kernel<7><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_tok, xq, n_embd, n_ff, gu_row, up_off, hq);
            break;
        case 8:
            hip_grouped_wmma_i8_gu_swiglu_kernel<8><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_tok, xq, n_embd, n_ff, gu_row, up_off, hq);
            break;
        case 12:
            hip_grouped_wmma_i8_gu_swiglu_kernel<12><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_tok, xq, n_embd, n_ff, gu_row, up_off, hq);
            break;
        case 13:
            hip_grouped_wmma_i8_gu_swiglu_kernel<13><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_tok, xq, n_embd, n_ff, gu_row, up_off, hq);
            break;
        case 14:
            hip_grouped_wmma_i8_gu_swiglu_kernel<14><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_tok, xq, n_embd, n_ff, gu_row, up_off, hq);
            break;
        default:
            return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_down_i8(int d_type, int64_t n_embd, int64_t n_ff,
                    std::size_t d_row, std::size_t down_off,
                    const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_dst,
                    int64_t cap_groups, int64_t cap_entries,
                    const void* h_q8_1, float* out, void* stream,
                    int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries < 8 || n_embd <= 0) return false;
    if (d_type == 13 || d_type == 14 || !type_shape_ok(d_type, n_ff) || d_row == 0u || down_off == 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !h_q8_1 || !out) return false;

    const unsigned gy = compute_grid_y(cap_groups, grid_groups);
    const dim3 grid(static_cast<unsigned>((n_embd + 63) / 64), gy, 1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* hq = static_cast<const block_q8_1*>(h_q8_1);

    switch (d_type) {
        case 7:
            hip_grouped_wmma_i8_down_kernel<7><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_dst, hq, n_embd, n_ff, d_row, down_off, out);
            break;
        case 8:
            hip_grouped_wmma_i8_down_kernel<8><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_dst, hq, n_embd, n_ff, d_row, down_off, out);
            break;
        case 12:
            hip_grouped_wmma_i8_down_kernel<12><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups, ent_dst, hq, n_embd, n_ff, d_row, down_off, out);
            break;
        default:
            return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool verify_wmma_moe_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_VERIFY_WMMA_MOE");
        return v != nullptr && (v[0] == '\0' || std::atoi(v) != 0);
    }();
    return on;
}

}  // namespace

// ===========================================================================
// Public Host API
// ===========================================================================

bool hip_grouped_wmma_i8_enabled() {
    static const bool opt_in = [] {
        const char* v = std::getenv("STRATA_HIP_GROUPED_WMMA_I8");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return opt_in && hip_device_is_gfx12_wmma();
}

bool hip_grouped_wmma_i8_type_supported(int ggml_type) noexcept {
    return ggml_type == 12 || ggml_type == 7 || ggml_type == 8;
}

bool hip_grouped_wmma_i8_gu_swiglu(int gu_type, int64_t n_embd, int64_t n_ff,
                                   std::size_t gu_row, std::size_t up_off,
                                   const unsigned long long* grp_ptr, const int32_t* grp_start,
                                   const int32_t* n_groups, const int32_t* ent_tok,
                                   int64_t cap_groups, int64_t cap_entries,
                                   const void* x_q8_1, void* h_q8_1, void* stream,
                                   int64_t grid_groups) {
    if (!hip_grouped_wmma_i8_enabled() || gu_type == 14) return false;
    // Q5_K (type 13) gate/up enters WMMA only under the STRATA_VERIFY_WMMA_MOE campaign knob so
    // live prod (STRATA_HIP_GROUPED_WMMA_I8=1, STRATA_VERIFY_WMMA_MOE=0) stays byte-identical on s27.
    if (gu_type == 13 && !verify_wmma_moe_enabled()) return false;
    return launch_gu_swiglu_i8(gu_type, n_embd, n_ff, gu_row, up_off, grp_ptr, grp_start,
                               n_groups, ent_tok, cap_groups, cap_entries, x_q8_1, h_q8_1,
                               stream, grid_groups);
}

bool hip_grouped_wmma_i8_down(int d_type, int64_t n_embd, int64_t n_ff,
                              std::size_t d_row, std::size_t down_off,
                              const unsigned long long* grp_ptr, const int32_t* grp_start,
                              const int32_t* n_groups, const int32_t* ent_dst,
                              int64_t cap_groups, int64_t cap_entries,
                              const void* h_q8_1, float* out, void* stream,
                              int64_t grid_groups) {
    if (!hip_grouped_wmma_i8_enabled()) return false;
    return launch_down_i8(d_type, n_embd, n_ff, d_row, down_off, grp_ptr, grp_start,
                          n_groups, ent_dst, cap_groups, cap_entries, h_q8_1, out,
                          stream, grid_groups);
}

bool hip_grouped_wmma_i8_verify_moe(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                   std::size_t gu_row, std::size_t up_off,
                                   std::size_t d_row, std::size_t down_off,
                                   const unsigned long long* grp_ptr, const int32_t* grp_start,
                                   const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                   int64_t cap_groups, int64_t cap_entries,
                                   const void* x_q8_1, void* h_q8_1, float* out, void* stream,
                                   int64_t grid_groups) {
    if (!hip_device_is_gfx12_wmma()) return false;
    if (gu_type != 8 && gu_type != 13 && gu_type != 14) return false;
    if (d_type != 7 && d_type != 8 && d_type != 12) return false;
    if (cap_groups <= 0 || cap_entries < 8 || n_embd <= 0 || n_ff <= 0 || (n_ff % 32) != 0) return false;
    if (!type_shape_ok(gu_type, n_embd) || !type_shape_ok(d_type, n_ff)) return false;
    if (gu_row == 0u || up_off == 0u || d_row == 0u || down_off == 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x_q8_1 || !h_q8_1 || !out) return false;

    if (!launch_gu_swiglu_i8(gu_type, n_embd, n_ff, gu_row, up_off, grp_ptr, grp_start,
                             n_groups, ent_tok, cap_groups, cap_entries, x_q8_1, h_q8_1,
                             stream, grid_groups)) {
        return false;
    }
    return launch_down_i8(d_type, n_embd, n_ff, d_row, down_off, grp_ptr, grp_start,
                          n_groups, ent_dst, cap_groups, cap_entries, h_q8_1, out,
                          stream, grid_groups);
}

bool hip_shared_wmma_i8_q80_enabled() {
    static const bool opt_in = [] {
        const char* v = std::getenv("STRATA_VERIFY_WMMA_SHARED");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return opt_in && hip_device_is_gfx12_wmma();
}

bool hip_shared_wmma_i8_q80(int n_tok, const void* w_gate, const void* w_up, const void* w_down,
                            const void* x_q8_1, void* h_q8_1, float* out,
                            int64_t n_embd, int64_t n_ff, void* stream) {
    if (!hip_shared_wmma_i8_q80_enabled()) return false;
    if (!verify_wmma_shared_q80_eligible(n_tok, 8, 8, 8, n_embd, n_ff, w_gate, w_up, w_down, x_q8_1, h_q8_1, out)) {
        return false;
    }

    const std::size_t gu_row = static_cast<std::size_t>(n_embd / 32) * 34u;
    const std::size_t d_row = static_cast<std::size_t>(n_ff / 32) * 34u;
    const unsigned ty = static_cast<unsigned>((n_tok + kTileT - 1) / kTileT);
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    auto* hq = static_cast<block_q8_1*>(h_q8_1);

    hip_shared_wmma_i8_gu_swiglu_q80_kernel<<<dim3(static_cast<unsigned>(n_ff / 32), ty, 1), 128, 0, s>>>(
        static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(w_up), xq,
        n_tok, n_embd, n_ff, gu_row, hq);
    if (hipGetLastError() != hipSuccess) return false;

    hip_shared_wmma_i8_down_q80_kernel<<<dim3(static_cast<unsigned>((n_embd + 63) / 64), ty, 1), 128, 0, s>>>(
        static_cast<const uint8_t*>(w_down), hq, n_tok, n_embd, n_ff, d_row, out);
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::kernels::hip_unsloth
