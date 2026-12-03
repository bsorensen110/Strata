// include/strata/kernels/native_wmma_gfx12.hpp - RDNA4 (gfx12 wave32) INT8 WMMA kernels and lane-mapping oracle.
#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// True when running on an RDNA4 (gfx1200 / gfx1201) HIP build with wave32 INT8 WMMA compiled in.
bool native_wmma_gfx12_available() noexcept;

/// Dense Q8_0 x Q8_1 via gfx12 16x16x16 INT8 wave32 WMMA (for wide verify windows, typically ncols >= 9).
/// Returns true if launched, false if unavailable/ineligible so caller falls back cleanly.
bool native_wmma_dense_q8_0(const void* weights, const void* x_q8_1, float* y,
                            int n_in, int n_out, int ncols, void* stream);

/// Multi-segment dense Q8_0 (QKV / gate+up fused launch) via gfx12 INT8 wave32 WMMA.
bool native_wmma_dense_q8_0_segs(const NativeMmvqSeg* segs, int n_segs, const void* x_q8_1,
                                 int n_in, int ncols, void* stream);

/// Dense Q6_K x Q8_1 via gfx12 16x16x16 INT8 wave32 WMMA.
bool native_wmma_dense_q6_k(const void* weights, const void* x_q8_1, float* y,
                            int n_in, int n_out, int ncols, void* stream);

/// Grouped MoE Q8_0/Q6_K helper for wide groups via gfx12 INT8 wave32 WMMA (returns false if not handled).
bool native_wmma_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups,
                                const int32_t* ent_dst, const int32_t* ent_tok,
                                int64_t cap_groups, int64_t cap_entries,
                                const void* x_q8_1, void* scratch, float* out, void* stream);

/// Software oracle modeling exact gfx12 wave32 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` lane layout:
/// lane l: l16 = l & 15, hi = l >> 4, A[l16][8*hi+j], B[8*hi+j][l16], D[8*hi+i][l16] (i,j = 0..7).
void native_wmma_gfx12_emulate_16x16x16_i8(const int8_t a_lane[32][8], const int8_t b_lane[32][8],
                                           int32_t d_lane[32][8]);

/// Tiled Q8_0 x Q8_1 CPU reference executing the exact gfx12 16x16x16 WMMA lane packing and scale broadcast.
void native_wmma_gfx12_q8_0_cpu_ref_tiled(const void* weights, const void* x_q8_1, float* y,
                                          int n_in, int n_out, int ncols);

/// Tiled Q6_K x Q8_1 CPU reference executing the exact gfx12 16x16x16 WMMA sub-block unpacking and scale broadcast.
void native_wmma_gfx12_q6_k_cpu_ref_tiled(const void* weights, const void* x_q8_1, float* y,
                                          int n_in, int n_out, int ncols);

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_Q6K_HD __host__ __device__ inline
#else
#define STRATA_Q6K_HD inline
#endif

/// Bytewise (q6 - 32) for 4 packed unsigned 6-bit codes in [0..63] -> signed int8_t in [-32..31].
STRATA_Q6K_HD int q6k_sub32_bytes(uint32_t u) noexcept {
    return static_cast<int>((u + 0x60606060u) ^ 0x80808080u);
}

/// Unpack 4 consecutive Q6_K elements into packed signed int8_t (q6 - 32) inside an int32_t word.
STRATA_Q6K_HD int q6k_unpack_word_i8(uint32_t ql4, uint32_t qh4, int ql_shift, int qh_shift) noexcept {
    const uint32_t u = ((ql4 >> ql_shift) & 0x0F0F0F0Fu) | (((qh4 >> qh_shift) << 4) & 0x30303030u);
    return q6k_sub32_bytes(u);
}

/// Unpack 4 consecutive Q5_K elements into packed non-negative signed int8_t ([0..31]) inside an int32_t word.
STRATA_Q6K_HD int q5k_unpack_word_i8(uint32_t qs4, uint32_t qh4, int ql_shift, int qh_shift) noexcept {
    const uint32_t low = (qs4 >> ql_shift) & 0x0F0F0F0Fu;
    const uint32_t hi  = ((qh4 >> qh_shift) << 4) & 0x10101010u;
    return static_cast<int>(low | hi);
}

#undef STRATA_Q6K_HD

/// Minimum contiguous row size in bytes for grouped WMMA i8 expert projections.
inline std::size_t verify_wmma_moe_min_row_bytes(int ggml_type, int64_t k_dim) noexcept {
    if (k_dim <= 0) return 0u;
    switch (ggml_type) {
        case 7:  return (k_dim % 32 == 0) ? (static_cast<std::size_t>(k_dim / 32) * 24u) : 0u;    // Q5_1
        case 8:  return (k_dim % 32 == 0) ? (static_cast<std::size_t>(k_dim / 32) * 34u) : 0u;    // Q8_0
        case 12: return (k_dim % 256 == 0) ? (static_cast<std::size_t>(k_dim / 256) * 144u) : 0u; // Q4_K
        case 13: return (k_dim % 256 == 0) ? (static_cast<std::size_t>(k_dim / 256) * 176u) : 0u; // Q5_K
        case 14: return (k_dim % 256 == 0) ? (static_cast<std::size_t>(k_dim / 256) * 210u) : 0u; // Q6_K
        default: return 0u;
    }
}

/// K-dimension alignment & format check shared by hip_grouped_wmma_i8 and VERIFY_WMMA_MOE host gating.
inline bool verify_wmma_moe_type_shape_ok(int ggml_type, int64_t k_dim) noexcept {
    return verify_wmma_moe_min_row_bytes(ggml_type, k_dim) != 0u;
}

/// Derives the `hq` byte offset inside `scratch` matching `native_expert_scratch_bytes` (iq_kernels.cu).
inline bool verify_wmma_moe_scratch_hq_offset(int64_t cap_entries, int64_t n_ff,
                                              std::size_t& hq_off_out) noexcept {
    if (cap_entries <= 0 || n_ff <= 0 || (n_ff % 32) != 0) return false;
    const std::size_t ce = static_cast<std::size_t>(cap_entries);
    const std::size_t ff = static_cast<std::size_t>(n_ff);
    if (ff > SIZE_MAX / sizeof(float) || ce > (SIZE_MAX - 255u) / (ff * sizeof(float))) return false;
    const std::size_t fa = (ce * ff * sizeof(float) + 255u) & ~std::size_t(255u);
    if (fa > SIZE_MAX / 3u) return false;
    hq_off_out = 3u * fa;
    return true;
}

/// Pure host precondition check for `native_wmma_expert_grouped` (does not query any GPU device).
inline bool verify_wmma_moe_layout_eligible(
    const NativeExpertLayout& L, int64_t cap_groups, int64_t cap_entries,
    const void* grp_ptr, const void* grp_start, const void* n_groups,
    const void* ent_dst, const void* ent_tok, const void* x_q8_1,
    const void* scratch, const void* out) noexcept {
    if (cap_groups <= 0 || cap_entries < 8) return false;
    if (L.n_embd <= 0 || L.n_ff <= 0 || (L.n_ff % 32) != 0) return false;
    if (L.gu_nib || L.had_block != 0 || L.tail_off != 0 || L.d_signs != nullptr) return false;
    if (L.gu_type != 8 && L.gu_type != 13 && L.gu_type != 14) return false;
    if (L.d_type != 7 && L.d_type != 8 && L.d_type != 12) return false;

    const std::size_t min_gu_row = verify_wmma_moe_min_row_bytes(L.gu_type, L.n_embd);
    const std::size_t min_d_row = verify_wmma_moe_min_row_bytes(L.d_type, L.n_ff);
    if (min_gu_row == 0u || min_d_row == 0u) return false;
    if (L.gu_row < min_gu_row || L.d_row < min_d_row) return false;
    if ((L.gu_row & 1u) != 0u || (L.up_off & 1u) != 0u || (L.d_row & 1u) != 0u || (L.down_off & 1u) != 0u) {
        return false;
    }

    const std::size_t ff = static_cast<std::size_t>(L.n_ff);
    const std::size_t embd = static_cast<std::size_t>(L.n_embd);
    if (L.gu_row > SIZE_MAX / ff || L.d_row > SIZE_MAX / embd) return false;
    const std::size_t gu_half_bytes = ff * L.gu_row;
    const std::size_t down_bytes = embd * L.d_row;
    if (L.up_off < gu_half_bytes || gu_half_bytes > SIZE_MAX - L.up_off) return false;
    if (L.down_off < L.up_off + gu_half_bytes || down_bytes > SIZE_MAX - L.down_off) return false;
    if (L.bytes != 0u && L.bytes < L.down_off + down_bytes) return false;

    std::size_t hq_off = 0u;
    if (!verify_wmma_moe_scratch_hq_offset(cap_entries, L.n_ff, hq_off)) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x_q8_1 || !scratch || !out) {
        return false;
    }
    return true;
}

/// Pure host precondition check for `hip_shared_wmma_i8_q80` (`STRATA_VERIFY_WMMA_SHARED`).
/// Requires wide windows (`n_tok >= 8`), Q8_0 weights across gate/up/down, 32-aligned dims,
/// and a non-aliasing intermediate q8_1 buffer (`h_q8_1 != x_q8_1`).
inline bool verify_wmma_shared_q80_eligible(
    int n_tok, int gate_type, int up_type, int down_type,
    int64_t n_embd, int64_t n_ff,
    const void* w_gate, const void* w_up, const void* w_down,
    const void* x_q8_1, const void* h_q8_1, const float* out) noexcept {
    if (n_tok < 8 || n_embd <= 0 || n_ff <= 0) return false;
    if ((n_embd % 32) != 0 || (n_ff % 32) != 0) return false;
    if (gate_type != 8 || up_type != 8 || down_type != 8) return false;
    if (!w_gate || !w_up || !w_down || !x_q8_1 || !h_q8_1 || !out) return false;
    if (h_q8_1 == x_q8_1) return false;
    return true;
}

}  // namespace strata::kernels
