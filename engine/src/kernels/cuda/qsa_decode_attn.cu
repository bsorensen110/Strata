// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

// STRATA_ATTN_CHUNK=128 selects wider decode chunks; unset/unknown keeps the original 64-cell grouping.
int attn_chunk_width() {
    static const int width = [] {
        const char* v = std::getenv("STRATA_ATTN_CHUNK");
        return v != nullptr && std::strcmp(v, "128") == 0 ? 128 : CHUNK;
    }();
    return width;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// LDS-only workgroup barrier: avoids the L0 vector cache invalidation (global_inv scope:SCOPE_SE) and in-flight
// global-load drain (s_wait_loadcnt 0x0) that __syncthreads() emits on gfx12 when only shared memory is synchronized.
__device__ __forceinline__ void qda_sync_lds() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    __asm__ volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp); uniform per launch
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
        return;
    }
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
// Keep (nibble * d) rounded before any downstream dot product so HIP -ffp-contract=fast cannot fold it
// differently under register pressure (e.g., pre75 NC=8 j=7 vs scalar/NC=2).
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
// One int8-layout code as a float (before the scale): an INT8 code, or an E4M3 byte under --kv fp8 (builds without STRATA_KV_FP8: the plain cast)
#if defined(STRATA_KV_FP8)
#define Q8_CODE(p, c) (qsa_pools_fp8(p) ? kv_fp8_to_f32((uint8_t) (c)) : (float) (c))
#else
#define Q8_CODE(p, c) ((float) (c))
#endif
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
#if defined(__HIPCC__)
#pragma clang fp contract(on)
#endif
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12, bool V4 = false, int CHUNK_ = CHUNK>
__device__ __forceinline__ void attn_chunk_body(const float* STRATA_PDL_RESTRICT_SM90 q, QsaAttnPools p,
                                                const int32_t* STRATA_PDL_RESTRICT_SM90 ids, const int32_t* STRATA_PDL_RESTRICT_SM90 step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* STRATA_PDL_RESTRICT_SM90 part_acc, float* STRATA_PDL_RESTRICT_SM90 part_m,
                                                float* STRATA_PDL_RESTRICT_SM90 part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK_];                // scores, then probabilities
    __shared__ long long srow[CHUNK_];             // pool row of each cell (page, kv head, slot)
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK_;
    const int n_here = min(CHUNK_, min(n_ids - c0, cap - c0));
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK_) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    qda_sync_lds();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK_ / THREADS;   // heads per thread
        const int c = t % CHUNK_, h0 = (t / CHUNK_) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK_; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    qda_sync_lds();
    static_assert(CHUNK_ % 32 == 0 && CHUNK_ >= 32, "attn chunk width must be a positive multiple of 32");
    constexpr int CPT = CHUNK_ / 32;
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        float s[CPT];
#pragma unroll
        for (int j = 0; j < CPT; ++j) s[j] = sp[h][lane + j * 32];
        float lm = s[0];
#pragma unroll
        for (int j = 1; j < CPT; ++j) lm = fmaxf(lm, s[j]);
        const float m = warp_max(lm);
        float e[CPT];
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
            const int c = lane + j * 32;
            e[j] = (c < n_here && srow[c] >= 0) ? __expf(s[j] - m) : 0.0f;
            sp[h][c] = e[j];
        }
        float ls = e[0];
#pragma unroll
        for (int j = 1; j < CPT; ++j) ls += e[j];
        const float l = warp_sum(ls);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    qda_sync_lds();
    if constexpr (V4 && KV_MODE == 1) {
        // STRATA_ATTN_V4: 4 groups of 64 threads each accumulate every 4th cell across 4 INT8 dims
        // via a uint32_t load + one v_scale read, then fold the 4 partials in dead sq[G][HD].
        static_assert(HD == THREADS && G % 4 == 0 && KV_Q8_GROUP >= 4 && KV_Q8_GROUP % 4 == 0,
                      "STRATA_ATTN_V4 requires HD==THREADS, G%4==0, and 4|KV_Q8_GROUP");
        struct alignas(4) q8x4_t { int8_t a, b, c, d; };
        const int grp = t >> 6, d0 = (t & 63) * 4;
        float acc4[G * 4];
#pragma unroll
        for (int i = 0; i < G * 4; ++i) acc4[i] = 0.0f;
        for (int c = grp; c < n_here; c += 4) {
            const int r = srow[c];
            if (r < 0) continue;   // masked above, weight 0
            const q8x4_t raw = *reinterpret_cast<const q8x4_t*>(p.v_q + (size_t) r * HD + d0);
            const float vs = __half2float(__ushort_as_half(
                p.v_scale[(size_t) r * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP]));
            const float v0 = Q8_CODE(p, raw.a) * vs;
            const float v1 = Q8_CODE(p, raw.b) * vs;
            const float v2 = Q8_CODE(p, raw.c) * vs;
            const float v3 = Q8_CODE(p, raw.d) * vs;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float w = sp[h][c];
                acc4[h * 4 + 0] = fmaf(w, v0, acc4[h * 4 + 0]);
                acc4[h * 4 + 1] = fmaf(w, v1, acc4[h * 4 + 1]);
                acc4[h * 4 + 2] = fmaf(w, v2, acc4[h * 4 + 2]);
                acc4[h * 4 + 3] = fmaf(w, v3, acc4[h * 4 + 3]);
            }
        }
        float* red = &sq[0][0];
        constexpr int DPT = 4, R = G / DPT;
#pragma unroll
        for (int h0 = 0; h0 < G; h0 += R) {
            if (h0 > 0) qda_sync_lds();
#pragma unroll
            for (int hr = 0; hr < R; ++hr)
                *reinterpret_cast<float4*>(&red[(hr * 4 + grp) * HD + d0]) = make_float4(
                    acc4[(h0 + hr) * 4 + 0], acc4[(h0 + hr) * 4 + 1],
                    acc4[(h0 + hr) * 4 + 2], acc4[(h0 + hr) * 4 + 3]);
            qda_sync_lds();
#pragma unroll
            for (int hr = 0; hr < R; ++hr) {
                float sum = 0.0f;
#pragma unroll
                for (int g2 = 0; g2 < 4; ++g2) sum += red[(hr * 4 + g2) * HD + t];
                part_acc[((size_t) slot * G + (h0 + hr)) * HD + t] = sum;
            }
        }
        return;
    }
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false, bool V4 = false,
          int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* q, QsaAttnPools p,
                                                             const int32_t* ids,
                                                             const int32_t* step, int n_kv_heads,
                                                             int page_size, float scale, float* part_acc,
                                                             float* part_m, float* part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12, V4, CHUNK_>(
        q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x) {
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, x.pages
#if defined(STRATA_KV_FP8)
                   , false
#endif
    };
    if constexpr (MODE == 0) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL, bool V4 = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* q, QsaAttnLegacySlots ps,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false, V4, CHUNK_>(
        q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
        scratch_stride);
}

// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.
template <int KV_MODE, bool LANE_CELL, bool V4 = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_kernel(const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size, float scale,
        float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_body<KV_MODE, LANE_CELL, false, false, V4, CHUNK_>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                  part_acc, part_m, part_l, n_chunks, cap, stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE, bool LANE_CELL = false, bool V4 = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* q, QsaAttnPoolsRows rows,
                                                                  const int32_t* ids,
                                                                  const int32_t* step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* part_acc,
                                                                  float* part_m,
                                                                  float* part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false, V4, CHUNK_>(
        q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
        scratch_stride);
}

#if !defined(STRATA_HIP_GFX906)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
template <int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* q_, QsaAttnPools p,
                                                                   const int32_t* ids_,
                                                                   const int32_t* step_, int n_kv_heads,
                                                                   int page_size, float scale, float* part_acc_,
                                                                   float* part_m_, float* part_l_,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK_][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK_];
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK_;
    const int n_here = min(CHUNK_, min(n_ids - c0, cap - c0));
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK_) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK_; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    static_assert(CHUNK_ % 32 == 0 && CHUNK_ >= 32, "attn chunk width must be a positive multiple of 32");
    constexpr int CPT = CHUNK_ / 32;
    for (int h = warp; h < G; h += WARPS) {
        float s[CPT];
#pragma unroll
        for (int j = 0; j < CPT; ++j) s[j] = spt[lane + j * 32][h];
        float lm = s[0];
#pragma unroll
        for (int j = 1; j < CPT; ++j) lm = fmaxf(lm, s[j]);
        const float m = warp_max(lm);
        float e[CPT];
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
            const int c = lane + j * 32;
            e[j] = (c < n_here && srow[c] >= 0) ? __expf(s[j] - m) : 0.0f;
            spt[c][h] = e[j];
        }
        float ls = e[0];
#pragma unroll
        for (int j = 1; j < CPT; ++j) ls += e[j];
        const float l = warp_sum(ls);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
#if defined(__HIPCC__)
    return false;
#else
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
#endif
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return Q8_CODE(p, p.v_q[row * HD + d]) * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}
#if defined(__HIPCC__)
#pragma clang fp contract(on)
#endif

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, int CHUNK_ = CHUNK>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, const QsaAttnPools& p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads,
                                                      int page_size, float scale, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK_];                // scores
    __shared__ long long srow[CHUNK_];             // pool row of each cell (page, kv head, slot)
    // Probabilities share sq's storage after the score phase.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK_ * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK_;
    const int n_here = min(CHUNK_, min(n_ids - c0, cap - c0));
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK_) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    qda_sync_lds();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK_ / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    qda_sync_lds();
    static_assert(CHUNK_ % 32 == 0 && CHUNK_ >= 32, "attn chunk width must be a positive multiple of 32");
    constexpr int CPT = CHUNK_ / 32;
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        float s[CPT];
#pragma unroll
        for (int j = 0; j < CPT; ++j) s[j] = sp[h][lane + j * 32];
        float lm = s[0];
#pragma unroll
        for (int j = 1; j < CPT; ++j) lm = fmaxf(lm, s[j]);
        const float m = warp_max_x<DPP_>(lm);
        float e[CPT];
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
            const int c = lane + j * 32;
            e[j] = (c < n_here && srow[c] >= 0) ? __expf(s[j] - m) : 0.0f;
            spt[c][h] = e[j];
        }
        float ls = e[0];
#pragma unroll
        for (int j = 1; j < CPT; ++j) ls += e[j];
        const float l = warp_sum_x<DPP_>(ls);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    qda_sync_lds();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

#if defined(__HIPCC__)   // the two prompt kernels below: HIP only (qsa_prompt_attn_rdna2 is a stub elsewhere)
// STRATA_PROMPT_ATTN_RDNA2=1 (opt-in, HIP gfx103x, INT8 K/V): a prompt's queries with attn_chunk_kernel_pre75's score
// phase, but one block per (query, KV head) walking all its chunks with an online softmax, so there is no per-chunk
// scratch and no merge pass, and a value phase with 4 dimensions per thread.  The decode path splits a query's cells
// over many blocks because one query has nothing else to fill the card with; a prompt has thousands of queries.  Not bit-identical to the split path: the
// chunks are folded into one running maximum instead of the merge's two passes (FP32-level differences).
template <int NC_, bool DPP_>
__global__ void __launch_bounds__(THREADS) attn_prompt_rdna2_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ step, int n_kv_heads,
                                                                    int page_size, float scale, float* __restrict__ attn,
                                                                    int cap) {
    constexpr int KV_MODE = 1;
    const int kvh = blockIdx.x, qi = blockIdx.y;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    __shared__ __align__(16) float sq[G][HD];     // this KV head's query heads, kept for every chunk
    __shared__ float sp[G][CHUNK];                // scores of the chunk
    __shared__ __align__(16) float spt[CHUNK][G]; // the chunk's weights, cell-major (the value loop reads 3 float4)
    __shared__ long long srow[CHUNK];
    __shared__ float s_m[G], s_l[G], s_a[G];      // running maximum and sum per head, and this chunk's rescale
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < G) { s_m[t] = -FLT_MAX; s_l[t] = 0.0f; }
    // the value phase: 4 consecutive dimensions per thread (one 4-byte load of codes), the block's 256 threads in 4
    // groups of 64 that take every 4th cell; the groups' sums are added at the end (E496: 0.74-0.78x the one dimension
    // per thread, which spent a load and three weight reads on 12 FMAs)
    constexpr int DPT = 4, TPG = HD / DPT;
    const int grp = t / TPG, d0 = (t % TPG) * DPT;
    float acc[G * DPT];
#pragma unroll
    for (int i = 0; i < G * DPT; ++i) acc[i] = 0.0f;
    constexpr int NC = NC_;
    const int hd = head_of_lane(lane);
    for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, n_ids - c0);
        __syncthreads();   // the previous chunk's value loop is done with srow / spt
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        // scores: attn_chunk_kernel_pre75's phase, unchanged
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<DPP_>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<DPP_>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
        // online softmax: warp w handles heads w and w+8
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const bool va = lane < n_here && srow[lane] >= 0, vb = lane + 32 < n_here && srow[lane + 32] >= 0;
            const float mc = warp_max_x<DPP_>(fmaxf(va ? a : -FLT_MAX, vb ? b : -FLT_MAX));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mc);
            const float ea = (va && m_new != -FLT_MAX) ? __expf(a - m_new) : 0.0f;
            const float eb = (vb && m_new != -FLT_MAX) ? __expf(b - m_new) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float lc = warp_sum_x<DPP_>(ea + eb);
            if (lane == 0) {
                const float al = m_old == -FLT_MAX ? 0.0f : __expf(m_old - m_new);
                s_a[h] = al;
                s_l[h] = fmaf(s_l[h], al, lc);
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        // values: the running sums rescaled, then this group's cells (every DPT-th), DPT dimensions each
        // the chunk's cells summed from zero, then folded in with one fma (acc = acc * rescale + chunk), as the split
        // path sums 64 cells per block before its merge: rescaling one running sum every chunk instead left 1.2-1.4x
        // the split path's RMS error against FP64 (hip_prompt_attn_rdna2); this way it is 0.93-0.94x, for ~1.6% time
        float part[G * DPT];
#pragma unroll
        for (int i = 0; i < G * DPT; ++i) part[i] = 0.0f;
        for (int c = grp; c < n_here; c += DPT) {
            const long long r = srow[c];
            if (r < 0) continue;   // masked above, weight 0
            const float vs = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP]));
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(p.v_q + r * HD + d0);
            float v[DPT];
#pragma unroll
            for (int j = 0; j < DPT; ++j) v[j] = (float) (int8_t) (raw >> (8 * j)) * vs;
            const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
            const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
            const float w[G] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z, w2.w};
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int j = 0; j < DPT; ++j) part[h * DPT + j] = fmaf(w[h], v[j], part[h * DPT + j]);
        }
#pragma unroll
        for (int i = 0; i < G * DPT; ++i) acc[i] = fmaf(acc[i], s_a[i / DPT], part[i]);
    }
    // the DPT groups' partial sums added through sq (dead now), R heads a round
    __syncthreads();
    constexpr int R = G / DPT;
    float* red = &sq[0][0];   // [R][DPT][HD]
#pragma unroll
    for (int h0 = 0; h0 < G; h0 += R) {
#pragma unroll
        for (int hr = 0; hr < R; ++hr)
#pragma unroll
            for (int j = 0; j < DPT; ++j) red[(hr * DPT + grp) * HD + d0 + j] = acc[(h0 + hr) * DPT + j];
        __syncthreads();
#pragma unroll
        for (int hr = 0; hr < R; ++hr) {
            float sum = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < DPT; ++g2) sum += red[(hr * DPT + g2) * HD + t];
            const int h = h0 + hr;
            attn[(size_t) (kvh * G + h) * HD + t] = s_l[h] > 0.0f ? sum / s_l[h] : 0.0f;
        }
        __syncthreads();
    }
}
#endif  // __HIPCC__
template <int KV_MODE, int NC_ = 2, bool DPP_ = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, CHUNK_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc,
                                                       part_m, part_l, n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* __restrict__ q, QsaAttnLegacySlots ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, CHUNK_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                       part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, CHUNK_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                                      n_chunks, cap, stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, CHUNK_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                       part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* part_acc_,
                                                        const float* part_m_,
                                                        const float* part_l_, int n_chunks,
                                                        float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* STRATA_PDL_RESTRICT_SM90 pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* STRATA_PDL_RESTRICT_SM90 pm, const float* STRATA_PDL_RESTRICT_SM90 pl,
                                                const float* STRATA_PDL_RESTRICT_SM90 pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U, int CHUNK_ = CHUNK>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* part_acc_,
                                                           const float* part_m_,
                                                           const float* part_l_, int n_chunks,
                                                           const int32_t* steps_,
                                                           float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = steps[(size_t) blockIdx.y * kStepCount + kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK_ + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: gfx103x and
// gfx12 use the measured wave32 kernel by default (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x or gfx12, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ||
                   strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName)) ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE, CW) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true, CW> : attn_chunk_kernel<M, false, false, false, false, CW>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE, CW) ((PRE) ? attn_chunk_kernel_pre75<M, 2, false, CW> : attn_chunk_kernel<M, false, false, false, false, CW>)
#endif
#define STRATA_ATTN_CHUNK(M, CW) STRATA_ATTN_CHUNK_SEL(M, pre75_attn(), CW)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE, CW) attn_chunk_kernel<M, false, false, false, false, CW>
#define STRATA_ATTN_CHUNK(M, CW) attn_chunk_kernel<M, false, false, false, false, CW>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT or STRATA_QSA_ATTN_BATCH64=1.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        if (b != nullptr && std::atoi(b) != 0) return true;
        const char* w = std::getenv("STRATA_QSA_ATTN_BATCH64");
        return w != nullptr && w[0] == '1' && w[1] == '\0';
    }();
    return on;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// STRATA_ATTN_V4 defaults on: 4 groups of 64 threads vectorize kv_mode==1 V loads (4x int8 + 1 v_scale per 4 cells).
bool attn_v4_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_V4"); return v == nullptr || v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY on CUDA, and is on by default on gfx12 (RDNA4).
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env;
#if defined(__HIPCC__)
    static int g12[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return 0; }
    if (g12[dev] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return 0; }
        g12[dev] = strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName) ? 2 : 1;
    }
    return g12[dev] == 2 ? 1 : 0;
#else
    return daily_attn() ? 1 : 0;
#endif
}

// STRATA_ATTN_MERGE_U selects v2's staging width (4, 8, 16); unset/unknown uses 16, preserving its original sequence.
int attn_merge_unroll() {
    static const int unroll = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_U");
        if (v != nullptr && std::strcmp(v, "4") == 0) return 4;
        if (v != nullptr && std::strcmp(v, "8") == 0) return 8;
        return 16;
    }();
    return unroll;
}

template <int CHUNK_>
void launch_merge_v2(int unroll, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                     const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q,
                     cudaStream_t st) {
    const dim3 grid(n_head, n_q);
    if (unroll == 4)
        launch_pdl(attn_merge_v2_kernel<4, CHUNK_>, grid, dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, steps, attn, stride);
    else if (unroll == 8)
        launch_pdl(attn_merge_v2_kernel<8, CHUNK_>, grid, dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, steps, attn, stride);
    else
        launch_pdl(attn_merge_v2_kernel<kMergeU, CHUNK_>, grid, dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, steps, attn, stride);
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, int chunk_width, const float* part_acc, const float* part_m, const float* part_l,
                  int n_chunks, const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q,
                  cudaStream_t st) {
    if (v2) {
        if (chunk_width == 128)
            launch_merge_v2<128>(attn_merge_unroll(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, n_head, n_q, st);
        else
            launch_merge_v2<64>(attn_merge_unroll(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, n_head, n_q, st);
    } else
        launch_pdl(attn_merge_kernel, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, attn,
                   stride);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
template <int CHUNK_>
void launch_chunks_batch_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st,
                              int kernel) {
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK_ - 1) / CHUNK_);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define STRATA_ATTN_LC(M, V4) launch_pdl(attn_chunk_kernel<M, true, false, false, V4, CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3, false);
        else if (kv_mode == 2) STRATA_ATTN_LC(2, false);
        else if (kv_mode == 1) {
            if (attn_v4_on()) STRATA_ATTN_LC(1, true);
            else STRATA_ATTN_LC(1, false);
        }
        else STRATA_ATTN_LC(0, false);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            launch_pdl(attn_chunk_kernel<1, false, true, true, false, CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            launch_pdl(attn_chunk_kernel<1, false, true, false, false, CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(STRATA_HIP_GFX906)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        launch_pdl(attn_chunk_q8_v3_kernel<CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kernel < 0 && kv_mode == 1 && attn_v4_on())
        launch_pdl(attn_chunk_kernel<1, false, false, false, true, CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(3, pre, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(2, pre, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(1, pre, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
        launch_pdl(STRATA_ATTN_CHUNK_SEL(0, pre, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
}

void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    if (attn_chunk_width() == 128)
        launch_chunks_batch_impl<128>(q, pools, ids, steps, cap, s, scratch, n_q, st, kernel);
    else
        launch_chunks_batch_impl<64>(q, pools, ids, steps, cap, s, scratch, n_q, st, kernel);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int chunk_width = attn_chunk_width();
    const int n_chunks = (int) ((cap + chunk_width - 1) / chunk_width);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, chunk_width, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
}

}  // namespace

// STRATA_PROMPT_ATTN_RDNA2=1: a prompt's attention on gfx103x without the decode path's split and merge (see
// attn_prompt_rdna2_kernel).  True when it ran; false (the caller keeps its path) when it does not apply here.
bool qsa_prompt_attn_rdna2(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(STRATA_ATTN_PRE75_BUILT) && defined(__HIPCC__)
    static const int mode = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_RDNA2"); return v == nullptr ? 0 : std::atoi(v); }();
    if (mode != 1 || n_q <= 0 || !pre75_attn()) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale || pools.k_q4 || pools.v_q4 || n_q > 65535)
        return false;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "strata prefill: STRATA_PROMPT_ATTN_RDNA2=1: the prompt's attention runs one block per (query, KV head) "
                             "with an online softmax (no split, no merge)\n");
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) n_q);
    attn_prompt_rdna2_kernel<8, true><<<grid, THREADS, 0, (cudaStream_t) stream>>>(
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, 1.0f / sqrtf((float) HD), attn, (int) cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rdna2: launch failed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int CHUNK_>
bool qsa_decode_attn_slots_impl(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q,
                                void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64"); return v && v[0] == '1' && v[1] == '\0';
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK_ - 1) / CHUNK_);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) { legacy.p[z] = p; continue; }
        auto& d = compact.p[z];
        d.k = kv_mode == 0 ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
        d.v = kv_mode == 0 ? (const void*)p.v_pool : kv_mode == 1 ? (const void*)p.v_q : (const void*)p.v_q4;
        d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
    }
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#define STRATA_ATTN_SLOTS(M, LC, V4) do { if (use64) launch_pdl(attn_chunk_slots64_kernel<M, LC, V4, CHUNK_>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_kernel<M, LC, V4, CHUNK_>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 8, true, CHUNK_>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 8, true, CHUNK_>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#else
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 2, false, CHUNK_>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 2, false, CHUNK_>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#endif
        if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
    } else
#endif
    {
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true, false);
            else if (kv_mode == 1) {
                if (attn_v4_on()) STRATA_ATTN_SLOTS(1, true, true);
                else STRATA_ATTN_SLOTS(1, true, false);
            }
            else STRATA_ATTN_SLOTS(0, true, false);
        } else {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false, false);
            else if (kv_mode == 1) {
                if (attn_v4_on()) STRATA_ATTN_SLOTS(1, false, true);
                else STRATA_ATTN_SLOTS(1, false, false);
            }
            else STRATA_ATTN_SLOTS(0, false, false);
        }
    }
#undef STRATA_ATTN_SLOTS
    launch_merge(attn_merge_v2(), CHUNK_, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (attn_chunk_width() == 128)
        return qsa_decode_attn_slots_impl<128>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
    return qsa_decode_attn_slots_impl<64>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
}

template <int CHUNK_>
void qsa_decode_attn_batch_rows_impl(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids,
                                     const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                     float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK_ - 1) / CHUNK_);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain or lane-cell kernel is what qsa_decode_attn_batch runs unless one of its other variants is on (the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    const bool lane_cell = lane_cell_attn();
    const bool v4 = kv_mode == 1 && attn_v4_on();
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    // Keep lane-cell's per-row default; batch only when explicitly requested and there is work to combine.
    static const bool lane_cell_batch = [] {
        const char* v = std::getenv("STRATA_ATTN_LANECELL_BATCH");
        return v && v[0] == '1';
    }();
    bool per_row = lane_cell_rows && !(lane_cell_batch && n_q > 1);
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kv_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && pre75_attn()) {
        if (pre75_slots_on()) use_pre75 = true;
        else if (!lane_cell && !v4) per_row = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#define STRATA_ATTN_ROWS(M, LC, V4) launch_pdl(attn_chunk_rows_kernel<M, LC, V4, CHUNK_>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 8, true, CHUNK_>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 2, false, CHUNK_>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
    } else
#endif
    {
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_ROWS(3, true, false);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2, true, false);
        else if (kv_mode == 1) {
            if (v4) STRATA_ATTN_ROWS(1, true, true);
            else STRATA_ATTN_ROWS(1, true, false);
        }
        else STRATA_ATTN_ROWS(0, true, false);
    } else {
        if (kv_mode == 3) STRATA_ATTN_ROWS(3, false, false);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2, false, false);
        else if (kv_mode == 1) {
            if (v4) STRATA_ATTN_ROWS(1, false, true);
            else STRATA_ATTN_ROWS(1, false, false);
        }
        else STRATA_ATTN_ROWS(0, false, false);
    }
    }
#undef STRATA_ATTN_ROWS
    launch_merge(attn_merge_v2(), CHUNK_, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (attn_chunk_width() == 128)
        qsa_decode_attn_batch_rows_impl<128>(q, rows, ids, steps, cap, s, scratch, attn, n_q, stream);
    else
        qsa_decode_attn_batch_rows_impl<64>(q, rows, ids, steps, cap, s, scratch, attn, n_q, stream);
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int chunk_width = attn_chunk_width();
    const int64_t chunks = (cap + chunk_width - 1) / chunk_width;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

template <int CHUNK_>
void qsa_decode_attn_step_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                               int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK_ - 1) / CHUNK_);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on())
        launch_pdl(attn_chunk_q8_v3_kernel<CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, 0);
    else
#endif
    if (kv_mode == 1 && attn_v4_on())
        launch_pdl(attn_chunk_kernel<1, false, false, false, true, CHUNK_>, grid, dim3(THREADS), 0, st, q, pools, ids, step,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, 0);
    else if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK(3, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, 0);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK(2, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, 0);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK(1, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, 0);
    else
        launch_pdl(STRATA_ATTN_CHUNK(0, CHUNK_), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, 0);
    launch_merge(attn_merge_v2(), CHUNK_, part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (attn_chunk_width() == 128)
        qsa_decode_attn_step_impl<128>(q, pools, ids, step, cap, s, scratch, attn, stream);
    else
        qsa_decode_attn_step_impl<64>(q, pools, ids, step, cap, s, scratch, attn, stream);
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_exact_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    constexpr int kCacheChunks = (G <= 8) ? 8 : 1;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ float sp_buf[kCacheChunks][G][CHUNK];
    __shared__ long long srow_buf[kCacheChunks][CHUNK];
    __shared__ float sm_buf[kCacheChunks][G];
    __shared__ float sM[G];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < G) sM[t] = -FLT_MAX;
    __syncthreads();

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);
    const bool cached_scores = (n_act <= kCacheChunks);

    auto load_chunk_rows_and_scores = [&](int slot, int c0, int n_here) {
        long long* srow = srow_buf[slot];
        float (*sp)[CHUNK] = sp_buf[slot];
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
    };

    if (cached_scores) {
        for (int ci = 0; ci < n_act; ++ci) {
            const int c0 = ci * CHUNK;
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(ci, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[ci][h][lane], b = sp_buf[ci][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) {
                    sm_buf[ci][h] = m;
                    sM[h] = fmaxf(sM[h], m);
                }
            }
            __syncthreads();
        }
    } else {
        for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(0, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[0][h][lane], b = sp_buf[0][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) sM[h] = fmaxf(sM[h], m);
            }
            __syncthreads();
        }
    }

    float L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { L[h] = 0.0f; out_acc[h] = 0.0f; }

    for (int ci = 0; ci < n_act; ++ci) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        const int slot = cached_scores ? ci : 0;
        if (!cached_scores) load_chunk_rows_and_scores(0, c0, n_here);
        const long long* srow = srow_buf[slot];
        const float (*sp)[CHUNK] = sp_buf[slot];
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = cached_scores ? sm_buf[ci][h] : warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                sm_c[h] = m;
                sl_c[h] = l;
            }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float w = __expf(mc - sM[h]);
                L[h] = fmaf(sl_c[h], w, L[h]);
                out_acc[h] = fmaf(chunk_acc[h], w, out_acc[h]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_fast_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ int2 sq_i8[G][32];
    __shared__ float sq_sc[G][4];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    if constexpr (KV_MODE == 1) {
        auto pack4 = [](float a, float b, float c, float d, float inv) -> int {
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(a * inv);
            const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(b * inv);
            const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(c * inv);
            const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(d * inv);
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        for (int h = warp; h < G; h += WARPS) {
            const float* qh = q + (size_t) (kvh * G + h) * HD + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qh);
            const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
            float mx = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                             fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
            mx = fmaxf(mx, shfl_x<true, 4>(mx));
            mx = fmaxf(mx, shfl_x<true, 2>(mx));
            mx = fmaxf(mx, shfl_x<true, 1>(mx));
            const float qsc = mx > 0.0f ? (mx / 127.0f) : 0.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            sq_i8[h][lane] = make_int2(pack4(qa.x, qa.y, qa.z, qa.w, inv), pack4(qb.x, qb.y, qb.z, qb.w, inv));
            if ((lane & 7) == 0) sq_sc[h][lane >> 3] = qsc;
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    __syncthreads();

    float M[G], L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { M[h] = -FLT_MAX; L[h] = 0.0f; out_acc[h] = 0.0f; }

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);

    for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float pp[NC][16];
                if constexpr (KV_MODE == 1) {
                    int2 kq[NC];
                    float ksc[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long row = srow[cc[j]];
                        kq[j] = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        ksc[j] = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const int2 qq = sq_i8[h][lane];
                        const float qsc = sq_sc[h][lane >> 3];
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            int idot = STRATA_DP4A(kq[j].x, qq.x, 0);
                            idot = STRATA_DP4A(kq[j].y, qq.y, idot);
                            pp[j][h] = (float) idot * (ksc[j] * qsc);
                        }
                    }
                } else {
                    float kk[NC][8];
#pragma unroll
                    for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                       kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float part[16];
                    if constexpr (KV_MODE == 1) {
                        const long long row = srow[c];
                        const int2 kq = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const int2 qq = sq_i8[h][lane];
                            int idot = STRATA_DP4A(kq.x, qq.x, 0);
                            idot = STRATA_DP4A(kq.y, qq.y, idot);
                            part[h] = (float) idot * (ksc * sq_sc[h][lane >> 3]);
                        }
                    } else {
                        float k8[8];
                        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) { sm_c[h] = m; sl_c[h] = l; }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float Mold = M[h];
                const float Mnew = fmaxf(Mold, mc);
                const float alpha = (Mold == -FLT_MAX) ? 0.0f : __expf(Mold - Mnew);
                const float beta = __expf(mc - Mnew);
                M[h] = Mnew;
                L[h] = fmaf(sl_c[h], beta, L[h] * alpha);
                out_acc[h] = fmaf(chunk_acc[h], beta, out_acc[h] * alpha);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

}  // namespace
#endif

bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q < 16 || !strata::core::rdna23_rx6700xt() || qsa_pools_fp8(pools) ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !pools.page_table || !attn)
        return false;
    const int kv_mode = pools.k_q != nullptr ? 1 : 0;
    if (kv_mode == 1 && (!pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (strata::core::rdna23_exact()) {
        if (kv_mode == 1)
            attn_prompt_rx6700_exact_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_exact_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
    } else {
        if (kv_mode == 1)
            attn_prompt_rx6700_fast_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_fast_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rx6700_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

namespace {

constexpr int kVerifyShareMax = 9;
constexpr int kVerifyMGrp = 2;   // 2 verify rows/CTA: 20-30 KiB SMEM, 0 reg spills, 2x less KV reads, full SM occupancy

__device__ __forceinline__ float verify_reduce_g(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

__device__ __forceinline__ int verify_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

template <int KV_MODE>
__device__ __forceinline__ float load_v1_shared(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(__ldg(p.v_pool + row * HD + d)));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
        return Q8_CODE(p, __ldg(p.v_q + row * HD + d)) * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float sc = __half2float(__ushort_as_half(__ldg(&blk->d)));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = __ldg(blk->qs + j);
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * sc;
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_verify_shared_chunk_kernel(const float* q_, QsaAttnPools p,
                                const int32_t* shared_ids_,
                                const int32_t* d_shared_n_,
                                const int32_t* steps_,
                                int n_kv_heads, int page_size, float scale,
                                float* part_acc_,
                                float* part_m_,
                                float* part_l_,
                                int n_chunks, int n_q, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 shared_ids = shared_ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m0 = (int) blockIdx.z * kVerifyMGrp;
    const int nm = min(kVerifyMGrp, n_q - m0);
    if (nm <= 0) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;

    const int raw_ids = __ldg(d_shared_n);
    const int max_ids = n_chunks * CHUNK;
    const int n_ids = raw_ids < max_ids ? raw_ids : max_ids;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) {
            for (int mi = 0; mi < nm; ++mi) {
                const int m = m0 + mi;
                part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) float sq[kVerifyMGrp][G][HD];   // 16 KiB (G=8) / 24 KiB (G=12)
    __shared__ float sp[kVerifyMGrp][G][CHUNK];              //  4 KiB (G=8) /  6 KiB (G=12)
    __shared__ long long srow[CHUNK];
    __shared__ int32_t scell[CHUNK];
    __shared__ int32_t s_max_pos[kVerifyMGrp];

    // Stage nm verify queries for this KV head into SMEM (0 global Q reads inside score loop!)
    for (int mi = 0; mi < nm; ++mi) {
        const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[mi][i / HD][i % HD] = qm[i];
    }
    if (t < CHUNK) {
        long long r = -1;
        int32_t cell = 0x7fffffff;
        if (t < n_here) {
            cell = __ldg(shared_ids + c0 + t);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
        scell[t] = cell;
    }
    if (t < nm) s_max_pos[t] = __ldg(steps + (size_t) (m0 + t) * kStepCount + kStepPos);
    __syncthreads();

    // Score pass: load each K cell ONCE into registers and evaluate nm verify rows from SMEM using 16-shuffle reduce
    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) {
                for (int mi = 0; mi < nm; ++mi) sp[mi][lane][c] = -FLT_MAX;
            }
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        const int32_t cell_pos = scell[c];
        for (int mi = 0; mi < nm; ++mi) {
            if (cell_pos > s_max_pos[mi]) {
                if (lane < G) sp[mi][lane][c] = -FLT_MAX;
                continue;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float s = verify_reduce_g(part, lane);
            if ((lane & 1) == 0 && hd < G) sp[mi][hd][c] = s * scale;
        }
    }
    __syncthreads();

    // Per-(verify row, head) chunk softmax; reuse sq storage for cell-major probabilities spt[mi][c][h]
    float (*const spt)[CHUNK][G] = reinterpret_cast<float (*)[CHUNK][G]>(&sq[0][0][0]);
    const int total_mh = nm * G;
    for (int mh = warp; mh < total_mh; mh += WARPS) {
        const int mi = mh / G;
        const int h = mh % G;
        const int m = m0 + mi;
        const float a = sp[mi][h][lane];
        const float b = sp[mi][h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const bool va = (lane < n_here && srow[lane] >= 0 && scell[lane] <= s_max_pos[mi] && a > -FLT_MAX * 0.5f);
        const bool vb = (lane + 32 < n_here && srow[lane + 32] >= 0 && scell[lane + 32] <= s_max_pos[mi] && b > -FLT_MAX * 0.5f);
        const float ea = va ? __expf(a - mx) : 0.0f;
        const float eb = vb ? __expf(b - mx) : 0.0f;
        spt[mi][lane][h] = ea;
        spt[mi][lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
            part_l[(size_t) m * scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();

    // Value accumulation: load each V element ONCE across nm verify rows (0 register spills, 4-cell ILP)
    float acc[kVerifyMGrp][G];
#pragma unroll
    for (int mi = 0; mi < kVerifyMGrp; ++mi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1_shared<KV_MODE>(p, r0, t);
        const float v1 = load_v1_shared<KV_MODE>(p, r1, t);
        const float v2 = load_v1_shared<KV_MODE>(p, r2, t);
        const float v3 = load_v1_shared<KV_MODE>(p, r3, t);
        for (int mi = 0; mi < nm; ++mi) {
            fold_cell<G>(acc[mi], spt[mi][c + 0], v0);
            fold_cell<G>(acc[mi], spt[mi][c + 1], v1);
            fold_cell<G>(acc[mi], spt[mi][c + 2], v2);
            fold_cell<G>(acc[mi], spt[mi][c + 3], v3);
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        const float v = load_v1_shared<KV_MODE>(p, srow[c], t);
        for (int mi = 0; mi < nm; ++mi) fold_cell<G>(acc[mi], spt[mi][c], v);
    }
    for (int mi = 0; mi < nm; ++mi) {
        float* dst = part_acc + (size_t) (m0 + mi) * scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) dst[((size_t) slot * G + h) * HD + t] = acc[mi][h];
    }
}

__global__ void __launch_bounds__(HD)
attn_verify_shared_merge_kernel(const float* part_acc_,
                                const float* part_m_,
                                const float* part_l_,
                                const int32_t* d_shared_n_,
                                int n_chunks, float* attn_,
                                long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int n_head = gridDim.x;
    const int kvh = head / G;
    const int h = head % G;
    const int d = threadIdx.x;
    const int n_ids = __ldg(d_shared_n);
    const int n_act = n_ids > 0 ? min(n_chunks, (n_ids + CHUNK - 1) / CHUNK) : 0;

    part_acc += (size_t) m * scratch_stride;
    part_m += (size_t) m * scratch_stride;
    part_l += (size_t) m * scratch_stride;
    attn += (size_t) m * (size_t) n_head * HD;

    float M = -FLT_MAX;
    for (int c = 0; c < n_act; ++c) {
        const int slot = kvh * n_chunks + c;
        M = fmaxf(M, part_m[slot * G + h]);
    }
    float L = 0.0f;
    float out = 0.0f;
    if (M > -FLT_MAX * 0.5f) {
        for (int c = 0; c < n_act; ++c) {
            const int slot = kvh * n_chunks + c;
            const float mc = part_m[slot * G + h];
            const float lc = part_l[slot * G + h];
            if (lc > 0.0f && mc > -FLT_MAX * 0.5f) {
                const float w = __expf(mc - M);
                L = fmaf(lc, w, L);
                out = fmaf(part_acc[((size_t) slot * G + h) * HD + d], w, out);
            }
        }
    }
    attn[(size_t) head * HD + d] = L > 0.0f ? (out / L) : 0.0f;
}

}  // namespace

bool qsa_decode_attn_verify_shared(const float* q, const QsaAttnPools& pools, const int32_t* shared_ids,
                                   const int32_t* d_shared_n, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                   float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q < 2 || n_q > kVerifyShareMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv ||
        cap <= 0 || !q || !shared_ids || !d_shared_n || !steps || !pools.page_table || !scratch || !attn) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        return false;
    }
    const int64_t cap_shared = cap + 16;
    const int n_chunks = (int) ((cap_shared + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap_shared, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const unsigned m_groups = (unsigned) ((n_q + kVerifyMGrp - 1) / kVerifyMGrp);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3)
        launch_pdl(attn_verify_shared_chunk_kernel<3>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 2)
        launch_pdl(attn_verify_shared_chunk_kernel<2>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 1)
        launch_pdl(attn_verify_shared_chunk_kernel<1>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else
        launch_pdl(attn_verify_shared_chunk_kernel<0>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    launch_pdl(attn_verify_shared_merge_kernel, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st,
               part_acc, part_m, part_l, d_shared_n, n_chunks, attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_verify_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
