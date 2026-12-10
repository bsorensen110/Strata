// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_mask.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gfx_arch.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "s26_tsum.cuh"

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
inline constexpr bool kDf2PdlPrefetch = true;
#define DF2_PDL_RESTRICT
#else
inline constexpr bool kDf2PdlPrefetch = false;
#define DF2_PDL_RESTRICT __restrict__
#endif
int g_gemm_variant = 0;   // bench only (df2_gemm_variant)
int g_attn_variant = 0;   // bench only (df2_attention_variant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// Bit-exact Wave32 register-only butterfly reductions via s26ts::xmov (v_permlanex16_b32 + DPP row_xmask on gfx10+,
// __shfl_xor_sync on CUDA / gfx906), eliminating ds_bpermute LDS round-trips across all DFlash2 drafter kernels.
__device__ __forceinline__ float df2_wave_sum(float v) { return s26ts::tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, s26ts::xmov<16>(v));
    v = fmaxf(v, s26ts::xmov<8>(v));
    v = fmaxf(v, s26ts::xmov<4>(v));
    v = fmaxf(v, s26ts::xmov<2>(v));
    v = fmaxf(v, s26ts::xmov<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

template <int R, int COLS, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][COLS], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = s26ts::tsum<R>(vr, lane);
        const int r_out = s26ts::tsum_token<R>(lane);
        if (lane == s26ts::tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX11 0
#endif

// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if ((b & 7) - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

__global__ void rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = pow((double) theta, -(double) (2 * i) / (double) HD);
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads
    inv[i] = pow((double) theta, -(double) (2 * i) / (double) HD);
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void rope_table_inv_kernel(const int32_t* pos_, int rows, const double* inv_tab, float* table_) {
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    float* DF2_PDL_RESTRICT table = table_;
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = inv_tab[i];
    pdl_wait();
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    pdl_trigger();
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

// one block per (row, head), 128 threads: out = rope(rmsnorm(in) * gamma)
__global__ void norm_rope_kernel(const float* __restrict__ in, int in_stride, const float* __restrict__ gamma, const int32_t* __restrict__ pos,
                                 const float* __restrict__ table, float* __restrict__ out, int slot_mod, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[(size_t) r * in_stride + h * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float v = x * rsqrtf(tot / (float) HD + eps) * gamma[d];
    float res = v;
    if (table != nullptr) {
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], s = table[(r * 2 + 1) * 64 + i];
        res = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
    }
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    // a ring (slot_mod > 0) is head-major [head][slot][128], the block's own keys row-major [row][head][128]
    out[slot_mod > 0 ? ((size_t) h * slot_mod + slot) * HD + d : ((size_t) slot * heads + h) * HD + d] = res;
}

__global__ void copy_rows_kernel(const float* __restrict__ in, float* __restrict__ out, const int32_t* __restrict__ pos, int slot_mod, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    out[slot_mod > 0 ? ((size_t) (c / HD) * slot_mod + slot) * HD + c % HD : (size_t) slot * cols + c] = in[i];
}

__device__ __forceinline__ uint2 pack_f16x4(float4 v) {
    return make_uint2((uint32_t) __half_as_ushort(__float2half_rn(v.x)) | ((uint32_t) __half_as_ushort(__float2half_rn(v.y)) << 16),
                      (uint32_t) __half_as_ushort(__float2half_rn(v.z)) | ((uint32_t) __half_as_ushort(__float2half_rn(v.w)) << 16));
}
__device__ __forceinline__ float4 unpack_f16x4(uint2 raw) {
    return make_float4(__half2float(__ushort_as_half((uint16_t) (raw.x & 0xffffu))),
                       __half2float(__ushort_as_half((uint16_t) (raw.x >> 16))),
                       __half2float(__ushort_as_half((uint16_t) (raw.y & 0xffffu))),
                       __half2float(__ushort_as_half((uint16_t) (raw.y >> 16))));
}
__device__ __forceinline__ void store_ring_elem(float* dst, size_t at, float v) { dst[at] = v; }
__device__ __forceinline__ void store_ring_elem(uint16_t* dst, size_t at, float v) { dst[at] = f16_from_f32(v); }

template <typename RingT> struct RegTraits;
template <> struct RegTraits<float> {
    using Reg = float4;
    static __device__ __forceinline__ Reg zero() { return make_float4(0.f, 0.f, 0.f, 0.f); }
    static __device__ __forceinline__ Reg load_ring(const float* p) { return *reinterpret_cast<const float4*>(p); }
    static __device__ __forceinline__ Reg load_blk(const float* p) { return *reinterpret_cast<const float4*>(p); }
    static __device__ __forceinline__ float4 unpack(Reg r) { return r; }
};
template <> struct RegTraits<uint16_t> {
    using Reg = uint2;
    static __device__ __forceinline__ Reg zero() { return make_uint2(0u, 0u); }
    static __device__ __forceinline__ Reg load_ring(const uint16_t* p) { return *reinterpret_cast<const uint2*>(p); }
    static __device__ __forceinline__ Reg load_blk(const float* p) { return pack_f16x4(*reinterpret_cast<const float4*>(p)); }
    static __device__ __forceinline__ float4 unpack(Reg r) { return unpack_f16x4(r); }
};

// ---- attention.  grid (query_heads / 4, kDf2MaxChunks), 128 threads.  The 32 queries (4 heads x 8 rows) of a query group share each key tile;
// S = Q K^T in 4 x 2 register tiles across all 128 threads, online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]

static bool df2_attn_f16_smem() {
    static const bool on = [] { const char* e = std::getenv("STRATA_DF2_ATTN_F16_SMEM"); return e && e[0] == '1'; }();
    return on;
}

template <bool F16Smem> struct AttnSmem;
template <> struct AttnSmem<false> {
    using Elem = float;
    static constexpr int kStride = 132;   // float4 aligned, conflict-free
    static __device__ __forceinline__ void store_f4(Elem* dst, float4 v) { *reinterpret_cast<float4*>(dst) = v; }
    static __device__ __forceinline__ float4 load_f4(const Elem* src) { return *reinterpret_cast<const float4*>(src); }
    static __device__ __forceinline__ void load_f8(const Elem* src, float4& a, float4& b) {
        a = *reinterpret_cast<const float4*>(src);
        b = *reinterpret_cast<const float4*>(src + 4);
    }
    static __device__ __forceinline__ void store_ring_reg(Elem* dst, float4 r) { *reinterpret_cast<float4*>(dst) = r; }
    static __device__ __forceinline__ void store_ring_reg(Elem* dst, uint2 r) { *reinterpret_cast<float4*>(dst) = unpack_f16x4(r); }
};
template <> struct AttnSmem<true> {
    using Elem = __half;
    static constexpr int kStride = 136;   // 8-half aligned (16B) -> < 28 KB total LDS (2x wave occupancy on 64 KB RDNA CUs)
    static __device__ __forceinline__ void store_f4(Elem* dst, float4 v) { *reinterpret_cast<uint2*>(dst) = pack_f16x4(v); }
    static __device__ __forceinline__ float4 load_f4(const Elem* src) { return unpack_f16x4(*reinterpret_cast<const uint2*>(src)); }
    static __device__ __forceinline__ void load_f8(const Elem* src, float4& a, float4& b) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        a = unpack_f16x4(make_uint2(raw.x, raw.y));
        b = unpack_f16x4(make_uint2(raw.z, raw.w));
    }
    static __device__ __forceinline__ void store_ring_reg(Elem* dst, float4 r) { *reinterpret_cast<uint2*>(dst) = pack_f16x4(r); }
    static __device__ __forceinline__ void store_ring_reg(Elem* dst, uint2 r) { *reinterpret_cast<uint2*>(dst) = r; }
};

template <typename RingT, bool F16Smem>
__device__ void attn_part_device(const float* __restrict__ q, const RingT* __restrict__ kring, const RingT* __restrict__ vring,
                                 const float* __restrict__ kblk, const float* __restrict__ vblk,
                                 const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv, float* __restrict__ part, int variant,
                                 const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
    using Traits = RegTraits<RingT>;
    using Reg = typename Traits::Reg;
    using Smem = AttnSmem<F16Smem>;
    using SmemElem = typename Smem::Elem;
    constexpr int kSmemStride = Smem::kStride;
    __shared__ __align__(16) SmemElem Qs[32 * kSmemStride];
    __shared__ __align__(16) SmemElem Ks[32 * kSmemStride];   // the K tile, then the V tile
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];   // key t of the tile holds the context row it should (ring tags, serve: a ring left by another conversation)
    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) {
        if (tid < 32) pbase[tid * 130] = -INFINITY;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        Smem::store_f4(&Qs[a * kSmemStride + d4 * 4], v);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    // a tile is 32 keys x 128 dims = 1024 float4: eight per thread, loaded into registers ahead of their use
    auto fetch = [&](int k0, Reg (&reg)[8], const RingT* ring, const float* blk) {
        if (k0 + 32 <= nctx) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
                reg[u] = Traits::load_ring(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
                Reg v = Traits::zero();
                if (k < nctx) v = Traits::load_ring(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
                else if (k < nkeys) v = Traits::load_blk(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                reg[u] = v;
            }
        }
    };
    auto put = [&](const Reg (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            Smem::store_ring_reg(&Ks[t * kSmemStride + d4 * 4], reg[u]);
        }
    };
    Reg kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();   // Ks free (the last tile's V reads done); Qs / m_s written on the first pass
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);   // this tile's V, hidden behind the S stage and the softmax
        __syncthreads();
        {   // S tile: 4 queries x 2 keys per thread across all 128 threads
            const int qg = tid >> 4, kg = tid & 15;
            float acc[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[2];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = Smem::load_f4(&Qs[(qg * 4 + i) * kSmemStride + d]);
#pragma unroll
                for (int j = 0; j < 2; ++j) kv[j] = Smem::load_f4(&Ks[(kg * 2 + j) * kSmemStride + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int qi = qg * 4 + i, t = kg * 2 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];   // s + row - j < window, and the slot holds that row
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();   // Ps, corr_s complete; every read of Ks (the S tile) done
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);   // the next tile's K, hidden behind the PV stage
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < ((variant & 2) ? 0 : 32); ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                float4 va, vb;
                Smem::load_f8(&Ks[t * kSmemStride + dg_pv * 8], va, vb);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = qg_pv * 4 + i;
        if (m_s[qi] == -INFINITY) continue;
        float* o = pbase + (size_t) qi * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

template <typename RingT, bool F16Smem>
__global__ void __launch_bounds__(128) attn_part_kernel(const float* __restrict__ q, const RingT* __restrict__ kring, const RingT* __restrict__ vring,
                                                       const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                       const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv, float* __restrict__ part, int variant,
                                                       const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
    attn_part_device<RingT, F16Smem>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, variant, tag, epoch_ptr, causal);
}

template <typename RingT, bool F16Smem>
__global__ void __launch_bounds__(128) attn_part_batch_kernel(const float* __restrict__ q, Df2BatchAttn ba,
                                                             const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                             const int32_t* __restrict__ anchor_pos_base, int ring_slots, int window,
                                                             float* __restrict__ part, int variant, const int32_t* __restrict__ epoch_base) {
    const int s_idx = blockIdx.z;
    const size_t part_stride = (size_t) kDf2MaxChunks * kDf2Kv * 32 * 130;
    attn_part_device<RingT, F16Smem>(q + (size_t) s_idx * kDf2Rows * 32 * HD,
                                     static_cast<const RingT*>(ba.kring[s_idx]),
                                     static_cast<const RingT*>(ba.vring[s_idx]),
                                     kblk + (size_t) s_idx * kDf2Rows * kDf2Kv * HD,
                                     vblk + (size_t) s_idx * kDf2Rows * kDf2Kv * HD,
                                     anchor_pos_base + s_idx, ring_slots, window, kDf2Kv, 1,
                                     part + (size_t) s_idx * part_stride, variant,
                                     ba.tag[s_idx], epoch_base + s_idx, false);
}

#if defined(__HIP_PLATFORM_AMD__)
// Wave32 FP16 WMMA DFlash2 attention (gfx1100..gfx1151, STRATA_DFLASH_WMMA=1):
// Stages Q[32][136] and K[32][136] / V^T[128][36] in _Float16 (~24.4 KiB LDS vs ~42 KiB FP32 -> 2x CTA occupancy).
// All 4 Wave32s stay 100% active on S = Q * K^T (2x2 tiles of 16x16x16) and O += P * V (2x8 tiles of 16x16x16)
// via direct __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (zero rocWMMA dependency).
typedef _Float16 df2_h16 __attribute__((ext_vector_type(16)));
typedef float df2_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_f8 df2_wmma_f16(df2_h16 a, df2_h16 b, df2_f8 c) {
#if STRATA_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ df2_h16 df2_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(df2_h16, t);
}

constexpr int AS_H = 136;   // 16-byte aligned FP16 Q/K stride (272 B)
constexpr int VS_H = 40;    // 16-byte aligned FP16 transposed V[d][t] stride (80 B = 32 keys + 8 pad)
constexpr int PS_H = 40;    // 16-byte aligned FP16 P[q][t] stride (80 B = 32 keys + 8 pad)

__global__ void __launch_bounds__(128) attn_part_wmma_gfx11_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv, float* __restrict__ part,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
#if STRATA_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    // Each wave covers 16 queries (q_tile = (wave >> 1) * 16) and 64 output dims (d_base = (wave & 1) * 64, 4 tiles of 16)
    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            const float4 v = kreg[u];
            _Float16 h4[4] = {(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        // S = Q * K^T: all 4 Wave32s active on 2x2 grid of 16x16 tiles, 8 K-steps of 16
        df2_f8 sc_acc = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_h16 qa = df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
            const df2_h16 kb = df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
            sc_acc = df2_wmma_f16(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        __syncthreads();

        // Online softmax: 4 lanes per query, DPP register reduction, writes row-major FP16 Ps[qi][t]
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Stage V transposed as Vt[d][t] so both P[q][0..15] and Vt[d][0..15] are contiguous 32B WMMA fragment loads
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            const float4 v = vreg[u];
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = (_Float16) v.x;
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = (_Float16) v.y;
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = (_Float16) v.z;
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = (_Float16) v.w;
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        // Rescale O and accumulate O += P * V via 2 K-steps of 16 keys across 4 dim tiles (64 dims/wave)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const df2_h16 pa0 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
        const df2_h16 pa1 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const df2_h16 vb0 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const df2_h16 vb1 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) kv_heads; (void) groups_per_kv; (void) ring_slots; (void) window; (void) part; (void) tag; (void) epoch_ptr;
    (void) causal;
    __builtin_trap();
#endif
}

static bool df2_attn_wmma_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g11_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const bool g11 = g11_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (!g11) return false;
    if (env > 0) return true;
    const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
    const char* woff11 = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return !(off11 != nullptr && off11[0] == '0') && !(woff11 != nullptr && woff11[0] == '0');
}

// ---- gfx12 (RDNA4) FP16 WMMA DFlash2 attention over the FP16 K/V ring: opt-in ----
// Production runs STRATA_DF2_FP16_RING=1 with STRATA_DF2_ATTN_F16_SMEM=1, which never reaches the gfx11 kernel above,
// so this variant is the only WMMA attention that can run there. Gate: STRATA_DFLASH_WMMA=1, a gfx1200/gfx1201 device,
// and g_attn_variant == 0. Differing bits: Q and P are rounded to FP16 before the products, so the output is not
// bit-equal to the FP32-accumulated scalar path that the FP16 ring keeps bitwise.
// Wave32 layout of v_wmma_f32_16x16x16_f16 on gfx12 (8 halves per lane, the mapping src/prefill/wmma_gemm.cu uses):
//   lane (l16 = lane & 15, hi = lane >> 4) holds A[row = l16][k = 8*hi + i] and B[k = 8*hi + i][col = l16];
//   the accumulator holds D[row = 8*hi + i][col = l16] for i = 0..7.
typedef _Float16 df2_h8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_h8 df2_ld_h8(const _Float16* p) {
    return __builtin_bit_cast(df2_h8, *reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ df2_f8 df2_wmma_f16_gfx12(df2_h8 a, df2_h8 b, df2_f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

static bool df2_attn_wmma_gfx12_f16_enabled() {
    static const bool want = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        return v != nullptr && v[0] == '1';
    }();
    if (!want || g_attn_variant != 0) return false;
    static strata::core::PerDeviceFlag<> g12_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return g12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
}

__global__ void __launch_bounds__(128) attn_part_wmma_gfx12_f16ring_kernel(
    const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring, const float* __restrict__ q,
    const float* __restrict__ kblk, const float* __restrict__ vblk, const int32_t* __restrict__ anchor_pos,
    int ring_slots, int window, float* __restrict__ part, const int64_t* __restrict__ tag,
    const int32_t* __restrict__ epoch_ptr) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int kvh = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * kDf2Kv + kvh) * 32) * 130;
    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * 32 + kvh * kDf2Gqa + g) * HD + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    // A 32-key tile is 32 x 128 halves = 512 units of 8 halves: thread tid takes units tid + u*128 (u < 4), key t = unit >> 4,
    // dims 8*(unit & 15) .. +7. Ring rows are copied as 16-byte units; block rows (float) are converted to FP16.
    auto fetch = [&](int k0, uint4 (&reg)[4], const uint16_t* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = i & 15, k = k0 + t;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k < nctx) {
                v = *reinterpret_cast<const uint4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d8 * 8);
            } else if (k < nkeys) {
                const float* f = blk + ((size_t) (k - nctx) * kDf2Kv + kvh) * HD + d8 * 8;
                const float4 f0 = *reinterpret_cast<const float4*>(f);
                const float4 f1 = *reinterpret_cast<const float4*>(f + 4);
                const df2_h8 h = {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                  (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                v = __builtin_bit_cast(uint4, h);
            }
            reg[u] = v;
        }
    };
    uint4 kreg[4], vreg[4];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = i & 15;
            *reinterpret_cast<uint4*>(&KV.Ks[t * AS_H + d8 * 8]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        // S = Q * K^T: 2x2 grid of 16x16 tiles, 8 K-steps of 16 dims; lane hi takes the 8 dims at d + 8*hi
        df2_f8 sc_acc = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_h8 qa = df2_ld_h8(&Qs[(q_tile + l16) * AS_H + d + 8 * hi]);
            const df2_h8 kb = df2_ld_h8(&KV.Ks[(k_tile + l16) * AS_H + d + 8 * hi]);
            sc_acc = df2_wmma_f16_gfx12(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 8 * hi + i;
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        __syncthreads();

        // Online softmax, identical to the gfx11 kernel: 4 lanes per query, row-major FP16 P
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Vt[d][t] from the 16-byte units: each unit is 8 dims of one key
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = i & 15;
            const df2_h8 hv = __builtin_bit_cast(df2_h8, vreg[u]);
#pragma unroll
            for (int j = 0; j < 8; ++j) KV.Vt[(d8 * 8 + j) * VS_H + t] = hv[j];
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        // O = O * corr, then O += P * V over 2 K-steps of 16 keys; lane hi takes keys 8*hi .. +7 of each step
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 8 * hi + i];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const df2_h8 pa0 = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + 8 * hi]);
        const df2_h8 pa1 = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + 16 + 8 * hi]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const df2_h8 vb0 = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 8 * hi]);
            const df2_h8 vb1 = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16 + 8 * hi]);
            O[dt] = df2_wmma_f16_gfx12(pa0, vb0, O[dt]);
            O[dt] = df2_wmma_f16_gfx12(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 8 * hi + i;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) part; (void) tag; (void) epoch_ptr;
    __builtin_trap();
#endif
}
#endif  // __HIP_PLATFORM_AMD__

// Clean-room MIT sm_80+ BF16 Tensor Core DFlash2 attention (Ampere RTX 3090 + Blackwell RTX 5090).
// Uses PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for both S = Q * K^T (all 128 threads active)
// and O = O * corr + P * V, keeping exact FP32 online softmax and full FP32 dynamic range via BF16 operands.
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_DF2_TC_SM80 1
#else
#define STRATA_DF2_TC_SM80 0
#endif

#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if STRATA_DF2_TC_SM80
constexpr int AS16 = 136;   // 128 bf16 + 8 pad (16-byte aligned, bank-conflict-free)
constexpr int VS16 = 36;    // 32 bf16 + 4 pad (8-byte aligned)
#endif
template <bool RING_BF16>
__global__ void __launch_bounds__(128) attn_part_tc_kernel(
    const float* q_, const void* kring_v, const void* vring_v,
    const float* kblk_, const float* vblk_,
    const int32_t* anchor_pos_, int ring_slots, int window, int kv_heads, int groups_per_kv, float* part_, int variant,
    const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];        // 8,704 B
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];                              // 8,704 B: [t][d]
        uint16_t VT[HD * VS16];                             // 9,216 B: [d][t]
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];      // 2,304 B: [qi][t]
    __shared__ float Sc[32 * 33];                           // 4,224 B
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;      // 0..1: 16 queries each
    const int wk = warp & 1;       // 0..1: 16 keys (S) or 64 dims (PV)
    const int g = lane >> 2;       // 0..7
    const int tig = lane & 3;      // 0..3

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    // Load-before-store Q staging: issue all 8 float4 global loads before dependent scale/convert/store.
    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128;
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        qreg[u] = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + gq) * HD + d4 * 4);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128;
        const int a = i >> 5, d4 = i & 31;
        const uint32_t p0 = f2bf16x2(qreg[u].x * scale, qreg[u].y * scale);
        const uint32_t p1 = f2bf16x2(qreg[u].z * scale, qreg[u].w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) { O[nd][0] = 0.0f; O[nd][1] = 0.0f; O[nd][2] = 0.0f; O[nd][3] = 0.0f; }

    const int k_end = min(k_begin + eff_chunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            uint2 v2 = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                if constexpr (RING_BF16) {
                    const uint16_t* DF2_PDL_RESTRICT r16 = static_cast<const uint16_t*>(ring_v);
                    v2 = *reinterpret_cast<const uint2*>(r16 + off);
                } else {
                    const float* DF2_PDL_RESTRICT r32 = static_cast<const float*>(ring_v);
                    const float4 v = *reinterpret_cast<const float4*>(r32 + off);
                    v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
                }
            } else if (k < nkeys) {
                const float4 v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
            }
            reg[u] = v2;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const int d0 = d4 * 4;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (reg[u].x & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (reg[u].x >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (reg[u].y & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (reg[u].y >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring_v, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring_v, vblk);
        __syncthreads();

        // Stage 1: S = Q * K^T (32 x 32 over HD=128) via BF16 Tensor Cores (all 4 warps active!).
        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
        if (!(variant & 1)) {
#pragma unroll
            for (int d = 0; d < HD; d += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
            }
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        // Stage 2: Exact FP32 online softmax -> write Ps16[qi][t] as BF16.
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = f2bf16x2(pf[0], pf[1]);
            pdst[1] = f2bf16x2(pf[2], pf[3]);
            pdst[2] = f2bf16x2(pf[4], pf[5]);
            pdst[3] = f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Stage 3: Transpose-store V into kv_s.VT, prefetch next K, run O = O*corr + P * V via BF16 TC!
        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring_v, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        if (!(variant & 2)) {
            const int d_base = wk * 64;
#pragma unroll
            for (int t = 0; t < 32; t += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    const int d_row = d_base + nd * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                    df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_v; (void) vring_v; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) kv_heads; (void) groups_per_kv; (void) ring_slots; (void) window; (void) part_; (void) variant; (void) tag_; (void) epoch_ptr_;
    (void) causal;
#endif
}
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd);

__device__ __forceinline__ int attn_active_chunks(int s, int window) {
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int n = (nkeys + kDf2Chunk - 1) / kDf2Chunk;
    return n < kDf2MaxChunks ? n : kDf2MaxChunks;
}

template <bool DYN_CHUNK = false>
__global__ void attn_merge_kernel(const float* part_, const int32_t* anchor_pos_, int window, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    const int a = blockIdx.x;                      // qgroup * 32 + qi
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = DYN_CHUNK ? ((nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk) : kDf2Chunk;
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}

__global__ void attn_merge_batch_kernel(const float* __restrict__ part, const int32_t* __restrict__ anchor_pos_base, int window,
                                        int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x, s_idx = blockIdx.y;
    const int kvh = a >> 5, qi = a & 31, d = threadIdx.x;
    const int n_chunks = attn_active_chunks(anchor_pos_base[s_idx], window);
    const size_t part_stride = (size_t) kDf2MaxChunks * kDf2Kv * 32 * 130;
    const float* part_s = part + (size_t) s_idx * part_stride;
    float mc_arr[kDf2MaxChunks];
    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) {
        mc_arr[c] = part_s[(((size_t) c * kDf2Kv + kvh) * 32 + qi) * 130];
        M = fmaxf(M, mc_arr[c]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = mc_arr[c];
        if (mc == -INFINITY) continue;
        const float* p = part_s + (((size_t) c * kDf2Kv + kvh) * 32 + qi) * 130;
        const float w = __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    quant_block(L > 0.0f ? o / L : 0.0f, (kvh * kDf2Gqa + g) * (HD / 32) + (d >> 5), s_idx * kDf2Rows + row, 32 * HD, xq, xd);
}

// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
constexpr int kDf2MaxSegs = 16;
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[kDf2MaxSegs]; int n; };

// The matrix a warp's rows belong to.  Constant indices only: a loop over segs.s[si] makes the by-value parameter struct live in local memory (STACK 104 in the spill guard).
__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1  && row_g >= segs.s[1].row0)  sg = segs.s[1];
    if (segs.n > 2  && row_g >= segs.s[2].row0)  sg = segs.s[2];
    if (segs.n > 3  && row_g >= segs.s[3].row0)  sg = segs.s[3];
    if (segs.n > 4  && row_g >= segs.s[4].row0)  sg = segs.s[4];
    if (segs.n > 5  && row_g >= segs.s[5].row0)  sg = segs.s[5];
    if (segs.n > 6  && row_g >= segs.s[6].row0)  sg = segs.s[6];
    if (segs.n > 7  && row_g >= segs.s[7].row0)  sg = segs.s[7];
    if (segs.n > 8  && row_g >= segs.s[8].row0)  sg = segs.s[8];
    if (segs.n > 9  && row_g >= segs.s[9].row0)  sg = segs.s[9];
    if (segs.n > 10 && row_g >= segs.s[10].row0) sg = segs.s[10];
    if (segs.n > 11 && row_g >= segs.s[11].row0) sg = segs.s[11];
    if (segs.n > 12 && row_g >= segs.s[12].row0) sg = segs.s[12];
    if (segs.n > 13 && row_g >= segs.s[13].row0) sg = segs.s[13];
    if (segs.n > 14 && row_g >= segs.s[14].row0) sg = segs.s[14];
    if (segs.n > 15 && row_g >= segs.s[15].row0) sg = segs.s[15];
    return sg;
}

template <int WARPS, bool COMPUTE, int UNR = 2, int NCOLS = 8>
__global__ void __launch_bounds__(WARPS * 32) gemm8_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;   // first row of this warp's group, over all the launch's matrices
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* __restrict__ wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][NCOLS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        if constexpr (!COMPUTE) {   // bench only: the same loads, almost no arithmetic
            for (int r = 0; r < R; ++r) acc[r][0] += (float) (w[r].x ^ w[r].y ^ w[r].z ^ w[r].w) * dw[r];
        } else {
            float xs[NCOLS];
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

template <int WARPS>
void launch_gemm8_ncols(int rows, cudaStream_t st, const Df2Segs& segs, const int8_t* xqp, const float* xd, int n_in, int ncols) {
    const int grid = rows / (WARPS * 8);
    const int blk = WARPS * 32;
    switch (ncols) {
        case 1: gemm8_kernel<WARPS, true, 2, 1><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 1); break;
        case 2: gemm8_kernel<WARPS, true, 2, 2><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 2); break;
        case 3: gemm8_kernel<WARPS, true, 2, 3><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 3); break;
        case 4: gemm8_kernel<WARPS, true, 2, 4><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 4); break;
        case 5: gemm8_kernel<WARPS, true, 2, 5><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 5); break;
        case 6: gemm8_kernel<WARPS, true, 2, 6><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 6); break;
        case 7: gemm8_kernel<WARPS, true, 2, 7><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 7); break;
        case 8: gemm8_kernel<WARPS, true, 2, 8><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 8); break;
        default: gemm8_kernel<WARPS, true, 2, 16><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
    }
}

// The same GEMM with R rows a warp instead of 8 (R = 4, 2, 1): a group of 8 rows is shared by 8 / R warps, each reading only its rows' weights.  Every output keeps
// the arithmetic of gemm8_kernel (lane l's partial sums run over the same steps in the same order, the same shuffle tree), so the result is bitwise the same;
// what changes is the number of warps in flight: the small matrices (fc 2560 rows = 320 groups, the 640-row convolution kernels) fill only a third of the
// card with one warp per group, and a warp that waits for its 4 KB step per row stalls the group.
template <int WARPS, int R, int UNR, int MAX_COLS = 8, bool EXACT = false>
__global__ void __launch_bounds__(WARPS * 32) gemm_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* __restrict__ wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][MAX_COLS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) acc[r][c] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
    constexpr int kEffUnr = (WARPS == 1 && R == 1 && UNR > 2) ? 2 : UNR;
#else
    constexpr int kEffUnr = UNR;
#endif
#pragma unroll kEffUnr
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[MAX_COLS];
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) xs[c] = (EXACT || c < ncols) ? xd[(size_t) c * nb + st * 16 + (lane >> 1)] : 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) {
            if (!EXACT && c >= ncols) break;
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

template <int W, int R, int U>
static void launch_gemm_rows_ncols(int rows, cudaStream_t st, const Df2Segs& segs, const int8_t* xqp, const float* xd, int n_in, int ncols) {
    const unsigned grid = (rows / 8) * (8 / R) / W, blk = W * 32;
    switch (ncols) {
        case 1:  gemm_rows_kernel<W, R, U, 1,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 1); break;
        case 2:  gemm_rows_kernel<W, R, U, 2,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 2); break;
        case 3:  gemm_rows_kernel<W, R, U, 3,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 3); break;
        case 4:  gemm_rows_kernel<W, R, U, 4,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 4); break;
        case 5:  gemm_rows_kernel<W, R, U, 5,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 5); break;
        case 6:  gemm_rows_kernel<W, R, U, 6,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 6); break;
        case 7:  gemm_rows_kernel<W, R, U, 7,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 7); break;
        case 8:  gemm_rows_kernel<W, R, U, 8,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 8); break;
        case 16: gemm_rows_kernel<W, R, U, 16, true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 16); break;
        default: gemm_rows_kernel<W, R, U, 16, false><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
    }
}

// ---- Q4_0 variant of the same GEMM (opt-in drafter pack, dtype "q4_0"; a weight is 4 bits, the activations stay int8)
//
// Same tiling as the Q8 plane: a group of 8 rows is a unit and a step is 512 values of the reduction axis.  A row's 512 values are 256 bytes in the
// step (2 KB for the group), lane = block * 2 + half takes 8 bytes = 16 values as two words.  Word 0 holds values 0-3 in its four low nibbles and
// 4-7 in its four high nibbles, word 1 holds 8-11 and 12-15, so (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F) are the int8 words dp4a wants, as
// unsigned q = 0..15 (value = (q - 8) * d, ggml Q4_0).  sum((q - 8) x) = sum(q x) - 8 sum(x): the sum of the lane's 16 activations is one more dp4a
// per word and column, shared by the 8 rows.  The fp16 block scales follow the nibble plane (n_out * n_in / 2 bytes) in the Q8 plane's order.
template <int WARPS, int UNR = 2, int MAX_COLS = 8>
__global__ void __launch_bounds__(WARPS * 32) gemm4_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][MAX_COLS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];   // 8 rows x 32 lanes x 8 bytes = 2 KB a step
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[MAX_COLS];
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) xs[c] = (c < ncols) ? xd[(size_t) c * nb + st * 16 + (lane >> 1)] : 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) {
            if (c >= ncols) break;
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// The Q4_0 GEMM with R rows a warp (R = 4, 2, 1) instead of 8, as gemm_rows_kernel is to gemm8_kernel: a group of 8 rows is shared by 8 / R warps, each reading only its
// rows' nibbles and scales; every output keeps the arithmetic of gemm4_kernel (same steps in the same order per lane, the same xsum and shuffle tree), so the result is bitwise
// the same.  The activations' per-column sum is recomputed by each of the group's warps (4 dp4a a column and step).
template <int WARPS, int R, int UNR, int MAX_COLS = 8, bool EXACT = false>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][MAX_COLS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[MAX_COLS];
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) xs[c] = (EXACT || c < ncols) ? xd[(size_t) c * nb + st * 16 + (lane >> 1)] : 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) {
            if (!EXACT && c >= ncols) break;
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// Clean-room MIT sm_80+ INT8 Tensor Core DFlash2 GEMM (Ampere RTX 3090 + Blackwell RTX 5090 / PRO 5000).
// Uses PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 matching DFlash2's exact ncols <= 8 shape:
// each 128-thread CTA owns 16 output rows (two 8-row tiled groups), stages the 512-K activation step in smem (4.5 KB),
// and splits the 16 K-blocks across 4 warps with 16-byte coalesced uint4 loads on Q4_0 weights (exact signed q - 8,
// zero xsum overhead, zero weight smem, zero spills).
#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact bit-parallel conversion of four 4-bit unsigned nibbles q in [0..15] (in bytes 0..3) to signed int8 (q - 8) in [-8..7].
__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}
#endif

template <bool Q4>
__global__ void __launch_bounds__(128) gemm_tc_kernel(Df2Segs segs, const int8_t* xq_,
                                                      const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][512];   // 4,096 B
    __shared__ float s_xd[8][16];                 //   512 B
    __shared__ float s_out[4][16][8];             // 2,048 B (total 6,656 B -> max occupancy)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* DF2_PDL_RESTRICT xq4 = reinterpret_cast<const int4*>(xq);

    pdl_wait();
    for (int st = 0; st < steps; ++st) {
        // Cooperatively stage 512 int8 activations + 16 scales for all ncols <= 8 columns (16-byte coalesced).
        const int tot_i4 = ncols * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4;
            const int bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint4 r1 = *reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = *reinterpret_cast<const uint32_t*>(p0 + tig * 4);
                a2 = *reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4);
                a1 = *reinterpret_cast<const uint32_t*>(p1 + tig * 4);
                a3 = *reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4);
            }
            const float dw0 = __half2float(base_d0[(size_t) st * 128 + g * 16 + bi]);
            const float dw1 = __half2float(base_d1[(size_t) st * 128 + g * 16 + bi]);
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    pdl_trigger();
    const int r = tid >> 3;
    const int c = tid & 7;
    if (c < ncols) {
        const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        sg.y[(size_t) c * sg.n_out + row0 + r] = sum;
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// Clean-room MIT sm_80+ batched INT8 Tensor Core DFlash2 GEMM for arbitrary ncols (prefill context updates):
// each 128-thread CTA owns 16 output rows x up to 64 columns, reading weights ONCE per 64 tokens (8x fewer weight loads!).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_tc_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                            const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[64][128];  // 8,192 B (64 cols x 4 blocks of 32)
    __shared__ float s_xd[64][4];                 // 1,024 B
    __shared__ float s_out[4][16][8];             // 2,048 B (total 11.2 KB)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * 64;
    const int nc = min(64, ncols - c_base);
    if (nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3;
                const int k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    __ldg(xq4 + (size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4);
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2;
                const int bi4 = i & 3;
                s_xd[c][bi4] = __ldg(xd + (size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4);
            }
            __syncthreads();

            const int bi = s * 4 + warp;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(__ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(__ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                if (c0 + t0 < nc) {
                    const float dx0 = s_xd[c0 + t0][warp];
                    acc[ct][0] = fmaf(dw0 * dx0, (float) d[0], acc[ct][0]);
                    acc[ct][2] = fmaf(dw1 * dx0, (float) d[2], acc[ct][2]);
                }
                if (c0 + t1 < nc) {
                    const float dx1 = s_xd[c0 + t1][warp];
                    acc[ct][1] = fmaf(dw0 * dx1, (float) d[1], acc[ct][1]);
                    acc[ct][3] = fmaf(dw1 * dx1, (float) d[3], acc[ct][3]);
                }
            }
            __syncthreads();
        }
    }

    const int r = tid >> 3;
    const int c = tid & 7;
    for (int ct = 0; ct < 8; ++ct) {
        const int c0 = ct * 8;
        if (c0 >= nc) break;
        s_out[warp][g][t0] = acc[ct][0];
        s_out[warp][g][t1] = acc[ct][1];
        s_out[warp][8 + g][t0] = acc[ct][2];
        s_out[warp][8 + g][t1] = acc[ct][3];
        __syncthreads();
        if (c0 + c < nc) {
            const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
            sg.y[(size_t) (c_base + c0 + c) * sg.n_out + row0 + r] = sum;
        }
        __syncthreads();
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

template <int W, int R, int U>
static void launch_gemm4_rows_ncols(int rows, cudaStream_t st, const Df2Segs& segs, const int8_t* xqp, const float* xd, int n_in, int ncols) {
    const unsigned grid = (rows / 8) * (8 / R) / W, blk = W * 32;
    switch (ncols) {
        case 1:  gemm4_rows_kernel<W, R, U, 1,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 1); break;
        case 2:  gemm4_rows_kernel<W, R, U, 2,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 2); break;
        case 3:  gemm4_rows_kernel<W, R, U, 3,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 3); break;
        case 4:  gemm4_rows_kernel<W, R, U, 4,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 4); break;
        case 5:  gemm4_rows_kernel<W, R, U, 5,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 5); break;
        case 6:  gemm4_rows_kernel<W, R, U, 6,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 6); break;
        case 7:  gemm4_rows_kernel<W, R, U, 7,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 7); break;
        case 8:  gemm4_rows_kernel<W, R, U, 8,  true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 8); break;
        case 16: gemm4_rows_kernel<W, R, U, 16, true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 16); break;
        default: gemm4_rows_kernel<W, R, U, 16, false><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
    }
}

// quantize one 32-block of one row to the planar activation layout (a warp: lane = element)
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// rows [ncols][K] -> planar; grid (ceil(K / 32 / 8), ncols), 256 threads (a warp per block)
__global__ void quant_rows_kernel(const float* x_, int K, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    pdl_wait();
    const float v = x[(size_t) col * K + blk * 32 + lane];
    pdl_trigger();
    quant_block(v, blk, col, K, xq_, xd_);
}

// RMS norm of row `col` (N values) then the planar quantization of the normalized values; also writes them when xn != null.  One block of 256 per row.
__global__ void rms_quant_kernel(const float* h_, const float* gamma, float* xn_, int N, float eps,
                                 int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    pdl_wait();
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    pdl_trigger();
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N, xq_, xd_);
    }
}

// conv (as conv_kernel, no residual) then the planar quantization: grid (ceil(H / 32 / 8), rows), 256 threads
__global__ void conv_quant_kernel(const float* x_, const float* dyn_, int dyn_stride, const float* base, int H, int group,
                                  int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    const float b0 = base[c];
    const float b1 = ((b & 7) > 0) ? base[H + c] : 0.0f;
    pdl_wait();
    float acc = (b0 + dyn[(size_t) b * dyn_stride + c / group]) * x[(size_t) b * H + c];
    if ((b & 7) > 0) {
        const float k1 = b1 + dyn[(size_t) b * dyn_stride + groups + c / group];
        acc = fmaf(k1, x[(size_t) (b - 1) * H + c], acc);
    }
    pdl_trigger();
    quant_block(acc, blk, b, H, xq_, xd_);
}

struct Df2Q81Block {
    half2 ds;
    int8_t qs[32];
};

// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization.
// Optionally also emits Q8_1 (xq_q81) and interleaved Q8_1 (bm/pm/dl) for rows [row0_q81, row0_q81 + nrows_q81).
// One block of 1024 threads per row: a warp owns whole 32-blocks (80 of them for 2560), so the quantization needs no exchange.
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* x_, const float* dyn_, int dyn_stride, const float* base,
                                                              float* h_, const float* gamma, float* xn_, int H, int group,
                                                              float eps, int8_t* xq_, float* xd_,
                                                              Df2Q81Block* __restrict__ xq_q81, int* __restrict__ bm, int* __restrict__ pm,
                                                              float* __restrict__ dl, int cp, int row0_q81, int nrows_q81) {
#pragma clang fp contract(off)
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32;
    const bool emit_q81 = xq_q81 != nullptr && b >= row0_q81 && b < row0_q81 + nrows_q81;
    const int col_q81 = b - row0_q81;
    __shared__ float red[32];
    pdl_wait();
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if ((b & 7) - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            quant_block(y, blk, b, H, xq_, xd_);
            if (emit_q81) {
                float amax = fabsf(y), sum = y;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(y, d, amax);
                const size_t q8_idx = (size_t) col_q81 * nb + blk;
                xq_q81[q8_idx].qs[lane] = q;
                const auto ds = q8_1_ds(d, sum);
                if (lane == 0) xq_q81[q8_idx].ds = ds;
                if (bm != nullptr) {
                    unsigned vq = unsigned(uint8_t(q)) << (8 * (lane & 3));
                    vq |= __shfl_xor_sync(0xffffffffu, vq, 1);
                    vq |= __shfl_xor_sync(0xffffffffu, vq, 2);
                    const int pp = lane >> 2;
                    if ((lane & 3) == 0) {
                        bm[(std::size_t(blk) * 8 + pp) * cp + col_q81] = int(vq);
                        pm[(std::size_t(pp) * nb + blk) * cp + col_q81] = int(vq);
                    }
                    if (lane == 0) dl[std::size_t(blk) * cp + col_q81] = __low2float(ds);
                }
            }
        }
    }
}

// q and k of the block: per (row, head) RMS norm and rope; blockIdx.y < q_heads is a q head (-> qo, row-major rows), the rest k heads (-> ko)
__global__ void norm_rope_qk_kernel(const float* q_, const float* k_, const float* gq, const float* gk,
                                    const float* table_, float* qo_, float* ko_, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* DF2_PDL_RESTRICT in = isq ? q_ : k_;
    const float* __restrict__ gamma = isq ? gq : gk;
    const float* DF2_PDL_RESTRICT table = table_;
    float* DF2_PDL_RESTRICT out = isq ? qo_ : ko_;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gamma[d];
    pdl_wait();
    const float x = in[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    pdl_trigger();
    out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

// the context update's ring write: K norm + rope of (row, head) and the V copy, both into the head-major ring slot pos % slots
template <typename RingT>
__global__ void kv_ring_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                               const float* table_, RingT* kring_, RingT* vring_, int slots, int heads, float eps,
                               int64_t* tag_, const int32_t* epoch_ptr_) {
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    RingT* DF2_PDL_RESTRICT kring = kring_;
    RingT* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    pdl_trigger();
    store_ring_elem(kring, at, d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    store_ring_elem(vring, at, vin[((size_t) r * heads + h) * HD + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

// BF16 KV ring write: bit-exact round-to-nearest-even bf16 matching attn_part_tc_kernel's conversion, halving KV ring traffic.
__global__ void kv_ring_bf16_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                                    const float* table_, uint16_t* kring_, uint16_t* vring_, int slots, int heads, float eps,
                                    int64_t* tag_, const int32_t* epoch_ptr_) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    uint16_t* DF2_PDL_RESTRICT kring = kring_;
    uint16_t* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&vu, &vb, 2);
    pdl_trigger();
    kring[at] = ku;
    vring[at] = vu;
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) kin_; (void) vin_; (void) gk; (void) pos_; (void) table_; (void) kring_; (void) vring_;
    (void) slots; (void) heads; (void) eps; (void) tag_; (void) epoch_ptr_;
#endif
}

template <typename RingT>
__global__ void kv_ring_batch_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk,
                                     const int32_t* __restrict__ pos, const float* __restrict__ table, Df2BatchKvRing bkv,
                                     int slots, int heads, float eps, const int32_t* __restrict__ epoch_base) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int s_idx = bkv.row_slot[r];
    RingT* kring = static_cast<RingT*>(bkv.kring[s_idx]);
    RingT* vring = static_cast<RingT*>(bkv.vring[s_idx]);
    int64_t* tag = bkv.tag[s_idx];
    const int32_t* epoch_ptr = epoch_base + s_idx;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    store_ring_elem(kring, at, d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    store_ring_elem(vring, at, vin[((size_t) r * heads + h) * HD + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

template <typename RingT>
__global__ void kv_ring_batch_precomp_kernel(const float* __restrict__ kin, const float* __restrict__ vin, size_t layer_stride,
                                             const int32_t* __restrict__ pos_dev, const float* __restrict__ table,
                                             Df2BatchKvRingPrecomp bkv, const int32_t* __restrict__ slot_info,
                                             const int32_t* __restrict__ epoch_base, int n_items, int n_layers,
                                             int slots, int heads, float eps, const double* __restrict__ rope_inv,
                                             const int32_t* __restrict__ blk_pos, float* __restrict__ blk_table, int total_B) {
    const int z = (int) blockIdx.z;
    if (z >= n_items * n_layers) {
        const int r = (int) (blockIdx.x * gridDim.y + blockIdx.y);
        const int i = (int) threadIdx.x;
        if (r < total_B && i < 64 && rope_inv != nullptr && blk_pos != nullptr && blk_table != nullptr) {
            double ang = (double) blk_pos[r] * rope_inv[i];
            const double two_pi = 6.283185307179586476925286766559;
            ang -= two_pi * rint(ang / two_pi);
            float s, c;
            sincosf((float) ang, &s, &c);
            float* row = blk_table + (size_t) r * 128;
            row[i] = c;
            row[64 + i] = s;
        }
        return;
    }
    const int r_local = (int) blockIdx.x, h = (int) blockIdx.y, d = (int) threadIdx.x;
    const int l = z / n_items, idx = z % n_items;
    const int c0 = slot_info[idx * 4 + 1];
    const int m  = slot_info[idx * 4 + 2];
    if (r_local >= m) return;
    const int r = c0 + r_local;
    RingT* kring = static_cast<RingT*>(bkv.kring[idx][l]);
    RingT* vring = static_cast<RingT*>(bkv.vring[idx][l]);
    const float* gk = bkv.gk[l];
    int64_t* tag = bkv.tag[idx];
    const int32_t* epoch_ptr = epoch_base + idx;
    const float* kin_l = kin + (size_t) l * layer_stride;
    const float* vin_l = vin + (size_t) l * layer_stride;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin_l[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos_dev[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    store_ring_elem(kring, at, d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    store_ring_elem(vring, at, vin_l[((size_t) r * heads + h) * HD + d]);
    if (l == 0 && tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos_dev[r];
}

// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / 8), rows), 256 threads
__global__ void swiglu_quant_kernel(const float* gate_, const float* up_, int I, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT gate = gate_;
    const float* DF2_PDL_RESTRICT up = up_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    pdl_wait();
    const float g = gate[i];
    const float v = g / (1.0f + __expf(-g)) * up[i];
    pdl_trigger();
    quant_block(v, blk, b, I, xq_, xd_);
}

// GGUF Q8_0 blocks (34 bytes: fp16 d, 32 int8) of a [n_out][n_in] matrix -> the tiled qs plane (n_out * n_in bytes) and the tiled d plane; one thread per block
__global__ void q8_tile_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

// ggml Q4_0 blocks (18 bytes: fp16 d, 16 bytes with value i in the low nibble of byte i and value i + 16 in the high nibble) of a [n_out][n_in] matrix -> the
// nibble plane (n_out * n_in / 2 bytes, the layout above) and the tiled d plane; one thread per block
__global__ void q4_tile_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    for (int half = 0; half < 2; ++half) {   // values half * 16 .. +15 of the block
        uint32_t wd[2];
        for (int w = 0; w < 2; ++w) {   // word w holds values w * 8 .. w * 8 + 7 of the half: byte p = (value w*8+p, value w*8+4+p) as (low, high) nibble
            uint32_t v = 0;
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[w] = v;
        }
        uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
        *reinterpret_cast<uint2*>(o) = make_uint2(wd[0], wd[1]);
    }
}

// ---- top-16
constexpr int TK_CHUNK_MAX = 4096;
constexpr int TK_PER_THR = TK_CHUNK_MAX / 256;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

template <int MAX_PER_THR>
__global__ void __launch_bounds__(256) topk_part_kernel(const float* logits_, int n, float* cval_, int32_t* cidx_) {
    const float* DF2_PDL_RESTRICT logits = logits_;
    float* DF2_PDL_RESTRICT cval = cval_;
    int32_t* DF2_PDL_RESTRICT cidx = cidx_;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    pdl_wait();
    float rv[MAX_PER_THR];
#pragma unroll
    for (int j = 0; j < MAX_PER_THR; ++j) {
        const int i = tid + j * 256;
        rv[j] = (i < cs && c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < MAX_PER_THR; ++j) {
        const int i = tid + j * 256;
        if (i < cs && better(rv[j], i, bv, bi)) { bv = rv[j]; bi = i; }
    }
    {
        float r_bv = bv;
        int r_bi = bi;
        df2_topk_step<16>(r_bv, r_bi);
        df2_topk_step<8>(r_bv, r_bi);
        df2_topk_step<4>(r_bv, r_bi);
        df2_topk_step<2>(r_bv, r_bi);
        df2_topk_step<1>(r_bv, r_bi);
        if ((tid & 31) == 0) { wv[warp] = r_bv; wi[warp] = r_bi; }
    }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        if (k == kDf2TopK - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            win = v == -INFINITY ? -1 : ix;
        }
        __syncthreads();
        const int w_ix = win;
        if (w_ix >= 0 && ((w_ix & 255) >> 5) == warp) {
            if ((w_ix & 255) == tid) {
                const int w_j = w_ix >> 8;
#pragma unroll
                for (int j = 0; j < MAX_PER_THR; ++j)
                    if (j == w_j) rv[j] = -INFINITY;
                bv = -INFINITY;
                bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < MAX_PER_THR; ++j) {
                    const int i = tid + j * 256;
                    if (i < cs && better(rv[j], i, bv, bi)) { bv = rv[j]; bi = i; }
                }
            }
            float r_bv = bv;
            int r_bi = bi;
            df2_topk_step<16>(r_bv, r_bi);
            df2_topk_step<8>(r_bv, r_bi);
            df2_topk_step<4>(r_bv, r_bi);
            df2_topk_step<2>(r_bv, r_bi);
            df2_topk_step<1>(r_bv, r_bi);
            if ((tid & 31) == 0) { wv[warp] = r_bv; wi[warp] = r_bi; }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk_merge_kernel(const float* cval_, const int32_t* cidx_, const int32_t* idx_map,
                                                         float* val_, int32_t* tok_) {
    const float* DF2_PDL_RESTRICT cval = cval_;
    const int32_t* DF2_PDL_RESTRICT cidx = cidx_;
    float* DF2_PDL_RESTRICT val = val_;
    int32_t* DF2_PDL_RESTRICT tok = tok_;
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    constexpr int TM_PER_THR = NC / 256;
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int win_p;
    const int row = blockIdx.x, tid = threadIdx.x;
    pdl_wait();
    const int warp = tid >> 5;
    float rv[TM_PER_THR];
    int ri[TM_PER_THR];
#pragma unroll
    for (int j = 0; j < TM_PER_THR; ++j) {
        const int i = tid + j * 256;
        rv[j] = cval[(size_t) row * NC + i];
        ri[j] = cidx[(size_t) row * NC + i];
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff, bp = -1;
#pragma unroll
    for (int j = 0; j < TM_PER_THR; ++j) {
        const int i = tid + j * 256;
        if (ri[j] >= 0 && better(rv[j], ri[j], bv, bi)) { bv = rv[j]; bi = ri[j]; bp = i; }
    }
    {
        float r_bv = bv;
        int r_bi = bi, r_bp = bp;
        df2_topk_step3<16>(r_bv, r_bi, r_bp);
        df2_topk_step3<8>(r_bv, r_bi, r_bp);
        df2_topk_step3<4>(r_bv, r_bi, r_bp);
        df2_topk_step3<2>(r_bv, r_bi, r_bp);
        df2_topk_step3<1>(r_bv, r_bi, r_bp);
        if ((tid & 31) == 0) { wv[warp] = r_bv; wi[warp] = r_bi; wp[warp] = r_bp; }
    }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        if (k == kDf2TopK - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            win_p = p;
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
        const int p = win_p;
        if (p >= 0 && ((p & 255) >> 5) == warp) {
            if ((p & 255) == tid) {
                const int p_j = p >> 8;
#pragma unroll
                for (int j = 0; j < TM_PER_THR; ++j)
                    if (j == p_j) ri[j] = -1;
                bv = -INFINITY;
                bi = 0x7fffffff;
                bp = -1;
#pragma unroll
                for (int j = 0; j < TM_PER_THR; ++j) {
                    const int i = tid + j * 256;
                    if (ri[j] >= 0 && better(rv[j], ri[j], bv, bi)) { bv = rv[j]; bi = ri[j]; bp = i; }
                }
            }
            float r_bv = bv;
            int r_bi = bi, r_bp = bp;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, r_bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, r_bi, o);
                const int op = __shfl_xor_sync(0xffffffffu, r_bp, o);
                if (better(ov, oi, r_bv, r_bi)) { r_bv = ov; r_bi = oi; r_bp = op; }
            }
            if ((tid & 31) == 0) { wv[warp] = r_bv; wi[warp] = r_bi; wp[warp] = r_bp; }
        }
        __syncthreads();
    }
}

// The same top-16 with no serial loop.  The order (value desc, key asc) is total, so the 16th best of the 256 threads' own bests is a bound no
// better than the block's 16th best: only the values at or above it can be in the top 16, and each one's place is the count of those better than it.
// A value above the bound belongs to one of the 15 threads whose best beats it, so there are at most 15 * PER + 1 of them.
constexpr int TK_CAND = 256;
struct TopRankSmem {
    unsigned long long wk[8][kDf2TopK];   // each warp's 16 best thread bests, best first
    unsigned long long ck[TK_CAND];
    float cv[TK_CAND];
    unsigned long long bound;
    int cnt;
};

// (value, key) as one number that orders like better(): the value's bits made monotone (-0 as +0, since better() has them equal), then the key
// reversed.  0 is below every value that is not -inf or NaN.
__device__ __forceinline__ unsigned long long top_key(float v, int k) {
    uint32_t b = v == 0.0f ? 0u : __float_as_uint(v);
    b ^= (b & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return ((unsigned long long) b << 32) | (uint32_t) (0x7fffffff - k);
}

// rv/ri: the thread's PER values and keys (ri < 0: none; a value with a key is never -inf or NaN).  Gathers the candidates into s.cv/s.ck; returns their count.
template <int PER>
__device__ __forceinline__ int top16_candidates(const float (&rv)[PER], const int (&ri)[PER], TopRankSmem& s) {
    static_assert((kDf2TopK - 1) * PER + 1 <= TK_CAND, "top16_candidates: the candidates must fit");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned long long mk = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j)
        if (ri[j] >= 0) {
            const unsigned long long k = top_key(rv[j], ri[j]);
            mk = k > mk ? k : mk;
        }
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {   // the warp's 32 thread bests, sorted best first (bitonic)
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, mk, j);
            mk = (((lane & j) == 0) == ((lane & k) == 0)) == (o > mk) ? o : mk;   // the lower lane of a pair keeps the larger in a descending run
        }
    }
    if (lane < kDf2TopK) s.wk[warp][lane] = mk;
    if (tid == 0) { s.bound = 0; s.cnt = 0; }
    __syncthreads();
    if (tid < 8 * kDf2TopK) {   // the 16th best of all 256 thread bests is in some warp's 16: its place = its place in its warp + the better ones in the others
        const int w = tid >> 4, p = tid & 15;
        const unsigned long long me = s.wk[w][p];
        if (me != 0) {
            int place = p;
            for (int w2 = 0; w2 < 8; ++w2) {
                if (w2 == w) continue;
                int lo = 0, hi = kDf2TopK;   // the count of s.wk[w2][*] > me (they are sorted best first)
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (s.wk[w2][mid] > me) lo = mid + 1; else hi = mid;
                }
                place += lo;
            }
            if (place == kDf2TopK - 1) s.bound = me;   // fewer than 16 thread bests: bound 0, every value is a candidate
        }
    }
    __syncthreads();
    const unsigned long long bound = s.bound;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (ri[j] >= 0) {
            const unsigned long long k = top_key(rv[j], ri[j]);
            if (k >= bound) {
                const int p = atomicAdd(&s.cnt, 1);
                s.ck[p] = k;
                s.cv[p] = rv[j];
            }
        }
    }
    __syncthreads();
    return s.cnt;
}

// the place of candidate p among the c (0 = best)
__device__ __forceinline__ int top16_place(const TopRankSmem& s, int c, int p) {
    const unsigned long long k = s.ck[p];
    int r = 0;
    for (int q = 0; q < c; ++q) r += s.ck[q] > k;
    return r;
}

__device__ __forceinline__ int top_key_index(unsigned long long k) { return 0x7fffffff - (int) (uint32_t) k; }
template <int MAX_PER_THR>
__global__ void __launch_bounds__(256) topk_part_rank_kernel(const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ TopRankSmem s;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    float rv[MAX_PER_THR];
    int ri[MAX_PER_THR];
#pragma unroll
    for (int j = 0; j < MAX_PER_THR; ++j) {
        const int i = tid + j * 256;
        const bool in = i < cs && c0 + i < c1;
        rv[j] = in ? logits[(size_t) row * n + c0 + i] : -INFINITY;
        ri[j] = in && rv[j] > -INFINITY ? i : -1;   // the serial loop never picks -inf (it ends the list) or NaN
    }
    const int c = top16_candidates<MAX_PER_THR>(rv, ri, s);
    const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK;
    if (tid < c) {
        const int r = top16_place(s, c, tid);
        if (r < kDf2TopK) { cval[o + r] = s.cv[tid]; cidx[o + r] = c0 + top_key_index(s.ck[tid]); }
    } else if (tid < kDf2TopK) {
        cval[o + tid] = -INFINITY;
        cidx[o + tid] = -1;
    }
}

__global__ void __launch_bounds__(256) topk_merge_rank_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                                              float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    constexpr int PER = NC / 256;
    __shared__ TopRankSmem s;
    const int row = blockIdx.x, tid = threadIdx.x;
    float rv[PER];
    int ri[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        rv[j] = cval[(size_t) row * NC + tid + j * 256];
        ri[j] = cidx[(size_t) row * NC + tid + j * 256];
    }
    const int c = top16_candidates<PER>(rv, ri, s);
    if (tid < c) {
        const int r = top16_place(s, c, tid);
        if (r < kDf2TopK) {
            const int ix = top_key_index(s.ck[tid]);
            val[row * kDf2TopK + r] = s.cv[tid];
            tok[row * kDf2TopK + r] = idx_map ? idx_map[ix] : ix;
        }
    } else if (tid < kDf2TopK) {
        val[row * kDf2TopK + tid] = -INFINITY;
        tok[row * kDf2TopK + tid] = 0;
    }
}

// one value / eight values of a ggml Q4_0 row of 256 (8 blocks of 18 bytes: fp16 d, then 16 bytes with value i in the low nibble of byte i and value i + 16 in the high one)
__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

// ---- the selector's walk: one block of 256 threads per slot (BEAM = 4 Viterbi log-prob beam search; BEAM = 1 greedy)
template <bool Q4>
__device__ void select_eval_step(const float* __restrict__ hp_row, const float* __restrict__ unary_row, const int32_t* __restrict__ tok_row,
                                 const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank,
                                 int ptok, float* __restrict__ vp, float* __restrict__ sc) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) ptok * (rank / 32 * 18), tid) * hp_row[tid];
    else vp[tid] = bf16f(pred_cb[(size_t) ptok * rank + tid]) * hp_row[tid];
    __syncthreads();
    float v_loc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v_loc[e] = vp[lane * 8 + e];
    for (int j = w * 2; j < w * 2 + 2; ++j) {
        const int t = tok_row[j];
        float acc = 0.0f;
        if (Q4) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), v_loc[e], acc);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), v_loc[e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), v_loc[e * 2 + 1], acc);
            }
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) sc[j] = unary_row[j] + acc;
    }
    __syncthreads();
}

// Every predecessor the walk can reach is the anchor (row 0) or one of row i - 1's 16 candidates, so the scores of all the walk's steps form a table
// T[i][jp][j] (row 0: jp = 0 only) that does not depend on the walk's choices.  One block per (jp, i) fills a row of it with select_eval_step, the very
// arithmetic of the walk's own step, so a walk that reads T picks the same tokens with the same probabilities, bitwise; the 16-25 dependent codebook
// steps of the one-block walk become one parallel launch.
template <bool Q4>
__global__ void __launch_bounds__(256) select_table_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                                                           const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank,
                                                           const int32_t* __restrict__ anchor_tok, float* __restrict__ table) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    const int jp = blockIdx.x, i = blockIdx.y;
    if (i == 0 && jp > 0) return;
    const int ptok = i == 0 ? *anchor_tok : tok[(i - 1) * kDf2TopK + jp];
    select_eval_step<Q4>(hp + (size_t) i * rank, unary + i * kDf2TopK, tok + i * kDf2TopK, pred_cb, succ_cb, rank, ptok, vp, sc);
    if (threadIdx.x < kDf2TopK) table[((size_t) i * kDf2TopK + jp) * kDf2TopK + threadIdx.x] = sc[threadIdx.x];
}

// TABLE: the step's scores come from select_table_kernel's T (indexed by the predecessor's candidate slot) instead of select_eval_step
template <bool Q4, int BEAM, bool TABLE = false>
__device__ void select_slot_walk(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                                 const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                                 int prev0, int32_t* __restrict__ out_tok, float* __restrict__ out_prob, const float* __restrict__ table = nullptr) {
    if (rows <= 0) return;
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    __shared__ float tab_s[TABLE ? kDf2Rows * kDf2TopK * kDf2TopK : 1];   // the whole table and the candidates up front: the walk's steps then wait on no memory
    __shared__ int32_t tok_s[TABLE ? kDf2Rows * kDf2TopK : 1];
    if constexpr (TABLE) {
        for (int k = tid; k < rows * kDf2TopK * kDf2TopK; k += blockDim.x) tab_s[k] = table[k];
        for (int k = tid; k < rows * kDf2TopK; k += blockDim.x) tok_s[k] = tok[k];
        __syncthreads();
        tok = tok_s;
    }
    if constexpr (BEAM <= 1) {
        __shared__ int prev, prev_j;
        if (tid == 0) { prev = prev0; prev_j = 0; }
        __syncthreads();
        for (int i = 0; i < rows; ++i) {
            if constexpr (TABLE) {
                if (tid < kDf2TopK) sc[tid] = tab_s[(i * kDf2TopK + prev_j) * kDf2TopK + tid];
                __syncthreads();
            } else
                select_eval_step<Q4>(hp + (size_t) i * rank, unary + i * kDf2TopK, tok + i * kDf2TopK, pred_cb, succ_cb, rank, prev, vp, sc);
            if (w == 0) {
                const float sj = (lane < kDf2TopK) ? sc[lane] : -INFINITY;
                float bv = sj;
                int bj = lane;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const float obv = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int obj = __shfl_xor_sync(0xffffffffu, bj, o);
                    if (obv > bv || (obv == bv && obj < bj)) {
                        bv = obv;
                        bj = obj;
                    }
                }
                bv = __shfl_sync(0xffffffffu, bv, 0);
                bj = __shfl_sync(0xffffffffu, bj, 0);
                const float ej = (lane < kDf2TopK) ? __expf(sj - bv) : 0.0f;
                float z = 0.0f;
#pragma unroll
                for (int j = 0; j < kDf2TopK; ++j) z += __shfl_sync(0xffffffffu, ej, j);
                if (lane == 0) {
                    const int32_t picked = tok[i * kDf2TopK + bj];
                    out_prob[i] = 1.0f / z;
                    prev = picked;
                    prev_j = bj;
                    if (i + 1 == rows) __threadfence_system();
                    out_tok[i] = picked;
                }
            }
            __syncthreads();
        }
        return;
    }
    __shared__ int32_t beam_tok[BEAM];
    __shared__ float beam_score[BEAM];
    __shared__ int32_t beam_path[BEAM][kDf2Rows];
    __shared__ float beam_prob[BEAM][kDf2Rows];
    __shared__ float cand_logp[BEAM * kDf2TopK];
    __shared__ float cand_prob[BEAM * kDf2TopK];
    __shared__ int32_t next_tok[BEAM];
    __shared__ float next_score[BEAM];
    __shared__ int32_t next_path[BEAM][kDf2Rows];
    __shared__ float next_prob[BEAM][kDf2Rows];
    for (int i = 0; i < rows; ++i) {
        const int n_prev = (i == 0) ? 1 : BEAM;
        for (int b = 0; b < n_prev; ++b) {
            const int ptok = (i == 0) ? prev0 : beam_tok[b];
            select_eval_step<Q4>(hp + (size_t) i * rank, unary + i * kDf2TopK, tok + i * kDf2TopK, pred_cb, succ_cb, rank, ptok, vp, sc);
            if (w == 0) {
                const float sj = (lane < kDf2TopK) ? sc[lane] : -INFINITY;
                float bv = sj;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, o));
                bv = __shfl_sync(0xffffffffu, bv, 0);
                const float ej = (lane < kDf2TopK) ? __expf(sj - bv) : 0.0f;
                float z = 0.0f;
#pragma unroll
                for (int j = 0; j < kDf2TopK; ++j) z += __shfl_sync(0xffffffffu, ej, j);
                if (lane < kDf2TopK) {
                    const float base = (i == 0) ? 0.0f : beam_score[b];
                    const float p = ej / z;
                    cand_logp[b * kDf2TopK + lane] = base + ((sj - bv) - logf(z));
                    cand_prob[b * kDf2TopK + lane] = p;
                }
            }
            __syncthreads();
        }
        if (w == 0) {
            // Viterbi deduplication per candidate token j = 0..kDf2TopK-1 (Markov-1 state depends only on tok[i][j])
            float v_logp = -INFINITY;
            float v_p = 0.0f;
            int v_b = 0;
            if (lane < kDf2TopK) {
                for (int b = 0; b < n_prev; ++b) {
                    const float lp = cand_logp[b * kDf2TopK + lane];
                    if (lp > v_logp) {
                        v_logp = lp;
                        v_b = b;
                        v_p = cand_prob[b * kDf2TopK + lane];
                    }
                }
            }
            for (int k = 0; k < BEAM; ++k) {
                float bv = v_logp;
                int bj = lane;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const float obv = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int obj = __shfl_xor_sync(0xffffffffu, bj, o);
                    if (obv > bv || (obv == bv && obj < bj)) {
                        bv = obv;
                        bj = obj;
                    }
                }
                const int win_j = __shfl_sync(0xffffffffu, bj, 0);
                if (lane == win_j) {
                    const int32_t t = tok[i * kDf2TopK + win_j];
                    next_tok[k] = t;
                    next_score[k] = v_logp;
                    for (int r = 0; r < i; ++r) {
                        next_path[k][r] = beam_path[v_b][r];
                        next_prob[k][r] = beam_prob[v_b][r];
                    }
                    next_path[k][i] = t;
                    next_prob[k][i] = v_p;
                    v_logp = -INFINITY;
                }
            }
        }
        __syncthreads();
        if (tid < BEAM) {
            beam_tok[tid] = next_tok[tid];
            beam_score[tid] = next_score[tid];
            for (int r = 0; r <= i; ++r) {
                beam_path[tid][r] = next_path[tid][r];
                beam_prob[tid][r] = next_prob[tid][r];
            }
        }
        __syncthreads();
    }
    if (tid < rows) {
        out_prob[tid] = beam_prob[0][tid];
        if (tid + 1 < rows) out_tok[tid] = beam_path[0][tid];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        out_tok[rows - 1] = beam_path[0][rows - 1];
    }
}

template <bool Q4, int BEAM = 1>
__global__ void select_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    select_slot_walk<Q4, BEAM>(hp, unary, tok, pred_cb, succ_cb, rank, rows, *anchor_tok, out_tok, out_prob);
}

// greedy (BEAM = 1) over the table
template <int BEAM>
__global__ void select_walk_table_kernel(const float* __restrict__ table, const int32_t* __restrict__ tok, int rows, int32_t* __restrict__ out_tok,
                                         float* __restrict__ out_prob) {
    select_slot_walk<false, BEAM, true>(nullptr, nullptr, tok, nullptr, nullptr, 0, rows, 0, out_tok, out_prob, table);
}

// The beam walk (BEAM > 1) over select_table_kernel's T, with select_slot_walk's arithmetic per value: warp b scores beam b (the beams of a row at once
// instead of one after another), warp 0 keeps the Viterbi pick, and each kept beam stores a back-pointer instead of copying its path (the path is
// read back once at the end).  Two barriers a row.
template <int BEAM>
__global__ void __launch_bounds__(BEAM * 32) select_walk_beam_table_kernel(const float* __restrict__ table, const int32_t* __restrict__ tok, int rows,
                                                                           int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    if (rows <= 0) return;
    __shared__ float tab_s[kDf2Rows * kDf2TopK * kDf2TopK];
    __shared__ int32_t tok_s[kDf2Rows * kDf2TopK];
    __shared__ float beam_score[BEAM];
    __shared__ int beam_j[BEAM];
    __shared__ float cand_logp[BEAM * kDf2TopK], cand_prob[BEAM * kDf2TopK];
    __shared__ int8_t parent[kDf2Rows][BEAM], keep_j[kDf2Rows][BEAM];
    __shared__ float keep_p[kDf2Rows][BEAM];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int k = tid; k < rows * kDf2TopK * kDf2TopK; k += blockDim.x) tab_s[k] = table[k];
    for (int k = tid; k < rows * kDf2TopK; k += blockDim.x) tok_s[k] = tok[k];
    if (tid < BEAM) { beam_score[tid] = 0.0f; beam_j[tid] = 0; }
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        const int n_prev = (i == 0) ? 1 : BEAM;
        if (w < n_prev) {
            const int b = w;
            const float sj = (lane < kDf2TopK) ? tab_s[(i * kDf2TopK + (i == 0 ? 0 : beam_j[b])) * kDf2TopK + lane] : -INFINITY;
            float bv = sj;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, o));
            bv = __shfl_sync(0xffffffffu, bv, 0);
            const float ej = (lane < kDf2TopK) ? __expf(sj - bv) : 0.0f;
            float z = 0.0f;
#pragma unroll
            for (int j = 0; j < kDf2TopK; ++j) z += __shfl_sync(0xffffffffu, ej, j);
            if (lane < kDf2TopK) {
                const float base = (i == 0) ? 0.0f : beam_score[b];
                cand_logp[b * kDf2TopK + lane] = base + ((sj - bv) - logf(z));
                cand_prob[b * kDf2TopK + lane] = ej / z;
            }
        }
        __syncthreads();
        if (w == 0) {
            float v_logp = -INFINITY, v_p = 0.0f;
            int v_b = 0;
            if (lane < kDf2TopK) {
                for (int b = 0; b < n_prev; ++b) {
                    const float lp = cand_logp[b * kDf2TopK + lane];
                    if (lp > v_logp) {
                        v_logp = lp;
                        v_b = b;
                        v_p = cand_prob[b * kDf2TopK + lane];
                    }
                }
            }
            for (int k = 0; k < BEAM; ++k) {
                float bv = v_logp;
                int bj = lane;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const float obv = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int obj = __shfl_xor_sync(0xffffffffu, bj, o);
                    if (obv > bv || (obv == bv && obj < bj)) {
                        bv = obv;
                        bj = obj;
                    }
                }
                const int win_j = __shfl_sync(0xffffffffu, bj, 0);
                if (lane == win_j) {
                    beam_j[k] = win_j;   // the beams' scores of this row are all read (the barrier above): the next row's state is written in place
                    beam_score[k] = v_logp;
                    parent[i][k] = (int8_t) v_b;
                    keep_j[i][k] = (int8_t) win_j;
                    keep_p[i][k] = v_p;
                    v_logp = -INFINITY;
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
    if (tid == 0) {   // the best beam's path, back to front
        int b = 0, last = 0;
        for (int r = rows - 1; r >= 0; --r) {
            const int32_t t = tok_s[r * kDf2TopK + keep_j[r][b]];
            out_prob[r] = keep_p[r][b];
            if (r + 1 < rows) out_tok[r] = t;
            else last = t;
            b = parent[r][b];
        }
        __threadfence_system();   // the last token is the host's sentinel: written after everything else
        out_tok[rows - 1] = last;
    }
}

template <bool Q4, int BEAM>
__global__ void select_multi_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                                    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank,
                                    const int32_t* __restrict__ batch_meta, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    const int s = blockIdx.x;
    const int row_off = batch_meta[s * 4 + 0];
    const int rows = batch_meta[s * 4 + 1];
    const int prev0 = batch_meta[s * 4 + 2];
    select_slot_walk<Q4, BEAM>(hp + (size_t) row_off * rank, unary + (size_t) row_off * kDf2TopK, tok + (size_t) row_off * kDf2TopK,
                               pred_cb, succ_cb, rank, rows, prev0, out_tok + s * 8, out_prob + s * 8);
}

__global__ void pack_head_rows_kernel(const float* __restrict__ fn_in, const float* __restrict__ hsel_in,
                                      float* __restrict__ fn_out, float* __restrict__ hsel_out, int N, int rank) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int r = blockIdx.y;
    if (i < N)
        fn_out[(size_t) r * N + i] = fn_in[(size_t) r * N + i];
    else if (i < N + rank)
        hsel_out[(size_t) r * rank + (i - N)] = hsel_in[(size_t) r * rank + (i - N)];
}

__global__ void pack_head_rows_batch_kernel(const float* __restrict__ fn_in, const float* __restrict__ hsel_in,
                                            float* __restrict__ fn_out, float* __restrict__ hsel_out,
                                            const int32_t* __restrict__ batch_meta, int N, int rank,
                                            const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in,
                                            int8_t* __restrict__ xq_out, float* __restrict__ xd_out,
                                            Df2Q81Block* __restrict__ xq_q81_out, int* __restrict__ bm, int* __restrict__ pm,
                                            float* __restrict__ dl, int cp, int il_rows, int max_q81_rows) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int r = blockIdx.y, s = blockIdx.z;
    const int row_off = batch_meta[s * 4 + 0];
    const int k_want = batch_meta[s * 4 + 1];
    if (r >= k_want) return;
    const size_t src_r = (size_t) s * kDf2Rows + 1 + r;
    const size_t dst_r = (size_t) (row_off + r);
    const int nb = N / 32;
    if (i < N) {
        const float y = fn_in[src_r * N + i];
        fn_out[dst_r * N + i] = y;
        if (xq_in && xq_out) xq_out[dst_r * N + i] = xq_in[src_r * N + i];
        if (xq_q81_out != nullptr && (int) dst_r < max_q81_rows) {
            const int blk = i >> 5;
            const int lane = threadIdx.x & 31;
            float amax = fabsf(y), sum = y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(y, d, amax);
            const size_t q8_idx = dst_r * (size_t) nb + blk;
            xq_q81_out[q8_idx].qs[lane] = q;
            const auto ds = q8_1_ds(d, sum);
            if (lane == 0) xq_q81_out[q8_idx].ds = ds;
            if (bm != nullptr && (int) dst_r < il_rows) {
                unsigned vq = unsigned(uint8_t(q)) << (8 * (lane & 3));
                vq |= __shfl_xor_sync(0xffffffffu, vq, 1);
                vq |= __shfl_xor_sync(0xffffffffu, vq, 2);
                const int pp = lane >> 2;
                if ((lane & 3) == 0) {
                    bm[(std::size_t(blk) * 8 + pp) * cp + dst_r] = int(vq);
                    pm[(std::size_t(pp) * nb + blk) * cp + dst_r] = int(vq);
                }
                if (lane == 0) dl[std::size_t(blk) * cp + dst_r] = __low2float(ds);
            }
        }
    } else if (hsel_in && hsel_out && i < N + rank) {
        hsel_out[dst_r * rank + (i - N)] = hsel_in[src_r * rank + (i - N)];
    } else if (xd_in && xd_out && i >= N && i < N + nb) {
        xd_out[dst_r * nb + (i - N)] = xd_in[src_r * nb + (i - N)];
    }
}

// Parallel pair-score precomputation: 1 + (rows - 1) * kDf2TopK blocks compute every possible (position, predecessor)
// score row concurrently in one DRAM round-trip instead of 7 serial codebook gather chains. Bitwise identical to select_kernel.
template <bool Q4>
__global__ void select_pair_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                                   const uint16_t* pred_cb, const uint16_t* succ_cb, int rank,
                                   const int32_t* anchor_tok_, float* pair_sc_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    __shared__ float vp[256];
    const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int i = (b == 0) ? 0 : (1 + (b - 1) / kDf2TopK);
    const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * kDf2TopK + ((b - 1) % kDf2TopK)];
    if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
    else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
    __syncthreads();
    float out_s[2];
    for (int jj = 0; jj < 2; ++jj) {
        const int j = w * 2 + jj;
        const int t = tok[i * kDf2TopK + j];
        float acc = 0.0f;
        if (Q4) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
        }
        acc = df2_wave_sum(acc);
        out_s[jj] = unary[i * kDf2TopK + j] + acc;
    }
    pdl_trigger();
    if (lane == 0) {
        pair_sc[b * kDf2TopK + w * 2] = out_s[0];
        pair_sc[b * kDf2TopK + w * 2 + 1] = out_s[1];
    }
}

__global__ void select_walk_kernel(const float* pair_sc_, const int32_t* tok_, int rows, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    pdl_wait();
    if (threadIdx.x == 0) {
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * kDf2TopK;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * kDf2TopK + bj;
        }
    }
    __syncwarp();
    pdl_trigger();
}

__global__ void tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
        wsum += 2.0f / (1.0f + expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
bool df2_current_dev(int& dev) {
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool df2_dev_is_sm80_plus(int dev) {
    static strata::core::PerDeviceFlag<> sm80_dev;
    return sm80_dev.get(dev, [](int d) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (strata::cc_major_of(major) < 8) return false;
        cudaFuncAttributes fa{};
        // REVIEW-NV S3: ptxVersion too - a compute_75 PTX JIT-compiled for an sm_80 card reports binaryVersion 80 but holds the (void) stubs
        if (cudaFuncGetAttributes(&fa, attn_part_tc_kernel<false>) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

bool df2_attn_tc_env_ok() {
    static const bool ok = [] {
        if (const char* e = std::getenv("STRATA_DF2_ATTN_TC"); e && e[0] == '0') return false;
        return true;
    }();
    return ok;
}

bool df2_dev_is_sm120(int dev) {
    if (strata::qwen_defaults_026() || !strata::sm120_series()) return false;
    static strata::core::PerDeviceFlag<> sm120_dev;
    return sm120_dev.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm120(maj, mnr) && strata::nv8211_device(d);   // a #8211 part: opt-in, strata/core/nv8211.hpp
    });
}
#endif

}  // namespace

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    copy_rows_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch, causal);
}

bool df2_bf16_ring_supported() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (const char* e = std::getenv("STRATA_DF2_BF16_RING"); e && e[0] == '0') return false;
    int dev = 0;
    return df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#else
    return false;
#endif
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
    if (df2_attn_f16_smem()) {
        attn_part_kernel<float, true><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        check("attn_part_f16_smem");
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        if (g_attn_variant == 0 && df2_attn_wmma_enabled()) {
            attn_part_wmma_gfx11_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
            check("attn_part_wmma_gfx11");
        } else
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        int dev = 0;
        if (df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            launch_pdl(attn_part_tc_kernel<false>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
            check("attn_part_tc");
            launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
            check("attn_merge");
            return;
        } else
#endif
        {
            attn_part_kernel<float, false><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
            check("attn_part");
        }
    }
    launch_pdl(attn_merge_kernel<false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}

void df2_attention_f16(const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                       int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch) {
#if defined(__HIP_PLATFORM_AMD__)
    if (g_attn_variant == 0 && df2_attn_wmma_gfx12_f16_enabled()) {
        attn_part_wmma_gfx12_f16ring_kernel<<<dim3(kDf2Kv, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            static_cast<const uint16_t*>(kring), static_cast<const uint16_t*>(vring), q, kblk, vblk, anchor_pos, ring_slots, window, part,
            tag, epoch);
        check("attn_part_wmma_gfx12_f16ring");
    } else
#endif
    if (df2_attn_f16_smem())
        attn_part_kernel<uint16_t, true><<<dim3(kDf2Kv, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, static_cast<const uint16_t*>(kring), static_cast<const uint16_t*>(vring),
            kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv, 1, part, g_attn_variant, tag, epoch, false);
    else
        attn_part_kernel<uint16_t, false><<<dim3(kDf2Kv, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, static_cast<const uint16_t*>(kring), static_cast<const uint16_t*>(vring),
            kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv, 1, part, g_attn_variant, tag, epoch, false);
    check("attn_part_f16");
    launch_pdl(attn_merge_kernel<false>, dim3(kDf2Kv * 32), dim3(HD), 0, (cudaStream_t) stream, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(attn_part_tc_kernel<true>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
    check("attn_part_tc_bf16");
    launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) q_heads; (void) kv_heads; (void) part;
    (void) xq; (void) xd; (void) stream; (void) tag; (void) epoch; (void) causal;
    throw std::runtime_error("df2_attention_bf16: unsupported on HIP");
#endif
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream,
                        void* xq_q81, void* x_il, int row0_q81, int nrows_q81) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    int *bm = nullptr, *pm = nullptr;
    float* dl = nullptr;
    int cp = 0;
    if (xq_q81 != nullptr && x_il != nullptr && nrows_q81 >= 2 && nrows_q81 <= 8) {
        cp = nrows_q81 <= 2 ? 2 : (nrows_q81 <= 4 ? 4 : 8);
        const std::size_t words = std::size_t(H / 32) * 8 * std::size_t(cp);
        bm = static_cast<int*>(x_il);
        pm = bm + words;
        dl = reinterpret_cast<float*>(bm + 2 * words);
    }
    launch_pdl(conv_rms_quant_kernel, dim3(rows), dim3(1024), 0, (cudaStream_t) stream,
               x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd,
               static_cast<Df2Q81Block*>(xq_q81), bm, pm, dl, cp, row0_q81, nrows_q81);
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    launch_pdl(norm_rope_qk_kernel, dim3(rows, q_heads + k_heads), dim3(HD), 0, (cudaStream_t) stream, q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_kernel<float>, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring_f16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, void* kring, void* vring, int slots, int rows,
                     int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_kernel<uint16_t>, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table,
               static_cast<uint16_t*>(kring), static_cast<uint16_t*>(vring), slots, heads, eps, tag, epoch);
    check("kv_ring_f16");
}

void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    launch_pdl(kv_ring_bf16_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_bf16");
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table; (void) kring; (void) vring;
    (void) slots; (void) rows; (void) heads; (void) eps; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_kv_ring_bf16: unsupported on HIP");
#endif
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    launch_pdl(rope_table_inv_kernel, dim3(rows), dim3(64), 0, (cudaStream_t) stream, pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows);
    check("iota_pos");
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }

// The Q4_0 variant by matrix size (rows = all the launch's output rows).  Default 17 (two warps a block, two rows a warp, unroll 2) on non-sm_120 CUDA.
// On sm_120 (RTX 50 / RTX PRO Blackwell, gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): 31 (1w x 1r, unroll 1)
// <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r) (measured bitwise winners across all 16 Qwen4 & Flash-Next shapes on sm_120).  gfx12 (R9700, gfx1201, p620, 8 columns, cold weights, two bench runs): the same shape with unroll 1
// (26) is 25-45% faster on every matrix of 1000 rows and more (gate+up 56 -> 44.5 us, down 39 -> 23.4, qkv 26.8 -> 21.4, o 23.6 -> 14.9, fc 61.5 -> 35.2, kv 15.2 -> 10.0), and one
// warp a row with unroll 1 (31) is 2x faster on the 256 and 640 row matrices (akp / mkp 12.1 -> 6.3 us, selector 11.1 -> 5.2); all bitwise the same results.
static bool df2_hip_wave32_u1() {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> rdna34_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return rdna34_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
    });
#else
    return false;
#endif
}

// The Q8_0 variant by matrix size (rows = all the launch's output rows).  On sm_120 (RTX 50 / RTX PRO Blackwell,
// gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): eliminate the rows >= 15000
// cliff that dropped Qwen4 gate+up (12288 rows) into legacy gemm8_kernel<4>, and use 1w x 1r u2/u8 (v28/v33 here; 0 spill on sm_120, bitwise identical).
static int df2_q8_auto(int rows) {
    if (df2_hip_wave32_u1()) return rows <= 640 ? 31 : 26;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev) && df2_dev_is_sm120(dev)) {
        return rows <= 3072 ? 28 : 33;
    }
#endif
    return rows <= 1024 ? 20 : rows <= 3072 ? 13 : rows >= 15000 ? 10 : (rows % 32 == 0 ? 1 : 2);
}

// CUDA: one row a warp for the small matrices (the selector's 256 rows, the 640 of akp/mkp) at up to 8 columns, measured 3 to 6 us a round faster on an RTX 5080.
static int df2_q4_auto(int rows, int ncols) {
    if (df2_hip_wave32_u1()) return rows <= 640 ? 31 : 26;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev) && df2_dev_is_sm120(dev)) {
        return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 45;
    }
#endif
    return rows <= 640 && ncols <= 8 ? 31 : 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows, ncols) df2_q4_auto(rows, ncols)
#endif
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    if (n < 1 || n > kDf2MaxSegs || n_in % 512 != 0 || ncols < 1 || ncols > 64) throw std::invalid_argument("df2_gemm: unsupported shape");
    static const bool single_pass_32 = [] { const char* e = std::getenv("STRATA_DF2_GEMM_32"); return !(e && e[0] == '0'); }();
    static const int tune4 = [] { const char* e = std::getenv("STRATA_DF2_GEMM4"); return e ? std::atoi(e) : 0; }();
    static const int tune = [] { const char* e = std::getenv("STRATA_DF2_GEMM"); return e ? std::atoi(e) : 1; }();
    const bool allow_sp32 = single_pass_32 && g_gemm_variant == 0 && !prefer_tc && (mats[0].q4 ? tune4 == 0 : tune == 1);
    if (ncols > 32 || (ncols > 16 && !allow_sp32)) {
        const int step = (ncols > 32 && allow_sp32) ? 32 : 16;
        for (int c0 = 0; c0 < ncols; c0 += step) {
            const int nc = std::min(step, ncols - c0);
            Df2Mat sub[kDf2MaxSegs];
            for (int i = 0; i < n; ++i) {
                sub[i] = Df2Mat{mats[i].w, mats[i].y + (size_t) c0 * mats[i].n_out, mats[i].n_out, mats[i].q4};
            }
            df2_gemm(sub, n, static_cast<const int8_t*>(xq) + (size_t) c0 * n_in, xd + (size_t) c0 * (n_in / 32), n_in, nc, stream, prefer_tc);
        }
        return;
    }
    const bool use_sp32 = ncols > 16 && allow_sp32;
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    if (use_sp32) {
        // 17..32 columns in 1 pass (R=1 row/warp keeps 32 float accumulators/thread, reading weights once for 3-4 slots).
        const unsigned grid = (unsigned) (rows / 2), blk = 64;
        if (mats[0].q4) {
            if (ncols == 32) gemm4_rows_kernel<2, 1, 1, 32, true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 32);
            else             gemm4_rows_kernel<2, 1, 1, 32, false><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols);
            check("gemm4_32");
        } else {
            if (ncols == 32) gemm_rows_kernel<2, 1, 1, 32, true><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, 32);
            else             gemm_rows_kernel<2, 1, 1, 32, false><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols);
            check("gemm8_32");
        }
        return;
    }
    if (ncols > 8) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        int dev = 0;
        if (g_gemm_variant == 0 && (rows & 15) == 0 && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 63) / 64));
            if (mats[0].q4) {
                gemm_batch_tc_kernel<true><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_batch_tc");
            } else {
                gemm_batch_tc_kernel<false><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm8_batch_tc");
            }
            return;
        }
#endif
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[kDf2MaxSegs];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc);
        }
        return;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    static const bool tc_gemm_env = [] {
        const char* e = std::getenv("STRATA_DF2_GEMM_TC");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (g_gemm_variant == 0 && (rows & 15) == 0 && (prefer_tc || (tc_gemm_env && ncols >= 2 && rows >= 1024))) {
        int dev = 0;
        if (df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            if (mats[0].q4) {
                launch_pdl(gemm_tc_kernel<true>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_tc");
            } else {
                launch_pdl(gemm_tc_kernel<false>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_tc");
            }
            return;
        }
    }
#else
    (void) prefer_tc;
#endif
    if (mats[0].q4) {   // the Q4_0 pack: 4 warps a block when the rows allow, else 2; the rows-a-warp variants (bitwise the same results) by matrix size
        int v4 = g_gemm_variant != 0 ? g_gemm_variant : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows, ncols);
#define DF2_ROWS4_CASE(V, W, R, U) case V: if (ncols <= 8) launch_pdl(gemm4_rows_kernel<W, R, U, 8>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); else launch_pdl(gemm4_rows_kernel<W, R, U, 16>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
        switch (v4) {
            DF2_ROWS4_CASE(10, 4, 4, 2)
            DF2_ROWS4_CASE(11, 4, 2, 2)
            DF2_ROWS4_CASE(12, 4, 1, 2)
            DF2_ROWS4_CASE(13, 8, 2, 2)
            DF2_ROWS4_CASE(14, 8, 1, 2)
            DF2_ROWS4_CASE(15, 4, 2, 4)
            DF2_ROWS4_CASE(16, 4, 1, 4)
            case 17: launch_gemm4_rows_ncols<2, 2, 2>(rows, st, segs, xqp, xd, n_in, ncols); break;
            DF2_ROWS4_CASE(18, 8, 1, 4)
            DF2_ROWS4_CASE(19, 4, 4, 4)
            DF2_ROWS4_CASE(20, 4, 1, 8)
            DF2_ROWS4_CASE(21, 8, 1, 8)
            DF2_ROWS4_CASE(22, 8, 2, 4)
            DF2_ROWS4_CASE(23, 2, 1, 4)
            DF2_ROWS4_CASE(24, 1, 2, 2)
            DF2_ROWS4_CASE(25, 1, 4, 2)
            case 26: launch_gemm4_rows_ncols<2, 2, 1>(rows, st, segs, xqp, xd, n_in, ncols); break;
            DF2_ROWS4_CASE(27, 2, 4, 2)
            DF2_ROWS4_CASE(28, 1, 1, 2)
            DF2_ROWS4_CASE(29, 1, 2, 4)
            DF2_ROWS4_CASE(30, 2, 2, 4)
            case 31: launch_gemm4_rows_ncols<1, 1, 1>(rows, st, segs, xqp, xd, n_in, ncols); break;
            DF2_ROWS4_CASE(32, 1, 1, 4)
            DF2_ROWS4_CASE(33, 1, 1, 8)
            DF2_ROWS4_CASE(34, 2, 1, 2)
            DF2_ROWS4_CASE(35, 4, 1, 2)
            DF2_ROWS4_CASE(36, 4, 2, 1)
            DF2_ROWS4_CASE(37, 8, 2, 1)
            DF2_ROWS4_CASE(38, 2, 1, 1)
            DF2_ROWS4_CASE(39, 4, 1, 1)
            DF2_ROWS4_CASE(40, 1, 2, 1)
            DF2_ROWS4_CASE(41, 1, 4, 1)
            DF2_ROWS4_CASE(42, 2, 4, 1)
            DF2_ROWS4_CASE(43, 4, 4, 1)
            DF2_ROWS4_CASE(44, 8, 1, 1)
            DF2_ROWS4_CASE(45, 1, 8, 1)
            case 2: if (ncols <= 8) launch_pdl(gemm4_kernel<2, 2, 8>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); else launch_pdl(gemm4_kernel<2, 2, 16>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
            default: if (rows % 32 == 0) { if (ncols <= 8) launch_pdl(gemm4_kernel<4, 2, 8>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); else launch_pdl(gemm4_kernel<4, 2, 16>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); }
                     else { if (ncols <= 8) launch_pdl(gemm4_kernel<2, 2, 8>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); else launch_pdl(gemm4_kernel<2, 2, 16>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); }
                     break;
        }
#undef DF2_ROWS4_CASE
        check("gemm4");
        return;
    }
    const int variant = g_gemm_variant != 0       ? g_gemm_variant
                        : tune >= 10              ? tune
                        : tune == 0               ? (rows % 32 == 0 ? 1 : 2)
                        : (tune >= 2 && tune < 10) ? tune
                                                  : df2_q8_auto(rows);
#define DF2_ROWS_CASE(V, W, R, U) case V: if (ncols <= 8) launch_pdl(gemm_rows_kernel<W, R, U, 8>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); else launch_pdl(gemm_rows_kernel<W, R, U, 16>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
    switch (variant) {
        case 10: launch_gemm_rows_ncols<4, 4, 2>(rows, st, segs, xqp, xd, n_in, ncols); break;
        DF2_ROWS_CASE(11, 4, 2, 2)
        DF2_ROWS_CASE(12, 4, 1, 2)
        case 13: launch_gemm_rows_ncols<8, 2, 2>(rows, st, segs, xqp, xd, n_in, ncols); break;
        DF2_ROWS_CASE(14, 8, 1, 2)
        DF2_ROWS_CASE(15, 4, 2, 4)
        DF2_ROWS_CASE(16, 4, 1, 4)
        DF2_ROWS_CASE(17, 2, 2, 2)
        DF2_ROWS_CASE(18, 8, 1, 4)
        DF2_ROWS_CASE(19, 4, 4, 4)
        case 20: launch_gemm_rows_ncols<4, 1, 8>(rows, st, segs, xqp, xd, n_in, ncols); break;
        DF2_ROWS_CASE(21, 8, 1, 8)
        DF2_ROWS_CASE(22, 8, 2, 4)
        DF2_ROWS_CASE(23, 2, 1, 4)
        DF2_ROWS_CASE(24, 1, 2, 2)
        DF2_ROWS_CASE(25, 1, 4, 2)
        case 26: launch_gemm_rows_ncols<2, 2, 1>(rows, st, segs, xqp, xd, n_in, ncols); break;
        DF2_ROWS_CASE(27, 2, 4, 2)
        DF2_ROWS_CASE(28, 1, 1, 2)
        DF2_ROWS_CASE(29, 1, 2, 4)
        DF2_ROWS_CASE(30, 2, 2, 4)
        case 31: launch_gemm_rows_ncols<1, 1, 1>(rows, st, segs, xqp, xd, n_in, ncols); break;
        DF2_ROWS_CASE(32, 1, 1, 4)
        DF2_ROWS_CASE(33, 1, 1, 8)
        DF2_ROWS_CASE(34, 2, 1, 2)
        DF2_ROWS_CASE(35, 4, 1, 2)
        DF2_ROWS_CASE(36, 4, 2, 1)
        DF2_ROWS_CASE(37, 8, 2, 1)
        DF2_ROWS_CASE(38, 2, 1, 1)
        DF2_ROWS_CASE(39, 4, 1, 1)
        DF2_ROWS_CASE(40, 1, 2, 1)
        DF2_ROWS_CASE(41, 1, 4, 1)
        DF2_ROWS_CASE(42, 2, 4, 1)
        DF2_ROWS_CASE(43, 4, 4, 1)
        DF2_ROWS_CASE(44, 8, 1, 1)
        DF2_ROWS_CASE(45, 1, 8, 1)
        case 3: launch_pdl(gemm8_kernel<2, false>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 4: launch_pdl(gemm8_kernel<1, true, 2>, dim3(rows / 8), dim3(32), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 5: launch_pdl(gemm8_kernel<2, true, 1>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 6: launch_pdl(gemm8_kernel<2, true, 4>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 7: launch_pdl(gemm8_kernel<4, true, 4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 8: launch_pdl(gemm8_kernel<8, true, 2>, dim3(rows / 64), dim3(256), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 9: launch_pdl(gemm8_kernel<4, false>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 2: launch_gemm8_ncols<2>(rows, st, segs, xqp, xd, n_in, ncols); break;   // 16 rows a block: every n_out is a multiple of 16
        default: launch_gemm8_ncols<4>(rows, st, segs, xqp, xd, n_in, ncols); break;
    }
#undef DF2_ROWS_CASE
    check("gemm8");
}

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                         static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    launch_pdl(quant_rows_kernel, dim3((K / 32 + 7) / 8, ncols), dim3(256), 0, (cudaStream_t) stream, x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream) {
    launch_pdl(conv_quant_kernel, dim3((H / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd);
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    launch_pdl(swiglu_quant_kernel, dim3((I / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

static int g_topk_variant = 0;
void df2_topk_variant(int v) { g_topk_variant = v; }
static bool df2_topk_rank() {
    static const bool on = [] { const char* e = std::getenv("STRATA_DF2_TOPK_RANK"); return e && e[0] == '1'; }();
    return g_topk_variant != 0 ? g_topk_variant == 2 : on;
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    if (cs > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid(rows, kDf2TopBlocks);
    if (df2_topk_rank()) {
        if (cs <= 8 * 256) topk_part_rank_kernel<8><<<grid, 256, 0, st>>>(logits, n, cval, cidx);
        else               topk_part_rank_kernel<TK_PER_THR><<<grid, 256, 0, st>>>(logits, n, cval, cidx);
        check("topk_part");
        topk_merge_rank_kernel<<<rows, 256, 0, st>>>(cval, cidx, idx_map, val, tok);
    } else {
        if (cs <= 8 * 256) launch_pdl(topk_part_kernel<8>, grid, dim3(256), 0, st, logits, n, cval, cidx);
        else               launch_pdl(topk_part_kernel<TK_PER_THR>, grid, dim3(256), 0, st, logits, n, cval, cidx);
        check("topk_part");
        launch_pdl(topk_merge_kernel, dim3(rows), dim3(256), 0, st, cval, cidx, idx_map, val, tok);
    }
    check("topk_merge");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, int beam, float* table) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (table != nullptr && rows >= 1 && rows <= kDf2Rows) {
        const dim3 grid(kDf2TopK, rows);
        if (cb_q4) select_table_kernel<true><<<grid, 256, 0, st>>>(hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, table);
        else select_table_kernel<false><<<grid, 256, 0, st>>>(hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, table);
        check("select_table");
        if (beam <= 1) select_walk_table_kernel<1><<<1, 256, 0, st>>>(table, tok, rows, out_tok, out_prob);
        else select_walk_beam_table_kernel<4><<<1, 4 * 32, 0, st>>>(table, tok, rows, out_tok, out_prob);
        check("select_walk_table");
        return;
    }
    if (beam <= 1) {
        if (cb_q4) launch_pdl(select_kernel<true, 1>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
        else launch_pdl(select_kernel<false, 1>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    } else {
        if (cb_q4) select_kernel<true, 4><<<1, 256, 0, st>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
        else select_kernel<false, 4><<<1, 256, 0, st>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    }
    check("select");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) launch_pdl(select_pair_kernel<true>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else launch_pdl(select_pair_kernel<false>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        launch_pdl(select_walk_kernel, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob);
        check("select_walk");
        return;
    }
    if (cb_q4) launch_pdl(select_kernel<true, 1>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    else launch_pdl(select_kernel<false, 1>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

void df2_select_multi(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank,
                      const int32_t* batch_meta, int n_items, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, int beam) {
    if (rank != 256) throw std::invalid_argument("df2_select_multi: the selector rank must be 256");
    if (n_items <= 0) return;
    if (beam <= 1) {
        if (cb_q4) select_multi_kernel<true, 1><<<n_items, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, batch_meta, out_tok, out_prob);
        else select_multi_kernel<false, 1><<<n_items, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, batch_meta, out_tok, out_prob);
    } else {
        if (cb_q4) select_multi_kernel<true, 4><<<n_items, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, batch_meta, out_tok, out_prob);
        else select_multi_kernel<false, 4><<<n_items, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, batch_meta, out_tok, out_prob);
    }
    check("select_multi");
}

void df2_pack_head_rows(const float* fn_in, const float* hsel_in, float* fn_out, float* hsel_out, int rows, int N, int rank, void* stream) {
    if (rows <= 0) return;
    pack_head_rows_kernel<<<dim3((unsigned) ((N + rank + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        fn_in, hsel_in, fn_out, hsel_out, N, rank);
    check("pack_head_rows");
}

void df2_pack_head_rows_batch(const float* fn_in, const float* hsel_in, float* fn_out, float* hsel_out,
                              const int32_t* batch_meta, int n_items, int N, int rank, void* stream,
                              const void* xq_in, const float* xd_in,
                              void* xq_out, float* xd_out,
                              uint8_t* xq_q81_out, uint8_t* xil_q81_out,
                              int il_rows, int max_q81_rows) {
    if (n_items <= 0) return;
    int *bm = nullptr, *pm = nullptr;
    float* dl = nullptr;
    int cp = 0;
    if (xq_q81_out != nullptr && xil_q81_out != nullptr && il_rows >= 2 && il_rows <= 16) {
        cp = il_rows <= 2 ? 2 : (il_rows <= 4 ? 4 : (il_rows <= 8 ? 8 : 16));
        const std::size_t words = std::size_t(N / 32) * 8 * std::size_t(cp);
        bm = reinterpret_cast<int*>(xil_q81_out);
        pm = bm + words;
        dl = reinterpret_cast<float*>(bm + 2 * words);
    }
    const int extra = (hsel_in && hsel_out) ? rank : ((xd_in && xd_out) ? (N / 32) : 0);
    pack_head_rows_batch_kernel<<<dim3((unsigned) ((N + extra + 255) / 256), (unsigned) (kDf2Rows - 1), (unsigned) n_items), 256, 0, (cudaStream_t) stream>>>(
        fn_in, hsel_in, fn_out, hsel_out, batch_meta, N, rank,
        static_cast<const int8_t*>(xq_in), xd_in, static_cast<int8_t*>(xq_out), xd_out,
        static_cast<Df2Q81Block*>(static_cast<void*>(xq_q81_out)), bm, pm, dl, cp, il_rows, max_q81_rows);
    check("pack_head_rows_batch");
}

void df2_kv_ring_batch(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                       Df2BatchKvRing bkv, int slots, int total_rows, int heads, float eps, void* stream,
                       const int32_t* epoch_base) {
    if (total_rows <= 0) return;
    kv_ring_batch_kernel<float><<<dim3((unsigned) total_rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, table, bkv, slots, heads, eps, epoch_base);
    check("kv_ring_batch");
}

void df2_kv_ring_batch_f16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                           Df2BatchKvRing bkv, int slots, int total_rows, int heads, float eps, void* stream,
                           const int32_t* epoch_base) {
    if (total_rows <= 0) return;
    kv_ring_batch_kernel<uint16_t><<<dim3((unsigned) total_rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, table, bkv, slots, heads, eps, epoch_base);
    check("kv_ring_batch_f16");
}

void df2_kv_ring_batch_precomp(const float* kin, const float* vin, size_t layer_stride,
                               const int32_t* pos_dev, const float* table,
                               Df2BatchKvRingPrecomp bkv, const int32_t* slot_info,
                               const int32_t* epoch_base, int n_items, int n_layers,
                               int slots, int n_kv, float eps, void* stream,
                               const double* rope_inv, const int32_t* blk_pos,
                               float* blk_table, int total_B) {
    if (n_items <= 0 || n_layers <= 0) return;
    const unsigned extra = (rope_inv && blk_pos && blk_table && total_B > 0) ? 1u : 0u;
    kv_ring_batch_precomp_kernel<float><<<dim3((unsigned) kDf2Rows, (unsigned) n_kv, (unsigned) (n_items * n_layers) + extra), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, layer_stride, pos_dev, table, bkv, slot_info, epoch_base, n_items, n_layers, slots, n_kv, eps, rope_inv, blk_pos, blk_table, total_B);
    check("kv_ring_batch_precomp");
}

void df2_kv_ring_batch_precomp_f16(const float* kin, const float* vin, size_t layer_stride,
                                   const int32_t* pos_dev, const float* table,
                                   Df2BatchKvRingPrecomp bkv, const int32_t* slot_info,
                                   const int32_t* epoch_base, int n_items, int n_layers,
                                   int slots, int n_kv, float eps, void* stream,
                                   const double* rope_inv, const int32_t* blk_pos,
                                   float* blk_table, int total_B) {
    if (n_items <= 0 || n_layers <= 0) return;
    const unsigned extra = (rope_inv && blk_pos && blk_table && total_B > 0) ? 1u : 0u;
    kv_ring_batch_precomp_kernel<uint16_t><<<dim3((unsigned) kDf2Rows, (unsigned) n_kv, (unsigned) (n_items * n_layers) + extra), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, layer_stride, pos_dev, table, bkv, slot_info, epoch_base, n_items, n_layers, slots, n_kv, eps, rope_inv, blk_pos, blk_table, total_B);
    check("kv_ring_batch_precomp_f16");
}

void df2_attention_batch(const float* q, Df2BatchAttn ba, const float* kblk, const float* vblk,
                         const int32_t* anchor_pos_base, int ring_slots, int window, float* part,
                         void* xq, float* xd, int n_slots, void* stream, const int32_t* epoch_base) {
    if (n_slots <= 0) return;
    if (df2_attn_f16_smem())
        attn_part_batch_kernel<float, true><<<dim3(kDf2Kv, kDf2MaxChunks, (unsigned) n_slots), 128, 0, (cudaStream_t) stream>>>(
            q, ba, kblk, vblk, anchor_pos_base, ring_slots, window, part, g_attn_variant, epoch_base);
    else
        attn_part_batch_kernel<float, false><<<dim3(kDf2Kv, kDf2MaxChunks, (unsigned) n_slots), 128, 0, (cudaStream_t) stream>>>(
            q, ba, kblk, vblk, anchor_pos_base, ring_slots, window, part, g_attn_variant, epoch_base);
    check("attn_part_batch");
    attn_merge_batch_kernel<<<dim3(kDf2Kv * 32, (unsigned) n_slots), HD, 0, (cudaStream_t) stream>>>(
        part, anchor_pos_base, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_batch");
}

void df2_attention_batch_f16(const float* q, Df2BatchAttn ba, const float* kblk, const float* vblk,
                             const int32_t* anchor_pos_base, int ring_slots, int window, float* part,
                             void* xq, float* xd, int n_slots, void* stream, const int32_t* epoch_base) {
    if (n_slots <= 0) return;
    if (df2_attn_f16_smem())
        attn_part_batch_kernel<uint16_t, true><<<dim3(kDf2Kv, kDf2MaxChunks, (unsigned) n_slots), 128, 0, (cudaStream_t) stream>>>(
            q, ba, kblk, vblk, anchor_pos_base, ring_slots, window, part, g_attn_variant, epoch_base);
    else
        attn_part_batch_kernel<uint16_t, false><<<dim3(kDf2Kv, kDf2MaxChunks, (unsigned) n_slots), 128, 0, (cudaStream_t) stream>>>(
            q, ba, kblk, vblk, anchor_pos_base, ring_slots, window, part, g_attn_variant, epoch_base);
    check("attn_part_batch_f16");
    attn_merge_batch_kernel<<<dim3(kDf2Kv * 32, (unsigned) n_slots), HD, 0, (cudaStream_t) stream>>>(
        part, anchor_pos_base, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_batch");
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}

}  // namespace strata::kernels
