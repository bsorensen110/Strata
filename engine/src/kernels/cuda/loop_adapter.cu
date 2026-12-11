// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/core/geometry.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/loop_adapter_detail.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
thread_local bool g_batch_capture = false;
constexpr float kRmsEps = 1e-6f;

bool loop_decode_fuse_cfg() {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_LOOP_DECODE_FUSE");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return enabled;
}

bool loop_weight_bf16_cfg() {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_LOOP_WEIGHT_BF16");
        return e != nullptr && e[0] == '1';
    }();
    return enabled;
}

inline bool is_vec4_ptr(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{15}) == 0;
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

using detail::JsonVal;
using detail::parse_json;

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err,
                          std::map<std::string, std::string>* meta = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (meta != nullptr && val.type == JsonVal::kObj)
                for (const auto& [mk, mv] : val.obj)
                    if (mv.type == JsonVal::kStr) (*meta)[mk] = mv.str;
            continue;
        }
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;        // [hc_dim]
    float* mix_a = nullptr;         // [mixer_rank, hc_dim]
    float* mix_b = nullptr;         // [hc_dim, mixer_rank]
    uint16_t* mix_a_bf16 = nullptr; // optional BF16 mirror (STRATA_LOOP_WEIGHT_BF16=1)
    uint16_t* mix_b_bf16 = nullptr; // optional BF16 mirror (STRATA_LOOP_WEIGHT_BF16=1)
    std::vector<float*> g_eff;      // per extra pass [hc_dim]
    std::vector<float*> dk_eff;     // per extra pass [hc_dim]
};

struct DflashBridgeDev {
    float* norm = nullptr;
    float* a = nullptr;
    float* b = nullptr;
};

struct LoopAdapterExecCtx {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    float* d_lora_tmp = nullptr;
    float* d_sh_lora_tmp = nullptr;
    float* d_f16_tmp = nullptr;
    float* d_ws_ns = nullptr;
    float* d_ws_na = nullptr;
    float* d_ws_rms = nullptr;

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: role-context cudaMalloc failed (") + std::to_string(bytes >> 20) +
                  " MiB): " + cudaGetErrorString(e) +
                  "; free VRAM or disable STRATA_BATCH_CONCURRENT_READ=1 and restart";
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    bool init(int dev, int hc, int64_t hc_dim, int max_f16_in_dim, bool require_blas, std::string& err) {
        device = dev;
        d_lora_tmp = static_cast<float*>(alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
        d_sh_lora_tmp = static_cast<float*>(alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
        d_f16_tmp =
            static_cast<float*>(alloc_dev((size_t) kChunkTok * (size_t) max_f16_in_dim * sizeof(float), err));
        d_ws_ns = static_cast<float*>(alloc_dev((size_t) kChunkTok * (size_t) hc_dim * sizeof(float), err));
        d_ws_na = static_cast<float*>(alloc_dev((size_t) kChunkTok * (size_t) hc_dim * sizeof(float), err));
        d_ws_rms = static_cast<float*>(alloc_dev((size_t) kChunkTok * (size_t) hc * sizeof(float), err));
        if (!d_lora_tmp || !d_sh_lora_tmp || !d_f16_tmp || !d_ws_ns || !d_ws_na || !d_ws_rms) {
            reset();
            return false;
        }
        const cublasStatus_t status = cublasCreate(&blas);
        if (status != CUBLAS_STATUS_SUCCESS) {
            blas = nullptr;
            if (require_blas) {
                err = "loop_adapter: could not allocate the dedicated prefill cuBLAS/hipBLAS handle (status " +
                      std::to_string((int) status) + "); free VRAM and restart";
                reset();
                return false;
            }
        }
        ready = true;
        return true;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        ready = false;
        device = -1;
    }
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    std::vector<void*> dev_allocs;
    LoopAdapterExecCtx roles[2];
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]
    DflashBridgeDev bridges[3];

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // max_f16_in_dim is immutable adapter metadata shared by both role contexts.
    int max_f16_in_dim = 0;
    float* d_zero = nullptr;         // [hc_dim] zeros (the dual-coda mixer has no delta_kappa term)

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    uint16_t* upload_bf16(const std::vector<float>& v, std::string& err) {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = bf16_from_f32(v[i]);
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(h.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        for (auto& role : roles) role.reset();
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        for (auto& bridge : bridges) bridge = DflashBridgeDev{};
        core_loras.clear();
        coda_loras.clear();
        max_f16_in_dim = 0;
        d_zero = nullptr;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

LoopAdapterExecCtx& current_role(LoopAdapterStore& st, LoopAdapterRole role) {
    return st.roles[loop_adapter_role_index(role) == loop_adapter_role_index(LoopAdapterRole::Prefill) ? 1 : 0];
}

LoopAdapterExecCtx& require_role(LoopAdapterStore& st, LoopAdapterRole role) {
    LoopAdapterExecCtx& ctx = current_role(st, role);
    if (!ctx.ready)
        throw std::runtime_error(std::string("loop_adapter: ") +
                                 (role == LoopAdapterRole::Prefill ? "prefill" : "verifier") +
                                 " execution context is not prepared");
    return ctx;
}

bool dflash_bridges_on() {
    static const bool enabled = detail::dflash_bridges_enabled(std::getenv("STRATA_DFLASH_BRIDGES"));
    return enabled;
}

// ================================ CUDA KERNELS ================================

__global__ void dflash_bridge_kernel(float* taps, int64_t stride, const float* norm, const float* a, const float* b) {
    constexpr int N = 2560, R = 64, B = 256;
    __shared__ float sums[B];
    __shared__ float rank[R];
    float* x = taps + (int64_t) blockIdx.x * stride;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < N; i += B) sum += x[i] * x[i];
    sums[tid] = sum;
    __syncthreads();
    for (int step = B / 2; step > 0; step /= 2) {
        if (tid < step) sums[tid] += sums[tid + step];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / N + kRmsEps);
    if (tid < R) {
        float v = 0.0f;
        for (int i = 0; i < N; ++i) v += a[(size_t) tid * N + i] * (x[i] * inv * norm[i]);
        rank[tid] = v;
    }
    __syncthreads();
    for (int i = tid; i < N; i += B) {
        float v = 0.0f;
        for (int r = 0; r < R; ++r) v += b[(size_t) i * R + r] * rank[r];
        x[i] += v;
    }
}

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

template <typename W>
__device__ __forceinline__ float load_w(const W* p);
template <>
__device__ __forceinline__ float load_w<float>(const float* p) {
    return *p;
}
template <>
__device__ __forceinline__ float load_w<uint16_t>(const uint16_t* p) {
    return f32_from_bf16(*p);
}

template <typename W>
__device__ __forceinline__ float4 load_w4(const W* p);
template <>
__device__ __forceinline__ float4 load_w4<float>(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}
template <>
__device__ __forceinline__ float4 load_w4<uint16_t>(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(f32_from_bf16((uint16_t) (u.x & 0xFFFFu)), f32_from_bf16((uint16_t) (u.x >> 16)),
                       f32_from_bf16((uint16_t) (u.y & 0xFFFFu)), f32_from_bf16((uint16_t) (u.y >> 16)));
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
template <typename W = float>
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const W* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const W* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * load_w(ar + k);
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

template <typename W = float>
__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const W* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const W* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * load_w(ar + k);
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
template <typename W = float>
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const W* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const W* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * load_w(br + r);
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
template <typename W = float>
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const W* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const W* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * load_w(br + r);
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Per-token ratio-preserving LoopCD-Hidden (CUDA-graph safe: reads live omega_per_tok[t] from device memory).
// Tokens with omega == 0.0f exit immediately with R_out bit-identical to m_cur.
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_per_tok_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                              float* __restrict__ R_out, const float* __restrict__ omega_per_tok,
                                              int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = cr[i];
        }
        return;
    }
    const float* rr = m_ref + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// strata_dual_coda_loop_v1 mixer, step 1: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]
// (one RMS over the whole hc_dim vector, w1 = 1 + mix_norm).  Launch: grid(n_tok), block(256)
__global__ void dual_mix_norm_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ w1, float* __restrict__ dn, int hc_dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim;
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        const float d = m[base + k] - x[base + k];
        sum += d * d;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) hc_dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int k = tid; k < hc_dim; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

__global__ void silu_inplace_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// tmp[t, :] *= cd where flag[t] > 0.5 (the coda LoRA's after-</think> attenuation; the LoRA is linear in tmp)
__global__ void scale_rows_flag_kernel(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag,
                                       float cd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * rank) return;
    if (flag[idx / rank] > 0.5f) tmp[idx] *= cd;
}

// Fused dual RMSNorm for WorkspaceEntry: bx in [0, hc) norms m_prev -> ns, bx in [hc, 2*hc) norms anchor -> na + rms.
// Launch: grid(2 * hc, n_tok), block(256)
__global__ void workspace_dual_rmsnorm_kernel(const float* __restrict__ s_ptr, const float* __restrict__ a_ptr,
                                              const float* __restrict__ norm_s_w, const float* __restrict__ norm_a_w,
                                              float* __restrict__ ns_out, float* __restrict__ na_out,
                                              float* __restrict__ rms_out, int n_embd, int hc, float eps) {
    const int bx = blockIdx.x;
    const bool is_a = bx >= hc;
    const int c = is_a ? (bx - hc) : bx;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = (is_a ? a_ptr : s_ptr) + base;
    const float* wr = (is_a ? norm_a_w : norm_s_w) + (size_t) c * (size_t) n_embd;
    float* yr = (is_a ? na_out : ns_out) + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (is_a && rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

template <int R_CTA>
__global__ void workspace_proj_a_vec4_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                             const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                             int rank) {
    const int r0 = blockIdx.x * R_CTA;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int hc_dim4 = hc_dim >> 2;
    const float4* nsr4 = reinterpret_cast<const float4*>(ns + (size_t) t * (size_t) hc_dim);
    const float4* nar4 = reinterpret_cast<const float4*>(na + (size_t) t * (size_t) hc_dim);
    float sums[R_CTA];
#pragma unroll
    for (int i = 0; i < R_CTA; ++i) sums[i] = 0.0f;
    for (int k4 = tid; k4 < hc_dim4; k4 += blockDim.x) {
        const float4 vn = nsr4[k4];
        const float4 va = nar4[k4];
#pragma unroll
        for (int i = 0; i < R_CTA; ++i) {
            const float* ar = entry_a + (size_t) (r0 + i) * (size_t) (2 * hc_dim);
            const float4 al = reinterpret_cast<const float4*>(ar)[k4];
            const float4 ar_r = reinterpret_cast<const float4*>(ar + hc_dim)[k4];
            sums[i] += vn.x * al.x + vn.y * al.y + vn.z * al.z + vn.w * al.w;
            sums[i] += va.x * ar_r.x + va.y * ar_r.y + va.z * ar_r.z + va.w * ar_r.w;
        }
    }
    __shared__ float smem[R_CTA][8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int i = 0; i < R_CTA; ++i) {
        sums[i] = warp_sum_f(sums[i]);
        if (lane == 0) smem[i][warp] = sums[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < R_CTA; ++i) {
            float tot = (tid < (int) (blockDim.x >> 5)) ? smem[i][tid] : 0.0f;
            tot = warp_sum_f(tot);
            if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) (r0 + i)] = tot;
        }
    }
}

__global__ void workspace_combine_vec4_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                              const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                              const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                              const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                              int hc, int hc_dim, int rank) {
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = j4 << 2;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const float rms = rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float4 a4 = *reinterpret_cast<const float4*>(anchor + idx);
    const float4 s4 = *reinterpret_cast<const float4*>(ns + idx);
    const float4 gs4 = *reinterpret_cast<const float4*>(gs_eff + j);
    const float4 gm4 = *reinterpret_cast<const float4*>(gm_eff + j);
    const float4* tr4 = reinterpret_cast<const float4*>(tmp + (size_t) t * (size_t) rank);
    const float4* br0 = reinterpret_cast<const float4*>(entry_b + (size_t) (j + 0) * (size_t) rank);
    const float4* br1 = reinterpret_cast<const float4*>(entry_b + (size_t) (j + 1) * (size_t) rank);
    const float4* br2 = reinterpret_cast<const float4*>(entry_b + (size_t) (j + 2) * (size_t) rank);
    const float4* br3 = reinterpret_cast<const float4*>(entry_b + (size_t) (j + 3) * (size_t) rank);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int rank4 = rank >> 2;
    for (int r4 = 0; r4 < rank4; ++r4) {
        const float4 tv = tr4[r4];
        const float4 b0 = br0[r4], b1 = br1[r4], b2 = br2[r4], b3 = br3[r4];
        d0 += tv.x * b0.x + tv.y * b0.y + tv.z * b0.z + tv.w * b0.w;
        d1 += tv.x * b1.x + tv.y * b1.y + tv.z * b1.z + tv.w * b1.w;
        d2 += tv.x * b2.x + tv.y * b2.y + tv.z * b2.z + tv.w * b2.w;
        d3 += tv.x * b3.x + tv.y * b3.y + tv.z * b3.z + tv.w * b3.w;
    }
    float4 out;
    out.x = a4.x + gs4.x * (s4.x * rms - a4.x) + gm4.x * d0;
    out.y = a4.y + gs4.y * (s4.y * rms - a4.y) + gm4.y * d1;
    out.z = a4.z + gs4.z * (s4.z * rms - a4.z) + gm4.z * d2;
    out.w = a4.w + gs4.w * (s4.w * rms - a4.w) + gm4.w * d3;
    *reinterpret_cast<float4*>(R_out + idx) = out;
}

template <typename W = float>
__global__ void mixer_combine_vec4_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                          const W* __restrict__ mix_b, const float* __restrict__ g_eff,
                                          const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                          int rank) {
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = j4 << 2;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float4 x4 = *reinterpret_cast<const float4*>(x + idx);
    const float4 g4 = *reinterpret_cast<const float4*>(g_eff + j);
    const float4 dk4 = *reinterpret_cast<const float4*>(dk_eff + j);
    const float4* tr4 = reinterpret_cast<const float4*>(tmp + (size_t) t * (size_t) rank);
    const W* br0 = mix_b + (size_t) (j + 0) * (size_t) rank;
    const W* br1 = mix_b + (size_t) (j + 1) * (size_t) rank;
    const W* br2 = mix_b + (size_t) (j + 2) * (size_t) rank;
    const W* br3 = mix_b + (size_t) (j + 3) * (size_t) rank;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int rank4 = rank >> 2;
    for (int r4 = 0; r4 < rank4; ++r4) {
        const float4 tv = tr4[r4];
        const float4 b0 = load_w4(br0 + (r4 << 2)), b1 = load_w4(br1 + (r4 << 2));
        const float4 b2 = load_w4(br2 + (r4 << 2)), b3 = load_w4(br3 + (r4 << 2));
        d0 += tv.x * b0.x + tv.y * b0.y + tv.z * b0.z + tv.w * b0.w;
        d1 += tv.x * b1.x + tv.y * b1.y + tv.z * b1.z + tv.w * b1.w;
        d2 += tv.x * b2.x + tv.y * b2.y + tv.z * b2.z + tv.w * b2.w;
        d3 += tv.x * b3.x + tv.y * b3.y + tv.z * b3.z + tv.w * b3.w;
    }
    float4 out;
    out.x = x4.x + dk4.x * x4.x + g4.x * d0;
    out.y = x4.y + dk4.y * x4.y + g4.y * d1;
    out.z = x4.z + dk4.z * x4.z + g4.z * d2;
    out.w = x4.w + dk4.w * x4.w + g4.w * d3;
    *reinterpret_cast<float4*>(R_out + idx) = out;
}

template <int R_CTA, typename W = float>
__global__ void lora_proj_a_f32_vec4_kernel(const float* __restrict__ x, int x_ld, const W* __restrict__ a,
                                            float* __restrict__ tmp, int in_dim, int rank) {
    const int r0 = blockIdx.x * R_CTA;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int in_dim4 = in_dim >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) x_ld);
    float sums[R_CTA];
#pragma unroll
    for (int i = 0; i < R_CTA; ++i) sums[i] = 0.0f;
    for (int k4 = tid; k4 < in_dim4; k4 += blockDim.x) {
        const float4 xv = xr4[k4];
#pragma unroll
        for (int i = 0; i < R_CTA; ++i) {
            const float4 av = load_w4(a + (size_t) (r0 + i) * (size_t) in_dim + (k4 << 2));
            sums[i] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
        }
    }
    __shared__ float smem[R_CTA][8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int i = 0; i < R_CTA; ++i) {
        sums[i] = warp_sum_f(sums[i]);
        if (lane == 0) smem[i][warp] = sums[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < R_CTA; ++i) {
            float tot = (tid < (int) (blockDim.x >> 5)) ? smem[i][tid] : 0.0f;
            tot = warp_sum_f(tot);
            if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) (r0 + i)] = tot;
        }
    }
}

template <typename W = float>
__global__ void lora_proj_b_add_vec4_kernel(const float* __restrict__ tmp, const W* __restrict__ b_eff,
                                            float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = o4 << 2;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float4* tr4 = reinterpret_cast<const float4*>(tmp + (size_t) t * (size_t) rank);
    const W* br0 = b_eff + (size_t) (o + 0) * (size_t) rank;
    const W* br1 = b_eff + (size_t) (o + 1) * (size_t) rank;
    const W* br2 = b_eff + (size_t) (o + 2) * (size_t) rank;
    const W* br3 = b_eff + (size_t) (o + 3) * (size_t) rank;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int rank4 = rank >> 2;
    for (int r4 = 0; r4 < rank4; ++r4) {
        const float4 tv = tr4[r4];
        const float4 b0 = load_w4(br0 + (r4 << 2)), b1 = load_w4(br1 + (r4 << 2));
        const float4 b2 = load_w4(br2 + (r4 << 2)), b3 = load_w4(br3 + (r4 << 2));
        a0 += tv.x * b0.x + tv.y * b0.y + tv.z * b0.z + tv.w * b0.w;
        a1 += tv.x * b1.x + tv.y * b1.y + tv.z * b1.z + tv.w * b1.w;
        a2 += tv.x * b2.x + tv.y * b2.y + tv.z * b2.z + tv.w * b2.w;
        a3 += tv.x * b3.x + tv.y * b3.y + tv.z * b3.z + tv.w * b3.w;
    }
    float4* y4 = reinterpret_cast<float4*>(y + (size_t) t * (size_t) y_ld + (size_t) o);
    float4 cur = *y4;
    cur.x += a0;
    cur.y += a1;
    cur.z += a2;
    cur.w += a3;
    *y4 = cur;
}

template <int R_CTA, typename W = float>
__global__ void lora_proj_a_pair_f32_kernel(const float* __restrict__ x, int x_ld, const W* __restrict__ a0,
                                            float* __restrict__ tmp0, const W* __restrict__ a1,
                                            float* __restrict__ tmp1, int in_dim, int rank) {
    const int r0 = blockIdx.x * R_CTA;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int in_dim4 = in_dim >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) x_ld);
    float s0[R_CTA], s1[R_CTA];
#pragma unroll
    for (int i = 0; i < R_CTA; ++i) { s0[i] = 0.0f; s1[i] = 0.0f; }
    for (int k4 = tid; k4 < in_dim4; k4 += blockDim.x) {
        const float4 xv = xr4[k4];
#pragma unroll
        for (int i = 0; i < R_CTA; ++i) {
            const float4 av0 = load_w4(a0 + (size_t) (r0 + i) * (size_t) in_dim + (k4 << 2));
            const float4 av1 = load_w4(a1 + (size_t) (r0 + i) * (size_t) in_dim + (k4 << 2));
            s0[i] += xv.x * av0.x + xv.y * av0.y + xv.z * av0.z + xv.w * av0.w;
            s1[i] += xv.x * av1.x + xv.y * av1.y + xv.z * av1.z + xv.w * av1.w;
        }
    }
    __shared__ float sm0[R_CTA][8], sm1[R_CTA][8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int i = 0; i < R_CTA; ++i) {
        s0[i] = warp_sum_f(s0[i]);
        s1[i] = warp_sum_f(s1[i]);
        if (lane == 0) { sm0[i][warp] = s0[i]; sm1[i][warp] = s1[i]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < R_CTA; ++i) {
            float t0 = (tid < (int) (blockDim.x >> 5)) ? sm0[i][tid] : 0.0f;
            float t1 = (tid < (int) (blockDim.x >> 5)) ? sm1[i][tid] : 0.0f;
            t0 = warp_sum_f(t0);
            t1 = warp_sum_f(t1);
            if (tid == 0) {
                tmp0[(size_t) t * (size_t) rank + (size_t) (r0 + i)] = t0;
                tmp1[(size_t) t * (size_t) rank + (size_t) (r0 + i)] = t1;
            }
        }
    }
}

template <typename W = float>
__global__ void lora_proj_b_pair_add_vec4_kernel(const float* __restrict__ tmp0, const W* __restrict__ b0,
                                                 float* __restrict__ y0, int y0_ld, int out0,
                                                 const float* __restrict__ tmp1, const W* __restrict__ b1,
                                                 float* __restrict__ y1, int y1_ld, int out1, int rank) {
    const int o4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = o4 << 2;
    const int t = blockIdx.y;
    const int rank4 = rank >> 2;
    if (o < out0) {
        const float4* tr4 = reinterpret_cast<const float4*>(tmp0 + (size_t) t * (size_t) rank);
        const W* br0 = b0 + (size_t) (o + 0) * (size_t) rank;
        const W* br1 = b0 + (size_t) (o + 1) * (size_t) rank;
        const W* br2 = b0 + (size_t) (o + 2) * (size_t) rank;
        const W* br3 = b0 + (size_t) (o + 3) * (size_t) rank;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int r4 = 0; r4 < rank4; ++r4) {
            const float4 tv = tr4[r4];
            const float4 v0 = load_w4(br0 + (r4 << 2)), v1 = load_w4(br1 + (r4 << 2));
            const float4 v2 = load_w4(br2 + (r4 << 2)), v3 = load_w4(br3 + (r4 << 2));
            a0 += tv.x * v0.x + tv.y * v0.y + tv.z * v0.z + tv.w * v0.w;
            a1 += tv.x * v1.x + tv.y * v1.y + tv.z * v1.z + tv.w * v1.w;
            a2 += tv.x * v2.x + tv.y * v2.y + tv.z * v2.z + tv.w * v2.w;
            a3 += tv.x * v3.x + tv.y * v3.y + tv.z * v3.z + tv.w * v3.w;
        }
        float4* yp4 = reinterpret_cast<float4*>(y0 + (size_t) t * (size_t) y0_ld + (size_t) o);
        float4 cur = *yp4;
        cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
        *yp4 = cur;
    }
    if (o < out1) {
        const float4* tr4 = reinterpret_cast<const float4*>(tmp1 + (size_t) t * (size_t) rank);
        const W* br0 = b1 + (size_t) (o + 0) * (size_t) rank;
        const W* br1 = b1 + (size_t) (o + 1) * (size_t) rank;
        const W* br2 = b1 + (size_t) (o + 2) * (size_t) rank;
        const W* br3 = b1 + (size_t) (o + 3) * (size_t) rank;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int r4 = 0; r4 < rank4; ++r4) {
            const float4 tv = tr4[r4];
            const float4 v0 = load_w4(br0 + (r4 << 2)), v1 = load_w4(br1 + (r4 << 2));
            const float4 v2 = load_w4(br2 + (r4 << 2)), v3 = load_w4(br3 + (r4 << 2));
            a0 += tv.x * v0.x + tv.y * v0.y + tv.z * v0.z + tv.w * v0.w;
            a1 += tv.x * v1.x + tv.y * v1.y + tv.z * v1.z + tv.w * v1.w;
            a2 += tv.x * v2.x + tv.y * v2.y + tv.z * v2.z + tv.w * v2.w;
            a3 += tv.x * v3.x + tv.y * v3.y + tv.z * v3.z + tv.w * v3.w;
        }
        float4* yp4 = reinterpret_cast<float4*>(y1 + (size_t) t * (size_t) y1_ld + (size_t) o);
        float4 cur = *yp4;
        cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
        *yp4 = cur;
    }
}

template <typename W = float>
__global__ void lora_proj_b_gdn_ab_epilogue_kernel(const float* __restrict__ tmp_a, const W* __restrict__ b_a,
                                                     int rank_a, const float* __restrict__ tmp_b,
                                                     const W* __restrict__ b_b, int rank_b,
                                                     const float* __restrict__ alpha, const float* __restrict__ beta,
                                                     const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                     float* __restrict__ gate_out, float* __restrict__ beta_out,
                                                     int hv, int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int t = idx / hv;
    const int h = idx % hv;
    float da = 0.0f;
    if (b_a != nullptr) {
        const float* ta = tmp_a + (size_t) t * (size_t) rank_a;
        const W* ba = b_a + (size_t) h * (size_t) rank_a;
        for (int r = 0; r < rank_a; ++r) da += ta[r] * load_w(ba + r);
    }
    float db = 0.0f;
    if (b_b != nullptr) {
        const float* tb = tmp_b + (size_t) t * (size_t) rank_b;
        const W* bb = b_b + (size_t) h * (size_t) rank_b;
        for (int r = 0; r < rank_b; ++r) db += tb[r] * load_w(bb + r);
    }
    const float a = alpha[idx] + da + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx] + db;
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

template <typename W = float>
__global__ void lora_proj_b_pair_swiglu_vec4_kernel(const float* __restrict__ tmp_g, const W* __restrict__ b_g,
                                                    const float* __restrict__ tmp_u, const W* __restrict__ b_u,
                                                    float* __restrict__ gate, const float* __restrict__ up,
                                                    int n_ff, int rank) {
    const int o4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = o4 << 2;
    const int t = blockIdx.y;
    if (o >= n_ff) return;
    const int rank4 = rank >> 2;
    const float4* tg4 = reinterpret_cast<const float4*>(tmp_g + (size_t) t * (size_t) rank);
    const float4* tu4 = reinterpret_cast<const float4*>(tmp_u + (size_t) t * (size_t) rank);
    const W* bg0 = b_g + (size_t) (o + 0) * (size_t) rank;
    const W* bg1 = b_g + (size_t) (o + 1) * (size_t) rank;
    const W* bg2 = b_g + (size_t) (o + 2) * (size_t) rank;
    const W* bg3 = b_g + (size_t) (o + 3) * (size_t) rank;
    const W* bu0 = b_u + (size_t) (o + 0) * (size_t) rank;
    const W* bu1 = b_u + (size_t) (o + 1) * (size_t) rank;
    const W* bu2 = b_u + (size_t) (o + 2) * (size_t) rank;
    const W* bu3 = b_u + (size_t) (o + 3) * (size_t) rank;
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    for (int r4 = 0; r4 < rank4; ++r4) {
        const float4 vg = tg4[r4];
        const float4 vu = tu4[r4];
        const float4 g0 = load_w4(bg0 + (r4 << 2)), g1 = load_w4(bg1 + (r4 << 2));
        const float4 g2 = load_w4(bg2 + (r4 << 2)), g3 = load_w4(bg3 + (r4 << 2));
        const float4 u0 = load_w4(bu0 + (r4 << 2)), u1 = load_w4(bu1 + (r4 << 2));
        const float4 u2 = load_w4(bu2 + (r4 << 2)), u3 = load_w4(bu3 + (r4 << 2));
        dg0 += vg.x * g0.x + vg.y * g0.y + vg.z * g0.z + vg.w * g0.w;
        dg1 += vg.x * g1.x + vg.y * g1.y + vg.z * g1.z + vg.w * g1.w;
        dg2 += vg.x * g2.x + vg.y * g2.y + vg.z * g2.z + vg.w * g2.w;
        dg3 += vg.x * g3.x + vg.y * g3.y + vg.z * g3.z + vg.w * g3.w;
        du0 += vu.x * u0.x + vu.y * u0.y + vu.z * u0.z + vu.w * u0.w;
        du1 += vu.x * u1.x + vu.y * u1.y + vu.z * u1.z + vu.w * u1.w;
        du2 += vu.x * u2.x + vu.y * u2.y + vu.z * u2.z + vu.w * u2.w;
        du3 += vu.x * u3.x + vu.y * u3.y + vu.z * u3.z + vu.w * u3.w;
    }
    const size_t idx = (size_t) t * (size_t) n_ff + (size_t) o;
    float4* g4p = reinterpret_cast<float4*>(gate + idx);
    const float4* u4p = reinterpret_cast<const float4*>(up + idx);
    const float4 gv = *g4p;
    const float4 uv = *u4p;
    const float gx = gv.x + dg0, gy = gv.y + dg1, gz = gv.z + dg2, gw = gv.w + dg3;
    float4 out;
    out.x = __fdividef(gx, 1.0f + __expf(-gx)) * (uv.x + du0);
    out.y = __fdividef(gy, 1.0f + __expf(-gy)) * (uv.y + du1);
    out.z = __fdividef(gz, 1.0f + __expf(-gz)) * (uv.z + du2);
    out.w = __fdividef(gw, 1.0f + __expf(-gw)) * (uv.w + du3);
    *g4p = out;
}

std::string g_coda_sel = "universal";

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, LoopTarget target, const detail::GdnVheadGeometry& vhead_geom,
                        float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot, LoopLoraPair& dst,
                        std::string& err, int* reordered_count = nullptr,
                        std::set<std::string>* consumed = nullptr) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    if (consumed != nullptr) {
        consumed->insert(ita->first);
        consumed->insert(itb->first);
    }
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    std::vector<float> a_buf = ta.data;
    std::vector<float> b_buf = tb.data;
    bool did_reorder = false;
    if (!detail::reorder_gdn_lora_for_gguf(target, vhead_geom, rank, in_dim, out_dim, a_buf, b_buf, err,
                                           &did_reorder)) {
        return false;
    }
    if (did_reorder && reordered_count != nullptr) ++(*reordered_count);
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            if (consumed != nullptr) {
                consumed->insert(itp->first);
                consumed->insert(itr->first);
            }
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                b_buf[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    dst.a = st.upload_f32(a_buf, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    if (loop_weight_bf16_cfg()) {
        dst.a_bf16 = st.upload_bf16(a_buf, err);
        if (!dst.a_bf16) return false;
        dst.b_eff_bf16 = st.upload_bf16(b_eff, err);
        if (!dst.b_eff_bf16) return false;
    }
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

// Load the verifier's fixed execution context before the adapter is published.
bool finish_store(LoopAdapterStore& st, LoopAdapter& cfg, int total_hooks, int max_in_dim, std::string& err) {
    st.max_f16_in_dim = max_in_dim;
    LoopAdapterExecCtx& verifier = st.roles[(int) LoopAdapterRole::Verifier];
    if (!verifier.init(st.device, (int) cfg.hc, cfg.hc_dim, max_in_dim, false, err)) {
        st.reset();
        return false;
    }
    if (st.bridges[0].norm != nullptr && dflash_bridges_on()) {
        // Lazy fatbin loading during stream capture can fail on HIP. Warm this kernel
        // on each device while loading the adapter, before any graph is captured.
        cudaError_t e = cudaMemset(verifier.d_ws_ns, 0, 2560 * sizeof(float));
        if (e == cudaSuccess) {
            const auto& bridge = st.bridges[0];
            dflash_bridge_kernel<<<1, 256>>>(verifier.d_ws_ns, 2560, bridge.norm, bridge.a, bridge.b);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: DFlash bridge warm-up failed: ") + cudaGetErrorString(e);
            st.reset();
            return false;
        }
    }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// strata_dual_coda_loop_v1 (03_train_dual_coda_loop.py): mixers.{il}.{norm,mix_a,mix_b,gate}, core_lora.pass_{1,2}.{il}.
// {attn,mlp}_{a,b}, coda_lora.{sel}.{il}.{attn,mlp}_{a,b}, meta.cd_omega. Every LoRA delta is scaled by 0.25.
bool upload_dual_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& T, LoopAdapter& cfg,
                       int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    const int hc_dim = (int) cfg.hc_dim;
    const int core_len = cfg.core_end - cfg.core_start;
    const int extra_p = cfg.num_passes - 1;
    if (extra_p > 2) { err = "loop_adapter: the dual-coda file holds core_lora.pass_1 and pass_2 only (--loop-passes <= 3)"; return false; }
    auto get = [&](const std::string& n) -> const HostTensor* {
        auto it = T.find(n);
        if (it == T.end()) { err = "loop_adapter: missing tensor '" + n + "'"; return nullptr; }
        return &it->second;
    };
    {
        std::vector<float> zeros((size_t) hc_dim, 0.0f);
        st.d_zero = st.upload_f32(zeros, err);
        if (!st.d_zero) return false;
    }
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor *nw = get(p + "norm.weight"), *ma = get(p + "mix_a.weight"), *mb = get(p + "mix_b.weight"),
                         *gt = get(p + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int) nw->data.size() != hc_dim || ma->shape.size() != 2 || ma->shape[1] != hc_dim || mb->shape.size() != 2 ||
            mb->shape[0] != hc_dim || mb->shape[1] != ma->shape[0] || (int) gt->data.size() != hc_dim) {
            err = "loop_adapter: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        std::vector<float> w1(nw->data), gs(gt->data);
        for (float& v : w1) v += 1.0f;                       // rms_norm_f32(delta, 1 + mix_norm)
        for (float& v : gs) v = 1.0f / (1.0f + std::exp(-v));  // g = sigmoid(mix_gate)
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        float* g = st.upload_f32(gs, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b || !g) return false;
        if (loop_weight_bf16_cfg()) {
            mx.mix_a_bf16 = st.upload_bf16(ma->data, err);
            mx.mix_b_bf16 = st.upload_bf16(mb->data, err);
            if (!mx.mix_a_bf16 || !mx.mix_b_bf16) return false;
        }
        mx.g_eff.assign((size_t) extra_p, g);
        mx.dk_eff.assign((size_t) extra_p, st.d_zero);
    }
    auto pair = [&](const std::string& an, const std::string& bn, LoopLoraPair& dst) -> bool {
        const HostTensor *ta = get(an), *tb = get(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] || ta->shape[0] > kMaxRank) {
            err = "loop_adapter: invalid LoRA shapes for " + an;
            return false;
        }
        std::vector<float> b_eff(tb->data);
        for (float& v : b_eff) v *= kLoraScale;
        dst.a = st.upload_f32(ta->data, err);
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.a || !dst.b_eff) return false;
        if (loop_weight_bf16_cfg()) {
            dst.a_bf16 = st.upload_bf16(ta->data, err);
            dst.b_eff_bf16 = st.upload_bf16(b_eff, err);
            if (!dst.a_bf16 || !dst.b_eff_bf16) return false;
        }
        dst.rank = (int) ta->shape[0];
        dst.in_dim = (int) ta->shape[1];
        dst.out_dim = (int) tb->shape[0];
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const char* kinds[2] = {"attn", "mlp"};
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "core_lora.pass_" + std::to_string(p + 1) + "." + std::to_string(cfg.core_start + i) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight",
                          st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]]))
                    return false;
            }
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) {
            const std::string b = "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." + kinds[k];
            if (!pair(b + "_a.weight", b + "_b.weight", st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]])) return false;
        }
    const HostTensor* cd = get("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));   // .clamp(0, 1)
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) { err = "loop_adapter: meta.cd_omega is shorter than the coda"; return false; }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err, bool warn_unread = false) {
    st.reset();
    st.device = dev;
    if (cfg.dual_coda) {
        int total_hooks = 0, max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) { st.reset(); return false; }
        return finish_store(st, cfg, total_hooks, max_in_dim, err);
    }

    std::set<std::string> consumed;
    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        consumed.insert(name);
        return &it->second;
    };
    auto find_opt = [&](const std::string& name) {
        auto it = tensors.find(name);
        if (it != tensors.end()) consumed.insert(name);
        return it;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = find_opt("workspace_entry.g_state_pass");
        auto it_gsr = find_opt("workspace_entry.g_state_rem");
        auto it_gmp = find_opt("workspace_entry.g_mix_pass");
        auto it_gmr = find_opt("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        if (loop_weight_bf16_cfg()) {
            mx.mix_a_bf16 = st.upload_bf16(ma->data, err);
            mx.mix_b_bf16 = st.upload_bf16(mb->data, err);
            if (!mx.mix_a_bf16 || !mx.mix_b_bf16) { st.reset(); return false; }
        }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = find_opt(pfx + "gamma_pass");
        auto it_gr = find_opt(pfx + "gamma_rem");
        auto it_dp = find_opt(pfx + "dkappa_pass");
        auto it_dr = find_opt(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    const detail::GdnVheadGeometry vhead_geom{
        (int) strata::core::kCompiledGeometry.ssm_k_heads,
        (int) strata::core::kCompiledGeometry.ssm_v_heads,
        (int) strata::core::kCompiledGeometry.ssm_state_size,
    };
    const bool vhead_selfcheck = []() {
        const char* e = std::getenv("STRATA_LOOP_VHEAD_SELFCHECK");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (vhead_selfcheck) {
        if (!detail::verify_vhead_reorder_selfcheck(vhead_geom, err)) { st.reset(); return false; }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int reordered_tensors = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), (LoopTarget) t, vhead_geom,
                                        cfg.lora_alpha, p_idx, rem_idx, per_pass_cond, max_slot, dst, err,
                                        &reordered_tensors, &consumed)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), (LoopTarget) t, vhead_geom,
                                    cfg.lora_alpha, -1, -1, false, max_slot, dst, err, &reordered_tensors,
                                    &consumed)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    if (vhead_selfcheck) {
        static std::atomic_flag logged_sites = ATOMIC_FLAG_INIT;
        if (!logged_sites.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr, "loop_adapter: vhead selfcheck reordered %d LoRA sites (passes=%d)\n",
                         reordered_tensors, num_passes);
        }
    }

    {
        std::set<std::string> names;
        for (const auto& [name, _] : tensors) names.insert(name);
        const auto missing = detail::missing_dflash_bridges(names);
        bool valid = missing.empty() && cfg.n_embd == 2560;
        if (valid) {
            for (int layer : {25, 35, 45}) {
                const std::string p = "dflash_bridges.layer_" + std::to_string(layer) + ".";
                valid = valid && tensors.at(p + "norm.weight").shape == std::vector<int64_t>{2560} &&
                        tensors.at(p + "proj_a").shape == std::vector<int64_t>({64, 2560}) &&
                        tensors.at(p + "proj_b").shape == std::vector<int64_t>({2560, 64});
            }
        }
        if (!valid) {
            if (warn_unread) std::fprintf(stderr, "%s\n", detail::disabled_dflash_bridges_message(missing).c_str());
        } else {
            const int layers[] = {25, 35, 45};
            for (int i = 0; i < 3; ++i) {
                const std::string p = "dflash_bridges.layer_" + std::to_string(layers[i]) + ".";
                auto& bridge = st.bridges[i];
                bridge.norm = st.upload_f32(tensors.at(p + "norm.weight").data, err);
                bridge.a = st.upload_f32(tensors.at(p + "proj_a").data, err);
                bridge.b = st.upload_f32(tensors.at(p + "proj_b").data, err);
                if (!bridge.norm || !bridge.a || !bridge.b) { st.reset(); return false; }
            }
            for (const auto& name : detail::dflash_bridge_names()) consumed.insert(name);
        }
    }

    if (warn_unread) {
        std::vector<std::string> all_names;
        all_names.reserve(tensors.size());
        for (const auto& [name, _] : tensors) all_names.push_back(name);
        std::vector<std::string> bridges, other;
        detail::partition_unread_loop_tensors(all_names, consumed, bridges, other);
        detail::log_unread_loop_tensors(bridges, other);
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    return finish_store(st, cfg, total_hooks, max_in_dim, err);
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

void loop_dflash_bridge(float* taps, int64_t stride, int n_rows, int layer, void* stream, LoopAdapterRole role) {
    if (!dflash_bridges_on()) return;
    const int index = layer == 25 ? 0 : layer == 35 ? 1 : layer == 45 ? 2 : -1;
    if (index < 0 || n_rows <= 0) return;
    LoopAdapterStore& st = current_store();
    (void) require_role(st, role);
    const auto& bridge = st.bridges[index];
    if (bridge.norm == nullptr) return;
    dflash_bridge_kernel<<<n_rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(taps, stride, bridge.norm, bridge.a, bridge.b);
}

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_prepare_batch(std::string& err, bool with_concurrent_prefill) {
    auto resolve = [&](auto fn, const char* name) {
#if defined(STRATA_USE_HIP)
        hipFuncAttributes attrs{};
        const auto e = hipFuncGetAttributes(&attrs, reinterpret_cast<const void*>(fn));
#else
        cudaFuncAttributes attrs{};
        const auto e = cudaFuncGetAttributes(&attrs, fn);
#endif
        if (e == cudaSuccess) return true;
        err = std::string("loop_adapter: warm-load ") + name + ": " + cudaGetErrorString(e);
        return false;
    };
#define STRATA_LOOP_RESOLVE(fn) resolve(fn, #fn)
    if (!(STRATA_LOOP_RESOLVE(grouped_rmsnorm_kernel) &&
          STRATA_LOOP_RESOLVE(lora_proj_a_f32_kernel<float>) &&
          STRATA_LOOP_RESOLVE(workspace_proj_a_kernel) &&
          STRATA_LOOP_RESOLVE(lora_proj_b_add_kernel<float>) &&
          STRATA_LOOP_RESOLVE(workspace_combine_kernel) &&
          STRATA_LOOP_RESOLVE(mixer_combine_kernel<float>) &&
          STRATA_LOOP_RESOLVE(workspace_combine_delta_kernel) &&
          STRATA_LOOP_RESOLVE(mixer_combine_delta_kernel) &&
          STRATA_LOOP_RESOLVE(gdn_ab_epilogue_kernel) &&
          STRATA_LOOP_RESOLVE(loop_cd_hidden_per_tok_kernel) &&
          STRATA_LOOP_RESOLVE(dual_mix_norm_kernel) &&
          STRATA_LOOP_RESOLVE(silu_inplace_kernel) &&
          STRATA_LOOP_RESOLVE(scale_rows_flag_kernel) &&
          STRATA_LOOP_RESOLVE(workspace_dual_rmsnorm_kernel) &&
          STRATA_LOOP_RESOLVE(workspace_proj_a_vec4_kernel<4>) &&
          STRATA_LOOP_RESOLVE(workspace_combine_vec4_kernel) &&
          STRATA_LOOP_RESOLVE(mixer_combine_vec4_kernel<float>) &&
          STRATA_LOOP_RESOLVE((lora_proj_a_f32_vec4_kernel<4, float>)) &&
          STRATA_LOOP_RESOLVE((lora_proj_a_f32_vec4_kernel<8, float>)) &&
          STRATA_LOOP_RESOLVE(lora_proj_b_add_vec4_kernel<float>) &&
          STRATA_LOOP_RESOLVE((lora_proj_a_pair_f32_kernel<4, float>)) &&
          STRATA_LOOP_RESOLVE(lora_proj_b_pair_add_vec4_kernel<float>) &&
          STRATA_LOOP_RESOLVE(lora_proj_b_gdn_ab_epilogue_kernel<float>) &&
          STRATA_LOOP_RESOLVE(lora_proj_b_pair_swiglu_vec4_kernel<float>)))
        return false;
    if (loop_weight_bf16_cfg()) {
        if (!(STRATA_LOOP_RESOLVE(lora_proj_a_f32_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE(lora_proj_b_add_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE(mixer_combine_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE(mixer_combine_vec4_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE((lora_proj_a_f32_vec4_kernel<4, uint16_t>)) &&
              STRATA_LOOP_RESOLVE((lora_proj_a_f32_vec4_kernel<8, uint16_t>)) &&
              STRATA_LOOP_RESOLVE(lora_proj_b_add_vec4_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE((lora_proj_a_pair_f32_kernel<4, uint16_t>)) &&
              STRATA_LOOP_RESOLVE(lora_proj_b_pair_add_vec4_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE(lora_proj_b_gdn_ab_epilogue_kernel<uint16_t>) &&
              STRATA_LOOP_RESOLVE(lora_proj_b_pair_swiglu_vec4_kernel<uint16_t>)))
            return false;
    }
#undef STRATA_LOOP_RESOLVE
    if (with_concurrent_prefill) {
        LoopAdapterStore& st = current_store();
        LoopAdapterExecCtx& verifier = st.roles[(int) LoopAdapterRole::Verifier];
        LoopAdapterExecCtx& prefill = st.roles[(int) LoopAdapterRole::Prefill];
        if (!st.ready || !verifier.ready || verifier.blas == nullptr) {
            err = "loop_adapter: verifier execution context is incomplete; concurrent loop-batch requires a "
                  "cuBLAS/hipBLAS handle";
            return false;
        }
        if (!prefill.ready &&
            !prefill.init(st.device, (int) g_pub.hc, g_pub.hc_dim, st.max_f16_in_dim, true, err))
            return false;
        if (!loop_adapter_contexts_are_separate(&verifier, &prefill) ||
            prefill.d_lora_tmp == verifier.d_lora_tmp || prefill.d_sh_lora_tmp == verifier.d_sh_lora_tmp ||
            prefill.d_f16_tmp == verifier.d_f16_tmp || prefill.d_ws_ns == verifier.d_ws_ns ||
            prefill.d_ws_na == verifier.d_ws_na || prefill.d_ws_rms == verifier.d_ws_rms ||
            prefill.blas == verifier.blas) {
            prefill.reset();
            err = "loop_adapter: concurrent prefill and verifier execution contexts are not isolated";
            return false;
        }
    }
    return true;
}

bool loop_adapter_role_context_ready(LoopAdapterRole role) {
    const LoopAdapterStore& st = current_store();
    const int index = loop_adapter_role_index(role);
    return index >= 0 && index < 2 && st.roles[index].ready;
}

bool loop_adapter_concurrent_contexts_ready() {
    const LoopAdapterStore& st = current_store();
    const auto& verifier = st.roles[(int) LoopAdapterRole::Verifier];
    const auto& prefill = st.roles[(int) LoopAdapterRole::Prefill];
    return st.ready && verifier.ready && prefill.ready &&
           loop_adapter_contexts_are_separate(&verifier, &prefill) && verifier.d_lora_tmp != nullptr &&
           verifier.d_sh_lora_tmp != nullptr && verifier.d_f16_tmp != nullptr && verifier.d_ws_ns != nullptr &&
           verifier.d_ws_na != nullptr && verifier.d_ws_rms != nullptr && prefill.d_lora_tmp != nullptr &&
           prefill.d_sh_lora_tmp != nullptr && prefill.d_f16_tmp != nullptr && prefill.d_ws_ns != nullptr &&
           prefill.d_ws_na != nullptr && prefill.d_ws_rms != nullptr && verifier.d_lora_tmp != prefill.d_lora_tmp &&
           verifier.d_sh_lora_tmp != prefill.d_sh_lora_tmp && verifier.d_f16_tmp != prefill.d_f16_tmp &&
           verifier.d_ws_ns != prefill.d_ws_ns && verifier.d_ws_na != prefill.d_ws_na &&
           verifier.d_ws_rms != prefill.d_ws_rms && verifier.blas != nullptr && prefill.blas != nullptr &&
           verifier.blas != prefill.blas;
}

void loop_adapter_batch_capture(bool active) { g_batch_capture = active; }

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err, bool cd_thinking,
                       int32_t think_start_id, int32_t think_end_id) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (cd_thinking && (think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id)) {
        err = "loop_adapter: --loop-cd-think-ids requires two distinct non-negative token IDs";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, max_passes, t_max, mode.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            detail::LoopSidecarConfig sc;
            sc.core_start = cfg.core_start;
            sc.core_end = cfg.core_end;
            sc.coda_lora_layers = cfg.coda_lora_layers;
            sc.max_passes = cfg.max_passes;
            sc.t_max = cfg.t_max;
            sc.lora_alpha = cfg.lora_alpha;
            sc.per_pass_conditioning = per_pass_cond;
            sc.mode = cfg.mode;
            if (detail::parse_loop_sidecar_json(jtxt, sc)) {
                cfg.core_start = sc.core_start;
                cfg.core_end = sc.core_end;
                cfg.coda_lora_layers = sc.coda_lora_layers;
                cfg.max_passes = sc.max_passes;
                cfg.t_max = sc.t_max;
                cfg.lora_alpha = sc.lora_alpha;
                per_pass_cond = sc.per_pass_conditioning;
                cfg.mode = sc.mode;
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    std::map<std::string, std::string> meta;
    if (!load_safetensors_cpu(safetensors_path, tensors, err, &meta)) return false;

    // The owner's Qwen4-35B-A3B-Loop.safetensors: metadata format = strata_dual_coda_loop_v1.
    if (meta.count("format") != 0 && meta["format"] == "strata_dual_coda_loop_v1") {
        auto range = [&](const char* key, int& lo, int& hi_excl) {
            const auto it = meta.find(key);   // "12..27" (inclusive)
            int a = 0, b = 0;
            if (it == meta.end() || std::sscanf(it->second.c_str(), "%d..%d", &a, &b) != 2) return false;
            lo = a;
            hi_excl = b + 1;
            return true;
        };
        int cs = 0, ce = 0, ds = 0, de = 0;
        if (!range("core_layers", cs, ce) || !range("coda_layers", ds, de) || ds != ce) {
            err = "loop_adapter: dual-coda metadata core_layers / coda_layers missing or not adjacent";
            return false;
        }
        if (g_coda_sel != "universal" && g_coda_sel != "compact") {
            err = "loop_adapter: coda selection must be 'universal' or 'compact' (got '" + g_coda_sel + "')";
            return false;
        }
        if (num_passes > 3) {
            err = "loop_adapter: the dual-coda file supports --loop-passes 2 or 3";
            return false;
        }
        cfg.dual_coda = true;
        cfg.core_start = cs;
        cfg.core_end = ce;
        cfg.coda_lora_layers = de - ds;
        cfg.coda_sel = g_coda_sel;
        cfg.mode = "dual_coda";
        cfg.t_max = 3;
        // LoopCD-Hidden is not part of this format; the per-token flag is "seen </think>" (sticky), see loop_adapter.hpp.
        // (cd_omega stays non-zero so the callers' "LoopCD on" test uploads the per-token flag vector; the cd-hidden kernels are no-ops here)
        cfg.cd_omega = 1.0f;
        cfg.cd_thinking = true;
        cfg.think_start_id = kLoopStickyClose;
        cfg.think_end_id = 248069;
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err, /*warn_unread=*/true)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[320];
    if (cfg.cd_thinking) {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f cd_thinking=1(%d,%d)",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.cd_omega, (int) cfg.think_start_id, (int) cfg.think_end_id);
    } else {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f", cfg.num_passes,
                      cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks, cfg.mode.c_str(),
                      cfg.cd_omega);
    }
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;   // (dual_coda, coda_sel, core range and cd table travel in the copy)
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream, LoopAdapterRole role) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (la.dual_coda) {   // the trainer restarts every extra pass from the core's entry state (R_entries[12])
        if (R_out != anchor)
            cudaMemcpyAsync(R_out, anchor, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        return;
    }
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (!g_batch_capture && n_tok >= kCublasMinTok && ctx.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(ctx.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        const bool fuse_ws = !use_blas && loop_decode_fuse_cfg() && (hc_dim & 3) == 0 && (n_embd & 3) == 0 &&
                             (rank & 3) == 0 && is_vec4_ptr(a_ptr) && is_vec4_ptr(s_ptr) && is_vec4_ptr(o_ptr);
        if (fuse_ws) {
            workspace_dual_rmsnorm_kernel<<<dim3((unsigned) (2 * hc), (unsigned) nt), 256, 0, cs>>>(
                s_ptr, a_ptr, st.we.norm_s_w, st.we.norm_a_w, ctx.d_ws_ns, ctx.d_ws_na, ctx.d_ws_rms, n_embd, hc,
                kRmsEps);
            if ((rank & 3) == 0) {
                workspace_proj_a_vec4_kernel<4><<<dim3((unsigned) (rank / 4), (unsigned) nt), 256, 0, cs>>>(
                    ctx.d_ws_ns, ctx.d_ws_na, st.we.entry_a, ctx.d_lora_tmp, hc_dim, rank);
            } else {
                workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    ctx.d_ws_ns, ctx.d_ws_na, st.we.entry_a, ctx.d_lora_tmp, hc_dim, rank);
            }
            workspace_combine_vec4_kernel<<<dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, ctx.d_ws_ns, ctx.d_ws_rms, ctx.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
            continue;
        }

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, ctx.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, ctx.d_ws_na, ctx.d_ws_rms, n_embd, hc, kRmsEps);
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        ctx.d_ws_ns, hc_dim, &zero, ctx.d_lora_tmp, rank);
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        ctx.d_ws_na, hc_dim, &one, ctx.d_lora_tmp, rank);
            // Reuse this role's second workspace as delta [nt, hc_dim] = tmp @ entry_b^T.
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, ctx.d_lora_tmp,
                        rank, &zero, ctx.d_ws_na, hc_dim);
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, ctx.d_ws_ns, ctx.d_ws_rms, ctx.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                ctx.d_ws_ns, ctx.d_ws_na, st.we.entry_a, ctx.d_lora_tmp, hc_dim, rank);
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, ctx.d_ws_ns, ctx.d_ws_rms, ctx.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream, LoopAdapterRole role) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const bool use_blas = (!g_batch_capture && n_tok >= kCublasMinTok && ctx.blas != nullptr);
    const bool use_bf16 = loop_weight_bf16_cfg() && mx.mix_a_bf16 != nullptr && mx.mix_b_bf16 != nullptr;
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(ctx.blas, cs);

    if (la.dual_coda) {
        // R_out = x + sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - x) * (1 + norm))))   (trainer: apply_mixer)
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
            const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            dual_mix_norm_kernel<<<(unsigned) nt, 256, 0, cs>>>(x_ptr, mp_ptr, mx.norm_w, ctx.d_ws_ns, hc_dim, kRmsEps);
            if (use_blas) {
                cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, ctx.d_ws_ns,
                            hc_dim, &zero, ctx.d_lora_tmp, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(ctx.d_lora_tmp, nt * rank);
                cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, ctx.d_lora_tmp,
                            rank, &zero, ctx.d_ws_na, hc_dim);
                mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, ctx.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            } else if (use_bf16) {
                lora_proj_a_f32_kernel<uint16_t><<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    ctx.d_ws_ns, hc_dim, mx.mix_a_bf16, ctx.d_lora_tmp, hc_dim, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(ctx.d_lora_tmp, nt * rank);
                mixer_combine_kernel<uint16_t><<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, ctx.d_lora_tmp, mx.mix_b_bf16, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx],
                    o_ptr, hc_dim, rank);
            } else {
                lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    ctx.d_ws_ns, hc_dim, mx.mix_a, ctx.d_lora_tmp, hc_dim, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(ctx.d_lora_tmp, nt * rank);
                mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, ctx.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank);
            }
        }
        return;
    }

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, ctx.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, ctx.d_ws_ns,
                        hc_dim, &zero, ctx.d_lora_tmp, rank);
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, ctx.d_lora_tmp, rank,
                        &zero, ctx.d_ws_na, hc_dim);
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, ctx.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
        } else if (loop_decode_fuse_cfg() && (hc_dim & 3) == 0 && (rank & 3) == 0 && is_vec4_ptr(x_ptr) &&
                   is_vec4_ptr(o_ptr)) {
            if (use_bf16) {
                if ((rank & 7) == 0 && rank >= 32) {
                    lora_proj_a_f32_vec4_kernel<8, uint16_t><<<dim3((unsigned) (rank / 8), (unsigned) nt), 256, 0, cs>>>(
                        ctx.d_ws_ns, hc_dim, mx.mix_a_bf16, ctx.d_lora_tmp, hc_dim, rank);
                } else {
                    lora_proj_a_f32_vec4_kernel<4, uint16_t><<<dim3((unsigned) (rank / 4), (unsigned) nt), 256, 0, cs>>>(
                        ctx.d_ws_ns, hc_dim, mx.mix_a_bf16, ctx.d_lora_tmp, hc_dim, rank);
                }
                mixer_combine_vec4_kernel<uint16_t><<<dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, ctx.d_lora_tmp, mx.mix_b_bf16, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx],
                    o_ptr, hc_dim, rank);
            } else {
                if ((rank & 7) == 0 && rank >= 32) {
                    lora_proj_a_f32_vec4_kernel<8><<<dim3((unsigned) (rank / 8), (unsigned) nt), 256, 0, cs>>>(
                        ctx.d_ws_ns, hc_dim, mx.mix_a, ctx.d_lora_tmp, hc_dim, rank);
                } else {
                    lora_proj_a_f32_vec4_kernel<4><<<dim3((unsigned) (rank / 4), (unsigned) nt), 256, 0, cs>>>(
                        ctx.d_ws_ns, hc_dim, mx.mix_a, ctx.d_lora_tmp, hc_dim, rank);
                }
                mixer_combine_vec4_kernel<<<dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, ctx.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank);
            }
        } else if (use_bf16) {
            lora_proj_a_f32_kernel<uint16_t><<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                ctx.d_ws_ns, hc_dim, mx.mix_a_bf16, ctx.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<uint16_t><<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, ctx.d_lora_tmp, mx.mix_b_bf16, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                ctx.d_ws_ns, hc_dim, mx.mix_a, ctx.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, ctx.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream, LoopAdapterRole role) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? ctx.d_sh_lora_tmp : ctx.d_lora_tmp;
    // Note: shared_expert in verify decode runs on a side stream (n_tok <= 8); prefill is single-stream.
    const bool use_blas = (!g_batch_capture && n_tok >= kCublasMinTok && ctx.blas != nullptr);
    const bool use_bf16 = loop_weight_bf16_cfg() && lp->a_bf16 != nullptr && lp->b_eff_bf16 != nullptr;
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(ctx.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else if (loop_decode_fuse_cfg() && (lp->in_dim & 3) == 0 && (x_ld & 3) == 0 && (lp->rank & 3) == 0 &&
                   is_vec4_ptr(xp) && is_vec4_ptr(lp->a)) {
            if (use_bf16) {
                if ((lp->rank & 7) == 0 && lp->rank >= 32) {
                    lora_proj_a_f32_vec4_kernel<8, uint16_t><<<dim3((unsigned) (lp->rank / 8), (unsigned) nt), 256, 0, cs>>>(
                        xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank);
                } else {
                    lora_proj_a_f32_vec4_kernel<4, uint16_t><<<dim3((unsigned) (lp->rank / 4), (unsigned) nt), 256, 0, cs>>>(
                        xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank);
                }
                if ((lp->out_dim & 3) == 0 && (y_ld & 3) == 0 && is_vec4_ptr(yp) && is_vec4_ptr(lp->b_eff_bf16)) {
                    lora_proj_b_add_vec4_kernel<uint16_t><<<dim3((unsigned) (((lp->out_dim >> 2) + 255) / 256), (unsigned) nt),
                                                            256, 0, cs>>>(tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim,
                                                                          lp->rank);
                } else {
                    lora_proj_b_add_kernel<uint16_t><<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                        tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank);
                }
            } else {
                if ((lp->rank & 7) == 0 && lp->rank >= 32) {
                    lora_proj_a_f32_vec4_kernel<8><<<dim3((unsigned) (lp->rank / 8), (unsigned) nt), 256, 0, cs>>>(
                        xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank);
                } else {
                    lora_proj_a_f32_vec4_kernel<4><<<dim3((unsigned) (lp->rank / 4), (unsigned) nt), 256, 0, cs>>>(
                        xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank);
                }
                if ((lp->out_dim & 3) == 0 && (y_ld & 3) == 0 && is_vec4_ptr(yp) && is_vec4_ptr(lp->b_eff)) {
                    lora_proj_b_add_vec4_kernel<<<dim3((unsigned) (((lp->out_dim >> 2) + 255) / 256), (unsigned) nt),
                                                  256, 0, cs>>>(tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
                } else {
                    lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                        tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
                }
            }
        } else if (use_bf16) {
            lora_proj_a_f32_kernel<uint16_t><<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<uint16_t><<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream, LoopAdapterRole role) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? ctx.d_sh_lora_tmp : ctx.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && ctx.blas != nullptr && ctx.d_f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    const bool use_bf16 = loop_weight_bf16_cfg() && lp->a_bf16 != nullptr && lp->b_eff_bf16 != nullptr;
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(ctx.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, ctx.d_f16_tmp,
                                                                                     lp->in_dim, nt);
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        ctx.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else if (use_bf16) {
            lora_proj_a_f16_kernel<uint16_t><<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<uint16_t><<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_adapter_set_coda(const std::string& sel) { g_coda_sel = sel; }

void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag, LoopAdapterRole role) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    const bool coda = layer >= g_pub.core_end;
    float cd = 1.0f;
    if (coda && flag != nullptr) {
        const size_t j = (size_t) (layer - g_pub.core_end);
        if (j < g_pub.coda_cd.size()) cd = g_pub.coda_cd[j];
    }
    const bool gate = coda && flag != nullptr && cd != 1.0f;
    LoopAdapterStore& st = current_store();
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = ctx.d_lora_tmp;
    const bool use_blas = (!g_batch_capture && n_tok >= kCublasMinTok && ctx.blas != nullptr);
    const bool use_bf16 = loop_weight_bf16_cfg() && lp->a_bf16 != nullptr && lp->b_eff_bf16 != nullptr;
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(ctx.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas)
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
        else if (use_bf16)
            lora_proj_a_f32_kernel<uint16_t><<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp->a_bf16, tmp, lp->in_dim, lp->rank);
        else
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
        if (gate)
            scale_rows_flag_kernel<<<(unsigned) ((nt * lp->rank + 255) / 256), 256, 0, cs>>>(tmp, lp->rank, nt,
                                                                                             flag + t0, cd);
        if (use_blas)
            cublasSgemm(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        else if (use_bf16)
            lora_proj_b_add_kernel<uint16_t><<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff_bf16, yp, y_ld, lp->out_dim, lp->rank);
        else
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream,
                    LoopAdapterRole role) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega == 0.0f || n_tok <= 0) return;
    (void) require_role(current_store(), role);
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream, LoopAdapterRole role) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega_per_tok == nullptr || n_tok <= 0) return;   // (dual-coda: the flag gates the coda LoRA instead)
    (void) require_role(current_store(), role);
    loop_cd_hidden_per_tok_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0,
                                    static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega_per_tok,
                                                                         (int) la.n_embd, (int) la.hc);
}

bool loop_decode_fuse_active() { return g_batch_capture && loop_decode_fuse_cfg(); }

void loop_lora_add_pair(const float* x, int x_ld, float* y0, int y0_ld, LoopTarget t0, float* y1, int y1_ld,
                        LoopTarget t1, int pass, int64_t layer, int n_tok, void* stream, LoopAdapterRole role) {
    const LoopLoraPair* lp0 = g_pub.lora(pass, layer, t0);
    const LoopLoraPair* lp1 = g_pub.lora(pass, layer, t1);
    if (!lp0 && !lp1) return;
    if (n_tok <= 0) return;
    if (!lp0 || !lp1 || !loop_decode_fuse_cfg() || (!g_batch_capture && n_tok >= kCublasMinTok) ||
        n_tok > kChunkTok || lp0->in_dim != lp1->in_dim || lp0->rank != lp1->rank ||
        (lp0->rank & 3) != 0 || 2 * lp0->rank > kMaxRank || (lp0->in_dim & 3) != 0 || (x_ld & 3) != 0 ||
        (lp0->out_dim & 3) != 0 || (lp1->out_dim & 3) != 0 || (y0_ld & 3) != 0 || (y1_ld & 3) != 0 ||
        !is_vec4_ptr(x) || !is_vec4_ptr(lp0->a) || !is_vec4_ptr(lp1->a) || !is_vec4_ptr(lp0->b_eff) ||
        !is_vec4_ptr(lp1->b_eff) || !is_vec4_ptr(y0) || !is_vec4_ptr(y1)) {
        if (lp0) loop_lora_add(x, x_ld, y0, y0_ld, pass, layer, t0, n_tok, stream, role);
        if (lp1) loop_lora_add(x, x_ld, y1, y1_ld, pass, layer, t1, n_tok, stream, role);
        return;
    }
    LoopAdapterStore& st = current_store();
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh = (t0 == LoopTarget::kShGate || t0 == LoopTarget::kShUp || t0 == LoopTarget::kShDown ||
                        t1 == LoopTarget::kShGate || t1 == LoopTarget::kShUp || t1 == LoopTarget::kShDown);
    float* tmp0 = is_sh ? ctx.d_sh_lora_tmp : ctx.d_lora_tmp;
    float* tmp1 = tmp0 + (size_t) n_tok * (size_t) lp0->rank;
    const int max_out4 = std::max(lp0->out_dim, lp1->out_dim) >> 2;
    const bool use_bf16 = loop_weight_bf16_cfg() && lp0->a_bf16 != nullptr && lp1->a_bf16 != nullptr &&
                          lp0->b_eff_bf16 != nullptr && lp1->b_eff_bf16 != nullptr;
    if (use_bf16) {
        lora_proj_a_pair_f32_kernel<4, uint16_t><<<dim3((unsigned) (lp0->rank / 4), (unsigned) n_tok), 256, 0, cs>>>(
            x, x_ld, lp0->a_bf16, tmp0, lp1->a_bf16, tmp1, lp0->in_dim, lp0->rank);
        lora_proj_b_pair_add_vec4_kernel<uint16_t><<<dim3((unsigned) ((max_out4 + 255) / 256), (unsigned) n_tok), 256,
                                                     0, cs>>>(tmp0, lp0->b_eff_bf16, y0, y0_ld, lp0->out_dim, tmp1,
                                                              lp1->b_eff_bf16, y1, y1_ld, lp1->out_dim, lp0->rank);
    } else {
        lora_proj_a_pair_f32_kernel<4><<<dim3((unsigned) (lp0->rank / 4), (unsigned) n_tok), 256, 0, cs>>>(
            x, x_ld, lp0->a, tmp0, lp1->a, tmp1, lp0->in_dim, lp0->rank);
        lora_proj_b_pair_add_vec4_kernel<<<dim3((unsigned) ((max_out4 + 255) / 256), (unsigned) n_tok), 256, 0, cs>>>(
            tmp0, lp0->b_eff, y0, y0_ld, lp0->out_dim, tmp1, lp1->b_eff, y1, y1_ld, lp1->out_dim, lp0->rank);
    }
}

void loop_gdn_ab_lora_epilogue(const float* x, int x_ld, float* alpha, float* beta, const float* dt, const float* ssm_a,
                               float* gate_out, float* beta_out, int hv, int pass, int64_t layer, int n_tok,
                               void* stream, LoopAdapterRole role) {
    if (n_tok <= 0 || hv <= 0) return;
    const LoopLoraPair* lpa = g_pub.lora(pass, layer, LoopTarget::kGdnA);
    const LoopLoraPair* lpb = g_pub.lora(pass, layer, LoopTarget::kGdnB);
    if (!lpa || !lpb || !loop_decode_fuse_cfg() || (!g_batch_capture && n_tok >= kCublasMinTok) ||
        n_tok > kChunkTok || lpa->in_dim != lpb->in_dim || lpa->rank != lpb->rank || (lpa->rank & 3) != 0 ||
        2 * lpa->rank > kMaxRank || (lpa->in_dim & 3) != 0 || (x_ld & 3) != 0 || lpa->out_dim != hv ||
        lpb->out_dim != hv || !is_vec4_ptr(x) || !is_vec4_ptr(lpa->a) || !is_vec4_ptr(lpb->a)) {
        if (lpa) loop_lora_add(x, x_ld, alpha, hv, pass, layer, LoopTarget::kGdnA, n_tok, stream, role);
        if (lpb) loop_lora_add(x, x_ld, beta, hv, pass, layer, LoopTarget::kGdnB, n_tok, stream, role);
        loop_gdn_ab_epilogue(alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok, stream);
        return;
    }
    LoopAdapterStore& st = current_store();
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp_a = ctx.d_lora_tmp;
    float* tmp_b = tmp_a + (size_t) n_tok * (size_t) lpa->rank;
    const int n = n_tok * hv;
    const bool use_bf16 = loop_weight_bf16_cfg() && lpa->a_bf16 != nullptr && lpb->a_bf16 != nullptr &&
                          lpa->b_eff_bf16 != nullptr && lpb->b_eff_bf16 != nullptr;
    if (use_bf16) {
        lora_proj_a_pair_f32_kernel<4, uint16_t><<<dim3((unsigned) (lpa->rank / 4), (unsigned) n_tok), 256, 0, cs>>>(
            x, x_ld, lpa->a_bf16, tmp_a, lpb->a_bf16, tmp_b, lpa->in_dim, lpa->rank);
        lora_proj_b_gdn_ab_epilogue_kernel<uint16_t><<<(unsigned) ((n + 127) / 128), 128, 0, cs>>>(
            tmp_a, lpa->b_eff_bf16, lpa->rank, tmp_b, lpb->b_eff_bf16, lpb->rank, alpha, beta, dt, ssm_a, gate_out,
            beta_out, hv, n_tok);
    } else {
        lora_proj_a_pair_f32_kernel<4><<<dim3((unsigned) (lpa->rank / 4), (unsigned) n_tok), 256, 0, cs>>>(
            x, x_ld, lpa->a, tmp_a, lpb->a, tmp_b, lpa->in_dim, lpa->rank);
        lora_proj_b_gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, cs>>>(
            tmp_a, lpa->b_eff, lpa->rank, tmp_b, lpb->b_eff, lpb->rank, alpha, beta, dt, ssm_a, gate_out, beta_out, hv,
            n_tok);
    }
}

bool loop_sh_lora_swiglu(const float* x, int x_ld, float* gate, float* up, int n_ff, int pass, int64_t layer,
                         int n_tok, void* stream, LoopAdapterRole role) {
    if (n_tok <= 0 || n_ff <= 0 || !loop_decode_fuse_cfg() || (!g_batch_capture && n_tok >= kCublasMinTok) ||
        n_tok > kChunkTok)
        return false;
    const LoopLoraPair* lpg = g_pub.lora(pass, layer, LoopTarget::kShGate);
    const LoopLoraPair* lpu = g_pub.lora(pass, layer, LoopTarget::kShUp);
    if (!lpg || !lpu || lpg->in_dim != lpu->in_dim || lpg->rank != lpu->rank || (lpg->rank & 3) != 0 ||
        2 * lpg->rank > kMaxRank || (lpg->in_dim & 3) != 0 || (x_ld & 3) != 0 || (n_ff & 3) != 0 ||
        lpg->out_dim != n_ff || lpu->out_dim != n_ff || !is_vec4_ptr(x) || !is_vec4_ptr(lpg->a) ||
        !is_vec4_ptr(lpu->a) || !is_vec4_ptr(lpg->b_eff) || !is_vec4_ptr(lpu->b_eff) || !is_vec4_ptr(gate) ||
        !is_vec4_ptr(up))
        return false;
    LoopAdapterStore& st = current_store();
    LoopAdapterExecCtx& ctx = require_role(st, role);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp_g = ctx.d_sh_lora_tmp;
    float* tmp_u = tmp_g + (size_t) n_tok * (size_t) lpg->rank;
    const bool use_bf16 = loop_weight_bf16_cfg() && lpg->a_bf16 != nullptr && lpu->a_bf16 != nullptr &&
                          lpg->b_eff_bf16 != nullptr && lpu->b_eff_bf16 != nullptr;
    if (use_bf16) {
        lora_proj_a_pair_f32_kernel<4, uint16_t><<<dim3((unsigned) (lpg->rank / 4), (unsigned) n_tok), 256, 0, cs>>>(
            x, x_ld, lpg->a_bf16, tmp_g, lpu->a_bf16, tmp_u, lpg->in_dim, lpg->rank);
        lora_proj_b_pair_swiglu_vec4_kernel<uint16_t><<<dim3((unsigned) (((n_ff >> 2) + 127) / 128), (unsigned) n_tok),
                                                        128, 0, cs>>>(tmp_g, lpg->b_eff_bf16, tmp_u, lpu->b_eff_bf16,
                                                                      gate, up, n_ff, lpg->rank);
    } else {
        lora_proj_a_pair_f32_kernel<4><<<dim3((unsigned) (lpg->rank / 4), (unsigned) n_tok), 256, 0, cs>>>(
            x, x_ld, lpg->a, tmp_g, lpu->a, tmp_u, lpg->in_dim, lpg->rank);
        lora_proj_b_pair_swiglu_vec4_kernel<<<dim3((unsigned) (((n_ff >> 2) + 127) / 128), (unsigned) n_tok), 128, 0,
                                              cs>>>(tmp_g, lpg->b_eff, tmp_u, lpu->b_eff, gate, up, n_ff, lpg->rank);
    }
    return true;
}

}  // namespace strata::kernels
