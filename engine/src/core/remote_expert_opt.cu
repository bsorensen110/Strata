#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/decode_shared_helper.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstring>

#if defined(STRATA_USE_HIP) && defined(__linux__)
namespace strata::core::seabraid_hot_mirror {
namespace {
__global__ void snapshot_replay_kernel(Replay* dst, const volatile Replay* src, const volatile uint32_t* flag) {
    __shared__ int chunks, rows;
    const int i = threadIdx.x;
    if (i == 0) {
        const bool live = *flag != UINT32_MAX;   // a watchdog drain does not publish host results
        chunks = live ? src->chunks : 0;
        rows = live ? src->rows : 0;
        dst->chunks = chunks;
        dst->rows = rows;
        dst->capture = live ? src->capture : 0;
        dst->aborted = !live;
    }
    __syncthreads();
    if (i < chunks) dst->ptr[i] = src->ptr[i];
    if (i <= chunks) dst->start[i] = chunks ? src->start[i] : 0;
    if (i < rows) {
        dst->dst[i] = src->dst[i];
        dst->tok[i] = src->tok[i];
    }
}

__global__ void finish_replay_kernel(float* parts, const Replay* replay, int width) {
    if (blockIdx.x >= (unsigned) replay->rows) return;
    float* row = parts + (size_t) replay->dst[blockIdx.x] * width;
    // The ordinary primary path writes native rows through moe_hit_add (0 + hit), including its signed zero semantics.
    volatile float zero = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) row[c] = zero + row[c];
}

__global__ void capture_output_kernel(float* mapped, const float* out, const Replay* replay, int64_t size) {
    if (!replay->capture) return;
    const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) mapped[i] = out[i];
}
}  // namespace

void snapshot_replay(Replay* dst, const Replay* mapped, const uint32_t* final_flag, void* stream) {
    snapshot_replay_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(dst, mapped, final_flag);
}

void finish_replay(float* parts, const Replay* replay, int rows, int width, void* stream) {
    finish_replay_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(parts, replay, width);
}

void capture_output(float* mapped, const float* out, const Replay* replay, int64_t size, void* stream) {
    capture_output_kernel<<<(unsigned) ((size + 255) / 256), 256, 0, (cudaStream_t) stream>>>(mapped, out, replay, size);
}
}  // namespace strata::core::seabraid_hot_mirror
#endif

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int K = 10, MAXT = strata::kernels::kWindowMaxT, CAP = MAXT * K;   // (a window's rows)
struct ReduceMeta { int32_t row[CAP]; float weight[CAP]; float entry_weight[CAP]; };

bool check(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("remote expert decode optimization: ") + cudaGetErrorString(status);
    return false;
}

__global__ void reduce_experts(const float* parts, const ReduceMeta* meta, float* sum) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float v = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int i = t * K + j, r = meta->row[i];
        if (r >= 0) v += parts[(int64_t) r * H + c] * meta->weight[i];
    }
    sum[(int64_t) t * H + c] = v;
}

// D4: one thread per (token, column); the picks in k order, fmaf from 0 - prefill_reduce_ref's order exactly.
__global__ void prefill_reduce_kernel(const float* rows, const int32_t* row_of, const float* wt, int64_t n_tok, int k,
                                      uint16_t* out16, int32_t* bad) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tok * H) return;
    const int64_t t = i / H, c = i % H;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int32_t r = row_of[t * k + j];
        if (r >= 0) s = fmaf(wt[t * k + j], rows[(int64_t) r * H + c], s);
    }
    const uint16_t h = strata::kernels::f16_from_f32(s);
    if ((h & 0x7C00u) == 0x7C00u) atomicOr(bad, 1);   // inf or NaN in fp16: card 1 must not add it
    out16[i] = h;
}

__global__ void prefill_f16_to_f32_kernel(const uint16_t* x16, float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = strata::kernels::f32_from_f16(x16[i]);
}

// Like the upstream mapped-row copy, also skip rows returned in the remote sum.
template<bool Abortable>
__global__ void copy_cpu_rows(float4* dst, const volatile float4* src, const int32_t* mask,
                              const int32_t* hit_rows, const int32_t* count, const int32_t* aborted) {
    const int row = blockIdx.x;
    __shared__ int skip;
    if (threadIdx.x == 0) {
        int s = Abortable && *aborted;
        if (!s) {
            s = mask[row];
            for (int i = 0; i < *count; ++i) s |= hit_rows[i] == row;
        }
        skip = s;
    }
    __syncthreads();
    const int64_t start = (int64_t) row * (H / 4);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x)
        dst[start + i] = skip ? make_float4(0, 0, 0, 0) : const_cast<const float4*>(src)[start + i];
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
__global__ void add_remote_unless_aborted(float* dst, const float* sum, int64_t n, const int32_t* aborted) {
    const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !*aborted) dst[i] += sum[i];
}
#endif
} // namespace

void prefill_reduce_f16(const float* rows, const int32_t* row_of, const float* wt, int64_t n_tok, int64_t k,
                        uint16_t* out16, int32_t* bad, void* stream) {
    if (n_tok <= 0) return;
    const int64_t n = n_tok * H;
    prefill_reduce_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, row_of, wt, n_tok, (int) k,
                                                                                          out16, bad);
}

void prefill_f16_to_f32(const uint16_t* x16, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    prefill_f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x16, x, n);
}

void RemoteExpertOpt::attach(RemoteExperts& remote) {
    remote.remote_opt_ = this;
    peers_.push_back({&remote});
}

void RemoteExpertOpt::init_host_only(float* mem) {
    h_sum_ = mem;
    h_mask_ = reinterpret_cast<int32_t*>(mem + MAXT * H);
    host_only_ = true;
}

const float* RemoteExpertOpt::sum_rows() const { return h_sum_ + token_begin_ * H; }

bool RemoteExpertOpt::init(std::string& err) {
    void* mapped = nullptr;
    if (!check(cudaHostAlloc((void**) &h_sum_, MAXT * (H + K) * sizeof(float),
                             cudaHostAllocPortable | cudaHostAllocMapped), err) ||
        !check(cudaHostGetDevicePointer(&mapped, h_sum_, 0), err)) return false;
    m_sum_ = (float*) mapped;
    h_mask_ = reinterpret_cast<int32_t*>(h_sum_ + MAXT * H);
    m_mask_ = reinterpret_cast<int32_t*>(m_sum_ + MAXT * H);
    for (auto& p : peers_) {
        // WHY skip: a seabraid remote has no GPU in this process; its helper reduces on its own card and the rows come
        // back through the channel (RemoteExperts::seabraid_helper_finish -> accumulate), so there is no device buffer to size.
        if (p.remote->process_tier()) continue;
        const OnDevice on(p.remote->device_);
        if (!check(cudaMalloc((void**) &p.sum, MAXT * H * sizeof(float)), err)) return false;
    }
    return true;
}

RemoteExpertOpt::~RemoteExpertOpt() {
    for (auto& p : peers_) {
        if (p.sum != nullptr) {
            const OnDevice on(p.remote->device_);
            if (p.remote->stream_) cudaStreamSynchronize(p.remote->stream_);
            cudaFree(p.sum);
        }
        p.remote->remote_opt_ = nullptr;
    }
    if (h_sum_ && !host_only_) cudaFreeHost(h_sum_);
}

size_t RemoteExpertOpt::metadata_bytes() { return sizeof(ReduceMeta); }

void RemoteExpertOpt::begin(const float* weights, int token_begin, int tokens, bool allow_shared) {
    weights_ = weights;
    token_begin_ = token_begin;
    tokens_ = tokens;
    shared_computed_ = false;
    allow_shared_ = allow_shared;
    std::memset(h_sum_ + token_begin * H, 0, tokens * H * sizeof(float));
    std::memset(h_mask_ + token_begin * K, 0, tokens * K * sizeof(int32_t));
}

void RemoteExpertOpt::prepare(const RemoteExperts& remote, void* metadata) const {
    auto* m = (ReduceMeta*) metadata;
    std::fill(m->row, m->row + tokens_ * K, -1);
    std::fill(m->entry_weight, m->entry_weight + CAP, 0.0f);
    for (size_t i = 0; i < remote.original_row_.size(); ++i) {
        m->row[remote.original_row_[i]] = (int32_t) i;
        m->entry_weight[remote.dst_[i]] = weights_[remote.original_row_[i]];
    }
    std::memcpy(m->weight, weights_, tokens_ * K * sizeof(float));
}

const float* RemoteExpertOpt::entry_weights(const void* metadata) const {
    return ((const ReduceMeta*) metadata)->entry_weight;
}

bool RemoteExpertOpt::reduce(RemoteExperts& remote, const void* metadata, bool already_reduced, std::string& err) {
    const auto& p = *std::find_if(peers_.begin(), peers_.end(), [&](const Peer& p) { return p.remote == &remote; });
    // finish() synchronizes this stream before the host reads h_out_. When mapped output is available,
    // write the reduced rows there directly, avoiding a separate device-to-host copy for every layer.
    float* sum = remote.zero_copy_ ? remote.z_out_ : p.sum;
    if (already_reduced) {
        remote.profile_gpu_recorded_[RemoteExperts::profile_reduce] = false;
    } else {
        if (remote.remote_profile_ &&
            !remote.profile_event_record(RemoteExperts::profile_reduce, false, remote.stream_, err)) return false;
        reduce_experts<<<dim3((H + 255) / 256, tokens_), 256, 0, remote.stream_>>>(
            remote.d_out_, (const ReduceMeta*) metadata, sum);
        if (remote.remote_profile_ &&
            !remote.profile_event_record(RemoteExperts::profile_reduce, true, remote.stream_, err)) return false;
    }
    if (remote.zero_copy_) return check(cudaGetLastError(), err);
    if (remote.remote_profile_ &&
        !remote.profile_event_record(RemoteExperts::profile_d2h, false, remote.stream_, err)) return false;
    if (!check(cudaMemcpyAsync(remote.h_out_, p.sum, tokens_ * H * sizeof(float),
                               cudaMemcpyDeviceToHost, remote.stream_), err)) return false;
    return !remote.remote_profile_ ||
           remote.profile_event_record(RemoteExperts::profile_d2h, true, remote.stream_, err);
}

void RemoteExpertOpt::accumulate(const RemoteExperts& remote) { accumulate(remote.h_out_, remote); }

void RemoteExpertOpt::accumulate(const float* rows, const RemoteExperts& remote) {
    for (int64_t i = 0; i < tokens_ * H; ++i) h_sum_[token_begin_ * H + i] += rows[i];
    if (remote.last_shared_computed() && !shared_computed_) {
        const float* sh_rows = rows + tokens_ * H;
        for (int64_t i = 0; i < tokens_ * H; ++i) h_sum_[token_begin_ * H + i] += sh_rows[i];
        shared_computed_ = true;
    }
    for (int i = 0; i < tokens_ * K; ++i)
        h_mask_[token_begin_ * K + i] |= remote.owns(i);
}

bool RemoteExpertOpt::shared_offload_layer(int64_t layer) const noexcept {
    if (!strata::core::decode_shared_helper_enabled()) return false;
    for (const auto& p : peers_) {
        if (p.remote != nullptr && p.remote->shared_layer_offloadable(layer)) return true;
    }
    return false;
}

void RemoteExpertOpt::copy_rows(float* dst, const float* src, int token_begin, int tokens,
                         const int32_t* hit_rows, const int32_t* count, void* stream) const {
    copy_cpu_rows<false><<<tokens * K, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * K, hit_rows, count, nullptr);
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
void RemoteExpertOpt::copy_rows_abortable(float* dst, const float* src, int token_begin, int tokens, const int32_t* hit_rows,
                                          const int32_t* count, const int32_t* aborted, void* stream) const {
    copy_cpu_rows<true><<<tokens * K, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * K, hit_rows, count, aborted);
}

void RemoteExpertOpt::combine_abortable(float* dst, int token_begin, int tokens, const int32_t* aborted, void* stream) const {
    const int64_t n = tokens * H;
    add_remote_unless_aborted<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        dst, m_sum_ + token_begin * H, n, aborted);
}
#endif

void RemoteExpertOpt::combine(float* dst, float* scratch, int token_begin, int tokens,
                       const uint32_t* skip, uint32_t ring, void* stream) const {
    const float* sum = m_sum_ + token_begin * H;
    if (skip) {
        // An all-primary device-planned group bypasses the host: ignore its stale sum.
        strata::kernels::copy_or_zero_from_mapped(scratch, sum, tokens * H, skip, ring, stream);
        sum = scratch;
    }
    strata::kernels::add_inplace(dst, sum, tokens * H, stream);
}

bool RemoteExpertOpt::owns(int64_t layer, int32_t expert) const {
    for (const auto& p : peers_)
        if (p.remote->holds(layer, expert)) return true;   // (holds() also answers for a seabraid remote, whose cache_ is unopened)
    return false;
}

bool RemoteExpertOpt::adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
                     const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
                     ExpertSource& source) {
    if (max_swaps <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<uint8_t> resident(primary.size(), 0);
    for (size_t i = 0; i < primary.size(); ++i) resident[i] = primary[i] >= 0;
    for (const auto& [i, slot] : pending) resident[(size_t) i] = 1;
    for (const auto& p : peers_) {
        const auto& r = *p.remote;
        if (r.process_tier()) continue;   // helper processes do not expose a local cache for adaptive writes
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l)
            for (int32_t e = 0; e < r.n_expert_; ++e)
                if (r.cache_.slot_of(l, e) >= 0) resident[(size_t) l * r.n_expert_ + e] = 1;
    }
    struct Swap { float gain; int32_t layer, in, out; };
    std::string err;
    for (auto& p : peers_) {
        auto& r = *p.remote;
        if (r.process_tier()) continue;   // helper tiers have no local cache to adapt
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int32_t>> candidates, victims;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            candidates.clear(); victims.clear();
            const size_t base = (size_t) l * r.n_expert_;
            float primary_cold = 1.0e30f;
            for (int32_t e = 0; e < r.n_expert_; ++e) {
                const float u = usage[base + e];
                if (primary[base + e] >= 0) primary_cold = std::min(primary_cold, u);
                if (r.cache_.slot_of(l, e) >= 0) victims.emplace_back(u, e);
                else if (!resident[base + e] && u >= 2.0f) candidates.emplace_back(u, e);
            }
            const size_t n = std::min(candidates.size(), victims.size());
            if (!n) continue;
            std::sort(candidates.begin(), candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(victims.begin(), victims.begin() + n, victims.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (victims[i].first > primary_cold) break;
                if (candidates[i].first < victims[i].first + 1.5f) break;
                swaps.push_back({candidates[i].first - victims[i].first, l, candidates[i].second, victims[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](auto& a, auto& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        if (swaps.empty()) continue;
        const OnDevice on(r.device_);
        for (const auto& s : swaps) {
            const uint8_t* in_blob = source.blob(s.layer, s.in);
            if (!r.cache_.fill_slot(r.cache_.slot_of(s.layer, s.out), in_blob,
                                    r.stream_, err, (int64_t) lay.blob_bytes(s.layer))) return false;
            source.note_async_read(in_blob, r.stream_);   // #1237
        }
        if (!check(cudaStreamSynchronize(r.stream_), err)) return false;
        for (const auto& s : swaps) {
            r.cache_.replace(s.layer, s.out, s.in);
            const size_t base = (size_t) s.layer * r.n_expert_;
            resident[base + s.out] = 0;
            resident[base + s.in] = 1;
        }
    }
    return true;
}
} // namespace strata::core
