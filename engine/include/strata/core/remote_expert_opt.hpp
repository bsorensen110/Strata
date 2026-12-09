#pragma once

#include "strata/kernels/window_limits.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
class RemoteExperts;
class ExpertSource;

namespace seabraid_hot_mirror {
// One moved expert, at most one pick per token, with a minimum chunk size of four.
inline constexpr int kReplayRows = strata::kernels::kWindowMaxT;
inline constexpr int kReplayChunks = (kReplayRows + 3) / 4;
struct Replay {
    int32_t chunks, rows, capture, aborted;
    unsigned long long ptr[kReplayChunks];
    int32_t start[kReplayChunks + 1], dst[kReplayRows], tok[kReplayRows];
};

void snapshot_replay(Replay* dst, const Replay* mapped, const uint32_t* final_flag, void* stream);
void finish_replay(float* parts, const Replay* replay, int rows, int width, void* stream);
void capture_output(float* mapped, const float* out, const Replay* replay, int64_t size, void* stream);
}  // namespace seabraid_hot_mirror

/// D4 (prompt reading in the expert process): the chunk-scale form of the reduction this file owns ("sum of w * expert(x)
/// per token").  out16[t] = fp16(sum over k with row_of[t, k] >= 0 of wt[t, k] * rows[row_of[t, k]], fmaf in k order from
/// 0) for n_tok tokens; *bad is set to 1 (device int) when a sum is not finite in fp16.  seabraid::prefill_reduce_ref
/// (prefill_wire.hpp) is the same arithmetic on the CPU, which the host test checks against card 1's own sum.
void prefill_reduce_f16(const float* rows, const int32_t* row_of, const float* wt, int64_t n_tok, int64_t k,
                        uint16_t* out16, int32_t* bad, void* stream);
/// x[i] = f32 of the fp16 bits x16[i] (exact): the request's rows on the expert process's device.
void prefill_f16_to_f32(const uint16_t* x16, float* x, int64_t n, void* stream);

// Remote Expert Decode Optimization v1 on existing helper caches. One instance per serial engine.
class RemoteExpertOpt {
public:
    RemoteExpertOpt() = default;
    ~RemoteExpertOpt();
    RemoteExpertOpt(const RemoteExpertOpt&) = delete;
    RemoteExpertOpt& operator=(const RemoteExpertOpt&) = delete;

    void attach(RemoteExperts& remote); // before RemoteExperts::open
    bool init(std::string& err);        // after all helper caches are open
    /// CPU tests only: take caller-owned host memory (kWindowMaxT * (H + 10) floats) for the sums instead of init()'s
    /// pinned allocation, so no CUDA context is created.  combine()/copy_rows() read the device mapping and are not usable.
    void init_host_only(float* mem);
    /// The helper process (seabraid-helper) reads the window's reduced rows here after RemoteExperts::finish():
    /// tokens x H floats, the first token being the one begin() was given.  Valid until the next begin().
    const float* sum_rows() const;
    bool owns(int64_t layer, int32_t expert) const;
    bool adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
               const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
               ExpertSource& source);

    // Bracket the existing pool callback; its signature and dispatch remain unchanged.
    void begin(const float* weights, int token_begin, int tokens, bool allow_shared = true);
    void end() { weights_ = nullptr; shared_computed_ = false; allow_shared_ = false; }
    bool shared_offload_layer(int64_t layer) const noexcept;
    bool shared_computed() const noexcept { return shared_computed_; }
    bool shared_allowed() const noexcept { return allow_shared_; }
    void copy_rows(float* dst, const float* src, int token_begin, int tokens,
                   const int32_t* hit_rows, const int32_t* count, void* stream) const;
    void combine(float* dst, float* scratch, int token_begin, int tokens,
                 const uint32_t* skip, uint32_t ring, void* stream) const;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    void copy_rows_abortable(float* dst, const float* src, int token_begin, int tokens, const int32_t* hit_rows,
                             const int32_t* count, const int32_t* aborted, void* stream) const;
    void combine_abortable(float* dst, int token_begin, int tokens, const int32_t* aborted, void* stream) const;
#endif

private:
    friend class RemoteExperts;
    static size_t metadata_bytes();
    bool active() const { return weights_ != nullptr; }
    void prepare(const RemoteExperts& remote, void* metadata) const;
    const float* entry_weights(const void* metadata) const;
    bool reduce(RemoteExperts& remote, const void* metadata, bool already_reduced, std::string& err);
    void accumulate(const RemoteExperts& remote);
    /// `rows` = this window's tokens x H reduced rows: the in-process remote's h_out_, or a seabraid helper's channel `out`.
    void accumulate(const float* rows, const RemoteExperts& remote);

    struct Peer { RemoteExperts* remote; float* sum = nullptr; };
    std::vector<Peer> peers_;
    float* h_sum_ = nullptr;
    float* m_sum_ = nullptr;
    int32_t* h_mask_ = nullptr;
    int32_t* m_mask_ = nullptr;
    const float* weights_ = nullptr;
    int token_begin_ = 0, tokens_ = 0;
    bool shared_computed_ = false;
    bool allow_shared_ = false;
    bool host_only_ = false;   // h_sum_ is caller-owned (init_host_only): never cudaFreeHost it
};
} // namespace strata::core
