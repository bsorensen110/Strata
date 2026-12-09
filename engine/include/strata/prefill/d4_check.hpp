#pragma once
// STRATA_D4_CHECK=1 (diagnostic, off by default): for every D4 layer, compare what the expert process returned with what this
// card computes for the SAME picks, and say where the two differ.  Reports per layer and per quant type:
//   E1  returned sums vs this card's exact-input product   (the whole D4 error: fp16 rows + fp16 sums + the two cards' kernels)
//   E2  returned sums vs this card's product of the fp16 rows (removes the row rounding: kernels + sum rounding)
//   E3  fp16-row product vs exact-input product              (the row rounding alone)
//   E4  returned sums vs fp16(E2's reference)                (removes the sum rounding too: kernel disagreement only)
//   DEC the combine's fp16 decode on this device vs the exact bit decode (a wrong decode would be invisible to E1-E4)
// Each is nrmse = |a-b|/|b|, max|a-b|/max|b|, signed bias = mean(a-b)/rms(b), scale = <a,b>/<b,b> (1 = no gain error).
#include "strata/core/remote_prefill.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::prefill {

struct D4CheckIn {
    int64_t layer = 0, T = 0, from = 0;     ///< the handed-over picks are the (token, k) whose `slot` is >= from
    const float* x = nullptr;               ///< the layer's f32 input (T x H, device)
    const uint16_t* x16 = nullptr;          ///< its fp16 image (what the request carried), device
    const int32_t* slot = nullptr;          ///< device (token, k) -> Dm row of the pick's product (see `from`)
    const float* w = nullptr;               ///< device router weights
    float* Dm = nullptr;
    const uint16_t* sum16 = nullptr;        ///< the expert process's sums (mapped host)
    std::vector<int32_t> experts;           ///< the handed-over experts of this layer
    const int32_t *off = nullptr, *cnt = nullptr, *row_tok = nullptr;
    void* stream = nullptr;
};

class D4Check {
public:
    D4Check() = default;
    ~D4Check();
    D4Check(const D4Check&) = delete;
    D4Check& operator=(const D4Check&) = delete;
    static bool enabled();   ///< STRATA_D4_CHECK is set and non-zero
    /// STRATA_D4_CHECK=2 (a CONTROL, not a mode to run in): after the comparison the layer uses THIS card's own product of the
    /// handed-over picks instead of the expert process's sums - the failure path, forced.  An arm run this way shows what the
    /// engine does when D4's remote arithmetic is replaced by the arithmetic of the path D4 is compared against.
    static bool use_reference();
    /// Computes the reference on `card1` and prints one line to stderr.  False with `err` when the reference cannot be run.
    bool run(core::Card1Rows& card1, core::ExpertSource& files, const D4CheckIn& in, std::string& err);

private:
    float *ref_ = nullptr, *refh_ = nullptr, *xr_ = nullptr, *dec_ = nullptr;
    size_t cap_ = 0;   // elements per buffer
    std::vector<float> h_ref_, h_refh_, h_dec_;
};

} // namespace strata::prefill
