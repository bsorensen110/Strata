// STRATA_D4_CHECK: see d4_check.hpp.  Diagnostic only - nothing here runs unless the variable is set, and the layer's output
// is still the expert process's (the reference rows go to Dm rows the combine does not read: rows >= rem_at).
#include "strata/prefill/d4_check.hpp"

#include "strata/core/remote_expert_opt.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill {
namespace {
constexpr int64_t N = strata::kernels::cpu::H;

struct Cmp { double nrmse = 0, maxrel = 0, bias = 0, scale = 1; };
Cmp compare(const float* a, const float* b, size_t n) {
    double ee = 0, bb = 0, ab = 0, sd = 0, maxd = 0, maxb = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        ee += d * d; bb += (double) b[i] * b[i]; ab += (double) a[i] * b[i]; sd += d;
        maxd = std::max(maxd, std::fabs(d)); maxb = std::max(maxb, std::fabs((double) b[i]));
    }
    Cmp c;
    if (bb > 0 && n > 0) {
        c.nrmse = std::sqrt(ee / bb); c.maxrel = maxb > 0 ? maxd / maxb : 0;
        c.bias = (sd / (double) n) / std::sqrt(bb / (double) n); c.scale = ab / bb;
    }
    return c;
}
bool cu(cudaError_t r, const char* what, std::string& err) {
    if (r == cudaSuccess) return true;
    err = std::string("D4 check ") + what + ": " + cudaGetErrorString(r);
    return false;
}
} // namespace

bool D4Check::enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_D4_CHECK"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool D4Check::use_reference() {
    static const bool on = [] { const char* v = std::getenv("STRATA_D4_CHECK"); return v != nullptr && std::atoi(v) == 2; }();
    return on;
}

D4Check::~D4Check() {
    for (void* p : {(void*) ref_, (void*) refh_, (void*) xr_, (void*) dec_}) if (p) cudaFree(p);
}

bool D4Check::run(core::Card1Rows& card1, core::ExpertSource& files, const D4CheckIn& in, std::string& err) {
    const size_t n = (size_t) (in.T * N);
    auto s = (cudaStream_t) in.stream;
    if (cap_ < n) {
        for (void* p : {(void*) ref_, (void*) refh_, (void*) xr_, (void*) dec_}) if (p) cudaFree(p);
        ref_ = refh_ = xr_ = dec_ = nullptr; cap_ = 0;
        if (!cu(cudaMalloc((void**) &ref_, n * 4), "ref", err) || !cu(cudaMalloc((void**) &refh_, n * 4), "refh", err) ||
            !cu(cudaMalloc((void**) &xr_, n * 4), "xr", err) || !cu(cudaMalloc((void**) &dec_, n * 4), "dec", err)) return false;
        cap_ = n;
        h_ref_.resize(n); h_refh_.resize(n); h_dec_.resize(n);
    }
    const int ne = (int) in.experts.size();
    // reference 1: this card's kernels on the exact f32 input
    if (!card1.run(in.layer, in.x, in.T, in.experts.data(), ne, in.off, in.cnt, in.row_tok, in.Dm, files, in.stream, err)) return false;
    d4_ref_sum(in.Dm, in.slot, in.w, in.from, ref_, in.T, in.stream);
    // reference 2: the same on the fp16 image of the input, which is what the request carried
    core::prefill_f16_to_f32(in.x16, xr_, (int64_t) n, in.stream);
    if (!card1.run(in.layer, xr_, in.T, in.experts.data(), ne, in.off, in.cnt, in.row_tok, in.Dm, files, in.stream, err)) return false;
    d4_ref_sum(in.Dm, in.slot, in.w, in.from, refh_, in.T, in.stream);
    // the combine's own fp16 decode, executed on this device
    d4_decode_f16(in.sum16, dec_, (int64_t) n, in.stream);
    if (!cu(cudaMemcpyAsync(h_ref_.data(), ref_, n * 4, cudaMemcpyDeviceToHost, s), "ref down", err) ||
        !cu(cudaMemcpyAsync(h_refh_.data(), refh_, n * 4, cudaMemcpyDeviceToHost, s), "refh down", err) ||
        !cu(cudaMemcpyAsync(h_dec_.data(), dec_, n * 4, cudaMemcpyDeviceToHost, s), "dec down", err) ||
        !cu(cudaStreamSynchronize(s), "sync", err)) return false;
    std::vector<float> got(n), refh16(n);
    size_t dec_bad = 0, got_ne_ref16 = 0;
    for (size_t i = 0; i < n; ++i) {
        got[i] = strata::kernels::f32_from_f16(in.sum16[i]);
        refh16[i] = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(h_refh_[i]));
        dec_bad += std::memcmp(&got[i], &h_dec_[i], 4) != 0 && !(std::isnan(got[i]) && std::isnan(h_dec_[i]));
        got_ne_ref16 += std::memcmp(&got[i], &refh16[i], 4) != 0;
    }
    const Cmp e1 = compare(got.data(), h_ref_.data(), n), e2 = compare(got.data(), h_refh_.data(), n),
              e3 = compare(h_refh_.data(), h_ref_.data(), n), e4 = compare(got.data(), refh16.data(), n);
    const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) in.layer];
    double rms = 0;
    for (size_t i = 0; i < n; ++i) rms += (double) h_ref_[i] * h_ref_[i];
    std::fprintf(stderr,
        "D4CHECK layer=%lld gu=%d d=%d had=%d%d experts=%d rms=%.4g"
        " E1[nrmse=%.3e max=%.3e bias=%+.2e scale=%.5f] E2[%.3e %.3e %+.2e %.5f] E3[%.3e %.3e %+.2e %.5f]"
        " E4[%.3e %.3e %+.2e %.5f] E4_bit_unequal=%.4f DEC_bad=%zu\n",
        (long long) in.layer, f.gu_type, f.d_type, (int) f.had_gu, (int) f.had_d, ne, std::sqrt(rms / (double) n),
        e1.nrmse, e1.maxrel, e1.bias, e1.scale, e2.nrmse, e2.maxrel, e2.bias, e2.scale, e3.nrmse, e3.maxrel, e3.bias, e3.scale,
        e4.nrmse, e4.maxrel, e4.bias, e4.scale, (double) got_ne_ref16 / (double) n, dec_bad);
    return true;
}

} // namespace strata::prefill
