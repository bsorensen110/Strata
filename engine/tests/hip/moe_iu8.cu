// SPDX-License-Identifier: MIT
// Port note: hipfire block_i8_128_quant.hip, gemm_mq6sym_i8.gfx1201.hip
// and CHANGELOG.md:856. Exact CPU-fold parity, not a speed/KLD receipt.
#include "strata/prefill/moe_iu8_gfx.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if defined(__HIPCC__) && defined(STRATA_MOE_IU8_CPU_ORACLE)
#include "strata/prefill/moe_iu8_reference.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"
#include "mmq_resident_sort.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <numeric>
#include <utility>

namespace iu8 = strata::prefill::iu8;
namespace ref = iu8::reference;
namespace detail = strata::prefill::detail;
namespace q = strata::quant;

namespace {
void check(hipError_t e, const char* message) {
    if (e != hipSuccess) throw std::runtime_error(std::string(message) + ": " + hipGetErrorString(e));
}
struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes), "allocate test buffer"); }
    ~Buffer() {
        if (p && hipFree(p) != hipSuccess) {
            std::fputs("FAIL hip_moe_iu8_test: free buffer\n", stderr); std::abort();
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
template<class T>
void upload(Buffer& b, const std::vector<T>& x) {
    check(hipMemcpy(b.p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice), "upload test data");
}
template<class T>
void download(const Buffer& b, std::vector<T>& x) {
    check(hipMemcpy(x.data(), b.p, x.size() * sizeof(T), hipMemcpyDeviceToHost), "download test data");
}

struct RelaxPackEnv {
    bool was_set;
    std::string value;
    RelaxPackEnv() : was_set(std::getenv("STRATA_HIP_RELAX_PACK") != nullptr),
                     value(was_set ? std::getenv("STRATA_HIP_RELAX_PACK") : "") {}
    ~RelaxPackEnv() {
        if (was_set) (void) setenv("STRATA_HIP_RELAX_PACK", value.c_str(), 1);
        else (void) unsetenv("STRATA_HIP_RELAX_PACK");
    }
    void set(const char* v) {
        ref::require(setenv("STRATA_HIP_RELAX_PACK", v, 1) == 0, "cannot set relaxed pack environment");
    }
    void unset() {
        ref::require(unsetenv("STRATA_HIP_RELAX_PACK") == 0, "cannot unset relaxed pack environment");
    }
};

std::vector<uint8_t> q6_single_scale(bool varied) {
    auto source = ref::source(GGML_TYPE_Q6_K, 1, 256);
    for (size_t offset = 0; offset < source.size(); offset += 210) {
        uint8_t* block = source.data() + offset;
        std::fill_n(block, 128, uint8_t{0x11});
        std::fill_n(block + 128, 64, uint8_t{0});
        for (int i = 0; i < 16; ++i) block[192 + i] = (uint8_t) (varied ? i % 8 + 1 : 1);
        const uint16_t d = 0x3c00;
        std::memcpy(block + 208, &d, sizeof(d));
    }
    return source;
}

std::vector<uint8_t> q4k_sample_block() {
    std::vector<uint8_t> buf(144, 0);
    const uint16_t d = 0x3800, dmin = 0x3400;
    std::memcpy(buf.data(), &d, 2);
    std::memcpy(buf.data() + 2, &dmin, 2);
    for (int i = 0; i < 12; ++i) buf[4 + i] = (uint8_t) ((i % 7) + 1);
    for (int i = 0; i < 128; ++i) buf[16 + i] = (uint8_t) (((i * 3) & 0x0f) | (((i * 5) & 0x0f) << 4));
    return buf;
}

std::vector<uint8_t> q5_1_sample_row() {
    std::vector<uint8_t> buf(4 * 24, 0);
    for (int b = 0; b < 4; ++b) {
        uint8_t* blk = buf.data() + b * 24;
        const uint16_t d = 0x3800, m = 0x3c00;
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &m, 2);
        const uint32_t qh = 0x5a3c960fu ^ (uint32_t) (b * 0x1111u);
        std::memcpy(blk + 4, &qh, 4);
        for (int i = 0; i < 16; ++i) blk[8 + i] = (uint8_t) ((i & 0x0f) | (((i + b + 1) & 0x0f) << 4));
    }
    return buf;
}

void relaxed_pack_arms() {
    RelaxPackEnv env;
    env.unset();
    const size_t iq4_bytes = ggml_row_size(GGML_TYPE_IQ4_NL, 128);
    std::vector<uint8_t> iq4(iq4_bytes);
    iu8::Pack strict;
    std::string why;
    ref::require(!iu8::pack_exact(GGML_TYPE_IQ4_NL, iq4.data(), iq4.size(), 1, 128, strict, why),
                 "strict path admitted nonlinear IQ4");
    ref::require(why.find("dequant bits are not symmetric-exact") == 0,
                 "strict nonlinear IQ4 refusal changed");

    const auto q4k = q4k_sample_block();
    ref::require(!iu8::pack_exact((int) q::Type::Q4_K, q4k.data(), q4k.size(), 1, 256, strict, why) &&
                 why.find("format is not an admitted IQ4/Q4_0/Q6_K source") == 0,
                 "strict path admitted Q4_K");
    const auto q5_1 = q5_1_sample_row();
    ref::require(!iu8::pack_exact((int) q::Type::Q5_1, q5_1.data(), q5_1.size(), 1, 128, strict, why) &&
                 why.find("format is not an admitted IQ4/Q4_0/Q6_K source") == 0,
                 "strict path admitted Q5_1");

    env.set("1");
    auto two_scale = q6_single_scale(true);
    std::vector<float> decoded(256);
    q::dequant_row(q::Type::Q6_K, two_scale.data(), decoded.data(), 256);
    iu8::Pack relaxed;
    ref::require(iu8::pack_exact(GGML_TYPE_Q6_K, two_scale.data(), two_scale.size(), 1, 256, relaxed, why), why.c_str());
    ref::require(relaxed.bits == 6 && relaxed.symmetric_verified && relaxed.relaxed,
                 "two-scale source did not produce verified relaxed W6");
    ref::require(relaxed.max_rel_err >= 0.0 && relaxed.max_rel_err <= 0.2,
                 "two-scale relaxed relative error out of bounds");
    double observed = 0.0;
    for (int k = 0; k < 128; ++k) {
        const float scale = iu8::half_value(relaxed.scales[0]);
        const float reconstructed = scale * (float) iu8::signed_code(relaxed, (size_t) k);
        observed = std::fmax(observed, std::fabs((double) reconstructed - decoded[k]));
        ref::require(std::fabs(reconstructed - decoded[k]) <= std::fabs(scale),
                     "two-scale relaxed readback exceeds one scale step");
    }
    std::printf("PASS relaxed W6 two-scale block: max_rel_err=%.3g max_abs_err=%.3g\n",
                relaxed.max_rel_err, observed);

    std::vector<uint8_t> q5(ggml_row_size(GGML_TYPE_Q5_0, 128));
    iu8::Pack q5_pack;
    ref::require(iu8::pack_exact(GGML_TYPE_Q5_0, q5.data(), q5.size(), 1, 128, q5_pack, why), why.c_str());
    ref::require(q5_pack.bits == 6 && q5_pack.relaxed, "Q5_0 source did not produce relaxed W6");

    for (const auto& spec : {std::pair{(int) q::Type::Q4_K, 256}, std::pair{(int) q::Type::Q5_1, 128}}) {
        const auto& src = spec.first == (int) q::Type::Q4_K ? q4k : q5_1;
        std::vector<float> ref_dec((size_t) spec.second);
        q::dequant_row(static_cast<q::Type>(spec.first), src.data(), ref_dec.data(), spec.second);
        iu8::Pack p;
        ref::require(iu8::pack_exact(spec.first, src.data(), src.size(), 1, spec.second, p, why), why.c_str());
        ref::require(p.bits == 6 && p.symmetric_verified && p.relaxed, "relaxed pack flags missing");
        for (int k = 0; k < spec.second; ++k) {
            const float scale = iu8::half_value(p.scales[(size_t) (k / 128)]);
            const float reconstructed = scale * (float) iu8::signed_code(p, (size_t) k);
            ref::require(std::fabs(reconstructed - ref_dec[(size_t) k]) <= std::fabs(scale) * 1.0001f + 1e-7f,
                         "relaxed Q4_K/Q5_1 readback exceeds one scale step");
        }
    }

    auto exact_source = q6_single_scale(false);
    q::dequant_row(q::Type::Q6_K, exact_source.data(), decoded.data(), 256);
    iu8::Pack exact_pack;
    ref::require(iu8::pack_exact(GGML_TYPE_Q6_K, exact_source.data(), exact_source.size(), 1, 256, exact_pack, why),
                 why.c_str());
    for (int k = 0; k < 128; ++k) {
        const float reconstructed = iu8::half_value(exact_pack.scales[0]) *
                                   (float) iu8::signed_code(exact_pack, (size_t) k);
        ref::require(reconstructed == decoded[k], "exact single-scale relaxed reconstruction differs");
    }
    std::puts("PASS relaxed exact single-scale reconstruction: max_abs_err=0");
}

void producers(hipStream_t stream) {
    constexpr int k = 256, n = 65, topk = 2;
    auto x = ref::activations(k, n);
    const auto want = ref::quantize(x.data(), k, n);
    std::vector<int32_t> slot((size_t) n * topk);
    for (int i = 0; i < n * topk; ++i) slot[i] = n * topk - 1 - i;
    Buffer dx(x.size() * sizeof(float)), dslot(slot.size() * sizeof(int32_t));
    Buffer dgate((want.size() + 1) * sizeof(iu8::Block)), ddown(((size_t) (k / 128) * n * topk + 1) * sizeof(iu8::Block));
    Buffer dh(((size_t) n * topk * k + 7) * sizeof(float));
    upload(dx, x); upload(dslot, slot);
    check(hipMemsetAsync(dgate.p, 0xa5, (want.size() + 1) * sizeof(iu8::Block), stream), "poison gate blocks");
    iu8::quantize((const float*) dx.p, nullptr, (iu8::Block*) dgate.p, k, k, n, stream);
    check(hipStreamSynchronize(stream), "quantize completion");
    std::vector<iu8::Block> got(want.size() + 1);
    download(dgate, got);
    ref::require(std::memcmp(got.data(), want.data(), want.size() * sizeof(iu8::Block)) == 0,
                 "quantize device/CPU bits differ");
    const uint8_t* tail = (const uint8_t*) &got.back();
    for (size_t i = 0; i < sizeof(iu8::Block); ++i) ref::require(tail[i] == 0xa5, "quantize overrun");
    Buffer dscatter(((size_t) (k / 128) * n * topk + 1) * sizeof(iu8::Block));
    check(hipMemsetAsync(dscatter.p, 0xa5, ((size_t) (k / 128) * n * topk + 1) * sizeof(iu8::Block), stream), "poison scatter");
    iu8::quantize_scatter((const float*) dx.p, (const int32_t*) dslot.p, (iu8::Block*) dscatter.p, k, k, n, topk, stream);
    check(hipStreamSynchronize(stream), "scatter completion");
    std::vector<iu8::Block> scat((size_t) (k / 128) * n * topk + 1);
    download(dscatter, scat);
    for (int t = 0; t < n; ++t)
    for (int r = 0; r < topk; ++r)
    for (int kb = 0; kb < k / 128; ++kb)
        ref::require(std::memcmp(&scat[(size_t) kb * n * topk + slot[t * topk + r]], &want[(size_t) kb * n + t], sizeof(iu8::Block)) == 0,
                     "scatter block differs");
    std::vector<float> gu((size_t) n * topk * 2 * k), h_want((size_t) n * topk * k);
    for (int i = 0; i < (int) gu.size(); ++i) gu[i] = std::sin((float) (i + 1) * 0.13f) * 1.9f;
    for (int r = 0; r < n * topk; ++r)
    for (int c = 0; c < k; ++c) {
        const float g = gu[(size_t) r * 2 * k + c], u = gu[(size_t) r * 2 * k + k + c];
        h_want[(size_t) r * k + c] = (g / (1.0f + std::exp(-g))) * u;
    }
    const size_t down_blocks = (size_t) (k / 128) * n * topk;
    Buffer dgu(gu.size() * sizeof(float));
    upload(dgu, gu);
    check(hipMemsetAsync(dh.p, 0xa5, (h_want.size() + 7) * sizeof(float), stream), "poison SwiGLU h");
    check(hipMemsetAsync(ddown.p, 0xa5, (down_blocks + 1) * sizeof(iu8::Block), stream), "poison SwiGLU blocks");
    iu8::swiglu_quantize((const float*) dgu.p, (float*) dh.p, (iu8::Block*) ddown.p, k, n * topk, stream);
    check(hipStreamSynchronize(stream), "SwiGLU completion");
    std::vector<float> h_got(h_want.size() + 7);
    download(dh, h_got);
    for (size_t i = 0; i < h_want.size(); ++i) {
        ref::require(std::isfinite(h_got[i]) &&
                     std::fabs(h_got[i] - h_want[i]) <= 1e-5f * std::fabs(h_want[i]) + 1e-6f,
                     "SwiGLU activation differs beyond __expf tolerance");
    }
    const uint8_t* h_tail = (const uint8_t*) (h_got.data() + h_want.size());
    for (size_t i = 0; i < 7 * sizeof(float); ++i) ref::require(h_tail[i] == 0xa5, "SwiGLU h overrun");
    // Device SwiGLU uses __expf/fast division, so quantize the device h output when checking bit-exact A8 parity.
    const auto d_want = ref::quantize(h_got.data(), k, n * topk);
    std::vector<iu8::Block> d_got(d_want.size() + 1);
    download(ddown, d_got);
    ref::require(std::memcmp(d_got.data(), d_want.data(), d_want.size() * sizeof(iu8::Block)) == 0,
                 "SwiGLU quantize differs");
    const uint8_t* d_tail = (const uint8_t*) &d_got.back();
    for (size_t i = 0; i < sizeof(iu8::Block); ++i) ref::require(d_tail[i] == 0xa5, "SwiGLU block overrun");
    std::puts("PASS quantize, scatter, and SwiGLU+quantize device/CPU parity");
}

void grouped(int type, int m, int k, hipStream_t stream) {
    const int bounds[6] = {0, 0, 1, 128, 256, 385};
    constexpr int ne = 5, n = 385, ld = 70;
    const auto x = ref::activations(k, n);
    const auto blocks = ref::quantize(x.data(), k, n);
    iu8::Product p;
    ref::require(detail::mmq_iu8_tile_ranges(bounds, ne, p), "valid sorted bounds refused");
    const int32_t invalid_bounds[2] = {5, 3};
    iu8::Product bad;
    ref::require(!detail::mmq_iu8_tile_ranges(invalid_bounds, 1, bad), "descending tile bounds admitted");
    std::vector<iu8::Pack> packs(ne);
    std::vector<iu8::DeviceWeight> weights(ne);
    for (int e = 0; e < ne; ++e) {
        const auto src = ref::source(type, m, k, (uint32_t) (e + 29));
        std::string why;
        const bool packed = iu8::pack_exact(type, src.data(), src.size(), m, k, packs[e], why);
        ref::require(packed, why.c_str());
        const bool uploaded = iu8::upload(packs[e], weights[e], why);
        ref::require(uploaded, why.c_str());
        p.weights[e] = iu8::view(weights[e]);
    }
    std::vector<int32_t> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = n - 1 - i;
    Buffer dx(x.size() * sizeof(float)), dq((blocks.size() + 1) * sizeof(iu8::Block));
    Buffer dy(((size_t) n * ld + 32) * sizeof(float)), did(ids.size() * sizeof(int32_t));
    upload(dx, x); upload(did, ids);
    iu8::quantize((const float*) dx.p, nullptr, (iu8::Block*) dq.p, k, k, n, stream);
    p.total_rows = n; p.tokens = 65; p.x = (const iu8::Block*) dq.p;
    p.dst = (float*) dy.p; p.ld = ld; p.ids = (const int32_t*) did.p;
    std::vector<float> expected((size_t) n * ld + 32), first(expected.size()), second(expected.size());
    std::memset(expected.data(), 0xa5, expected.size() * sizeof(float));
    for (int e = 0; e < ne; ++e)
    for (int token = bounds[e]; token < bounds[e + 1]; ++token)
    for (int r = 0; r < m; ++r)
        expected[(size_t) ids[token] * ld + r] = ref::fold(packs[e], blocks.data(), n, token, r);
    for (auto* result : {&first, &second}) {
        check(hipMemsetAsync(dy.p, 0xa5, expected.size() * sizeof(float), stream), "group poison");
        iu8::run(p, stream);
        check(hipStreamSynchronize(stream), "group completion");
        download(dy, *result);
        ref::require(std::memcmp(result->data(), expected.data(), expected.size() * sizeof(float)) == 0,
                     "GPU grouped fold/scatter/canaries differ from CPU bits");
    }
    ref::require(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0,
                 "GPU grouped run is nondeterministic");
    std::printf("PASS grouped W%d M=%d K=%d: empty/1/127/128/129 slots, offset, ids, tails, repeat\n",
                packs[0].bits, m, k);
}

void narrow_tiles(hipStream_t stream) {
    for (const auto& spec : {std::pair{GGML_TYPE_Q4_0, 128}, std::pair{GGML_TYPE_Q4_0, 384},
                             std::pair{GGML_TYPE_Q6_K, 512}}) {
        constexpr int m = 65, ld = 68;
        const int type = spec.first, k = spec.second;
        const auto src = ref::source(type, m, k);
        iu8::Pack w;
        iu8::DeviceWeight dw;
        std::string why;
        ref::require(iu8::pack_exact(type, src.data(), src.size(), m, k, w, why), why.c_str());
        ref::require(iu8::upload(w, dw, why), why.c_str());
        for (int n : {1, 5, 9, 16, 17, 24, 48}) {
            const auto x = ref::quantize(ref::activations(k, n).data(), k, n);
            Buffer dx(x.size() * sizeof(iu8::Block));
            const size_t words = (size_t) n * ld + 17;
            Buffer dy(words * sizeof(float)), baseline(words * sizeof(float));
            upload(dx, x);
            iu8::Product pre;
            pre.weights[0] = iu8::view(dw); pre.ranges[0] = {0, n, 0};
            pre.n = pre.tiles = 1; pre.total_rows = n; pre.tokens = 64;
            pre.x = (const iu8::Block*) dx.p; pre.dst = (float*) baseline.p; pre.ld = ld;
            check(hipMemsetAsync(baseline.p, 0xa5, words * sizeof(float), stream), "prefill poison");
            iu8::run(pre, stream);
            check(hipStreamSynchronize(stream), "prefill cross-arm");
            std::vector<float> expected(words), got(words);
            download(baseline, expected);
            for (int t = 0; t < n; ++t)
            for (int r = 0; r < m; ++r) {
                const float f = ref::fold(w, x.data(), n, t, r);
                ref::require(std::memcmp(&f, &expected[(size_t) t * ld + r], 4) == 0, "prefill cross-arm CPU mismatch");
            }
            for (int entry = 0; entry < 24; ++entry) {
                const auto tile = iu8::kNarrowTiles[entry];
                if (!tile.split && n > tile.tokens) continue;
                iu8::Window p;
                p.weight = iu8::view(dw); p.x = pre.x; p.y = dy.p;
                p.rows = m; p.cols = k; p.tokens = p.x_rows = n; p.ld = ld;
                check(hipMemsetAsync(dy.p, 0xa5, words * sizeof(float), stream), "narrow poison");
                hipGraph_t graph = nullptr;
                check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "narrow capture");
                iu8::run_narrow(p, entry, stream);
                check(hipStreamEndCapture(stream, &graph), "end narrow capture");
                hipGraphExec_t exec = nullptr;
                check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate narrow");
                check(hipGraphLaunch(exec, stream), "replay narrow");
                check(hipStreamSynchronize(stream), "narrow completion");
                if (!tile.bf16) {
                    download(dy, got);
                    ref::require(std::memcmp(got.data(), expected.data(), words * sizeof(float)) == 0,
                                 "narrow/pre-fill GPU bits or tail canaries differ");
                } else {
                    std::vector<uint16_t> bits(words * 2, 0xa5a5), want(bits);
                    for (int t = 0; t < n; ++t)
                    for (int r = 0; r < m; ++r) {
                        const float f = 0.0f + expected[(size_t) t * ld + r];
                        uint32_t u; std::memcpy(&u, &f, 4);
                        want[(size_t) t * ld + r] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                    }
                    download(dy, bits);
                    ref::require(bits == want, "narrow bf16 bits/canaries differ");
                }
                check(hipGraphExecDestroy(exec), "free narrow exec");
                check(hipGraphDestroy(graph), "free narrow graph");
            }
        }
    }
}

void window_groups(hipStream_t stream) {
    constexpr int n = 24, k = 256, m = 65, ld = 68, cap = 48, prefix = 2, ne = 3;
    const int counts[ne] = {1, 5, 24};
    std::vector<int32_t> starts{prefix}, tok(cap), dst(cap), route(cap);
    for (int e = 0; e < ne; ++e) {
        for (int j = 0; j < counts[e]; ++j) {
            const int s = starts.back() + j;
            tok[s] = (j * 5 + e) % n; dst[s] = cap - 1 - (s - prefix); route[dst[s]] = e;
        }
        starts.push_back(starts.back() + counts[e]);
    }
    iu8::Layer layer;
    std::vector<iu8::Pack> packs(ne);
    for (int e = 0; e < ne; ++e) {
        const auto src = ref::source(GGML_TYPE_Q4_0, m, k, 71 + e);
        std::string why;
        ref::require(iu8::pack_exact(GGML_TYPE_Q4_0, src.data(), src.size(), m, k, packs[e], why), why.c_str());
        iu8::Expert expert;
        ref::require(iu8::upload(packs[e], expert.gu, why), why.c_str());
        ref::require(iu8::upload(packs[e], expert.down, why), why.c_str());
        layer.experts.push_back(std::move(expert));
    }
    iu8::WindowWeights table; table.upload(layer);
    const auto x = ref::quantize(ref::activations(k, n).data(), k, n);
    Buffer dtok(cap * 4), ddst(cap * 4), droute(cap * 4), dstart(starts.size() * 4), dcount(4);
    upload(dtok, tok); upload(ddst, dst); upload(droute, route); upload(dstart, starts); upload(dcount, std::vector<int32_t>{ne});
    for (bool sorted_x : {false, true})
    for (bool sorted_y : {false, true}) {
        std::vector<iu8::Block> input = sorted_x ? std::vector<iu8::Block>((k / 128) * cap) : x;
        if (sorted_x)
            for (int kb = 0; kb < k / 128; ++kb)
            for (int s = prefix; s < starts.back(); ++s) input[kb * cap + s] = x[kb * n + tok[s]];
        Buffer dx(input.size() * sizeof(iu8::Block)), dy(((size_t) cap * ld + 17) * 4);
        upload(dx, input);
        std::vector<float> want((size_t) cap * ld + 17), got(want.size());
        std::memset(want.data(), 0xa5, want.size() * 4);
        for (int e = 0; e < ne; ++e)
        for (int s = starts[e]; s < starts[e + 1]; ++s)
        for (int r = 0; r < m; ++r) want[(size_t) (sorted_y ? s : dst[s]) * ld + r] = ref::fold(packs[e], x.data(), n, tok[s], r);
        iu8::Window p;
        p.table = table.gu; p.count = (const int32_t*) dcount.p; p.starts = (const int32_t*) dstart.p;
        p.tok = (const int32_t*) dtok.p; p.dst = (const int32_t*) ddst.p; p.route = (const int32_t*) droute.p;
        p.x = (const iu8::Block*) dx.p; p.y = dy.p; p.rows = m; p.cols = k; p.tokens = n;
        p.x_rows = sorted_x ? cap : n; p.groups = cap; p.topk = 2; p.ld = ld; p.sorted_x = sorted_x; p.sorted_y = sorted_y;
        check(hipMemsetAsync(dy.p, 0xa5, want.size() * 4, stream), "window-group poison");
        hipGraph_t graph = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "window-group capture");
        iu8::run_narrow(p, iu8::narrow_entry(p.rows, p.tokens), stream);
        check(hipStreamEndCapture(stream, &graph), "window-group end capture");
        hipGraphExec_t exec = nullptr;
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "window-group instantiate");
        check(hipGraphLaunch(exec, stream), "window-group replay");
        check(hipStreamSynchronize(stream), "window-group done");
        download(dy, got);
        ref::require(std::memcmp(want.data(), got.data(), want.size() * 4) == 0, "IU8 dynamic expert/token/destination map drift");
        check(hipGraphExecDestroy(exec), "window-group free exec");
        check(hipGraphDestroy(graph), "window-group free graph");
    }
}
}  // namespace

int main() {
    try {
        ref::require(std::fesetround(FE_TONEAREST) == 0, "cannot set CPU RNE");
        relaxed_pack_arms();
        int count = 0;
        const hipError_t e = hipGetDeviceCount(&count);
        if (e == hipErrorNoDevice || e == hipErrorInsufficientDriver || (e == hipSuccess && count == 0)) {
            std::puts("SKIP hip_moe_iu8_test: no HIP GPU"); return 77;
        }
        check(e, "device count");
        int tested = 0;
        for (int d = 0; d < count; ++d) {
            check(hipSetDevice(d), "device");
            hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop, d), "properties");
            if (prop.warpSize != 32 || !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1201")) continue;
            hipStream_t stream = nullptr; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
            producers(stream);
            grouped(GGML_TYPE_Q4_0, 65, 256, stream);
            grouped(GGML_TYPE_Q6_K, 65, 512, stream);
            narrow_tiles(stream);
            window_groups(stream);
            check(hipStreamDestroy(stream), "free stream");
            ++tested;
        }
        if (!tested) { std::puts("SKIP hip_moe_iu8_test: exact gfx1201 required"); return 77; }
        std::puts("PASS hip_moe_iu8_test: GPU W4/W6 parity");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL hip_moe_iu8_test: %s\n", e.what()); return 1;
    }
}
#else
int main() { std::puts("SKIP hip_moe_iu8_test: HIP oracle build required"); return 77; }
#endif
