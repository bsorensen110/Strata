// SPDX-License-Identifier: MIT
// Port note: hipfire gemm_mq6sym_i8.gfx1201.hip frozen CPU fold;
// CHANGELOG.md:856 measured ~0.65% RMS is a fixture gate, not a universal bound.
// CPU only: moe_iu8_parity; or --real WEIGHTS.ggml TYPE M K N [ACTIVATIONS.f32].
// The dump is exactly one raw GGML expert matrix, no inferred headers or offsets.
#include "strata/prefill/moe_iu8_reference.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"
#include <algorithm>
#include <cfenv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace iu8 = strata::prefill::iu8;
namespace ref = iu8::reference;
namespace q = strata::quant;

namespace {
int number(const char* s) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    ref::require(end != s && *end == '\0' && v > 0 && v <= INT_MAX, "invalid positive integer");
    return (int) v;
}
template<class T>
std::vector<T> read(const char* path, size_t count) {
    ref::require(count <= (size_t) (256 << 20) / sizeof(T), "dump exceeds 256 MiB oracle limit");
    std::ifstream f(path, std::ios::binary);
    std::vector<T> out(count);
    ref::require((bool) f.read((char*) out.data(), (std::streamsize) (count * sizeof(T))), "truncated dump");
    ref::require(f.peek() == std::char_traits<char>::eof(), "dump has trailing bytes");
    return out;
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

// Q4_K layout: 256 elements / 144 bytes: {fp16 d, fp16 dmin, uint8 scales[12], uint8 qs[128]}
std::vector<uint8_t> make_q4_k_source(int rows, int cols, uint32_t seed) {
    ref::require(cols > 0 && cols % 256 == 0, "Q4_K test source needs K % 256 == 0");
    const size_t nblk = (size_t) cols / 256;
    std::vector<uint8_t> buf((size_t) rows * nblk * 144, 0);
    for (int r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = buf.data() + ((size_t) r * nblk + b) * 144;
            const uint16_t d = ((r + b) & 1) ? 0x3800 : 0x3a00;     // 0.5 / 0.625
            const uint16_t dmin = ((r + b) & 1) ? 0x3400 : 0x3000;  // 0.25 / 0.125 (asymmetric shift)
            std::memcpy(blk + 0, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
            for (int i = 0; i < 12; ++i)
                blk[4 + i] = (uint8_t) ((((seed + r * 7 + b * 13 + i * 5) % 15) + 1) |
                                        ((((seed + r * 3 + i) % 3) + 1) << 4));
            for (int i = 0; i < 128; ++i)
                blk[16 + i] = (uint8_t) (((seed + i * 3 + r * 11) & 0x0f) |
                                         (((seed + i * 7 + b * 5) & 0x0f) << 4));
        }
    }
    return buf;
}

// Q5_1 layout: 32 elements / 24 bytes: {fp16 d, fp16 m, uint8 qh[4], uint8 qs[16]}
std::vector<uint8_t> make_q5_1_source(int rows, int cols, bool positive_shift, uint32_t seed) {
    ref::require(cols > 0 && cols % 32 == 0, "Q5_1 test source needs K % 32 == 0");
    const size_t nblk = (size_t) cols / 32;
    std::vector<uint8_t> buf((size_t) rows * nblk * 24, 0);
    for (int r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = buf.data() + ((size_t) r * nblk + b) * 24;
            const uint16_t d = ((b + r) & 1) ? 0x3800 : 0x3600;                  // 0.5 / 0.375
            const uint16_t m = positive_shift ? 0x3c00 : uint16_t{0xbc00};       // +1.0 (shifted) or -1.0 (zero-centered-ish)
            std::memcpy(blk + 0, &d, 2);
            std::memcpy(blk + 2, &m, 2);
            const uint32_t qh = 0x5a3c960fu ^ (uint32_t) ((r + 1) * 0x01010101u + (uint32_t) b * 0x1111u + seed);
            std::memcpy(blk + 4, &qh, 4);
            for (int i = 0; i < 16; ++i)
                blk[8 + i] = (uint8_t) (((seed + i * 5 + r * 3 + b) & 0x0f) |
                                        (((seed + i * 9 + r + b * 7) & 0x0f) << 4));
        }
    }
    return buf;
}

void verify_relaxed_w6_tensor(int type_id, const char* label, const std::vector<uint8_t>& src,
                              int rows, int cols, double rel_bound) {
    const auto* info = q::type_info(type_id);
    ref::require(info != nullptr && q::can_dequant(info->type), "missing strata quant dequantizer");
    iu8::Pack relaxed;
    std::string why;
    ref::require(iu8::pack_exact(type_id, src.data(), src.size(), rows, cols, relaxed, why), why.c_str());
    ref::require(relaxed.bits == 6 && relaxed.symmetric_verified && relaxed.relaxed,
                 "relaxed packer did not emit verified W6");
    ref::require(relaxed.rows == rows && relaxed.cols == cols, "relaxed pack shape mismatch");
    ref::require(std::isfinite(relaxed.max_rel_err) && relaxed.max_rel_err >= 0.0 &&
                 relaxed.max_rel_err <= rel_bound, "relaxed pack max_rel_err exceeded test bound");

    const size_t row_bytes = src.size() / (size_t) rows;
    std::vector<float> decoded((size_t) cols);
    double observed_abs = 0.0;
    double max_abs_val = 0.0;
    for (int r = 0; r < rows; ++r) {
        q::dequant_row(info->type, src.data() + (size_t) r * row_bytes, decoded.data(), cols);
        for (int kb = 0; kb < cols / 128; ++kb) {
            const float scale = iu8::half_value(relaxed.scales[(size_t) r * (cols / 128) + kb]);
            ref::require(std::isfinite(scale), "nonfinite relaxed K128 scale");
            for (int j = 0; j < 128; ++j) {
                const int col = kb * 128 + j;
                const int code = iu8::signed_code(relaxed, (size_t) r * cols + col);
                ref::require(code >= -31 && code <= 31, "relaxed W6 code out of [-31, 31] range");
                const float reconstructed = scale * (float) code;
                const double diff = std::fabs((double) reconstructed - decoded[(size_t) col]);
                observed_abs = std::fmax(observed_abs, diff);
                max_abs_val = std::fmax(max_abs_val, std::fabs((double) decoded[(size_t) col]));
                ref::require(diff <= std::fabs((double) scale) * 1.0001 + 1e-7,
                             "relaxed element readback exceeds one K128 scale step");
            }
        }
    }
    ref::require(max_abs_val > 0.0, "relaxed test tensor decoded to all zeros");

    // Verify deterministic CPU fold and bounded GEMM RMS error against FP32 reference dequant.
    constexpr int n_tok = 9;
    const auto act_f = ref::activations(cols, n_tok);
    const auto act_q = ref::quantize(act_f.data(), cols, n_tok);
    double num = 0.0, den = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < rows; ++r) {
            q::dequant_row(info->type, src.data() + (size_t) r * row_bytes, decoded.data(), cols);
            double ref_dot = 0.0;
            for (int c = 0; c < cols; ++c)
                ref_dot += (double) decoded[(size_t) c] * (double) act_f[(size_t) t * cols + c];
            const float got = ref::fold(relaxed, act_q.data(), n_tok, t, r);
            ref::require(std::isfinite(got), "relaxed CPU fold returned nonfinite");
            const double d = (double) got - ref_dot;
            num += d * d;
            den += ref_dot * ref_dot;
        }
    }
    const double gemm_rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    ref::require(std::isfinite(gemm_rel_rms) && gemm_rel_rms <= rel_bound,
                 "relaxed CPU fold GEMM relative RMS exceeded bound");
    std::printf("PASS relaxed W6 %s (%dx%d): max_rel_err=%.3g gemm_rel_rms=%.3g max_abs=%.3g\n",
                label, rows, cols, relaxed.max_rel_err, gemm_rel_rms, observed_abs);
}

void relaxed_pack_arms() {
    RelaxPackEnv env;
    env.unset();
    std::string why;

    // Strict mode (default OFF): must refuse IQ4_NL (nonlinear), Q4_K (12), and Q5_1 (7).
    {
        iu8::Pack strict;
        std::vector<uint8_t> iq4(ggml_row_size(GGML_TYPE_IQ4_NL, 128), 0);
        ref::require(!iu8::pack_exact(GGML_TYPE_IQ4_NL, iq4.data(), iq4.size(), 1, 128, strict, why) &&
                     !strict.symmetric_verified && strict.codes.empty(),
                     "strict path admitted nonlinear IQ4");
        ref::require(why.find("dequant bits are not symmetric-exact") == 0,
                     "strict nonlinear IQ4 refusal changed");

        const auto q4k = make_q4_k_source(2, 256, 17);
        ref::require(!iu8::pack_exact((int) q::Type::Q4_K, q4k.data(), q4k.size(), 2, 256, strict, why) &&
                     !strict.symmetric_verified && strict.codes.empty(),
                     "strict path admitted Q4_K without STRATA_HIP_RELAX_PACK=1");
        ref::require(why.find("format is not an admitted IQ4/Q4_0/Q6_K source") == 0,
                     "strict Q4_K refusal changed");

        const auto q5_1 = make_q5_1_source(2, 128, true, 31);
        ref::require(!iu8::pack_exact((int) q::Type::Q5_1, q5_1.data(), q5_1.size(), 2, 128, strict, why) &&
                     !strict.symmetric_verified && strict.codes.empty(),
                     "strict path admitted Q5_1 without STRATA_HIP_RELAX_PACK=1");
        ref::require(why.find("format is not an admitted IQ4/Q4_0/Q6_K source") == 0,
                     "strict Q5_1 refusal changed");
        std::puts("PASS strict whitelist refusal for IQ4_NL, Q4_K (12), and Q5_1 (7)");
    }

    // Opt-in relaxed mode: STRATA_HIP_RELAX_PACK=1
    env.set("1");
    {
        auto two_scale = q6_single_scale(true);
        std::vector<float> decoded(256);
        q::dequant_row(q::Type::Q6_K, two_scale.data(), decoded.data(), 256);
        iu8::Pack relaxed;
        ref::require(iu8::pack_exact(GGML_TYPE_Q6_K, two_scale.data(), two_scale.size(), 1, 256, relaxed, why),
                     why.c_str());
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
    }

    {
        std::vector<uint8_t> q5(ggml_row_size(GGML_TYPE_Q5_0, 128), 0);
        iu8::Pack q5_pack;
        ref::require(iu8::pack_exact(GGML_TYPE_Q5_0, q5.data(), q5.size(), 1, 128, q5_pack, why), why.c_str());
        ref::require(q5_pack.bits == 6 && q5_pack.relaxed, "Q5_0 source did not produce relaxed W6");
        std::vector<float> q5_decoded(128);
        q::dequant_row(q::Type::Q5_0, q5.data(), q5_decoded.data(), 128);
        ref::require(std::all_of(q5_decoded.begin(), q5_decoded.end(), [](float x) { return x == 0.0f; }),
                     "Q5_0 payload did not decode cleanly");
        std::puts("PASS relaxed Q5_0 source admitted through strata::quant dequantizer");
    }

    {
        auto exact_source = q6_single_scale(false);
        std::vector<float> decoded(256);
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

    // Q4_K (type 12) non-zero asymmetric multi-block relaxed W6 tests
    verify_relaxed_w6_tensor((int) q::Type::Q4_K, "Q4_K", make_q4_k_source(4, 256, 23), 4, 256, 0.05);

    // Q5_1 (type 7) non-zero negative+positive and positive-shifted asymmetric relaxed W6 tests
    verify_relaxed_w6_tensor((int) q::Type::Q5_1, "Q5_1-centered", make_q5_1_source(4, 256, false, 41), 4, 256, 0.05);
    verify_relaxed_w6_tensor((int) q::Type::Q5_1, "Q5_1-shifted", make_q5_1_source(4, 256, true, 73), 4, 256, 0.05);

    // Truncated / misaligned shape guards must still refuse even with STRATA_HIP_RELAX_PACK=1
    {
        iu8::Pack bad;
        const auto q4k_bad = make_q4_k_source(1, 256, 5);
        ref::require(!iu8::pack_exact((int) q::Type::Q4_K, q4k_bad.data(), q4k_bad.size() - 1, 1, 256, bad, why),
                     "relaxed mode must still refuse truncated Q4_K");
        ref::require(!iu8::pack_exact((int) q::Type::Q4_K, q4k_bad.data(), q4k_bad.size(), 1, 128, bad, why),
                     "relaxed mode must still refuse K < block_elems Q4_K");
        const auto q5_1_bad = make_q5_1_source(1, 128, false, 9);
        ref::require(!iu8::pack_exact((int) q::Type::Q5_1, q5_1_bad.data(), q5_1_bad.size() - 1, 1, 128, bad, why),
                     "relaxed mode must still refuse truncated Q5_1");
    }
}

void check_adapter() {
    iu8::Pack p;
    std::string why;
    std::vector<uint8_t> iq(4 * 18);
    const uint16_t scale = 0x3000;
    for (int b = 0; b < 4; ++b) {
        std::memcpy(iq.data() + b * 18, &scale, 2);
        for (int j = 0; j < 16; ++j) iq[b * 18 + 2 + j] = (uint8_t) (j | ((15 - j) << 4));
    }
    ref::require(!iu8::pack_exact(GGML_TYPE_IQ4_NL, iq.data(), iq.size(), 1, 128, p, why) &&
                 !p.symmetric_verified && p.codes.empty() && !why.empty(), "nonlinear IQ4 must refuse");
    for (int b = 0; b < 4; ++b) std::fill_n(iq.data() + b * 18 + 2, 16, uint8_t{0x88});
    ref::require(iu8::pack_exact(GGML_TYPE_IQ4_NL, iq.data(), iq.size(), 1, 128, p, why),
                 "exact sparse IQ4 subset must admit");
    ref::require(!iu8::pack_exact(GGML_TYPE_IQ4_NL, iq.data(), iq.size() - 1, 1, 128, p, why) &&
                 !p.symmetric_verified, "truncated tensor must clear proof");
    ref::require(!iu8::pack_exact(GGML_TYPE_IQ4_NL, iq.data(), iq.size(), 1, 1088, p, why),
                 "K1088 must refuse instead of reading padding");
    auto q = ref::source(GGML_TYPE_Q4_0, 1, 128);
    const uint16_t inf = 0x7c00;
    std::memcpy(q.data(), &inf, 2);
    ref::require(!iu8::pack_exact(GGML_TYPE_Q4_0, q.data(), q.size(), 1, 128, p, why),
                 "nonfinite source must refuse");
    q = ref::source(GGML_TYPE_Q4_0, 1, 128);
    std::fill(q.begin(), q.end(), 0);
    ref::require(!iu8::pack_exact(GGML_TYPE_Q4_0, q.data(), q.size(), 1, 128, p, why),
                 "negative zero dequant must not silently become positive zero");
}

void product(const iu8::Pack& p, int n, const std::vector<float>& x) {
    const auto blocks = ref::quantize(x.data(), p.cols, n);
    const auto repeat_blocks = ref::quantize(x.data(), p.cols, n);
    ref::require(std::memcmp(blocks.data(), repeat_blocks.data(), blocks.size() * sizeof(iu8::Block)) == 0,
                 "activation quantization is nondeterministic");
    std::vector<float> a((size_t) n * p.rows), b(a.size());
    for (int t = 0; t < n; ++t)
    for (int r = 0; r < p.rows; ++r) a[(size_t) t * p.rows + r] = ref::fold(p, blocks.data(), n, t, r);
    for (int t = 0; t < n; ++t)
    for (int r = 0; r < p.rows; ++r) b[(size_t) t * p.rows + r] = ref::fold(p, repeat_blocks.data(), n, t, r);
    ref::require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "fold is nondeterministic");
    const double rms = ref::rms_f16(p, x, n, a);
    std::printf("W%d M=%d K=%d N=%d: relative RMS vs F16 %.6f; deterministic bits\n",
                p.bits, p.rows, p.cols, n, rms);
    ref::require(std::isfinite(rms) && rms <= 0.0065, "RMS exceeds 0.65% fixture gate");
}

void narrow_tiles() {
    for (int type : {GGML_TYPE_Q4_0, GGML_TYPE_Q6_K}) {
        const auto src = ref::source(type, 65, 512);
        iu8::Pack w;
        std::string why;
        ref::require(iu8::pack_exact(type, src.data(), src.size(), 65, 512, w, why), why.c_str());
        for (int n : {1, 5, 9, 16, 17, 24, 48}) {
            const auto x = ref::quantize(ref::activations(512, n).data(), 512, n);
            constexpr int ld = 68;
            std::vector<float> expected((size_t) n * ld + 17, -1234.0f);
            for (int t = 0; t < n; ++t)
            for (int r = 0; r < w.rows; ++r) expected[(size_t) t * ld + r] = ref::fold(w, x.data(), n, t, r);
            for (int entry = 0; entry < 12; ++entry) {
                const auto tile = iu8::kNarrowTiles[entry];
                if (!tile.split && n > tile.tokens) continue;
                for (bool gfx12 : {false, true}) {
                    std::vector<float> got(expected.size(), -1234.0f);
                    ref::narrow(w, x.data(), n, entry, gfx12, got.data(), ld);
                    ref::require(std::memcmp(expected.data(), got.data(), got.size() * sizeof(float)) == 0,
                                 "narrow/prefill CPU lane arms differ (including canaries)");
                }
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        ref::require(std::fesetround(FE_TONEAREST) == 0, "cannot set RNE");
        relaxed_pack_arms();
        check_adapter();
        narrow_tiles();
        iu8::Pack p;
        std::string why;
        if (argc == 1) {
            for (int type : {GGML_TYPE_Q4_0, GGML_TYPE_Q6_K}) {
                const auto bytes = ref::source(type, 129, 256);
                const bool packed = iu8::pack_exact(type, bytes.data(), bytes.size(), 129, 256, p, why);
                ref::require(packed, why.c_str());
                product(p, 65, ref::activations(256, 65));
            }
        } else {
            ref::require((argc == 7 || argc == 8) && std::string(argv[1]) == "--real",
                         "usage: moe_iu8_parity [--real WEIGHTS TYPE M K N [ACTIVATIONS.f32]]");
            const int type = number(argv[3]), m = number(argv[4]), k = number(argv[5]), n = number(argv[6]);
            const auto* qinfo = q::type_info(type);
            const bool strict_ok = type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS ||
                                   type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q6_K;
            ref::require(strict_ok || (iu8::relax_requested() && qinfo && q::can_dequant(qinfo->type)),
                         "unsupported dump type");
            ref::require(k % 128 == 0 && k % ggml_blck_size((ggml_type) type) == 0, "dump needs K128/source blocks");
            const auto bytes = read<uint8_t>(argv[2], (size_t) m * ggml_row_size((ggml_type) type, k));
            if (!iu8::pack_exact(type, bytes.data(), bytes.size(), m, k, p, why)) {
                std::printf("REFUSED real tensor: %s (incumbent required)\n", why.c_str()); return 77;
            }
            ref::require((size_t) k * n <= (256 << 20) / sizeof(float), "activation extent exceeds oracle limit");
            product(p, n, argc == 8 ? read<float>(argv[7], (size_t) k * n) : ref::activations(k, n));
        }
        std::puts("PASS moe_iu8_parity (CPU oracle only; no GPU or performance claim)");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL moe_iu8_parity: %s\n", e.what()); return 1;
    }
}
