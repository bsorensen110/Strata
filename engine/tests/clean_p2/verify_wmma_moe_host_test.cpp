// tests/clean_p2/verify_wmma_moe_host_test.cpp - CPU-only oracle & precondition tests for VERIFY_WMMA_MOE.
// Covers:
//   1. Exact SWAR bytewise (q6 - 32) mapping [-32..31] across q6 in [0..63] without cross-byte carry.
//   2. Q6_K (210-byte / 256-elem) & Q5_K (176-byte / 256-elem) pack/unpack round-trip vs scalar oracle.
//   3. Host emulation of gfx12 Wave32 INT8 WMMA stage & DP4A stage on synthetic multi-block Q6_K & Q5_K x Q8_1 rows,
//      plus Q8_0 shared-expert (gate/up -> SwiGLU + q8_1 -> down) emulation across T in {7, 8, 15, 16}.
//   4. Pure-host gate/layout/scratch precondition validation (`verify_wmma_moe_layout_eligible` &
//      `verify_wmma_shared_q80_eligible`).
// No HIP/CUDA runtime libraries or GPU device access.

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_wmma_gfx12.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels;

struct HostQ6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(HostQ6KBlock) == 210, "Q6_K block must be 210 bytes");

struct HostQ5KBlock {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(HostQ5KBlock) == 176, "Q5_K block must be 176 bytes");

struct HostQ80Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(HostQ80Block) == 34, "Q8_0 block must be 34 bytes");

struct HostQ81Block {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(HostQ81Block) == 36, "Q8_1 block must be 36 bytes");

uint32_t load_le32_u16(const uint8_t* p) noexcept {
    const uint32_t lo = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
    const uint32_t hi = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 8);
    return lo | (hi << 16);
}

void emulate_16x16x16_i8_host(const int8_t a_lane[32][8], const int8_t b_lane[32][8],
                               int32_t d_lane[32][8]) noexcept {
    int8_t A[16][16]{};
    int8_t B[16][16]{};
    for (int l = 0; l < 32; ++l) {
        const int l16 = l & 15;
        const int hi = l >> 4;
        for (int j = 0; j < 8; ++j) {
            A[l16][8 * hi + j] = a_lane[l][j];
            B[8 * hi + j][l16] = b_lane[l][j];
        }
    }
    for (int l = 0; l < 32; ++l) {
        const int l16 = l & 15;
        const int hi = l >> 4;
        for (int i = 0; i < 8; ++i) {
            const int row = 8 * hi + i;
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) {
                acc += static_cast<int32_t>(A[row][k]) * static_cast<int32_t>(B[k][l16]);
            }
            d_lane[l][i] = acc;
        }
    }
}

void unpack_q6k_8_host(const HostQ6KBlock& blk, int qb, int slot8, int& w0, int& w1) noexcept {
    const int half = qb >> 2;
    const int ni = (qb >> 1) & 1;
    const int quad = qb & 1;
    const int ql_shift = 4 * ni;
    const int qh_shift = 2 * quad + 4 * ni;
    const int idx32 = 8 * slot8;
    const uint8_t* qlp = blk.ql + 64 * half + 32 * quad + idx32;
    const uint8_t* qhp = blk.qh + 32 * half + idx32;
    w0 = q6k_unpack_word_i8(load_le32_u16(qlp + 0), load_le32_u16(qhp + 0), ql_shift, qh_shift);
    w1 = q6k_unpack_word_i8(load_le32_u16(qlp + 4), load_le32_u16(qhp + 4), ql_shift, qh_shift);
}

void pack_q6k_block(const int8_t q_i8[256], const int8_t scales[16], uint16_t d_f16,
                    HostQ6KBlock& out) noexcept {
    std::memset(&out, 0, sizeof(out));
    for (int sb = 0; sb < 16; ++sb) out.scales[sb] = scales[sb];
    out.d = d_f16;
    for (int qb = 0; qb < 8; ++qb) {
        const int half = qb >> 2;
        const int ni = (qb >> 1) & 1;
        const int quad = qb & 1;
        const int ql_shift = 4 * ni;
        const int qh_shift = 2 * quad + 4 * ni;
        for (int r = 0; r < 32; ++r) {
            const int q6 = static_cast<int>(q_i8[qb * 32 + r]) + 32;  // [0..63]
            out.ql[64 * half + 32 * quad + r] |= static_cast<uint8_t>((q6 & 0x0F) << ql_shift);
            out.qh[32 * half + r] |= static_cast<uint8_t>(((q6 >> 4) & 0x03) << qh_shift);
        }
    }
}

void scalar_decode_q6k_i8(const HostQ6KBlock& blk, int8_t q_out[256], float f_out[256]) noexcept {
    const float d = f32_from_f16(blk.d);
    for (int qb = 0; qb < 8; ++qb) {
        const int half = qb >> 2;
        const int ni = (qb >> 1) & 1;
        const int quad = qb & 1;
        for (int r = 0; r < 32; ++r) {
            const uint8_t qlb = blk.ql[64 * half + 32 * quad + r];
            const uint8_t qhb = blk.qh[32 * half + r];
            const int q6 = ((qlb >> (4 * ni)) & 0x0F) | (((qhb >> (2 * quad + 4 * ni)) & 0x03) << 4);
            const int8_t qs = static_cast<int8_t>(q6 - 32);
            const int sb = 2 * qb + (r >> 4);
            q_out[qb * 32 + r] = qs;
            f_out[qb * 32 + r] = d * static_cast<float>(blk.scales[sb]) * static_cast<float>(qs);
        }
    }
}

void quantize_host_q8_1(const float* x, int n_in, int ncols, std::vector<HostQ81Block>& out) {
    const int nblk = n_in / 32;
    out.resize(static_cast<std::size_t>(ncols) * nblk);
    for (int c = 0; c < ncols; ++c) {
        for (int b = 0; b < nblk; ++b) {
            const float* xp = x + static_cast<std::size_t>(c) * n_in + b * 32;
            float amax = 0.0f;
            float sum = 0.0f;
            for (int k = 0; k < 32; ++k) {
                amax = std::fmax(amax, std::fabs(xp[k]));
                sum += xp[k];
            }
            const float d = amax / 127.0f;
            HostQ81Block& dst = out[static_cast<std::size_t>(c) * nblk + b];
            dst.d = f16_from_f32(d);
            dst.s = f16_from_f32(sum);
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
            for (int k = 0; k < 32; ++k) {
                const int qi = (amax == 0.0f) ? 0 : static_cast<int>(std::lrintf(xp[k] * inv_d));
                dst.qs[k] = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            }
        }
    }
}

bool test_swar_sub32_oracle() {
    auto check_word = [](uint32_t u, const uint8_t bytes[4]) -> bool {
        const uint32_t got = static_cast<uint32_t>(q6k_sub32_bytes(u));
        for (int k = 0; k < 4; ++k) {
            const int8_t gs = static_cast<int8_t>((got >> (8 * k)) & 0xFFu);
            const int8_t want = static_cast<int8_t>(static_cast<int>(bytes[k]) - 32);
            if (gs != want || gs < -32 || gs > 31) return false;
        }
        return true;
    };

    // Exhaustive all pairs (b0, b1) across [0..63]^2 with corners (0, 63, 31, 32) in other lanes.
    const uint8_t corners[4] = {0u, 31u, 32u, 63u};
    for (uint8_t b0 = 0; b0 < 64; ++b0) {
        for (uint8_t b1 = 0; b1 < 64; ++b1) {
            for (uint8_t c2 : corners) {
                const uint8_t bytes0[4] = {b0, b1, c2, static_cast<uint8_t>(63u - c2)};
                const uint32_t u0 = static_cast<uint32_t>(bytes0[0]) |
                                    (static_cast<uint32_t>(bytes0[1]) << 8) |
                                    (static_cast<uint32_t>(bytes0[2]) << 16) |
                                    (static_cast<uint32_t>(bytes0[3]) << 24);
                if (!check_word(u0, bytes0)) return false;

                const uint8_t bytes1[4] = {c2, static_cast<uint8_t>(63u - c2), b0, b1};
                const uint32_t u1 = static_cast<uint32_t>(bytes1[0]) |
                                    (static_cast<uint32_t>(bytes1[1]) << 8) |
                                    (static_cast<uint32_t>(bytes1[2]) << 16) |
                                    (static_cast<uint32_t>(bytes1[3]) << 24);
                if (!check_word(u1, bytes1)) return false;
            }
        }
    }

    // Random sweep checking `q6k_unpack_word_i8` across all (ni, quad) nibble/2-bit shifts.
    std::mt19937 rng(0x516B1201u);
    for (int it = 0; it < 200000; ++it) {
        const uint32_t ql4 = rng();
        const uint32_t qh4 = rng();
        for (int qb = 0; qb < 4; ++qb) {
            const int ni = (qb >> 1) & 1;
            const int quad = qb & 1;
            const uint32_t got = static_cast<uint32_t>(q6k_unpack_word_i8(ql4, qh4, 4 * ni, 2 * quad + 4 * ni));
            for (int t = 0; t < 4; ++t) {
                const uint8_t qlb = static_cast<uint8_t>((ql4 >> (8 * t)) & 0xFFu);
                const uint8_t qhb = static_cast<uint8_t>((qh4 >> (8 * t)) & 0xFFu);
                const int q6 = ((qlb >> (4 * ni)) & 0x0F) | (((qhb >> (2 * quad + 4 * ni)) & 0x03) << 4);
                const int8_t gs = static_cast<int8_t>((got >> (8 * t)) & 0xFFu);
                if (gs != static_cast<int8_t>(q6 - 32)) return false;
            }
        }
    }
    return true;
}

bool test_q6k_pack_unpack_roundtrip() {
    std::mt19937 rng(0x6B000014u);
    std::uniform_int_distribution<int> qdist(-32, 31);
    std::uniform_int_distribution<int> sdist(-128, 127);
    std::uniform_real_distribution<float> ddist(1e-4f, 0.25f);

    const int8_t edge_scales[16] = {-128, -127, -64, -1, 0, 1, 15, 32, 64, 127, -33, 45, -12, 7, -128, 127};

    for (int case_id = 0; case_id < 260; ++case_id) {
        int8_t q_want[256]{};
        int8_t sc_want[16]{};
        for (int i = 0; i < 16; ++i) {
            sc_want[i] = (case_id < 4) ? edge_scales[i] : static_cast<int8_t>(sdist(rng));
        }
        const uint16_t d_want = f16_from_f32((case_id % 2 ? 1.0f : -1.0f) * ddist(rng));

        for (int k = 0; k < 256; ++k) {
            if (case_id == 0) q_want[k] = -32;
            else if (case_id == 1) q_want[k] = 31;
            else if (case_id == 2) q_want[k] = (k & 1) ? 31 : -32;
            else if (case_id == 3) q_want[k] = static_cast<int8_t>((k % 64) - 32);
            else q_want[k] = static_cast<int8_t>(qdist(rng));
        }

        HostQ6KBlock blk{};
        pack_q6k_block(q_want, sc_want, d_want, blk);

        // Decode with exact GPU word unpack path (all qb=0..7, half16=0..1, hi=0..1).
        int8_t q_gpu[256]{};
        float f_gpu[256]{};
        const float d_dec = f32_from_f16(blk.d);
        for (int qb = 0; qb < 8; ++qb) {
            for (int half16 = 0; half16 < 2; ++half16) {
                const float sc_dec = d_dec * static_cast<float>(blk.scales[2 * qb + half16]);
                for (int hi = 0; hi < 2; ++hi) {
                    int w0 = 0, w1 = 0;
                    unpack_q6k_8_host(blk, qb, 2 * half16 + hi, w0, w1);
                    const int base = qb * 32 + half16 * 16 + hi * 8;
                    for (int t = 0; t < 4; ++t) {
                        const int8_t v0 = static_cast<int8_t>((static_cast<uint32_t>(w0) >> (8 * t)) & 0xFFu);
                        const int8_t v1 = static_cast<int8_t>((static_cast<uint32_t>(w1) >> (8 * t)) & 0xFFu);
                        q_gpu[base + t] = v0;
                        q_gpu[base + 4 + t] = v1;
                        f_gpu[base + t] = sc_dec * static_cast<float>(v0);
                        f_gpu[base + 4 + t] = sc_dec * static_cast<float>(v1);
                    }
                }
            }
        }

        int8_t q_scalar[256]{};
        float f_scalar[256]{};
        scalar_decode_q6k_i8(blk, q_scalar, f_scalar);

        for (int k = 0; k < 256; ++k) {
            if (q_gpu[k] != q_want[k] || q_scalar[k] != q_want[k]) {
                std::fprintf(stderr, "Q6_K i8 decode mismatch case %d idx %d\n", case_id, k);
                return false;
            }
            if (std::memcmp(&f_gpu[k], &f_scalar[k], sizeof(float)) != 0) {
                std::fprintf(stderr, "Q6_K float decode mismatch case %d idx %d\n", case_id, k);
                return false;
            }
        }

        HostQ6KBlock repacked{};
        pack_q6k_block(q_gpu, blk.scales, blk.d, repacked);
        if (std::memcmp(&repacked, &blk, sizeof(HostQ6KBlock)) != 0) {
            std::fprintf(stderr, "Q6_K block repack mismatch case %d\n", case_id);
            return false;
        }
    }
    return true;
}

bool test_q6k_wmma_and_dp4a_stage_oracle() {
    constexpr int kIn = 512;
    constexpr int kOut = 16;
    constexpr int kCols = 16;
    constexpr int kSuper = kIn / 256;
    constexpr int kXBlks = kIn / 32;

    std::mt19937 rng(0xCAFE1412u);
    std::uniform_int_distribution<int> qdist(-32, 31);
    std::uniform_int_distribution<int> sdist(-64, 64);
    std::uniform_real_distribution<float> ddist(1e-4f, 5e-3f);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<HostQ6KBlock> w(static_cast<std::size_t>(kOut) * kSuper);
    for (auto& blk : w) {
        int8_t q[256]{};
        int8_t sc[16]{};
        for (int i = 0; i < 256; ++i) q[i] = static_cast<int8_t>(qdist(rng));
        for (int i = 0; i < 16; ++i) sc[i] = static_cast<int8_t>(sdist(rng));
        pack_q6k_block(q, sc, f16_from_f32((rng() & 1 ? 1.0f : -1.0f) * ddist(rng)), blk);
    }

    std::vector<float> x_f(static_cast<std::size_t>(kCols) * kIn);
    for (float& v : x_f) v = xdist(rng);
    std::vector<HostQ81Block> x_q8;
    quantize_host_q8_1(x_f.data(), kIn, kCols, x_q8);

    // 1. Scalar reference using dequantized Q6_K x quantized Q8_1 (in double).
    std::vector<double> ref(static_cast<std::size_t>(kCols) * kOut, 0.0);
    for (int r = 0; r < kOut; ++r) {
        for (int kbx = 0; kbx < kSuper; ++kbx) {
            int8_t q_dec[256]{};
            float f_dec[256]{};
            scalar_decode_q6k_i8(w[static_cast<std::size_t>(r) * kSuper + kbx], q_dec, f_dec);
            for (int c = 0; c < kCols; ++c) {
                double s = 0.0;
                for (int qb = 0; qb < 8; ++qb) {
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(c) * kXBlks + kbx * 8 + qb];
                    const double dx = static_cast<double>(f32_from_f16(xb.d));
                    for (int k = 0; k < 32; ++k) {
                        s += static_cast<double>(f_dec[qb * 32 + k]) * dx * static_cast<double>(xb.qs[k]);
                    }
                }
                ref[static_cast<std::size_t>(c) * kOut + r] += s;
            }
        }
    }

    // 2. Host emulation of `wmma_stage_step<14>` via `native_wmma_gfx12_emulate_16x16x16_i8` (all 16 cols).
    std::vector<float> wmma_out(static_cast<std::size_t>(kCols) * kOut, 0.0f);
    for (int kbx = 0; kbx < kSuper; ++kbx) {
        for (int qb = 0; qb < 8; ++qb) {
            for (int half16 = 0; half16 < 2; ++half16) {
                int8_t a_lane[32][8]{};
                int8_t b_lane[32][8]{};
                int32_t d_lane[32][8]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi = lane >> 4;
                    int w0 = 0, w1 = 0;
                    unpack_q6k_8_host(w[static_cast<std::size_t>(l16) * kSuper + kbx], qb,
                                      2 * half16 + hi, w0, w1);
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(l16) * kXBlks + kbx * 8 + qb];
                    const int base = 16 * half16 + 8 * hi;
                    for (int j = 0; j < 4; ++j) {
                        a_lane[lane][j] = static_cast<int8_t>((static_cast<uint32_t>(w0) >> (8 * j)) & 0xFFu);
                        a_lane[lane][4 + j] = static_cast<int8_t>((static_cast<uint32_t>(w1) >> (8 * j)) & 0xFFu);
                        b_lane[lane][j] = xb.qs[base + j];
                        b_lane[lane][4 + j] = xb.qs[base + 4 + j];
                    }
                }
                emulate_16x16x16_i8_host(a_lane, b_lane, d_lane);
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi = lane >> 4;
                    const float dx = f32_from_f16(x_q8[static_cast<std::size_t>(l16) * kXBlks + kbx * 8 + qb].d);
                    for (int i = 0; i < 8; ++i) {
                        const int r = 8 * hi + i;
                        const HostQ6KBlock& wb = w[static_cast<std::size_t>(r) * kSuper + kbx];
                        const float dw = f32_from_f16(wb.d);
                        const int sc = static_cast<int>(wb.scales[2 * qb + half16]);
                        wmma_out[static_cast<std::size_t>(l16) * kOut + r] +=
                            dw * dx * static_cast<float>(d_lane[lane][i] * sc);
                    }
                }
            }
        }
    }

    // 3. Host emulation of `dp4a_stage_step<14>` (`dot_s_x_range<0,2>` + `dot_s_x_range<2,4>`).
    std::vector<float> dp4a_out(static_cast<std::size_t>(kCols) * kOut, 0.0f);
    for (int r = 0; r < kOut; ++r) {
        for (int kbx = 0; kbx < kSuper; ++kbx) {
            const HostQ6KBlock& wb = w[static_cast<std::size_t>(r) * kSuper + kbx];
            const float dw = f32_from_f16(wb.d);
            for (int qb = 0; qb < 8; ++qb) {
                int wq[8]{};
                unpack_q6k_8_host(wb, qb, 0, wq[0], wq[1]);
                unpack_q6k_8_host(wb, qb, 1, wq[2], wq[3]);
                unpack_q6k_8_host(wb, qb, 2, wq[4], wq[5]);
                unpack_q6k_8_host(wb, qb, 3, wq[6], wq[7]);
                const int sc0 = static_cast<int>(wb.scales[2 * qb + 0]);
                const int sc1 = static_cast<int>(wb.scales[2 * qb + 1]);
                for (int c = 0; c < kCols; ++c) {
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(c) * kXBlks + kbx * 8 + qb];
                    const float dx = f32_from_f16(xb.d);
                    int sumi0 = 0, sumi1 = 0;
                    for (int k = 0; k < 16; ++k) {
                        const int w_byte0 = static_cast<int8_t>((static_cast<uint32_t>(wq[k >> 2]) >> (8 * (k & 3))) & 0xFFu);
                        const int w_byte1 = static_cast<int8_t>((static_cast<uint32_t>(wq[4 + (k >> 2)]) >> (8 * (k & 3))) & 0xFFu);
                        sumi0 += w_byte0 * static_cast<int>(xb.qs[k]);
                        sumi1 += w_byte1 * static_cast<int>(xb.qs[16 + k]);
                    }
                    dp4a_out[static_cast<std::size_t>(c) * kOut + r] +=
                        dw * dx * static_cast<float>(sumi0 * sc0 + sumi1 * sc1);
                }
            }
        }
    }

    auto check_rel = [&](const char* label, const std::vector<float>& got) -> bool {
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double diff = static_cast<double>(got[i]) - ref[i];
            num += diff * diff;
            den += ref[i] * ref[i];
        }
        const double rel = std::sqrt(num) / (std::sqrt(den) + 1e-30);
        if (!(rel < 1e-5)) {
            std::fprintf(stderr, "%s vs scalar Q6_K ref failed: rel=%.3e\n", label, rel);
            return false;
        }
        return true;
    };

    return check_rel("q6k_wmma_emulated", wmma_out) && check_rel("q6k_dp4a_emulated", dp4a_out);
}

void pack_q4k_scale_min_host(int j, uint8_t sc, uint8_t m, uint8_t scales[12]) noexcept {
    if (j < 4) {
        scales[j] = static_cast<uint8_t>(sc & 63u);
        scales[j + 4] = static_cast<uint8_t>(m & 63u);
    } else {
        scales[j + 4] = static_cast<uint8_t>((sc & 0x0Fu) | ((m & 0x0Fu) << 4));
        scales[j - 4] |= static_cast<uint8_t>((sc >> 4) << 6);
        scales[j] |= static_cast<uint8_t>((m >> 4) << 6);
    }
}

void q4k_scale_min_host(const uint8_t scales[12], int qb, uint32_t& sc, uint32_t& m) noexcept {
    if (qb < 4) {
        sc = scales[qb] & 63u;
        m = scales[qb + 4] & 63u;
    } else {
        sc = (scales[qb + 4] & 0x0Fu) | ((scales[qb - 4] >> 6) << 4);
        m = (scales[qb + 4] >> 4) | ((scales[qb] >> 6) << 4);
    }
}

bool test_q5k_swar_and_stage_oracle() {
    // 1. Verify q5k_unpack_word_i8 across ql_shift in {0, 4}, qh_shift in 0..7, and neighboring noise bits.
    std::mt19937 rng(0xBEEF1357u);
    for (int qb = 0; qb < 8; ++qb) {
        const int ql_shift = (qb & 1) * 4;
        for (int trial = 0; trial < 200; ++trial) {
            uint8_t vals[4]{};
            uint32_t qs4 = static_cast<uint32_t>(rng()) & ~(0x0F0F0F0Fu << ql_shift);
            uint32_t qh4 = static_cast<uint32_t>(rng()) & ~(0x01010101u << qb);
            for (int k = 0; k < 4; ++k) {
                vals[k] = static_cast<uint8_t>(rng() % 32u);
                qs4 |= static_cast<uint32_t>(vals[k] & 0x0Fu) << (8 * k + ql_shift);
                qh4 |= static_cast<uint32_t>((vals[k] >> 4) & 0x01u) << (8 * k + qb);
            }
            const uint32_t got = static_cast<uint32_t>(q5k_unpack_word_i8(qs4, qh4, ql_shift, qb));
            for (int k = 0; k < 4; ++k) {
                const int8_t gs = static_cast<int8_t>((got >> (8 * k)) & 0xFFu);
                if (gs != static_cast<int8_t>(vals[k])) {
                    std::fprintf(stderr, "q5k_unpack_word_i8 mismatch qb=%d k=%d: got=%d want=%u\n",
                                 qb, k, int(gs), vals[k]);
                    return false;
                }
            }
        }
    }

    // 2. Multi-block Q5_K x Q8_1 (kIn=512, kOut=16, kCols=16): scalar ref vs emulated WMMA & DP4A stages.
    constexpr int kIn = 512;
    constexpr int kOut = 16;
    constexpr int kCols = 16;
    constexpr int kSuper = kIn / 256;
    constexpr int kXBlks = kIn / 32;

    std::uniform_int_distribution<int> qdist(0, 31);
    std::uniform_int_distribution<int> sdist(4, 52);
    std::uniform_real_distribution<float> ddist(1e-4f, 4e-3f);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<HostQ5KBlock> w(static_cast<std::size_t>(kOut) * kSuper);
    for (auto& blk : w) {
        const float d = ddist(rng);
        blk.d = f16_from_f32(d);
        blk.dmin = f16_from_f32(0.45f * d);
        std::memset(blk.scales, 0, sizeof(blk.scales));
        for (int qb = 0; qb < 8; ++qb) {
            pack_q4k_scale_min_host(qb, static_cast<uint8_t>(sdist(rng)), static_cast<uint8_t>(sdist(rng)), blk.scales);
        }
        std::memset(blk.qh, 0, sizeof(blk.qh));
        std::memset(blk.qs, 0, sizeof(blk.qs));
        for (int qb = 0; qb < 8; ++qb) {
            const int il = qb >> 1;
            const int shift = (qb & 1) * 4;
            for (int r = 0; r < 32; ++r) {
                const int q5 = qdist(rng);
                blk.qs[32 * il + r] |= static_cast<uint8_t>((q5 & 0x0F) << shift);
                blk.qh[r] |= static_cast<uint8_t>(((q5 >> 4) & 1) << qb);
            }
        }
    }

    std::vector<float> x_f(static_cast<std::size_t>(kCols) * kIn);
    for (float& v : x_f) v = xdist(rng);
    std::vector<HostQ81Block> x_q8;
    quantize_host_q8_1(x_f.data(), kIn, kCols, x_q8);

    std::vector<double> ref(static_cast<std::size_t>(kCols) * kOut, 0.0);
    for (int r = 0; r < kOut; ++r) {
        for (int kbx = 0; kbx < kSuper; ++kbx) {
            const HostQ5KBlock& wb = w[static_cast<std::size_t>(r) * kSuper + kbx];
            const double d = static_cast<double>(f32_from_f16(wb.d));
            const double dmin = static_cast<double>(f32_from_f16(wb.dmin));
            for (int qb = 0; qb < 8; ++qb) {
                uint32_t sc = 0, m = 0;
                q4k_scale_min_host(wb.scales, qb, sc, m);
                const double d_sc = d * static_cast<double>(sc);
                const double m_sc = dmin * static_cast<double>(m);
                const int il = qb >> 1;
                const int shift = (qb & 1) * 4;
                for (int c = 0; c < kCols; ++c) {
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(c) * kXBlks + kbx * 8 + qb];
                    const double dx = static_cast<double>(f32_from_f16(xb.d));
                    double s = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const int q5 = ((wb.qs[32 * il + k] >> shift) & 0x0F) | (((wb.qh[k] >> qb) & 1) << 4);
                        s += (d_sc * static_cast<double>(q5) - m_sc) * dx * static_cast<double>(xb.qs[k]);
                    }
                    ref[static_cast<std::size_t>(c) * kOut + r] += s;
                }
            }
        }
    }

    auto sumu_q8 = [](const HostQ81Block& xb) -> int {
        int s = 0;
        for (int k = 0; k < 32; ++k) s += xb.qs[k];
        return s;
    };

    // Emulate wmma_stage_step<13>
    std::vector<float> wmma_out(static_cast<std::size_t>(kCols) * kOut, 0.0f);
    for (int kbx = 0; kbx < kSuper; ++kbx) {
        float sumf_d[16][16]{};
        float sumf_m[16][16]{};
        for (int il = 0; il < 4; ++il) {
            for (int p = 0; p < 2; ++p) {
                const int qb = 2 * il + p;
                const int shift = p * 4;
                int8_t a0_lane[32][8]{}, b0_lane[32][8]{}, a1_lane[32][8]{}, b1_lane[32][8]{};
                int32_t ci[32][8]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi = lane >> 4;
                    const HostQ5KBlock& wb = w[static_cast<std::size_t>(l16) * kSuper + kbx];
                    const uint32_t w0 = static_cast<uint32_t>(q5k_unpack_word_i8(
                        load_le32_u16(wb.qs + 32 * il + 4 * (2 * hi + 0)),
                        load_le32_u16(wb.qh + 4 * (2 * hi + 0)), shift, qb));
                    const uint32_t w1 = static_cast<uint32_t>(q5k_unpack_word_i8(
                        load_le32_u16(wb.qs + 32 * il + 4 * (2 * hi + 1)),
                        load_le32_u16(wb.qh + 4 * (2 * hi + 1)), shift, qb));
                    const uint32_t w2 = static_cast<uint32_t>(q5k_unpack_word_i8(
                        load_le32_u16(wb.qs + 32 * il + 4 * (4 + 2 * hi + 0)),
                        load_le32_u16(wb.qh + 4 * (4 + 2 * hi + 0)), shift, qb));
                    const uint32_t w3 = static_cast<uint32_t>(q5k_unpack_word_i8(
                        load_le32_u16(wb.qs + 32 * il + 4 * (4 + 2 * hi + 1)),
                        load_le32_u16(wb.qh + 4 * (4 + 2 * hi + 1)), shift, qb));
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(l16) * kXBlks + kbx * 8 + qb];
                    for (int j = 0; j < 4; ++j) {
                        a0_lane[lane][j] = static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu);
                        a0_lane[lane][4 + j] = static_cast<int8_t>((w1 >> (8 * j)) & 0xFFu);
                        b0_lane[lane][j] = xb.qs[8 * hi + j];
                        b0_lane[lane][4 + j] = xb.qs[8 * hi + 4 + j];
                        a1_lane[lane][j] = static_cast<int8_t>((w2 >> (8 * j)) & 0xFFu);
                        a1_lane[lane][4 + j] = static_cast<int8_t>((w3 >> (8 * j)) & 0xFFu);
                        b1_lane[lane][j] = xb.qs[16 + 8 * hi + j];
                        b1_lane[lane][4 + j] = xb.qs[16 + 8 * hi + 4 + j];
                    }
                }
                int32_t d0[32][8]{}, d1[32][8]{};
                emulate_16x16x16_i8_host(a0_lane, b0_lane, d0);
                emulate_16x16x16_i8_host(a1_lane, b1_lane, d1);
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi = lane >> 4;
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(l16) * kXBlks + kbx * 8 + qb];
                    const float dx = f32_from_f16(xb.d);
                    const int sumu = sumu_q8(xb);
                    for (int i = 0; i < 8; ++i) {
                        const int r = 8 * hi + i;
                        const HostQ5KBlock& wb = w[static_cast<std::size_t>(r) * kSuper + kbx];
                        uint32_t sc = 0, m = 0;
                        q4k_scale_min_host(wb.scales, qb, sc, m);
                        ci[lane][i] = d0[lane][i] + d1[lane][i];
                        sumf_d[r][l16] = std::fmaf(dx, static_cast<float>(ci[lane][i] * static_cast<int>(sc)), sumf_d[r][l16]);
                        sumf_m[r][l16] = std::fmaf(dx, static_cast<float>(sumu * static_cast<int>(m)), sumf_m[r][l16]);
                    }
                }
            }
        }
        for (int r = 0; r < kOut; ++r) {
            const HostQ5KBlock& wb = w[static_cast<std::size_t>(r) * kSuper + kbx];
            const float dw = f32_from_f16(wb.d);
            const float mw = f32_from_f16(wb.dmin);
            for (int c = 0; c < kCols; ++c) {
                wmma_out[static_cast<std::size_t>(c) * kOut + r] =
                    std::fmaf(dw, sumf_d[r][c], std::fmaf(-mw, sumf_m[r][c], wmma_out[static_cast<std::size_t>(c) * kOut + r]));
            }
        }
    }

    // Emulate dp4a_stage_step<13>
    std::vector<float> dp4a_out(static_cast<std::size_t>(kCols) * kOut, 0.0f);
    for (int r = 0; r < kOut; ++r) {
        for (int kbx = 0; kbx < kSuper; ++kbx) {
            const HostQ5KBlock& wb = w[static_cast<std::size_t>(r) * kSuper + kbx];
            const float d = f32_from_f16(wb.d);
            const float dmin = f32_from_f16(wb.dmin);
            for (int qb = 0; qb < 8; ++qb) {
                uint32_t sc = 0, m = 0;
                q4k_scale_min_host(wb.scales, qb, sc, m);
                const float d_sc = d * static_cast<float>(sc);
                const float m_sc = dmin * static_cast<float>(m);
                const int shift = (qb & 1) * 4;
                const uint8_t* qs = wb.qs + (qb >> 1) * 32;
                for (int c = 0; c < kCols; ++c) {
                    const HostQ81Block& xb = x_q8[static_cast<std::size_t>(c) * kXBlks + kbx * 8 + qb];
                    const float dx = f32_from_f16(xb.d);
                    const int sumu = sumu_q8(xb);
                    int sumi = 0;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t wq = static_cast<uint32_t>(
                            q5k_unpack_word_i8(load_le32_u16(qs + 4 * j), load_le32_u16(wb.qh + 4 * j), shift, qb));
                        for (int b = 0; b < 4; ++b) {
                            const int8_t wi = static_cast<int8_t>((wq >> (8 * b)) & 0xFFu);
                            sumi += static_cast<int>(wi) * static_cast<int>(xb.qs[4 * j + b]);
                        }
                    }
                    dp4a_out[static_cast<std::size_t>(c) * kOut + r] = std::fmaf(
                        dx, std::fmaf(d_sc, static_cast<float>(sumi), -m_sc * static_cast<float>(sumu)),
                        dp4a_out[static_cast<std::size_t>(c) * kOut + r]);
                }
            }
        }
    }

    double err_w2 = 0.0, err_d2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double ew = static_cast<double>(wmma_out[i]) - ref[i];
        const double ed = static_cast<double>(dp4a_out[i]) - ref[i];
        err_w2 += ew * ew;
        err_d2 += ed * ed;
        ref2 += ref[i] * ref[i];
    }
    const double rel_w = std::sqrt(err_w2) / (std::sqrt(ref2) + 1e-30);
    const double rel_d = std::sqrt(err_d2) / (std::sqrt(ref2) + 1e-30);
    if (!std::isfinite(rel_w) || !std::isfinite(rel_d) || rel_w > 1e-5 || rel_d > 1e-5) {
        std::fprintf(stderr, "Q5_K stage oracle failed: rel_wmma=%.3e rel_dp4a=%.3e\n", rel_w, rel_d);
        return false;
    }
    return true;
}

bool test_host_preconditions() {
    auto make_layout = [](int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
        NativeExpertLayout L{};
        L.gu_type = gu_type;
        L.d_type = d_type;
        L.n_embd = n_embd;
        L.n_ff = n_ff;
        L.gu_row = verify_wmma_moe_min_row_bytes(gu_type, n_embd);
        L.d_row = verify_wmma_moe_min_row_bytes(d_type, n_ff);
        L.up_off = static_cast<std::size_t>(n_ff) * L.gu_row;
        L.down_off = 2u * L.up_off;
        L.bytes = L.down_off + static_cast<std::size_t>(n_embd) * L.d_row;
        return L;
    };

    int dummy = 1;
    void* p = &dummy;

    // Valid matrix: gu in {8, 13, 14} x d in {7, 8, 12} with matching K alignments.
    struct Case { int gu; int d; int64_t embd; int64_t ff; int64_t cap; };
    const Case valid_cases[] = {
        {8, 7, 2560, 640, 8},
        {8, 8, 2560, 640, 16},
        {8, 12, 2048, 512, 8},
        {13, 7, 2560, 640, 16},
        {13, 8, 2560, 640, 8},
        {13, 12, 2048, 512, 16},
        {14, 7, 2560, 640, 16},
        {14, 8, 2560, 640, 8},
        {14, 12, 2048, 512, 16},
    };
    for (const auto& c : valid_cases) {
        const NativeExpertLayout L = make_layout(c.gu, c.d, c.embd, c.ff);
        if (!verify_wmma_moe_layout_eligible(L, 2, c.cap, p, p, p, p, p, p, p, p)) {
            std::fprintf(stderr, "valid case rejected: gu=%d d=%d\n", c.gu, c.d);
            return false;
        }
    }

    // Invalid cases must all return false.
    const NativeExpertLayout base = make_layout(14, 8, 2560, 640);
    if (verify_wmma_moe_layout_eligible(base, 2, 7, p, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 0, 8, p, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(make_layout(12, 8, 2560, 640), 2, 8, p, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(make_layout(13, 13, 2048, 512), 2, 8, p, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(make_layout(13, 14, 2048, 512), 2, 8, p, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(make_layout(14, 14, 2048, 512), 2, 8, p, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(make_layout(8, 12, 2560, 640), 2, 8, p, p, p, p, p, p, p, p)) return false;  // n_ff 640 % 256 != 0
    if (verify_wmma_moe_layout_eligible(make_layout(13, 8, 288, 640), 2, 8, p, p, p, p, p, p, p, p)) return false;   // n_embd 288 % 256 != 0
    if (verify_wmma_moe_layout_eligible(make_layout(14, 8, 288, 640), 2, 8, p, p, p, p, p, p, p, p)) return false;   // n_embd 288 % 256 != 0

    { NativeExpertLayout x = base; x.gu_nib = true; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.had_block = 32; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.tail_off = 128; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { float s = 1.0f; NativeExpertLayout x = base; x.d_signs = &s; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.n_ff = 48; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.up_off -= 2; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.down_off -= 2; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.bytes -= 2; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }
    { NativeExpertLayout x = base; x.up_off += 1; x.down_off += 1; if (verify_wmma_moe_layout_eligible(x, 1, 8, p, p, p, p, p, p, p, p)) return false; }

    if (verify_wmma_moe_layout_eligible(base, 1, 8, nullptr, p, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, nullptr, p, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, p, nullptr, p, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, p, p, nullptr, p, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, p, p, p, nullptr, p, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, p, p, p, p, nullptr, p, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, p, p, p, p, p, nullptr, p)) return false;
    if (verify_wmma_moe_layout_eligible(base, 1, 8, p, p, p, p, p, p, p, nullptr)) return false;

    std::size_t hq_off = 0;
    if (!verify_wmma_moe_scratch_hq_offset(16, 640, hq_off) ||
        hq_off != 3u * ((16u * 640u * sizeof(float) + 255u) & ~std::size_t(255u))) {
        return false;
    }
    if (verify_wmma_moe_scratch_hq_offset(INT64_MAX / 4, 640, hq_off)) return false;
    return true;
}

bool test_shared_q80_oracle_and_preconditions() {
    int dummy_i = 1;
    float dummy_f = 1.0f;
    void* p = &dummy_i;
    int other_i = 2;
    void* p2 = &other_i;

    // 1. Preconditions: T >= 8 & Q8_0 across all three matrices & non-aliasing h_q8_1 != x_q8_1.
    for (int t : {8, 15, 16, 24}) {
        if (!verify_wmma_shared_q80_eligible(t, 8, 8, 8, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
        if (!verify_wmma_shared_q80_eligible(t, 8, 8, 8, 288, 96, p, p, p, p, p2, &dummy_f)) return false;
    }
    if (verify_wmma_shared_q80_eligible(7, 8, 8, 8, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(0, 8, 8, 8, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(-1, 8, 8, 8, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, p, p, p, p, p, &dummy_f)) return false;  // h_q8_1 == x_q8_1 alias
    if (verify_wmma_shared_q80_eligible(16, 12, 8, 8, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 13, 8, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 7, 2560, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 272, 640, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 48, p, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, nullptr, p, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, p, nullptr, p, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, p, p, nullptr, p, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, p, p, p, nullptr, p2, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, p, p, p, p, nullptr, &dummy_f)) return false;
    if (verify_wmma_shared_q80_eligible(16, 8, 8, 8, 2560, 640, p, p, p, p, p2, nullptr)) return false;

    // 2. Host emulation of dense Q8_0 gu_swiglu + down across T in {7, 8, 15, 16},
    //    exercising both DP4A (T < 8) and WMMA (T >= 8), partial k-stage (n_ff=640 -> 20=8+8+4),
    //    and non-64-multiple n_embd (288 -> 96-wide tail masking).
    auto run_shape = [](int n_embd, int n_ff, int T, uint32_t seed) -> bool {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> qdist(-127, 127);
        std::uniform_real_distribution<float> ddist(1e-4f, 4e-3f);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

        const int embd_blk = n_embd / 32;
        const int ff_blk = n_ff / 32;
        auto fill_q80 = [&](int n_out, int n_blk) {
            std::vector<HostQ80Block> w(static_cast<std::size_t>(n_out) * n_blk);
            for (auto& b : w) {
                b.d = f16_from_f32(((rng() & 1u) ? 1.0f : -1.0f) * ddist(rng));
                for (int k = 0; k < 32; ++k) b.qs[k] = static_cast<int8_t>(qdist(rng));
            }
            return w;
        };
        const auto w_gate = fill_q80(n_ff, embd_blk);
        const auto w_up = fill_q80(n_ff, embd_blk);
        const auto w_down = fill_q80(n_embd, ff_blk);

        std::vector<float> x_f(static_cast<std::size_t>(T) * n_embd);
        for (float& v : x_f) v = xdist(rng);
        std::vector<HostQ81Block> x_q8;
        quantize_host_q8_1(x_f.data(), n_embd, T, x_q8);

        auto gemm_q80 = [&](const std::vector<HostQ80Block>& w, const std::vector<HostQ81Block>& a,
                            int n_out, int n_blk, bool use_wmma) -> std::vector<float> {
            std::vector<float> y(static_cast<std::size_t>(T) * n_out, 0.0f);
            if (!use_wmma) {
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < n_out; ++r) {
                        float acc = 0.0f;
                        for (int b = 0; b < n_blk; ++b) {
                            const HostQ80Block& wb = w[static_cast<std::size_t>(r) * n_blk + b];
                            const HostQ81Block& xb = a[static_cast<std::size_t>(t) * n_blk + b];
                            int sumi = 0;
                            for (int k = 0; k < 32; ++k) sumi += static_cast<int>(wb.qs[k]) * static_cast<int>(xb.qs[k]);
                            acc = std::fmaf(f32_from_f16(wb.d) * f32_from_f16(xb.d), static_cast<float>(sumi), acc);
                        }
                        y[static_cast<std::size_t>(t) * n_out + r] = acc;
                    }
                }
                return y;
            }
            for (int row0 = 0; row0 < n_out; row0 += 16) {
                float acc[32][8]{};
                for (int k_blk0 = 0; k_blk0 < n_blk; k_blk0 += 8) {
                    const int stage_blks = std::min(8, n_blk - k_blk0);
                    for (int qb = 0; qb < stage_blks; ++qb) {
                        for (int half16 = 0; half16 < 2; ++half16) {
                            int8_t a_lane[32][8]{}, b_lane[32][8]{};
                            int32_t ci[32][8]{};
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi = lane >> 4;
                                if (row0 + l16 < n_out) {
                                    const HostQ80Block& wb = w[static_cast<std::size_t>(row0 + l16) * n_blk + k_blk0 + qb];
                                    std::memcpy(a_lane[lane], wb.qs + 16 * half16 + 8 * hi, 8);
                                }
                                if (l16 < T) {
                                    const HostQ81Block& xb = a[static_cast<std::size_t>(l16) * n_blk + k_blk0 + qb];
                                    std::memcpy(b_lane[lane], xb.qs + 16 * half16 + 8 * hi, 8);
                                }
                            }
                            emulate_16x16x16_i8_host(a_lane, b_lane, ci);
                            for (int lane = 0; lane < 32; ++lane) {
                                const int l16 = lane & 15;
                                const int hi = lane >> 4;
                                const float dx = (l16 < T)
                                    ? f32_from_f16(a[static_cast<std::size_t>(l16) * n_blk + k_blk0 + qb].d)
                                    : 0.0f;
                                for (int i = 0; i < 8; ++i) {
                                    const int r = row0 + 8 * hi + i;
                                    const float dw = (r < n_out)
                                        ? f32_from_f16(w[static_cast<std::size_t>(r) * n_blk + k_blk0 + qb].d)
                                        : 0.0f;
                                    acc[lane][i] = std::fmaf(dw * dx, static_cast<float>(ci[lane][i]), acc[lane][i]);
                                }
                            }
                        }
                    }
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int l16 = lane & 15;
                    const int hi = lane >> 4;
                    if (l16 >= T) continue;
                    for (int i = 0; i < 8; ++i) {
                        const int r = row0 + 8 * hi + i;
                        if (r < n_out) y[static_cast<std::size_t>(l16) * n_out + r] = acc[lane][i];
                    }
                }
            }
            return y;
        };

        auto scalar_q80_double = [&](const std::vector<HostQ80Block>& w, const std::vector<HostQ81Block>& a,
                                     int n_out, int n_blk) -> std::vector<double> {
            std::vector<double> y(static_cast<std::size_t>(T) * n_out, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < n_out; ++r) {
                    double acc = 0.0;
                    for (int b = 0; b < n_blk; ++b) {
                        const HostQ80Block& wb = w[static_cast<std::size_t>(r) * n_blk + b];
                        const HostQ81Block& xb = a[static_cast<std::size_t>(t) * n_blk + b];
                        const double scale = static_cast<double>(f32_from_f16(wb.d)) * static_cast<double>(f32_from_f16(xb.d));
                        for (int k = 0; k < 32; ++k) {
                            acc += scale * static_cast<double>(wb.qs[k]) * static_cast<double>(xb.qs[k]);
                        }
                    }
                    y[static_cast<std::size_t>(t) * n_out + r] = acc;
                }
            }
            return y;
        };

        const bool use_wmma = (T >= 8);
        const auto g_emu = gemm_q80(w_gate, x_q8, n_ff, embd_blk, use_wmma);
        const auto u_emu = gemm_q80(w_up, x_q8, n_ff, embd_blk, use_wmma);
        std::vector<float> sw_emu(static_cast<std::size_t>(T) * n_ff);
        for (std::size_t i = 0; i < sw_emu.size(); ++i) {
            sw_emu[i] = (g_emu[i] / (1.0f + std::exp(-g_emu[i]))) * u_emu[i];
        }
        std::vector<HostQ81Block> hq_emu;
        quantize_host_q8_1(sw_emu.data(), n_ff, T, hq_emu);
        const auto out_emu = gemm_q80(w_down, hq_emu, n_embd, ff_blk, use_wmma);

        const auto g_ref = scalar_q80_double(w_gate, x_q8, n_ff, embd_blk);
        const auto u_ref = scalar_q80_double(w_up, x_q8, n_ff, embd_blk);
        std::vector<float> sw_ref(static_cast<std::size_t>(T) * n_ff);
        for (std::size_t i = 0; i < sw_ref.size(); ++i) {
            sw_ref[i] = static_cast<float>((g_ref[i] / (1.0 + std::exp(-g_ref[i]))) * u_ref[i]);
        }
        std::vector<HostQ81Block> hq_ref;
        quantize_host_q8_1(sw_ref.data(), n_ff, T, hq_ref);
        const auto out_ref = scalar_q80_double(w_down, hq_ref, n_embd, ff_blk);

        double e2 = 0.0, r2 = 0.0;
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            const double d = static_cast<double>(out_emu[i]) - out_ref[i];
            e2 += d * d;
            r2 += out_ref[i] * out_ref[i];
        }
        const double rel = std::sqrt(e2) / (std::sqrt(r2) + 1e-30);
        if (!std::isfinite(rel) || rel > 2.4e-5) {
            std::fprintf(stderr, "shared Q8_0 oracle failed T=%d %dx%d: rel=%.3e\n", T, n_embd, n_ff, rel);
            return false;
        }
        return true;
    };

    for (int t : {7, 8, 15, 16}) {
        if (!run_shape(256, 640, t, static_cast<uint32_t>(0xD800u + t))) return false;
    }
    if (!run_shape(288, 96, 15, 0xD90Fu)) return false;
    return true;
}

}  // namespace

int main() {
    if (!test_swar_sub32_oracle()) {
        std::fprintf(stderr, "FAILED: test_swar_sub32_oracle\n");
        return 1;
    }
    if (!test_q6k_pack_unpack_roundtrip()) {
        std::fprintf(stderr, "FAILED: test_q6k_pack_unpack_roundtrip\n");
        return 1;
    }
    if (!test_q6k_wmma_and_dp4a_stage_oracle()) {
        std::fprintf(stderr, "FAILED: test_q6k_wmma_and_dp4a_stage_oracle\n");
        return 1;
    }
    if (!test_q5k_swar_and_stage_oracle()) {
        std::fprintf(stderr, "FAILED: test_q5k_swar_and_stage_oracle\n");
        return 1;
    }
    if (!test_host_preconditions()) {
        std::fprintf(stderr, "FAILED: test_host_preconditions\n");
        return 1;
    }
    if (!test_shared_q80_oracle_and_preconditions()) {
        std::fprintf(stderr, "FAILED: test_shared_q80_oracle_and_preconditions\n");
        return 1;
    }
    std::printf("verify_wmma_moe_host_test: PASSED (SWAR q6-32 & q5k, Q6_K/Q5_K/shared-Q8_0 emulation, preconditions)\n");
    return 0;
}
