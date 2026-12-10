// src/core/dflash2_q4_parity.cpp - the drafter's Q4_0 GEMM (kernels/dflash2.hpp df2_gemm with Df2Mat::q4, after df2_q4_tile) against a CPU reference.
//
//     dflash2_q4_parity
//
// Random float matrices are quantized to ggml Q4_0 blocks on the CPU (the reference of tools/dflash2_pack.py quant_q4_0), tiled on the device, and multiplied by
// random planar-int8 activations (df2_quant_rows).  The reference reads the same blocks and the same activation codes back and sums per block in integers,
// so the only difference to the kernel is the float order of the sum over blocks.  Shapes: the drafter's (n_in 2560, 4096, 7680, 12800), one, two and three
// matrices to a launch, 1..8 columns.  Exit 0 when every output is within 2e-5 of the largest value (relative), 1 otherwise.
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f2h(float f) {   // IEEE half, round to nearest even (the d of a block is stored this way)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (sign | r);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (sign | r);
}

float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = sign;
        else {
            int s = 0;
            uint32_t mm = m;
            while (!(mm & 0x400)) { mm <<= 1; ++s; }
            x = sign | ((uint32_t) (127 - 15 - s + 1) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ggml quantize_row_q4_0_ref: 18 bytes a block
void quant_q4_0(const float* x, int n, uint8_t* out) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0, mx = 0;
        for (int i = 0; i < 32; ++i)
            if (std::fabs(x[b * 32 + i]) > amax) { amax = std::fabs(x[b * 32 + i]); mx = x[b * 32 + i]; }
        const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f2h(d);
        out[b * 18] = (uint8_t) (dh & 0xff);
        out[b * 18 + 1] = (uint8_t) (dh >> 8);
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::min(15, (int) (x[b * 32 + i] * id + 8.5f)), q1 = std::min(15, (int) (x[b * 32 + 16 + i] * id + 8.5f));
            out[b * 18 + 2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

struct Case { int n_in; std::vector<int> n_out; };

}  // namespace

int main() {
    std::mt19937 rng(20261031);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    const Case cases[] = {{2560, {64}}, {2560, {64, 32}}, {2560, {4096, 1024, 1024}}, {4096, {2560}}, {7680, {2560}}, {12800, {2560}}, {2560, {7680, 7680}}, {2560, {16}}};
    int bad = 0, total = 0;
    for (const Case& cs : cases) {
        const int n_in = cs.n_in, nb = n_in / 32, nm = (int) cs.n_out.size();
        std::vector<std::vector<uint8_t>> blocks(nm);
        std::vector<uint8_t*> dev_w(nm);
        std::vector<float*> dev_y(nm);
        for (int m = 0; m < nm; ++m) {
            const int n_out = cs.n_out[m];
            std::vector<float> w((size_t) n_out * n_in);
            for (float& v : w) v = nd(rng);
            blocks[m].resize((size_t) n_out * nb * 18);
            for (int r = 0; r < n_out; ++r) quant_q4_0(&w[(size_t) r * n_in], n_in, &blocks[m][(size_t) r * nb * 18]);
            uint8_t* tmp;
            cudaMalloc((void**) &tmp, blocks[m].size());
            cudaMemcpy(tmp, blocks[m].data(), blocks[m].size(), cudaMemcpyHostToDevice);
            cudaMalloc((void**) &dev_w[m], blocks[m].size());
            strata::kernels::df2_q4_tile(tmp, dev_w[m], dev_w[m] + (size_t) n_out * n_in / 2, n_in, (int64_t) n_out * nb, nullptr);
            cudaDeviceSynchronize();
            cudaFree(tmp);
            cudaMalloc((void**) &dev_y[m], (size_t) 32 * n_out * 4);
        }
        std::vector<float> x((size_t) 32 * n_in);
        for (float& v : x) v = nd(rng) * 4.0f;
        float* dx;
        int8_t* dxq;
        float* dxd;
        cudaMalloc((void**) &dx, x.size() * 4);
        cudaMalloc((void**) &dxq, (size_t) 32 * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) 32 * nb * 4 + 64);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_quant_rows(dx, n_in, 32, dxq, dxd, nullptr);
        cudaDeviceSynchronize();
        std::vector<int8_t> xq((size_t) 32 * n_in);
        std::vector<float> xd((size_t) 32 * nb);
        cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);
        for (int ncols : {1, 2, 3, 5, 8, 12, 16, 24}) {
            strata::kernels::Df2Mat mats[3];
            for (int m = 0; m < nm; ++m) mats[m] = strata::kernels::Df2Mat{dev_w[m], dev_y[m], cs.n_out[m], true};
            strata::kernels::df2_gemm(mats, nm, dxq, dxd, n_in, ncols, nullptr);
            cudaDeviceSynchronize();
            double worst = 0, big = 0;
            for (int m = 0; m < nm; ++m) {
                const int n_out = cs.n_out[m];
                std::vector<float> y((size_t) ncols * n_out);
                cudaMemcpy(y.data(), dev_y[m], y.size() * 4, cudaMemcpyDeviceToHost);
                for (int c = 0; c < ncols; ++c)
                    for (int r = 0; r < n_out; ++r) {
                        double ref = 0;
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t* blk = &blocks[m][((size_t) r * nb + b) * 18];
                            const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                            long isum = 0;
                            for (int i = 0; i < 16; ++i) {
                                isum += (long) ((blk[2 + i] & 15) - 8) * xq[(size_t) c * n_in + b * 32 + i];
                                isum += (long) ((blk[2 + i] >> 4) - 8) * xq[(size_t) c * n_in + b * 32 + 16 + i];
                            }
                            ref += (double) h2f(dh) * (double) xd[(size_t) c * nb + b] * (double) isum;
                        }
                        const double got = y[(size_t) c * n_out + r];
                        worst = std::max(worst, std::fabs(got - ref));
                        big = std::max(big, std::fabs(ref));
                    }
            }
            const bool ok = worst <= 2e-5 * std::max(big, 1e-9);
            ++total;
            if (!ok) ++bad;
            std::printf("n_in %5d mats %d rows %5d cols %d: max |kernel - cpu| %.3g of %.3g (%.2g)  %s\n", n_in, nm, cs.n_out[0], ncols, worst, big, worst / std::max(big, 1e-9), ok ? "ok" : "MISMATCH");
        }
        // prefer_tc parity: ncols <= 8 (gemm_tc_kernel) must match the CPU reference and be bitwise identical to ncols > 8 (gemm_batch_tc_kernel),
        // including multi-subtile (17) and multi-CTA-Y (72, repeating columns 0..7 at 64..71) launches.
        {
            constexpr int kBig = 72;
            std::vector<int8_t> xq_big((size_t) kBig * n_in, 0);
            std::vector<float> xd_big((size_t) kBig * nb, 0.0f);
            for (int c = 0; c < kBig; ++c) {
                std::memcpy(&xq_big[(size_t) c * n_in], &xq[(size_t) (c % 8) * n_in], (size_t) n_in);
                std::memcpy(&xd_big[(size_t) c * nb], &xd[(size_t) (c % 8) * nb], (size_t) nb * sizeof(float));
            }
            int8_t* dxq_big = nullptr;
            float* dxd_big = nullptr;
            std::vector<float*> dev_y_big(nm, nullptr);
            cudaMalloc((void**) &dxq_big, (size_t) kBig * n_in + 4096);
            cudaMalloc((void**) &dxd_big, (size_t) kBig * nb * 4 + 64);
            cudaMemcpy(dxq_big, xq_big.data(), xq_big.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dxd_big, xd_big.data(), xd_big.size() * 4, cudaMemcpyHostToDevice);
            for (int m = 0; m < nm; ++m) cudaMalloc((void**) &dev_y_big[m], (size_t) kBig * cs.n_out[m] * 4);

            std::vector<std::vector<float>> ref_tc(nm);
            for (int ncols : {72, 17, 1, 2, 3, 5, 8}) {
                for (int m = 0; m < nm; ++m) cudaMemset(dev_y_big[m], 0, (size_t) ncols * cs.n_out[m] * 4);
                strata::kernels::Df2Mat mats[3];
                for (int m = 0; m < nm; ++m) mats[m] = strata::kernels::Df2Mat{dev_w[m], dev_y_big[m], cs.n_out[m], true};
                strata::kernels::df2_gemm(mats, nm, dxq_big, dxd_big, n_in, ncols, nullptr, /*prefer_tc=*/true);
                cudaDeviceSynchronize();
                if (ncols == 72) {
                    bool bit_ok = true;
                    double worst = 0, big = 0;
                    for (int m = 0; m < nm; ++m) {
                        const int n_out = cs.n_out[m];
                        std::vector<float> y((size_t) ncols * n_out);
                        cudaMemcpy(y.data(), dev_y_big[m], y.size() * 4, cudaMemcpyDeviceToHost);
                        ref_tc[m].assign(y.begin(), y.begin() + (ptrdiff_t) 8 * n_out);
                        // every repeated 8-column tile (including blockIdx.y == 1 at 64..71) must be bitwise equal to columns 0..7
                        for (int c0 = 8; c0 < ncols; c0 += 8)
                            if (std::memcmp(y.data(), y.data() + (size_t) c0 * n_out, (size_t) 8 * n_out * 4) != 0) bit_ok = false;
                        for (int c = 0; c < 8; ++c)
                            for (int r = 0; r < n_out; ++r) {
                                double ref = 0;
                                for (int b = 0; b < nb; ++b) {
                                    const uint8_t* blk = &blocks[m][((size_t) r * nb + b) * 18];
                                    const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                                    long isum = 0;
                                    for (int i = 0; i < 16; ++i) {
                                        isum += (long) ((blk[2 + i] & 15) - 8) * xq[(size_t) c * n_in + b * 32 + i];
                                        isum += (long) ((blk[2 + i] >> 4) - 8) * xq[(size_t) c * n_in + b * 32 + 16 + i];
                                    }
                                    ref += (double) h2f(dh) * (double) xd[(size_t) c * nb + b] * (double) isum;
                                }
                                const double got = ref_tc[m][(size_t) c * n_out + r];
                                worst = std::max(worst, std::fabs(got - ref));
                                big = std::max(big, std::fabs(ref));
                            }
                    }
                    const bool ok = bit_ok && worst <= 2e-5 * std::max(big, 1e-9);
                    ++total;
                    if (!ok) ++bad;
                    std::printf("n_in %5d mats %d rows %5d cols %2d (tc): max |kernel - cpu| %.3g of %.3g (%.2g) bit_tiles=%s  %s\n",
                                n_in, nm, cs.n_out[0], ncols, worst, big, worst / std::max(big, 1e-9), bit_ok ? "ok" : "MISMATCH", ok ? "ok" : "MISMATCH");
                } else {
                    bool bit_ok = true;
                    for (int m = 0; m < nm; ++m) {
                        const int n_out = cs.n_out[m];
                        std::vector<float> y((size_t) ncols * n_out);
                        cudaMemcpy(y.data(), dev_y_big[m], y.size() * 4, cudaMemcpyDeviceToHost);
                        for (int c = 0; c < ncols; ++c)
                            if (std::memcmp(&y[(size_t) c * n_out], &ref_tc[m][(size_t) (c % 8) * n_out], (size_t) n_out * 4) != 0) bit_ok = false;
                    }
                    ++total;
                    if (!bit_ok) ++bad;
                    std::printf("n_in %5d mats %d rows %5d cols %2d (tc): bitwise == cols 72  %s\n",
                                n_in, nm, cs.n_out[0], ncols, bit_ok ? "ok" : "MISMATCH");
                }
            }
            for (int m = 0; m < nm; ++m) cudaFree(dev_y_big[m]);
            cudaFree(dxq_big); cudaFree(dxd_big);
        }
        for (int m = 0; m < nm; ++m) { cudaFree(dev_w[m]); cudaFree(dev_y[m]); }
        cudaFree(dx); cudaFree(dxq); cudaFree(dxd);
    }
    // 2. Q8_0 df2_gemm (NCOLS-specialized gemm8_kernel) + df2_topk + df2_pack_head_rows + df2_select_multi parity against per-slot df2_select.
    {
        const int n_in = 2560, nb = n_in / 32, n_out = 64;
        std::vector<uint8_t> q8_blocks((size_t) n_out * nb * 34);
        std::vector<int8_t> wq((size_t) n_out * n_in);
        std::vector<uint16_t> wd((size_t) n_out * nb);
        for (int r = 0; r < n_out; ++r)
            for (int b = 0; b < nb; ++b) {
                const uint16_t dh = f2h(std::fabs(nd(rng)) + 0.01f);
                wd[(size_t) r * nb + b] = dh;
                uint8_t* blk = &q8_blocks[((size_t) r * nb + b) * 34];
                blk[0] = (uint8_t) (dh & 0xff);
                blk[1] = (uint8_t) (dh >> 8);
                for (int i = 0; i < 32; ++i) {
                    const int8_t qv = (int8_t) std::clamp((int) std::lrint(nd(rng) * 40.0f), -127, 127);
                    wq[(size_t) r * n_in + b * 32 + i] = qv;
                    blk[2 + i] = (uint8_t) qv;
                }
            }
        uint8_t* raw_q8;
        uint8_t* tiled_q8;
        cudaMalloc((void**) &raw_q8, q8_blocks.size());
        cudaMalloc((void**) &tiled_q8, q8_blocks.size());
        cudaMemcpy(raw_q8, q8_blocks.data(), q8_blocks.size(), cudaMemcpyHostToDevice);
        strata::kernels::df2_q8_tile(raw_q8, tiled_q8, tiled_q8 + wq.size(), n_in, (int64_t) n_out * nb, nullptr);
        cudaFree(raw_q8);
        std::vector<float> x((size_t) 32 * n_in);
        for (float& v : x) v = nd(rng) * 4.0f;
        float *dx, *dxd, *dy;
        int8_t* dxq;
        cudaMalloc((void**) &dx, x.size() * 4);
        cudaMalloc((void**) &dxq, (size_t) 32 * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) 32 * nb * 4 + 64);
        cudaMalloc((void**) &dy, (size_t) 32 * n_out * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_quant_rows(dx, n_in, 32, dxq, dxd, nullptr);
        cudaDeviceSynchronize();
        std::vector<int8_t> xq((size_t) 32 * n_in);
        std::vector<float> xd((size_t) 32 * nb);
        cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);
        for (int ncols : {1, 2, 3, 5, 8, 12, 16, 24}) {
            strata::kernels::Df2Mat mat{tiled_q8, dy, n_out, false};
            strata::kernels::df2_gemm(&mat, 1, dxq, dxd, n_in, ncols, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> y((size_t) ncols * n_out);
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0, big = 0;
            for (int c = 0; c < ncols; ++c)
                for (int r = 0; r < n_out; ++r) {
                    double ref = 0;
                    for (int b = 0; b < nb; ++b) {
                        long isum = 0;
                        for (int i = 0; i < 32; ++i)
                            isum += (long) wq[(size_t) r * n_in + b * 32 + i] * xq[(size_t) c * n_in + b * 32 + i];
                        ref += (double) h2f(wd[(size_t) r * nb + b]) * (double) xd[(size_t) c * nb + b] * (double) isum;
                    }
                    const double got = y[(size_t) c * n_out + r];
                    worst = std::max(worst, std::fabs(got - ref));
                    big = std::max(big, std::fabs(ref));
                }
            const bool ok = worst <= 2e-5 * std::max(big, 1e-9);
            ++total;
            if (!ok) ++bad;
            std::printf("Q8_0 n_in %5d cols %d: max |kernel - cpu| %.3g of %.3g  %s\n", n_in, ncols, worst, big, ok ? "ok" : "MISMATCH");
        }
        cudaFree(tiled_q8); cudaFree(dx); cudaFree(dxq); cudaFree(dxd); cudaFree(dy);

        // 3a. the ranked top-16 vs the serial one: bitwise the same values and tokens (ties, -inf, short and empty chunks)
        {
            bool tk_ok = true;
            std::vector<int32_t> h_map(4096);
            for (int i = 0; i < 4096; ++i) h_map[i] = (i * 13) % 4096;
            int32_t* d_map;
            cudaMalloc((void**) &d_map, 4096 * 4);
            cudaMemcpy(d_map, h_map.data(), 4096 * 4, cudaMemcpyHostToDevice);
            const int tk_n[5] = {248320, 4096, 500, 70000, 131072};
            for (int t = 0; t < 5; ++t) {
                const int n = tk_n[t], rows = 7;
                std::vector<float> lg((size_t) rows * n);
                for (size_t i = 0; i < lg.size(); ++i) {
                    const float v = std::round(nd(rng) * (t == 3 ? 2.0f : 50.0f)) / 4.0f;   // coarse: many ties
                    lg[i] = (i % 97 == 5) ? -INFINITY : v;
                }
                if (t == 2) for (int i = 0; i < n; ++i) lg[(size_t) 3 * n + i] = -INFINITY;   // a row with no candidate
                if (t == 4) for (int i = 0; i < n; ++i) lg[(size_t) 1 * n + i] = (i % 1000 == 0) ? 1.0f : -INFINITY;   // fewer than 16 in most chunks
                if (t == 3) for (int i = 0; i < n; ++i) {   // +0 and -0 tie (better() has them equal); denormals are values of their own
                    const float z = (i * 2654435761u) & 64 ? -0.0f : 0.0f;
                    lg[(size_t) 5 * n + i] = i % 9001 == 7 ? ((i & 1) ? 1e-40f : -1e-40f) : z;
                }
                if (t == 0) {   // each chunk's best values all in one thread: the most candidates the bound lets through
                    const int cs = (n + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks;
                    for (int i = 0; i < n; ++i) if ((i % cs) % 256 == 0) lg[(size_t) 2 * n + i] = 1000.0f + (float) (i % 7);
                }
                float *dl, *dv[2];
                int32_t* dt[2];
                uint32_t* dsc;
                cudaMalloc((void**) &dl, lg.size() * 4);
                cudaMalloc((void**) &dsc, (size_t) rows * strata::kernels::kDf2TopBlocks * 16 * 2 * 4);
                cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
                std::vector<float> hv[2];
                std::vector<int32_t> ht[2];
                for (int k = 0; k < 2; ++k) {
                    cudaMalloc((void**) &dv[k], rows * 16 * 4);
                    cudaMalloc((void**) &dt[k], rows * 16 * 4);
                    strata::kernels::df2_topk_variant(k + 1);
                    strata::kernels::df2_topk(dl, n, t == 1 ? d_map : nullptr, rows, dsc, dv[k], dt[k], nullptr);
                    hv[k].resize(rows * 16);
                    ht[k].resize(rows * 16);
                    cudaMemcpy(hv[k].data(), dv[k], rows * 16 * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ht[k].data(), dt[k], rows * 16 * 4, cudaMemcpyDeviceToHost);
                    cudaFree(dv[k]);
                    cudaFree(dt[k]);
                }
                strata::kernels::df2_topk_variant(0);
                const bool same = std::memcmp(hv[0].data(), hv[1].data(), hv[0].size() * 4) == 0 && ht[0] == ht[1];
                std::printf("top-16 ranked vs serial, n %6d: %s\n", n, same ? "ok" : "MISMATCH");
                tk_ok = tk_ok && same;
                cudaFree(dl);
                cudaFree(dsc);
            }
            cudaFree(d_map);
            ++total;
            if (!tk_ok) ++bad;
        }

        // 3. df2_topk + df2_pack_head_rows + df2_select_multi vs per-slot df2_select
        const int n_vocab = 4096, rank = 256, n_slots = 4;
        const int kw[4] = {4, 7, 2, 5};
        const int prev0[4] = {11, 22, 33, 44};
        int total_rows = 0;
        for (int s = 0; s < n_slots; ++s) total_rows += kw[s];
        std::vector<float> h_logits((size_t) total_rows * n_vocab);
        for (float& v : h_logits) v = nd(rng) * 5.0f;
        std::vector<uint16_t> h_pcb((size_t) n_vocab * rank), h_scb((size_t) n_vocab * rank);
        for (uint16_t& u : h_pcb) u = f2h(nd(rng));
        for (uint16_t& u : h_scb) u = f2h(nd(rng));
        std::vector<int32_t> h_dv(n_vocab);
        for (int i = 0; i < n_vocab; ++i) h_dv[i] = (i * 7) % n_vocab;
        float *d_logits, *d_tv;
        int32_t *d_ti, *d_dv;
        uint32_t* d_scratch;
        uint16_t *d_pcb, *d_scb;
        cudaMalloc((void**) &d_logits, h_logits.size() * 4);
        cudaMalloc((void**) &d_tv, (size_t) total_rows * 16 * 4);
        cudaMalloc((void**) &d_ti, (size_t) total_rows * 16 * 4);
        cudaMalloc((void**) &d_scratch, (size_t) total_rows * strata::kernels::kDf2TopBlocks * 16 * 2 * 4);
        cudaMalloc((void**) &d_pcb, h_pcb.size() * 2);
        cudaMalloc((void**) &d_scb, h_scb.size() * 2);
        cudaMalloc((void**) &d_dv, h_dv.size() * 4);
        cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pcb, h_pcb.data(), h_pcb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_scb, h_scb.data(), h_scb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dv, h_dv.data(), h_dv.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_topk(d_logits, n_vocab, d_dv, total_rows, d_scratch, d_tv, d_ti, nullptr);

        // Slot fn and hsel buffers, packed via df2_pack_head_rows
        float *slot_fn[4], *slot_hsel[4], *fn_batch, *hsel_batch;
        cudaMalloc((void**) &fn_batch, (size_t) total_rows * n_in * 4);
        cudaMalloc((void**) &hsel_batch, (size_t) total_rows * rank * 4);
        int off = 0;
        std::vector<int32_t> bmeta(n_slots * 4, 0);
        for (int s = 0; s < n_slots; ++s) {
            cudaMalloc((void**) &slot_fn[s], (size_t) 8 * n_in * 4);
            cudaMalloc((void**) &slot_hsel[s], (size_t) 8 * rank * 4);
            std::vector<float> h_fn((size_t) 8 * n_in), h_hs((size_t) 8 * rank);
            for (float& v : h_fn) v = nd(rng);
            for (float& v : h_hs) v = nd(rng);
            cudaMemcpy(slot_fn[s], h_fn.data(), h_fn.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(slot_hsel[s], h_hs.data(), h_hs.size() * 4, cudaMemcpyHostToDevice);
            strata::kernels::df2_pack_head_rows(slot_fn[s] + n_in, slot_hsel[s], fn_batch + (size_t) off * n_in,
                                              hsel_batch + (size_t) off * rank, kw[s], n_in, rank, nullptr);
            bmeta[s * 4 + 0] = off;
            bmeta[s * 4 + 1] = kw[s];
            bmeta[s * 4 + 2] = prev0[s];
            off += kw[s];
        }
        int32_t *d_bmeta, *d_btok, *d_stok, *d_anchor;
        float *d_bprob, *d_sprob;
        cudaMalloc((void**) &d_bmeta, bmeta.size() * 4);
        cudaMalloc((void**) &d_btok, (size_t) n_slots * 8 * 4);
        cudaMalloc((void**) &d_bprob, (size_t) n_slots * 8 * 4);
        cudaMalloc((void**) &d_stok, 8 * 4);
        cudaMalloc((void**) &d_sprob, 8 * 4);
        cudaMalloc((void**) &d_anchor, 4);
        cudaMemcpy(d_bmeta, bmeta.data(), bmeta.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_select_multi(hsel_batch, d_tv, d_ti, d_pcb, d_scb, rank, d_bmeta, n_slots, d_btok, d_bprob, nullptr, false);
        cudaDeviceSynchronize();
        std::vector<int32_t> btok(n_slots * 8);
        std::vector<float> bprob(n_slots * 8);
        cudaMemcpy(btok.data(), d_btok, btok.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(bprob.data(), d_bprob, bprob.size() * 4, cudaMemcpyDeviceToHost);
        bool sel_ok = true, tab_ok = true;
        float* d_tab;
        cudaMalloc((void**) &d_tab, (size_t) 8 * 16 * 16 * 4);
        off = 0;
        for (int s = 0; s < n_slots; ++s) {
            cudaMemcpy(d_anchor, &prev0[s], 4, cudaMemcpyHostToDevice);
            strata::kernels::df2_select(slot_hsel[s], d_tv + (size_t) off * 16, d_ti + (size_t) off * 16,
                                      d_pcb, d_scb, rank, kw[s], d_anchor, d_stok, d_sprob, nullptr, false);
            cudaDeviceSynchronize();
            int32_t stok[8] = {};
            float sprob[8] = {};
            cudaMemcpy(stok, d_stok, 8 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(sprob, d_sprob, 8 * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < kw[s]; ++i)
                if (stok[i] != btok[s * 8 + i] || std::memcmp(&sprob[i], &bprob[s * 8 + i], 4) != 0) sel_ok = false;
            // the walk over the precomputed step table (df2_select's `table`) against the one-block walk: beam and greedy, bf16 and Q4_0 codebooks
            for (int beam : {4, 1})
                for (int q4 = 0; q4 < 2; ++q4) {
                    int32_t rt[2][8] = {};
                    float rp[2][8] = {};
                    for (int use = 0; use < 2; ++use) {
                        cudaMemset(d_stok, 0, 8 * 4);
                        cudaMemset(d_sprob, 0, 8 * 4);
                        strata::kernels::df2_select(slot_hsel[s], d_tv + (size_t) off * 16, d_ti + (size_t) off * 16, d_pcb, d_scb, rank, kw[s], d_anchor, d_stok,
                                                    d_sprob, nullptr, q4 != 0, beam, use ? d_tab : nullptr);
                        cudaDeviceSynchronize();
                        cudaMemcpy(rt[use], d_stok, 8 * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(rp[use], d_sprob, 8 * 4, cudaMemcpyDeviceToHost);
                    }
                    if (std::memcmp(rt[0], rt[1], sizeof(rt[0])) != 0 || std::memcmp(rp[0], rp[1], sizeof(rp[0])) != 0) tab_ok = false;
                }
            off += kw[s];
            cudaFree(slot_fn[s]); cudaFree(slot_hsel[s]);
        }
        ++total;
        if (!sel_ok) ++bad;
        std::printf("df2_pack_head_rows + df2_select_multi (4 slots, 18 total rows): %s\n", sel_ok ? "bitwise equal" : "MISMATCH");
        ++total;
        if (!tab_ok) ++bad;
        std::printf("df2_select over the step table vs the one-block walk (4 slots, beam 4 and 1, bf16 and q4_0): %s\n", tab_ok ? "bitwise equal" : "MISMATCH");
        cudaFree(d_tab);
        cudaFree(d_logits); cudaFree(d_tv); cudaFree(d_ti); cudaFree(d_scratch);
        cudaFree(d_pcb); cudaFree(d_scb); cudaFree(d_dv); cudaFree(fn_batch); cudaFree(hsel_batch);
        cudaFree(d_bmeta); cudaFree(d_btok); cudaFree(d_bprob); cudaFree(d_stok); cudaFree(d_sprob); cudaFree(d_anchor);
    }
    std::printf("%s: %d of %d cases match the CPU reference\n", bad == 0 ? "PASS" : "FAIL", total - bad, total);
    return bad == 0 ? 0 : 1;
}
