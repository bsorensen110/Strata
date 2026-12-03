// src/kernels/verify_wmma_moe_parity.cpp - GPU parity test for STRATA_VERIFY_WMMA_MOE=1
// grouped expert Wave32 INT8 WMMA/DP4A vs the generic iq_kernels.cu grouped path.
//
// Compares end-to-end `native_expert_grouped(...)` with STRATA_VERIFY_WMMA_MOE=1 (candidate)
// against an isolated subprocess running with STRATA_VERIFY_WMMA_MOE=0 (generic path) and a
// CPU scalar oracle across Q8_0 (8) and Q6_K (14) gate/up with Q5_1 (7), Q8_0 (8), Q4_K (12) down.
// Exercises cap_entries in {7, 8, 16, 24}, nt tile boundaries {7, 8, 15, 16}, non-zero grp_start[0],
// empty/unused groups, sentinel preservation, negative precondition fallback, and rel <= 2.4e-5
// with s2_expert_grouped-style differing float/byte reporting.

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_wmma_gfx12.hpp"

#include <cuda_runtime.h>

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;

struct SynQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct SynQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct SynQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct SynQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(SynQ5_1) == 24);
static_assert(sizeof(SynQ8_0) == 34);
static_assert(sizeof(SynQ4_K) == 144);
static_assert(sizeof(SynQ6_K) == 210);

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA/HIP error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

bool write_all(int fd, const void* buf, std::size_t n) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

bool read_all(int fd, void* buf, std::size_t n) {
    auto* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        n -= static_cast<std::size_t>(r);
    }
    return true;
}

void fill_q8_0_rows(uint8_t* dst, int64_t n_rows, int64_t k_dim, float scale_hi, std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(-96, 96);
    std::uniform_real_distribution<float> ddist(scale_hi * 0.25f, scale_hi);
    const int64_t nb = k_dim / 32;
    auto* blocks = reinterpret_cast<SynQ8_0*>(dst);
    for (int64_t i = 0; i < n_rows * nb; ++i) {
        const float sign = (rng() & 1u) ? 1.0f : -1.0f;
        blocks[i].d = f16_from_f32(sign * ddist(rng));
        for (int k = 0; k < 32; ++k) blocks[i].qs[k] = static_cast<int8_t>(qdist(rng));
    }
}

void fill_q5_1_rows(uint8_t* dst, int64_t n_rows, int64_t k_dim, float scale_hi, std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(0, 31);
    std::uniform_real_distribution<float> ddist(scale_hi * 0.25f, scale_hi);
    const int64_t nb = k_dim / 32;
    auto* blocks = reinterpret_cast<SynQ5_1*>(dst);
    for (int64_t i = 0; i < n_rows * nb; ++i) {
        const float d = ((rng() & 1u) ? 1.0f : -1.0f) * ddist(rng);
        blocks[i].d = f16_from_f32(d);
        blocks[i].m = f16_from_f32(-15.5f * d);
        std::memset(blocks[i].qh, 0, sizeof(blocks[i].qh));
        std::memset(blocks[i].qs, 0, sizeof(blocks[i].qs));
        uint32_t qh = 0;
        for (int k = 0; k < 32; ++k) {
            const uint32_t q = static_cast<uint32_t>(qdist(rng));
            if (k < 16) blocks[i].qs[k] |= static_cast<uint8_t>(q & 0x0Fu);
            else blocks[i].qs[k - 16] |= static_cast<uint8_t>((q & 0x0Fu) << 4);
            qh |= ((q >> 4) & 1u) << k;
        }
        blocks[i].qh[0] = static_cast<uint8_t>(qh & 0xFFu);
        blocks[i].qh[1] = static_cast<uint8_t>((qh >> 8) & 0xFFu);
        blocks[i].qh[2] = static_cast<uint8_t>((qh >> 16) & 0xFFu);
        blocks[i].qh[3] = static_cast<uint8_t>((qh >> 24) & 0xFFu);
    }
}

void pack_q4k_scale_min(int j, uint8_t sc, uint8_t m, uint8_t scales[12]) {
    if (j < 4) {
        scales[j] = static_cast<uint8_t>((scales[j] & 0xC0u) | (sc & 0x3Fu));
        scales[j + 4] = static_cast<uint8_t>((scales[j + 4] & 0xC0u) | (m & 0x3Fu));
    } else {
        scales[j + 4] = static_cast<uint8_t>((sc & 0x0Fu) | ((m & 0x0Fu) << 4));
        scales[j - 4] = static_cast<uint8_t>((scales[j - 4] & 0x3Fu) | ((sc >> 4) << 6));
        scales[j] = static_cast<uint8_t>((scales[j] & 0x3Fu) | ((m >> 4) << 6));
    }
}

void fill_q4_k_rows(uint8_t* dst, int64_t n_rows, int64_t k_dim, float scale_hi, std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(0, 15);
    std::uniform_int_distribution<int> sdist(4, 24);
    std::uniform_real_distribution<float> ddist(scale_hi * 0.25f, scale_hi);
    const int64_t nb = k_dim / 256;
    auto* blocks = reinterpret_cast<SynQ4_K*>(dst);
    for (int64_t i = 0; i < n_rows * nb; ++i) {
        const float d = ddist(rng);
        blocks[i].d = f16_from_f32(d);
        blocks[i].dmin = f16_from_f32(0.5f * d);
        std::memset(blocks[i].scales, 0, sizeof(blocks[i].scales));
        for (int j = 0; j < 8; ++j) {
            const uint8_t sc = static_cast<uint8_t>(sdist(rng));
            const uint8_t m = static_cast<uint8_t>(sc);  // keeps zero mean with dmin = 0.5*d and ~15/2 offset
            pack_q4k_scale_min(j, sc, m, blocks[i].scales);
        }
        std::memset(blocks[i].qs, 0, sizeof(blocks[i].qs));
        for (int il = 0; il < 4; ++il) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t q0 = static_cast<uint8_t>(qdist(rng));
                const uint8_t q1 = static_cast<uint8_t>(qdist(rng));
                blocks[i].qs[32 * il + l] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
}

void fill_q6_k_rows(uint8_t* dst, int64_t n_rows, int64_t k_dim, float scale_hi, std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(-32, 31);
    std::uniform_int_distribution<int> sdist(-32, 32);
    std::uniform_real_distribution<float> ddist(scale_hi * 0.25f, scale_hi);
    const int64_t nb = k_dim / 256;
    auto* blocks = reinterpret_cast<SynQ6_K*>(dst);
    for (int64_t i = 0; i < n_rows * nb; ++i) {
        const float sign = (rng() & 1u) ? 1.0f : -1.0f;
        blocks[i].d = f16_from_f32(sign * ddist(rng));
        for (int sb = 0; sb < 16; ++sb) blocks[i].scales[sb] = static_cast<int8_t>(sdist(rng));
        std::memset(blocks[i].ql, 0, sizeof(blocks[i].ql));
        std::memset(blocks[i].qh, 0, sizeof(blocks[i].qh));
        for (int qb = 0; qb < 8; ++qb) {
            const int half = qb >> 2;
            const int ni = (qb >> 1) & 1;
            const int quad = qb & 1;
            for (int r = 0; r < 32; ++r) {
                const int q6 = qdist(rng) + 32;
                blocks[i].ql[64 * half + 32 * quad + r] |= static_cast<uint8_t>((q6 & 0x0Fu) << (4 * ni));
                blocks[i].qh[32 * half + r] |= static_cast<uint8_t>(((q6 >> 4) & 0x03u) << (2 * quad + 4 * ni));
            }
        }
    }
}

void fill_matrix(int type, uint8_t* dst, int64_t n_rows, int64_t k_dim, float scale_hi, std::mt19937& rng) {
    switch (type) {
        case 7: fill_q5_1_rows(dst, n_rows, k_dim, scale_hi, rng); break;
        case 8: fill_q8_0_rows(dst, n_rows, k_dim, scale_hi, rng); break;
        case 12: fill_q4_k_rows(dst, n_rows, k_dim, scale_hi, rng); break;
        case 14: fill_q6_k_rows(dst, n_rows, k_dim, scale_hi, rng); break;
        default: std::abort();
    }
}

double dequant_row_dot(int type, const uint8_t* w_row, int64_t k_dim, const float* x) {
    double acc = 0.0;
    if (type == 8) {
        const auto* b = reinterpret_cast<const SynQ8_0*>(w_row);
        for (int64_t blk = 0; blk < k_dim / 32; ++blk) {
            const double d = static_cast<double>(f32_from_f16(b[blk].d));
            for (int k = 0; k < 32; ++k) {
                acc += d * static_cast<double>(b[blk].qs[k]) * static_cast<double>(x[blk * 32 + k]);
            }
        }
    } else if (type == 7) {
        const auto* b = reinterpret_cast<const SynQ5_1*>(w_row);
        for (int64_t blk = 0; blk < k_dim / 32; ++blk) {
            const double d = static_cast<double>(f32_from_f16(b[blk].d));
            const double m = static_cast<double>(f32_from_f16(b[blk].m));
            const uint32_t qh = static_cast<uint32_t>(b[blk].qh[0]) |
                                (static_cast<uint32_t>(b[blk].qh[1]) << 8) |
                                (static_cast<uint32_t>(b[blk].qh[2]) << 16) |
                                (static_cast<uint32_t>(b[blk].qh[3]) << 24);
            for (int k = 0; k < 32; ++k) {
                const int lo4 = (k < 16) ? (b[blk].qs[k] & 0x0F) : ((b[blk].qs[k - 16] >> 4) & 0x0F);
                const int hi1 = static_cast<int>((qh >> k) & 1u) << 4;
                acc += (d * static_cast<double>(lo4 | hi1) + m) * static_cast<double>(x[blk * 32 + k]);
            }
        }
    } else if (type == 12) {
        const auto* b = reinterpret_cast<const SynQ4_K*>(w_row);
        for (int64_t blk = 0; blk < k_dim / 256; ++blk) {
            const double d = static_cast<double>(f32_from_f16(b[blk].d));
            const double dmin = static_cast<double>(f32_from_f16(b[blk].dmin));
            auto sb = [&](int idx) -> uint32_t { return b[blk].scales[idx]; };
            for (int j = 0; j < 8; ++j) {
                const uint32_t sc = (j < 4) ? (sb(j) & 63u) : ((sb(j + 4) & 15u) | ((sb(j - 4) >> 6) << 4));
                const uint32_t m = (j < 4) ? (sb(j + 4) & 63u) : ((sb(j + 4) >> 4) | ((sb(j) >> 6) << 4));
                const double d_sc = d * static_cast<double>(sc);
                const double m_sc = dmin * static_cast<double>(m);
                const int il = j >> 1;
                const int shift = (j & 1) * 4;
                for (int l = 0; l < 32; ++l) {
                    const int q4 = (b[blk].qs[32 * il + l] >> shift) & 0x0F;
                    acc += (d_sc * static_cast<double>(q4) - m_sc) * static_cast<double>(x[blk * 256 + j * 32 + l]);
                }
            }
        }
    } else if (type == 14) {
        const auto* b = reinterpret_cast<const SynQ6_K*>(w_row);
        for (int64_t blk = 0; blk < k_dim / 256; ++blk) {
            const double d = static_cast<double>(f32_from_f16(b[blk].d));
            for (int qb = 0; qb < 8; ++qb) {
                const int half = qb >> 2;
                const int ni = (qb >> 1) & 1;
                const int quad = qb & 1;
                for (int r = 0; r < 32; ++r) {
                    const uint8_t qlb = b[blk].ql[64 * half + 32 * quad + r];
                    const uint8_t qhb = b[blk].qh[32 * half + r];
                    const int q6 = ((qlb >> (4 * ni)) & 0x0F) | (((qhb >> (2 * quad + 4 * ni)) & 0x03) << 4);
                    const int sb = 2 * qb + (r >> 4);
                    acc += d * static_cast<double>(b[blk].scales[sb]) * static_cast<double>(q6 - 32) *
                           static_cast<double>(x[blk * 256 + qb * 32 + r]);
                }
            }
        }
    }
    return acc;
}

struct ParityCase {
    const char* name;
    uint32_t seed;
    int gu_type;
    int d_type;
    int64_t n_embd;
    int64_t n_ff;
    int64_t cap_groups;
    int64_t cap_entries;
    int32_t n_groups_active;
    int32_t base;
    std::vector<int32_t> group_sizes;
    bool expect_wmma;
};

struct CaseResult {
    std::vector<float> out;
    std::vector<uint8_t> hq;
    std::size_t hq_off = 0;
    std::size_t hq_bytes = 0;
    std::size_t out_floats = 0;
    std::vector<uint8_t> row_used;
    std::vector<float> cpu_ref;  // flat [cap_entries * n_embd], only active ent_dst rows populated
};

std::vector<ParityCase> build_cases() {
    return {
        {"q8_q8_2560x640_cap8_nt8",     0x1001u, 8,  8,  2560, 640, 1, 8,  1, 0, {8},       true},
        {"q8_q51_2560x640_cap8_nt7_1",  0x1002u, 8,  7,  2560, 640, 2, 8,  2, 0, {7, 1},    true},
        {"q8_q8_2560x640_cap16_nt15",   0x1003u, 8,  8,  2560, 640, 1, 16, 1, 0, {15},      true},
        {"q8_q51_2560x640_cap16_nt16",  0x1004u, 8,  7,  2560, 640, 1, 16, 1, 0, {16},      true},
        {"q8_q4k_2048x512_cap16_7_8",   0x1005u, 8,  12, 2048, 512, 3, 16, 2, 1, {7, 8},    true},
        {"q6k_q8_2560x640_cap8_nt8",    0x2001u, 14, 8,  2560, 640, 1, 8,  1, 0, {8},       true},
        {"q6k_q51_2560x640_cap8_nt7_1", 0x2002u, 14, 7,  2560, 640, 2, 8,  2, 0, {7, 1},    true},
        {"q6k_q8_2560x640_cap16_nt15",  0x2003u, 14, 8,  2560, 640, 1, 16, 1, 0, {15},      true},
        {"q6k_q51_2560x640_cap16_nt16", 0x2004u, 14, 7,  2560, 640, 1, 16, 1, 0, {16},      true},
        {"q6k_q4k_2048x512_cap16_7_8",  0x2005u, 14, 12, 2048, 512, 4, 16, 3, 0, {7, 0, 8}, true},
        {"q6k_q8_512x256_cap24_16_7",   0x3001u, 14, 8,  512,  256, 1, 24, 1, 0, {23},      true},
        {"q8_q4k_512x256_cap24_16_8",   0x3002u, 8,  12, 512,  256, 1, 24, 1, 0, {24},      true},
        {"q6k_q8_512x256_cap7_fallback",0x3003u, 14, 8,  512,  256, 1, 7,  1, 0, {7},       false},
    };
}

CaseResult run_one_case(const ParityCase& pc, bool compute_cpu_ref, bool also_test_direct_and_negative) {
    const NativeExpertLayout L = native_expert_layout(pc.gu_type, pc.d_type, pc.n_embd, pc.n_ff);
    std::mt19937 rng(pc.seed);

    const float gu_scale = (pc.gu_type == 14) ? 0.00025f : 0.0018f;
    const float d_scale = (pc.d_type == 12) ? 0.0015f : (pc.d_type == 7 ? 0.006f : 0.002f);

    const int n_exp = std::max<int>(2, pc.n_groups_active + 1);
    std::vector<uint8_t> h_blobs(static_cast<std::size_t>(n_exp) * L.bytes, 0);
    for (int g = 0; g < n_exp; ++g) {
        uint8_t* bp = h_blobs.data() + static_cast<std::size_t>(g) * L.bytes;
        fill_matrix(pc.gu_type, bp, pc.n_ff, pc.n_embd, gu_scale, rng);
        fill_matrix(pc.gu_type, bp + L.up_off, pc.n_ff, pc.n_embd, gu_scale, rng);
        fill_matrix(pc.d_type, bp + L.down_off, pc.n_embd, pc.n_ff, d_scale, rng);
    }

    const int64_t n_tok = pc.cap_entries + 2;
    std::vector<float> h_x(static_cast<std::size_t>(n_tok) * pc.n_embd);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    for (float& v : h_x) v = xdist(rng);

    std::vector<int32_t> h_grp_start(static_cast<std::size_t>(pc.cap_groups + 1), pc.base);
    int32_t cur = pc.base;
    for (int32_t g = 0; g < pc.n_groups_active; ++g) {
        h_grp_start[g] = cur;
        cur += pc.group_sizes[g];
    }
    for (int32_t g = pc.n_groups_active; g <= pc.cap_groups; ++g) h_grp_start[g] = cur;

    const int64_t n_out_rows = pc.cap_entries + 4;
    std::vector<int32_t> h_ent_tok(static_cast<std::size_t>(pc.cap_entries), 0);
    std::vector<int32_t> h_ent_dst(static_cast<std::size_t>(pc.cap_entries), 0);
    std::vector<int32_t> dst_perm(static_cast<std::size_t>(n_out_rows));
    for (int64_t i = 0; i < n_out_rows; ++i) dst_perm[i] = static_cast<int32_t>(i);
    std::shuffle(dst_perm.begin(), dst_perm.end(), rng);
    for (int32_t e = 0; e < cur; ++e) {
        h_ent_tok[e] = static_cast<int32_t>((e * 3 + 1) % n_tok);
        h_ent_dst[e] = dst_perm[e];
    }

    uint8_t* d_blobs = nullptr;
    ck(cudaMalloc(&d_blobs, h_blobs.size()), "malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "h2d blobs");

    std::vector<unsigned long long> h_grp_ptr(static_cast<std::size_t>(pc.cap_groups), 0ull);
    for (int64_t g = 0; g < pc.cap_groups; ++g) {
        h_grp_ptr[g] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<std::size_t>((g * 3 + 1) % n_exp) * L.bytes);
    }

    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float* d_x = nullptr;
    void* d_xq = nullptr;
    uint8_t* d_scratch = nullptr;
    float* d_out = nullptr;

    ck(cudaMalloc(&d_grp_ptr, h_grp_ptr.size() * sizeof(unsigned long long)), "malloc grp_ptr");
    ck(cudaMalloc(&d_grp_start, h_grp_start.size() * sizeof(int32_t)), "malloc grp_start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "malloc n_groups");
    ck(cudaMalloc(&d_ent_dst, h_ent_dst.size() * sizeof(int32_t)), "malloc ent_dst");
    ck(cudaMalloc(&d_ent_tok, h_ent_tok.size() * sizeof(int32_t)), "malloc ent_tok");
    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), h_grp_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d grp_ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), h_grp_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d grp_start");
    ck(cudaMemcpy(d_n_groups, &pc.n_groups_active, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d n_groups");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), h_ent_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ent_dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), h_ent_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ent_tok");

    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    const std::size_t xq_bytes = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(pc.n_embd / 32) * 36u;
    ck(cudaMalloc(&d_xq, xq_bytes), "malloc xq");
    quantize_q8_1_rows(d_x, n_tok, pc.n_embd, d_xq, nullptr);
    ck(cudaGetLastError(), "quantize_q8_1_rows");

    const std::size_t scratch_bytes = native_expert_scratch_bytes(pc.cap_entries, pc.n_ff);
    std::size_t hq_off = 0u;
    if (!verify_wmma_moe_scratch_hq_offset(pc.cap_entries, pc.n_ff, hq_off)) std::abort();
    const std::size_t hq_bytes = static_cast<std::size_t>(pc.cap_entries) * static_cast<std::size_t>(pc.n_ff / 32) * 36u;
    const std::size_t out_floats = static_cast<std::size_t>(n_out_rows) * static_cast<std::size_t>(pc.n_embd);

    ck(cudaMalloc(&d_scratch, scratch_bytes), "malloc scratch");
    ck(cudaMalloc(&d_out, out_floats * sizeof(float)), "malloc out");
    ck(cudaMemset(d_scratch, 0x5A, scratch_bytes), "sentinel scratch");
    ck(cudaMemset(d_out, 0xA5, out_floats * sizeof(float)), "sentinel out");

    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          pc.cap_groups, pc.cap_entries, d_xq, d_scratch, d_out, nullptr);
    ck(cudaGetLastError(), pc.name);
    ck(cudaDeviceSynchronize(), pc.name);

    CaseResult res;
    res.hq_off = hq_off;
    res.hq_bytes = hq_bytes;
    res.out_floats = out_floats;
    res.out.resize(out_floats);
    res.hq.resize(hq_bytes);
    ck(cudaMemcpy(res.out.data(), d_out, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");
    ck(cudaMemcpy(res.hq.data(), d_scratch + hq_off, hq_bytes, cudaMemcpyDeviceToHost), "d2h hq");

    res.row_used.assign(static_cast<std::size_t>(n_out_rows), 0u);
    for (int32_t g = 0; g < pc.n_groups_active; ++g) {
        for (int32_t e = h_grp_start[g]; e < h_grp_start[g + 1]; ++e) {
            res.row_used[static_cast<std::size_t>(h_ent_dst[e])] = 1u;
        }
    }

    // Verify unreferenced out rows preserved exact 0xA5 sentinel bytes.
    std::vector<uint8_t> want_sentinel(static_cast<std::size_t>(pc.n_embd) * sizeof(float), 0xA5u);
    for (int64_t r = 0; r < n_out_rows; ++r) {
        if (res.row_used[static_cast<std::size_t>(r)]) continue;
        const auto* rp = reinterpret_cast<const uint8_t*>(res.out.data() + static_cast<std::size_t>(r) * pc.n_embd);
        if (std::memcmp(rp, want_sentinel.data(), want_sentinel.size()) != 0) {
            std::fprintf(stderr, "%s: untouched row %lld sentinel overwritten!\n", pc.name, (long long)r);
            std::exit(1);
        }
    }

    if (also_test_direct_and_negative && pc.expect_wmma) {
        // Direct call to `native_wmma_expert_grouped` must return true and match gated output bitwise.
        ck(cudaMemset(d_scratch, 0x5A, scratch_bytes), "sentinel direct scratch");
        ck(cudaMemset(d_out, 0xA5, out_floats * sizeof(float)), "sentinel direct out");
        const bool ok_direct = native_wmma_expert_grouped(
            L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
            pc.cap_groups, pc.cap_entries, d_xq, d_scratch, d_out, nullptr);
        if (!ok_direct) {
            std::fprintf(stderr, "%s: direct native_wmma_expert_grouped unexpectedly returned false\n", pc.name);
            std::exit(1);
        }
        ck(cudaDeviceSynchronize(), "direct sync");
        std::vector<float> direct_out(out_floats);
        ck(cudaMemcpy(direct_out.data(), d_out, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h direct out");
        if (std::memcmp(direct_out.data(), res.out.data(), out_floats * sizeof(float)) != 0) {
            std::fprintf(stderr, "%s: direct call differed from gated call\n", pc.name);
            std::exit(1);
        }

        // Negative precondition checks: must return false AND leave sentinel out/scratch untouched.
        auto check_reject = [&](const char* label, const NativeExpertLayout& badL, int64_t bad_cap_g, int64_t bad_cap_e) {
            ck(cudaMemset(d_scratch, 0x5A, scratch_bytes), "neg sentinel scratch");
            ck(cudaMemset(d_out, 0xA5, out_floats * sizeof(float)), "neg sentinel out");
            const bool launched = native_wmma_expert_grouped(
                badL, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                bad_cap_g, bad_cap_e, d_xq, d_scratch, d_out, nullptr);
            if (launched) {
                std::fprintf(stderr, "%s (%s): expected false return, got true\n", pc.name, label);
                std::exit(1);
            }
            ck(cudaDeviceSynchronize(), label);
            std::vector<uint8_t> h_s(scratch_bytes), h_o(out_floats * sizeof(float));
            ck(cudaMemcpy(h_s.data(), d_scratch, scratch_bytes, cudaMemcpyDeviceToHost), "d2h neg scratch");
            ck(cudaMemcpy(h_o.data(), d_out, h_o.size(), cudaMemcpyDeviceToHost), "d2h neg out");
            for (uint8_t b : h_s) {
                if (b != 0x5Au) {
                    std::fprintf(stderr, "%s (%s): rejected call touched scratch!\n", pc.name, label);
                    std::exit(1);
                }
            }
            for (uint8_t b : h_o) {
                if (b != 0xA5u) {
                    std::fprintf(stderr, "%s (%s): rejected call touched out!\n", pc.name, label);
                    std::exit(1);
                }
            }
        };

        check_reject("cap_entries=7", L, pc.cap_groups, 7);
        check_reject("cap_groups=0", L, 0, pc.cap_entries);
        { NativeExpertLayout bad = L; bad.gu_nib = true; check_reject("gu_nib=true", bad, pc.cap_groups, pc.cap_entries); }
        { NativeExpertLayout bad = L; bad.had_block = 32; check_reject("had_block=32", bad, pc.cap_groups, pc.cap_entries); }
        { NativeExpertLayout bad = L; bad.tail_off = 128; check_reject("tail_off=128", bad, pc.cap_groups, pc.cap_entries); }
        { NativeExpertLayout bad = L; bad.d_type = 14; check_reject("d_type=14", bad, pc.cap_groups, pc.cap_entries); }
        { NativeExpertLayout bad = L; bad.gu_type = 12; check_reject("gu_type=12", bad, pc.cap_groups, pc.cap_entries); }
        { NativeExpertLayout bad = L; bad.up_off = 0; check_reject("up_off=0", bad, pc.cap_groups, pc.cap_entries); }
        if (pc.n_ff % 256 != 0) {
            NativeExpertLayout bad = L;
            bad.d_type = 12;
            check_reject("d_type=12_unaligned_nff", bad, pc.cap_groups, pc.cap_entries);
        }
    }

    if (compute_cpu_ref) {
        res.cpu_ref.assign(out_floats, 0.0f);
        for (int32_t g = 0; g < pc.n_groups_active; ++g) {
            const uint8_t* bp = h_blobs.data() + static_cast<std::size_t>((g * 3 + 1) % n_exp) * L.bytes;
            for (int32_t e = h_grp_start[g]; e < h_grp_start[g + 1]; ++e) {
                const float* xp = h_x.data() + static_cast<std::size_t>(h_ent_tok[e]) * pc.n_embd;
                std::vector<float> mid(static_cast<std::size_t>(pc.n_ff));
                for (int64_t r = 0; r < pc.n_ff; ++r) {
                    const double gv = dequant_row_dot(pc.gu_type, bp + static_cast<std::size_t>(r) * L.gu_row, pc.n_embd, xp);
                    const double uv = dequant_row_dot(pc.gu_type, bp + L.up_off + static_cast<std::size_t>(r) * L.gu_row, pc.n_embd, xp);
                    mid[static_cast<std::size_t>(r)] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
                float* outp = res.cpu_ref.data() + static_cast<std::size_t>(h_ent_dst[e]) * pc.n_embd;
                for (int64_t r = 0; r < pc.n_embd; ++r) {
                    outp[r] = static_cast<float>(dequant_row_dot(
                        pc.d_type, bp + L.down_off + static_cast<std::size_t>(r) * L.d_row, pc.n_ff, mid.data()));
                }
            }
        }
    }

    ck(cudaFree(d_blobs), "free blobs");
    ck(cudaFree(d_grp_ptr), "free grp_ptr");
    ck(cudaFree(d_grp_start), "free grp_start");
    ck(cudaFree(d_n_groups), "free n_groups");
    ck(cudaFree(d_ent_dst), "free ent_dst");
    ck(cudaFree(d_ent_tok), "free ent_tok");
    ck(cudaFree(d_x), "free x");
    ck(cudaFree(d_xq), "free xq");
    ck(cudaFree(d_scratch), "free scratch");
    ck(cudaFree(d_out), "free out");
    return res;
}

int run_child_generic(int fd) {
    const uint8_t avail = native_wmma_gfx12_available() ? 1u : 0u;
    if (!write_all(fd, &avail, sizeof(avail))) return 2;
    if (!avail) {
        ::close(fd);
        return 77;
    }
    const auto cases = build_cases();
    for (const auto& pc : cases) {
        const CaseResult r = run_one_case(pc, false, false);
        const uint64_t out_n = r.out.size();
        const uint64_t hq_n = r.hq.size();
        if (!write_all(fd, &out_n, sizeof(out_n)) ||
            !write_all(fd, r.out.data(), out_n * sizeof(float)) ||
            !write_all(fd, &hq_n, sizeof(hq_n)) ||
            !write_all(fd, r.hq.data(), hq_n)) {
            return 2;
        }
    }
    ::close(fd);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--child-generic") == 0) {
        return run_child_generic(std::atoi(argv[2]));
    }

    // Spawn generic reference process BEFORE any HIP/CUDA initialization in the parent.
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) {
        std::perror("pipe");
        return 2;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        std::perror("fork");
        return 2;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::setenv("STRATA_VERIFY_WMMA_MOE", "0", 1);
        ::setenv("STRATA_HIP_GROUPED_WMMA_I8", "0", 1);
        char fd_buf[32];
        std::snprintf(fd_buf, sizeof(fd_buf), "%d", pipefd[1]);
        char arg0[] = "/proc/self/exe";
        char arg1[] = "--child-generic";
        char* child_argv[] = {arg0, arg1, fd_buf, nullptr};
        ::execv("/proc/self/exe", child_argv);
        ::execv(argv[0], child_argv);
        ::_exit(127);
    }
    ::close(pipefd[1]);

    // Configure parent env for candidate path BEFORE touching HIP/CUDA.
    ::setenv("STRATA_VERIFY_WMMA_MOE", "1", 1);
    ::setenv("STRATA_HIP_GROUPED_WMMA_I8", "0", 1);

    uint8_t child_avail = 0u;
    if (!read_all(pipefd[0], &child_avail, sizeof(child_avail))) {
        std::fprintf(stderr, "verify_wmma_moe_parity: failed reading availability from generic child\n");
        ::close(pipefd[0]);
        int status = 0;
        ::waitpid(pid, &status, 0);
        return 2;
    }

    if (!native_wmma_gfx12_available() || !child_avail) {
        std::printf("verify_wmma_moe_parity: SKIP (requires gfx12 Wave32 INT8 WMMA hardware)\n");
        ::close(pipefd[0]);
        int status = 0;
        ::waitpid(pid, &status, 0);
        return 77;
    }

    const auto cases = build_cases();
    int failures = 0;
    std::printf("verify_wmma_moe_parity: STRATA_VERIFY_WMMA_MOE=1 vs generic path (tol rel <= 2.4e-5)\n");

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const ParityCase& pc = cases[ci];
        uint64_t gen_out_n = 0, gen_hq_n = 0;
        if (!read_all(pipefd[0], &gen_out_n, sizeof(gen_out_n))) {
            std::fprintf(stderr, "short pipe read for %s\n", pc.name);
            return 2;
        }
        std::vector<float> gen_out(static_cast<std::size_t>(gen_out_n));
        if (!read_all(pipefd[0], gen_out.data(), gen_out.size() * sizeof(float)) ||
            !read_all(pipefd[0], &gen_hq_n, sizeof(gen_hq_n))) {
            std::fprintf(stderr, "short pipe read payload for %s\n", pc.name);
            return 2;
        }
        std::vector<uint8_t> gen_hq(static_cast<std::size_t>(gen_hq_n));
        if (!read_all(pipefd[0], gen_hq.data(), gen_hq.size())) {
            std::fprintf(stderr, "short pipe read hq for %s\n", pc.name);
            return 2;
        }

        const CaseResult cand = run_one_case(pc, true, ci == 0 || ci == 5);
        if (cand.out.size() != gen_out.size() || cand.hq.size() != gen_hq.size()) {
            std::fprintf(stderr, "size mismatch on %s\n", pc.name);
            return 2;
        }

        double err2 = 0.0, gen2 = 0.0;
        double ref_err2 = 0.0, ref2 = 0.0;
        std::size_t diff_out_floats = 0;
        bool finite_ok = true;
        const std::size_t n_rows = cand.row_used.size();
        for (std::size_t r = 0; r < n_rows && finite_ok; ++r) {
            if (!cand.row_used[r]) continue;
            for (int64_t k = 0; k < pc.n_embd; ++k) {
                const std::size_t idx = r * static_cast<std::size_t>(pc.n_embd) + static_cast<std::size_t>(k);
                const float c = cand.out[idx];
                const float g = gen_out[idx];
                if (!std::isfinite(c) || !std::isfinite(g)) {
                    std::fprintf(stderr, "%s: non-finite value at idx %zu (cand=%g gen=%g)\n", pc.name, idx, c, g);
                    finite_ok = false;
                    break;
                }
                if (std::memcmp(&c, &g, sizeof(float)) != 0) ++diff_out_floats;
                const double d = static_cast<double>(c) - static_cast<double>(g);
                err2 += d * d;
                gen2 += static_cast<double>(g) * static_cast<double>(g);
                const double dr = static_cast<double>(c) - static_cast<double>(cand.cpu_ref[idx]);
                ref_err2 += dr * dr;
                ref2 += static_cast<double>(cand.cpu_ref[idx]) * static_cast<double>(cand.cpu_ref[idx]);
            }
        }
        std::size_t diff_hq_bytes = 0;
        for (std::size_t i = 0; i < cand.hq.size(); ++i) {
            diff_hq_bytes += (cand.hq[i] != gen_hq[i]);
        }

        const double rel = std::sqrt(err2) / (std::sqrt(gen2) + 1e-30);
        const double rel_cpu = std::sqrt(ref_err2) / (std::sqrt(ref2) + 1e-30);
        const bool ok = finite_ok &&
                        (pc.expect_wmma ? (rel <= 2.4e-5 && rel_cpu <= 5e-2)
                                        : (diff_out_floats == 0 && diff_hq_bytes == 0));
        std::printf("  %-30s rel=%.3e (cpu_ref %.2e) diff_out=%zu/%zu floats diff_hq=%zu/%zu B  %s\n",
                    pc.name, rel, rel_cpu, diff_out_floats, cand.out.size(), diff_hq_bytes, cand.hq.size(),
                    ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    ::close(pipefd[0]);
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "verify_wmma_moe_parity: generic child exited abnormally\n");
        return 2;
    }

    std::printf("verify_wmma_moe_parity: %d failures\n%s\n", failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
