// seabraid_q51_down_dispatch_test: host-only check that CUDA selects the LDS down path for Q5_1 (d_type == 7)
// at window-16 geometry (n_ff = 640, STRATA_EXP_MODE=8) while leaving HIP/gfx1151 unchanged.
#define GGML_COMMON_DECL_CPP
#include "strata/quant/strata-quant-common.h"
#include "strata/kernels/iq_kernels.hpp"

#include <cstdio>

namespace {
namespace k = strata::kernels;

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

void check_q51_constants() {
    static_assert(QK5_1 == 32, "Q5_1 block must be 32 elements");
    static_assert(sizeof(block_q5_1) == 24, "block_q5_1 must be 24 bytes");
    static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

    constexpr int qi5_1 = static_cast<int>(sizeof(((block_q5_1*) nullptr)->qs) / sizeof(uint32_t));
    static_assert(qi5_1 == 4, "Q5_1 qs must be 4 32-bit words (QI5_1=4)");
    static_assert(sizeof(((block_q5_1*) nullptr)->qh) == 4, "Q5_1 qh must be 4 bytes (32 high bits)");

    constexpr int vdr_q5_1 = 2;
    constexpr int ipb = qi5_1 / vdr_q5_1;
    static_assert(ipb == 2, "Fmt<7>::ipb must be 2");

    // Production Qwen3.8-Flash-Next shape (n_ff = 640): nb = 20, n_items = 40 -> pass8 (8-lane sub-warp).
    constexpr int64_t n_ff = 640;
    constexpr int64_t nb = n_ff / QK5_1;
    constexpr int64_t n_items = nb * ipb;
    static_assert(nb == 20 && n_items == 40, "Q5_1 n_ff=640 must hit use_sub8 (n_items=40)");

    // LDS staging size for LDS_NT=4 entries of q8_1 activations at n_ff=640.
    constexpr size_t sh4 = 4u * static_cast<size_t>(n_ff / 32) * sizeof(block_q8_1);
    static_assert(sh4 == 2880, "LDS shared memory for Q5_1 n_ff=640 must be 2880 bytes");
    static_assert(sh4 <= 49152, "LDS shared memory must fit in 48 KiB default shared memory");
}

void check_dispatch_predicates() {
    // 1. CUDA Ada default (STRATA_EXP_MODE=8 -> em0d=8), Q5_1 (d_type=7), n_ff=640, non-fused -> Lds.
    k::NativeDownDispatchSpec cuda_q51{7, 640, 8, false, false, false, true};
    CHECK(k::lds_down_type_ok(cuda_q51));
    CHECK(k::native_down_lds_route(cuda_q51) == k::NativeDownLdsRoute::Lds);

    // 2. CUDA Ada default, Q5_1 at n_ff=512 (Qwen3.6-35B-A3B geometry) -> Lds (R2 hoisted S27<7>).
    k::NativeDownDispatchSpec cuda_q51_512{7, 512, 8, false, false, false, true};
    CHECK(k::native_down_lds_route(cuda_q51_512) == k::NativeDownLdsRoute::Lds);

    // 3. CUDA Q8_0 (d_type=8), n_ff=640, em0d=8 -> Lds.
    k::NativeDownDispatchSpec cuda_q80{8, 640, 8, false, false, false, true};
    CHECK(k::native_down_lds_route(cuda_q80) == k::NativeDownLdsRoute::Lds);

    // 4. Fused reduce (token_sum != nullptr) bypasses LDS down and routes to launch_down.
    k::NativeDownDispatchSpec cuda_q51_fused{7, 640, 8, true, false, false, true};
    CHECK(k::native_down_lds_route(cuda_q51_fused) == k::NativeDownLdsRoute::Fallback);

    // 5. em0d == 0 (no Ada default / verify partial grid) falls back to launch_down.
    k::NativeDownDispatchSpec cuda_q51_em0{7, 640, 0, false, false, false, true};
    CHECK(k::native_down_lds_route(cuda_q51_em0) == k::NativeDownLdsRoute::Fallback);

    // 6. Bounds guard: n_ff <= 0 or n_ff > 4096 falls back cleanly.
    CHECK(!k::lds_down_type_ok({7, 0, 8, false, false, false, true}));
    CHECK(!k::lds_down_type_ok({7, 4128, 8, false, false, false, true}));

    // 7. HIP / gfx1151 guard: Q5_1 must stay on Fallback so HIP behavior is bit-identical.
    k::NativeDownDispatchSpec hip_q51{7, 640, 8, false, true, false, true};
    k::NativeDownDispatchSpec gfx1151_q51{7, 640, 8, false, true, true, true};
    CHECK(!k::lds_down_type_ok(hip_q51));
    CHECK(k::native_down_lds_route(hip_q51) == k::NativeDownLdsRoute::Fallback);
    CHECK(!k::lds_down_type_ok(gfx1151_q51));
    CHECK(k::native_down_lds_route(gfx1151_q51) == k::NativeDownLdsRoute::Fallback);

    // 8. Existing IQ4_NL (d_type=20) gfx1151 exclusion remains intact.
    CHECK(!k::lds_down_type_ok({20, 640, 8, false, true, true, true}));
    CHECK(k::lds_down_type_ok({20, 640, 8, false, true, false, true}));
    CHECK(k::lds_down_type_ok({20, 640, 8, false, false, false, true}));
}

}  // namespace

int main() {
    check_q51_constants();
    check_dispatch_predicates();
    if (g_fail != 0) return 1;
    std::puts("seabraid_q51_down_dispatch_test OK");
    return 0;
}
