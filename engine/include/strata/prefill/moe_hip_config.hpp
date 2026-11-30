// SPDX-License-Identifier: MIT
// Port note: hipfire narrow IU8 tile/operand contracts.
#pragma once
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_MOE_IU8_CPU_ORACLE)
#include "strata/core/arch_defaults.hpp"
#include "strata/prefill/moe_iu8_tiles.hpp"
#include <type_traits>

namespace strata::prefill::mmq {
enum class HipPrec { Default, F32, Q8, Q4 };
enum class HipEntry { None, Iu8Prefill, Iu8Narrow };
struct HipConfig {
    HipEntry entry;
    HipPrec precision;
    int rows, tokens, threads, lds, k_step, narrow;
    bool split, bf16;
};
inline constexpr HipConfig kHipNone{HipEntry::None, HipPrec::Default, 0,0,0,0,0,-1,false,false};
inline constexpr HipConfig kHipIu8Prefill{HipEntry::Iu8Prefill, HipPrec::Q8, 128,128,256,36864,16,-1,false,false};
inline constexpr auto kHipNarrowConfigs = [] {
    std::array<HipConfig,24> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        const auto t = iu8::kNarrowTiles[i];
        table[i] = {HipEntry::Iu8Narrow, HipPrec::Q8, t.rows,t.tokens,t.rows/16*32,
                    t.tokens*136,16,(int)i,t.split,t.bf16};
    }
    return table;
}();
static_assert(std::is_standard_layout_v<HipConfig> && std::is_aggregate_v<HipConfig>);
static_assert(kHipIu8Prefill.precision == HipPrec::Q8 && kHipIu8Prefill.threads == 256);
static_assert(kHipNarrowConfigs[23].narrow == 23 && kHipNarrowConfigs[23].split && kHipNarrowConfigs[23].bf16);

inline HipConfig hip_config(HipPrec precision, const char* arch, int m, int k, int n,
                             int weight_bits, bool window, int narrow = -1) {
    if (m <= 0 || k <= 0 || k % 128 || n <= 0) return kHipNone;
    if (precision != HipPrec::Q8 || (weight_bits != 4 && weight_bits != 6) ||
        !strata::core::hip_moe_iu8_capable(arch)) return kHipNone;
    if (!window) return n >= 64 ? kHipIu8Prefill : kHipNone;
    if (n > 48 || narrow < -1 || narrow >= (int) kHipNarrowConfigs.size()) return kHipNone;
    const auto c = kHipNarrowConfigs[narrow < 0 ? iu8::narrow_entry(m,n) : narrow];
    return !c.split && n > c.tokens ? kHipNone : c;
}
}  // namespace strata::prefill::mmq
#endif
