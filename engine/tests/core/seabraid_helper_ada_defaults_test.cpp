// seabraid_helper_ada_defaults_test: host-only check that apply_nv_defaults enables Ada (sm_89)
// switches including STRATA_EXP_MODE=8 while honoring user overrides and STRATA_SM89_PERF=0.
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

void unset_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void set_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

bool env_eq(const char* name, const char* expected) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, expected) == 0;
}

}  // namespace

int main() {
    using namespace strata::core;

    const char* all_sm89_vars[] = {
        "STRATA_SM89_PERF", "STRATA_DEFAULTS",
        "STRATA_ADAPT_LAG", "STRATA_ATTN_DAILY", "STRATA_GR_UP75", "STRATA_GU_SWIGLU",
        "STRATA_QSA_ROWS", "STRATA_B6_MMVQ_ROWS", "STRATA_HC_UPMIX", "STRATA_Q80_ROWS1",
        "STRATA_EXP_MODE", "STRATA_SIDE_MIXER", "STRATA_DEQUANT_SIDE", "STRATA_LFUSE",
        "STRATA_PLE_COMPACT", "STRATA_PLE_COPY_STREAM", "STRATA_PF_FUSED_KQ",
        "STRATA_PREFILL_CPU_SHARE_NT", "STRATA_PREFILL_CPU_SHARE_MAX",
        "STRATA_ADAPT_FETCH", "STRATA_VERIFY_DEVICE_HITS",
    };

    // 1. User override wins (e.g., STRATA_EXP_MODE=0 pre-set by operator).
    for (const char* v : all_sm89_vars) unset_var(v);
    set_var("STRATA_EXP_MODE", "0");
    const auto set_override = apply_nv_defaults(8, 9, 8ull << 30);
    CHECK(!set_override.empty());
    CHECK(env_eq("STRATA_EXP_MODE", "0"));
    CHECK(env_eq("STRATA_GU_SWIGLU", "1"));

    // 2. Clean Ada 8 GB (RTX 4060 Ti) environment applies the full 18-switch set incl. STRATA_EXP_MODE=8.
    for (const char* v : all_sm89_vars) unset_var(v);
    const auto set_clean = apply_nv_defaults(8, 9, 8ull << 30);
    CHECK(set_clean.size() == 18);
    CHECK(env_eq("STRATA_EXP_MODE", "8"));
    CHECK(env_eq("STRATA_GU_SWIGLU", "1"));
    CHECK(env_eq("STRATA_PF_FUSED_KQ", "1"));
    CHECK(env_eq("STRATA_ADAPT_FETCH", "2"));
    CHECK(std::getenv("STRATA_VERIFY_DEVICE_HITS") == nullptr);

    // 3. STRATA_SM89_PERF=0 suppresses Ada defaults.
    for (const char* v : all_sm89_vars) unset_var(v);
    set_var("STRATA_SM89_PERF", "0");
    const auto set_off = apply_nv_defaults(8, 9, 8ull << 30);
    CHECK(set_off.empty());
    CHECK(std::getenv("STRATA_EXP_MODE") == nullptr);

    // 4. Non-Ada (e.g. sm_80) is unaffected by apply_nv_defaults(8, 0).
    for (const char* v : all_sm89_vars) unset_var(v);
    const auto set_80 = apply_nv_defaults(8, 0, 8ull << 30);
    CHECK(set_80.empty());
    CHECK(std::getenv("STRATA_EXP_MODE") == nullptr);

    if (g_fail != 0) return 1;
    std::puts("seabraid_helper_ada_defaults_test OK");
    return 0;
}
