// remote_experts_fused_eligibility_test: host-only check for L4 fused native reduce eligibility
// (nt 1..kWindowMaxT=16, d_type in {7, 8}, zero-copy/group-cap fallbacks) and CUDA-graph key sensitivity.
#include "strata/core/remote_experts.hpp"

#include <cstdio>

namespace strata::core {

class RemoteExpertsConcurrencyTestAccess {
public:
    static bool run_fused_eligibility_checks() {
        int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

        const auto base = []() {
            FusedNativeReduceSpec s;
            s.remote_fused = true;
            s.reduce = true;
            s.native = true;
            s.zero_copy = false;
            s.n_tok = 16;
            s.groups = 8;
            s.d_type = 7;
            s.is_hip = false;
            s.is_metal = false;
            return s;
        };

        // 1. Token cap raised from 12 to kWindowMaxT (16): nt 1..16 eligible, 0 and 17 fall back.
        CHECK(strata::kernels::kWindowMaxT == 16);
        for (int64_t nt : {1, 8, 12, 13, 14, 15, 16}) {
            auto s = base();
            s.n_tok = nt;
            CHECK(fused_native_reduce_eligible(s));
        }
        {
            auto s0 = base(); s0.n_tok = 0; CHECK(!fused_native_reduce_eligible(s0));
            auto s17 = base(); s17.n_tok = strata::kernels::kWindowMaxT + 1; CHECK(!fused_native_reduce_eligible(s17));
        }

        // 2. d_type 7 (Q5_1) and d_type 8 (Q8_0) eligible; other formats fall back cleanly.
        {
            auto s7 = base(); s7.d_type = 7; CHECK(fused_native_reduce_eligible(s7));
            auto s8 = base(); s8.d_type = 8; CHECK(fused_native_reduce_eligible(s8));
            for (int dt : {12, 13, 14, 20, 40, 42}) {
                auto so = base();
                so.d_type = dt;
                CHECK(!fused_native_reduce_eligible(so));
            }
        }

        // 3. zero-copy interaction, group cap, and backend/flag guards.
        {
            auto szc = base(); szc.zero_copy = true; CHECK(!fused_native_reduce_eligible(szc));
            auto sg16 = base(); sg16.groups = 16; CHECK(fused_native_reduce_eligible(sg16));
            auto sg17 = base(); sg17.groups = 17; CHECK(!fused_native_reduce_eligible(sg17));
            auto sg0 = base(); sg0.groups = 0; CHECK(!fused_native_reduce_eligible(sg0));
            auto snf = base(); snf.remote_fused = false; CHECK(!fused_native_reduce_eligible(snf));
            auto snr = base(); snr.reduce = false; CHECK(!fused_native_reduce_eligible(snr));
            auto snn = base(); snn.native = false; CHECK(!fused_native_reduce_eligible(snn));
            auto ship = base(); ship.is_hip = true; CHECK(!fused_native_reduce_eligible(ship));
            auto smtl = base(); smtl.is_metal = true; CHECK(!fused_native_reduce_eligible(smtl));
        }

        // 4. CUDA-graph key changes whenever eligibility or layout changes so stale hits cannot occur.
        RemoteExperts re;
        auto snap_base = re.current_decode_graph_snapshot();
        snap_base.remote_fused = true;
        snap_base.zero_copy = false;
        const auto lay_q51 = strata::kernels::native_expert_layout(12, 7, 2560, 640);
        const auto lay_q80 = strata::kernels::native_expert_layout(12, 8, 2560, 640);
        const auto key_q51_fused = re.build_decode_graph_key(
            16, 10, 8, 24, 16 * 2560 * 4, true, true, 16, false, true, true, snap_base, &lay_q51);
        const auto key_q80_fused = re.build_decode_graph_key(
            16, 10, 8, 24, 16 * 2560 * 4, true, true, 16, false, true, true, snap_base, &lay_q80);
        const auto key_q80_nofused = re.build_decode_graph_key(
            16, 10, 8, 24, 16 * 2560 * 4, true, true, 16, false, false, false, snap_base, &lay_q80);
        auto snap_zc = snap_base;
        snap_zc.zero_copy = true;
        const auto key_q80_zc = re.build_decode_graph_key(
            16, 10, 8, 24, 16 * 2560 * 4, true, true, 16, false, false, false, snap_zc, &lay_q80);
        auto snap_rf_off = snap_base;
        snap_rf_off.remote_fused = false;
        const auto key_q80_rfoff = re.build_decode_graph_key(
            16, 10, 8, 24, 16 * 2560 * 4, true, true, 16, false, false, false, snap_rf_off, &lay_q80);
        const auto key_nt13 = re.build_decode_graph_key(
            13, 10, 8, 24, 13 * 2560 * 4, true, true, 13, false, true, true, snap_base, &lay_q80);

        CHECK(key_q51_fused != key_q80_fused);
        CHECK(key_q80_fused != key_q80_nofused);
        CHECK(key_q80_nofused != key_q80_zc);
        CHECK(key_q80_nofused != key_q80_rfoff);
        CHECK(key_q80_fused != key_nt13);

#undef CHECK
        return g_fail == 0;
    }
};

}  // namespace strata::core

int main() {
    if (!strata::core::RemoteExpertsConcurrencyTestAccess::run_fused_eligibility_checks()) return 1;
    std::puts("remote_experts_fused_eligibility_test OK");
    return 0;
}
