// remote_experts_graph_retier_test: host-only check for L3 decode CUDA graph survive/wipe predicates
// across retier rounds and buffer/address/size/mode mutations (no GPU execution).
#include "strata/core/remote_experts.hpp"

#include <cstdio>
#include <vector>

namespace strata::core {

class RemoteExpertsConcurrencyTestAccess {
public:
    static bool run_graph_retier_checks() {
        RemoteExperts re;
        auto snap0 = re.current_decode_graph_snapshot();
        auto insert_graph = [&](uint64_t id, const RemoteExperts::DecodeGraphSnapshot& snap) {
            std::vector<uint64_t> key{id, 16u, 10u};
            re.decode_graph_lru_.push_front(key);
            re.decode_graphs_.emplace(
                key, RemoteExperts::DecodeGraphEntry{nullptr, re.decode_graph_lru_.begin(), snap});
            re.seen_counts_.emplace(key, RemoteExperts::SeenGraphEntry{2, snap});
            return key;
        };

        // 1. Content-only tier round: snapshot unchanged -> graph and seen_counts survive.
        const auto k_keep = insert_graph(1, snap0);
        const size_t wiped0 = re.invalidate_stale_decode_graphs(re.current_decode_graph_snapshot());
        if (wiped0 != 0 || re.decode_graphs_.size() != 1 || re.decode_graph_lru_.size() != 1 ||
            re.seen_counts_.size() != 1) {
            std::fprintf(stderr, "content-only tier round unexpectedly wiped decode graphs\n");
            return false;
        }

        // 2. Selective invalidation: stale entry with changed baked pointer/size/mode is wiped; matching entry survives.
        int dummy_buf = 0;
        const auto test_field_wipe = [&](auto mutate_fn, const char* label) {
            auto stale_snap = snap0;
            mutate_fn(stale_snap);
            const auto k_stale = insert_graph(100, stale_snap);
            const size_t wiped = re.invalidate_stale_decode_graphs(snap0);
            if (wiped != 1 || re.decode_graphs_.count(k_stale) != 0 ||
                re.seen_counts_.count(k_stale) != 0 || re.decode_graphs_.count(k_keep) != 1 ||
                re.seen_counts_.count(k_keep) != 1 || re.decode_graph_lru_.size() != 1) {
                std::fprintf(stderr, "selective wipe failed for %s\n", label);
                return false;
            }
            return true;
        };

        if (!test_field_wipe([&](auto& s) { s.cache_base = &dummy_buf; }, "cache_base") ||
            !test_field_wipe([](auto& s) { s.cache_bytes += 4096; }, "cache_bytes") ||
            !test_field_wipe([&](auto& s) { s.stream = &dummy_buf; }, "stream") ||
            !test_field_wipe([&](auto& s) { s.h_meta = &dummy_buf; }, "h_meta") ||
            !test_field_wipe([&](auto& s) { s.d_meta = &dummy_buf; }, "d_meta") ||
            !test_field_wipe([&](auto& s) { s.d_ptr = &dummy_buf; }, "d_ptr") ||
            !test_field_wipe([&](auto& s) { s.d_q8 = &dummy_buf; }, "d_q8") ||
            !test_field_wipe([&](auto& s) { s.d_scratch = &dummy_buf; }, "d_scratch") ||
            !test_field_wipe([&](auto& s) { s.d_out = &dummy_buf; }, "d_out") ||
            !test_field_wipe([&](auto& s) { s.z_out = &dummy_buf; }, "z_out") ||
            !test_field_wipe([&](auto& s) { s.opt_peer_sum = &dummy_buf; }, "opt_peer_sum") ||
            !test_field_wipe([](auto& s) { s.meta_bytes += 64; }, "meta_bytes") ||
            !test_field_wipe([](auto& s) { s.zero_copy = !s.zero_copy; }, "zero_copy") ||
            !test_field_wipe([](auto& s) { s.remote_fused = !s.remote_fused; }, "remote_fused")) {
            return false;
        }

        // 3. Full wipe (close path) clears everything.
        re.clear_decode_graphs();
        if (!re.decode_graphs_.empty() || !re.decode_graph_lru_.empty() || !re.seen_counts_.empty()) {
            std::fprintf(stderr, "clear_decode_graphs did not empty all graph tables\n");
            return false;
        }
        return true;
    }
};

}  // namespace strata::core

int main() {
    if (!strata::core::RemoteExpertsConcurrencyTestAccess::run_graph_retier_checks()) return 1;
    std::puts("remote_experts_graph_retier_test OK");
    return 0;
}
