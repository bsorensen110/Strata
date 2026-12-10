#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::core::private_decode {

struct Startup {
    bool serve = false;
    bool batch_zero = false;
    bool split = false;
    bool hybrid = false;
    bool peer = false;
    bool pipelined = false;
    bool remote_opt = false;
    bool explicit_slots = false;
    bool extra_helpers = false;
    bool named_helper = false;
    bool hot_share = false;
    bool retier = false;
    bool placement = false;
    bool file_moves = false;
    bool adapter_available = false;
};

inline const char* refusal(const Startup& s) noexcept {
    if (!s.adapter_available) return "SEABRAID_QWEN_HELPER needs STRATA_SEABRAID_SOURCE_DIR";
    if (!s.serve) return "SEABRAID_QWEN_HELPER needs --serve";
    if (!s.batch_zero) return "SEABRAID_QWEN_HELPER needs --batch 0";
    if (s.hybrid) return "SEABRAID_QWEN_HELPER does not support hybrid-pinned routing";
    if (s.split) return "SEABRAID_QWEN_HELPER does not support a layer split";
    if (s.peer) return "SEABRAID_QWEN_HELPER does not support --peer-device";
    if (s.pipelined) return "SEABRAID_QWEN_HELPER does not support --pipeline-windows";
    if (!s.remote_opt) return "SEABRAID_QWEN_HELPER needs --remote-expert-opt";
    if (!s.explicit_slots) return "SEABRAID_QWEN_HELPER needs one positive explicit --expert-cache-device1 slot count";
    if (s.extra_helpers) return "SEABRAID_QWEN_HELPER does not support additional helper slots";
    if (s.named_helper) return "SEABRAID_QWEN_HELPER cannot be combined with SEABRAID_STRATA_SHM";
    if (s.hot_share) return "SEABRAID_QWEN_HELPER cannot use SEABRAID_STRATA_HOT_SHARE: private helper capacity is not preflighted";
    if (s.retier && !s.placement) return "private Qwen decode supports --retier only with --retier-promote seabraid";
    if (s.placement && s.named_helper) return "private Qwen placement cannot be combined with SEABRAID_STRATA_SHM";
    if (s.file_moves) return "--retier-file-moves requires a named Seabraid helper";
    return nullptr;
}

inline bool can_claim(int32_t kind, int32_t primary_slot, bool held, bool has_router_weights) noexcept {
    return kind == -1 && primary_slot < 0 && held && has_router_weights;
}

inline bool select_claims(int64_t layers, int64_t experts, int slots,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked,
                          const std::vector<uint8_t>& primary,
                          const std::vector<uint8_t>& claimed,
                          std::vector<std::pair<int32_t, int32_t>>& selected,
                          std::string& error) {
    selected.clear();
    if (layers <= 0 || experts <= 0 || slots <= 0 ||
        static_cast<uint64_t>(layers) > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(experts)) {
        error = "private Qwen slot count or geometry is invalid";
        return false;
    }
    const size_t cells = static_cast<size_t>(layers) * static_cast<size_t>(experts);
    if (primary.size() != cells || claimed.size() != cells || static_cast<size_t>(slots) > cells) {
        error = "private Qwen claim tables or slot count do not match compiled geometry";
        return false;
    }
    std::vector<uint8_t> seen(cells, 0);
    selected.reserve(static_cast<size_t>(slots));
    for (const auto& [layer, expert] : ranked) {
        if (layer < 0 || layer >= layers || expert < 0 || expert >= experts) continue;
        const size_t i = static_cast<size_t>(layer) * static_cast<size_t>(experts) + static_cast<size_t>(expert);
        if (seen[i] || primary[i] || claimed[i]) continue;
        seen[i] = 1;
        selected.emplace_back(layer, expert);
        if (selected.size() == static_cast<size_t>(slots)) break;
    }
    if (selected.size() != static_cast<size_t>(slots)) {
        selected.clear();
        error = "private Qwen helper has fewer eligible experts than its explicit slot count";
        return false;
    }
    return true;
}

class LostMask {
public:
    void capture(const std::vector<uint8_t>& submitted) { picks_ = submitted; }
    void capture(const uint8_t* submitted, size_t count) { picks_.assign(submitted, submitted + count); }
    bool owns(size_t pick) const noexcept { return pick < picks_.size() && picks_[pick] != 0; }
    size_t size() const noexcept { return picks_.size(); }
    bool empty() const noexcept { return picks_.empty(); }
    void clear() noexcept { picks_.clear(); }

private:
    std::vector<uint8_t> picks_;
};

}  // namespace strata::core::private_decode
