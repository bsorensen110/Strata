#include "strata/core/remote_experts.hpp"
#if defined(STRATA_HAVE_SEABRAID)
#include "executor_view.hpp"
#endif

#include "strata/core/geometry.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/route_hist.hpp"
#include "strata/kernels/window_limits.hpp"

#if defined(STRATA_HAVE_SEABRAID)
#include "qwen_decode.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::core {

void RemoteExperts::SeabraidDelete::operator()(seabraid::strata_adapter::QwenDecodeTier* ptr) const noexcept {
#if defined(STRATA_HAVE_SEABRAID)
    if (ptr != nullptr) ptr->disable();
    delete ptr;
#else
    (void) ptr;
#endif
}

bool RemoteExperts::open_seabraid(const char* helper, const std::string& pack, const std::string& native,
                                  int slots, int64_t layers, int64_t experts,
                                  const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                                  std::vector<uint8_t>& claimed, std::string& err) {
    close();
#if !defined(STRATA_HAVE_SEABRAID)
    (void) helper; (void) pack; (void) native; (void) slots; (void) layers; (void) experts;
    (void) ranked; (void) primary; (void) claimed;
    err = "SEABRAID_QWEN_HELPER needs a build with STRATA_SEABRAID_SOURCE_DIR";
    return false;
#else
    if (helper == nullptr || helper[0] == '\0' || pack.empty() || native.empty() ||
        layers != strata::core::kCompiledGeometry.n_layers ||
        experts != strata::core::kCompiledGeometry.n_expert ||
        strata::core::kCompiledGeometry.n_expert_used != 10 ||
        strata::kernels::kWindowMaxT != 12) {
        err = "private Qwen helper requires the selected pack/native checkpoint, compiled model geometry, top-k 10, and window 12";
        return false;
    }

    const size_t cells = static_cast<size_t>(layers) * static_cast<size_t>(experts);
    if (layers <= 0 || experts <= 0 || claimed.size() != cells) {
        err = "private Qwen helper claim table does not match model geometry";
        return false;
    }
    std::vector<uint8_t> primary_cells(cells, 0);
    for (int64_t layer = 0; layer < layers; ++layer)
        for (int64_t expert = 0; expert < experts; ++expert)
            primary_cells[static_cast<size_t>(layer) * static_cast<size_t>(experts) + static_cast<size_t>(expert)] =
                primary.slot_of(layer, static_cast<int32_t>(expert)) >= 0;

    std::vector<std::pair<int32_t, int32_t>> selected;
    if (!private_decode::select_claims(layers, experts, slots, ranked, primary_cells, claimed, selected, err))
        return false;

    seabraid::strata_adapter::PrivateQwenPlan plan;
    plan.slots = slots;
    plan.ranked.reserve(selected.size());
    for (const auto& [layer, expert] : selected)
        plan.ranked.push_back({layer, expert});

    seabraid::strata_adapter::PrivateQwenLaunch launch;
    launch.helper_path = helper;
    launch.expert_pack = pack;
    launch.native_gguf = native;

    std::unique_ptr<seabraid::strata_adapter::QwenDecodeTier> tier =
        seabraid::strata_adapter::QwenDecodeTier::start(launch, plan, 30000, err);
    if (!tier) return false;
    for (const auto& [layer, expert] : selected) {
        if (!tier->held(layer, expert) || !tier->holds(layer, expert)) {
            err = "private Qwen helper startup did not verify every selected residency claim";
            tier->disable();
            return false;
        }
    }

    for (const auto& [layer, expert] : selected)
        claimed[static_cast<size_t>(layer) * static_cast<size_t>(experts) + static_cast<size_t>(expert)] = 1;
    seabraid_.reset(tier.release());
    n_expert_ = experts;
    bl_resident_ = static_cast<int64_t>(selected.size());
    bl_gib_ = 0.0;
    return true;
#endif
}

void RemoteExperts::disable_seabraid() noexcept {
#if defined(STRATA_HAVE_SEABRAID)
    if (seabraid_) seabraid_->disable();
#endif
}

bool RemoteExperts::holds(int64_t layer, int32_t expert) const {
    std::shared_lock<std::shared_mutex> lock(bl_state_mu_);
    return holds_locked(layer, expert);
}

bool RemoteExperts::holds_locked(int64_t layer, int32_t expert) const {
    if (!physically_holds_locked(layer, expert)) return false;
    if (bl_ && !bl_mirror_.empty() && bl_mirror_[(size_t) layer * (size_t) n_expert_ + (size_t) expert]) return false;
#if defined(STRATA_HAVE_SEABRAID)
    return placement_view_ == nullptr || placement_view_->routes_to(layer, expert, placement_rung_);
#else
    return true;
#endif
}

bool RemoteExperts::physically_holds(int64_t layer, int32_t expert) const {
    std::shared_lock<std::shared_mutex> lock(bl_state_mu_);
    return physically_holds_locked(layer, expert);
}

bool RemoteExperts::physically_holds_locked(int64_t layer, int32_t expert) const {
    if (seabraid_) {
#if defined(STRATA_HAVE_SEABRAID)
        return seabraid_->holds(layer, expert);
#else
        return false;
#endif
    }
    if (bl_) return bl_closed_.load(std::memory_order_relaxed) == 0 && layer >= 0 && expert >= 0 && expert < n_expert_ &&
                    (size_t) layer * (size_t) n_expert_ + (size_t) expert < bl_held_.size() &&
                    bl_held_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != 0 &&
                    (bl_mirror_.empty() || bl_loss_code() == 0);
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    return cache_.slot_of(layer, expert) >= 0 && !tier_suspect_locked(layer, expert);
}

int RemoteExperts::seabraid_closed() const {
    if (seabraid_) {
#if defined(STRATA_HAVE_SEABRAID)
        return seabraid_->retired() ? 3 : 0;
#else
        return 3;
#endif
    }
    const int c = bl_closed_.load(std::memory_order_relaxed);
    return c != 0 ? c : bl_loss_code();
}

SeabraidFileFacts RemoteExperts::seabraid_file_facts() const noexcept {
    SeabraidFileFacts facts;
    if (bl_ == nullptr) return facts;
    const seabraid::Header* header = bl_->header();
    facts.io = header->file_io;
    facts.count = header->file_count;
    facts.table_id = header->file_table_id;
    facts.direct_bytes = __atomic_load_n(&header->file_direct_bytes, __ATOMIC_RELAXED);
    facts.buffered_bytes = __atomic_load_n(&header->file_buffered_bytes, __ATOMIC_RELAXED);
    facts.reads = __atomic_load_n(&header->file_reads, __ATOMIC_RELAXED);
    return facts;
}

bool RemoteExperts::drain_for_placement(std::string& err) {
    if (bl_ != nullptr && bl_pending_ && !seabraid_helper_finish(nullptr, err)) return false;
    if (seabraid_ != nullptr && private_pending_ && !seabraid_finish(err)) return false;
    return seabraid_closed() == 0;
}

bool RemoteExperts::seabraid_owns(size_t index) const {
#if defined(STRATA_HAVE_SEABRAID)
    return seabraid_ && seabraid_->owns(index);
#else
    (void) index;
    return false;
#endif
}

bool RemoteExperts::can_claim_decode(int64_t layer, int32_t expert) const {
#if defined(STRATA_HAVE_SEABRAID)
    return seabraid_ && !seabraid_->retired() && remote_opt_ != nullptr && remote_opt_->active() &&
           remote_opt_->weights_ != nullptr && holds(layer, expert);
#else
    (void) layer; (void) expert;
    return false;
#endif
}

bool RemoteExperts::seabraid_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                                   const float* router_weights, const int32_t* kind, const int32_t* primary_res,
                                   const uint8_t* helper_skip, std::string& err) {
#if !defined(STRATA_HAVE_SEABRAID)
    (void) layer; (void) x; (void) ids; (void) n_tok; (void) k;
    (void) router_weights; (void) kind; (void) primary_res; (void) helper_skip;
    err = "private Qwen adapter was not linked";
    return false;
#else
    private_rows_lost_ = false;
    private_pending_ = false;
    private_tokens_ = n_tok;
    private_k_ = k;
    private_lost_.clear();
    if (!seabraid_ || seabraid_->retired()) return true;
    if (remote_opt_ == nullptr || !remote_opt_->active())
        router_weights = nullptr;
    else {
        if (remote_opt_->tokens_ != n_tok) {
            err = "private Qwen helper window does not match the remote reducer token count";
            return false;
        }
        router_weights = remote_opt_->weights_;
    }

    if (layer < 0 || layer >= strata::core::kCompiledGeometry.n_layers ||
        x == nullptr || ids == nullptr || n_tok <= 0 || k <= 0 || n_tok > strata::kernels::kWindowMaxT ||
        k != strata::core::kCompiledGeometry.n_expert_used ||
        static_cast<uint64_t>(n_tok) > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(k)) {
        err = "private Qwen decode received unsupported layer or window geometry";
        return false;
    }
    const size_t picks = static_cast<size_t>(n_tok * k);
    std::vector<uint8_t> submitted(picks, 0);
    std::vector<int32_t> filtered_kind;
    const int32_t* begin_kind = kind;
    if (helper_skip != nullptr) {
        filtered_kind.resize(picks);
        for (size_t i = 0; i < picks; ++i)
            filtered_kind[i] = helper_skip[i] ? 2 : (kind == nullptr ? -1 : kind[i]);
        begin_kind = filtered_kind.data();
    }
    for (size_t i = 0; i < picks; ++i) {
        const int32_t expert = ids[i];
        if (helper_skip != nullptr && helper_skip[i]) continue;
        if (expert < 0 || expert >= n_expert_) continue;
        const int32_t primary_slot = primary_res == nullptr
            ? -1 : primary_res[static_cast<size_t>(layer) * static_cast<size_t>(n_expert_) + static_cast<size_t>(expert)];
        if (private_decode::can_claim(kind == nullptr ? -1 : kind[i], primary_slot,
                                      holds(layer, expert), router_weights != nullptr))
            submitted[i] = 1;
    }

    if (!seabraid_->begin(layer, x, ids, router_weights, n_tok, k, begin_kind, primary_res, err)) {
        private_lost_.capture(submitted);
        private_rows_lost_ = !private_lost_.empty();
        private_pending_ = false;
        std::fprintf(stderr, "strata: private Qwen helper could not submit layer %lld: %s; replaying on CPU\n",
                     static_cast<long long>(layer), err.c_str());
        err.clear();
        disable_seabraid();
        return true;
    }
    private_lost_.capture(submitted);
    bool any = false;
    for (size_t i = 0; i < picks; ++i) {
        const bool actual = seabraid_->owns(i);
        any = any || actual;
        if (actual != (submitted[i] != 0)) {
            err = "private Qwen helper accepted a different pick mask than the verifier admitted";
            private_lost_.clear();
            std::fill(submitted.begin(), submitted.end(), 0);
            for (size_t j = 0; j < picks; ++j)
                if (seabraid_->owns(j)) submitted[j] = 1;
            private_lost_.capture(submitted);
            disable_seabraid();
            private_rows_lost_ = std::any_of(submitted.begin(), submitted.end(), [](uint8_t value) { return value != 0; });
            private_pending_ = false;
            return true;
        }
    }
    if (any) {
        private_pending_ = true;
        computed_ += static_cast<int64_t>(std::count(submitted.begin(), submitted.end(), uint8_t{1}));
        ++launched_layers_;
        full_row_bytes_ += static_cast<uint64_t>(picks) * static_cast<uint64_t>(strata::core::kCompiledGeometry.n_embd) * sizeof(float);
    }
    return true;
#endif
}

bool RemoteExperts::seabraid_finish(std::string& err) {
#if !defined(STRATA_HAVE_SEABRAID)
    err = "private Qwen adapter was not linked";
    return false;
#else
    if (!private_pending_) return true;
    const auto start = std::chrono::steady_clock::now();
    if (RouteHist::get().on()) ms_own_ += std::chrono::duration<double, std::milli>(start - begin_end_).count();
    const float* rows = nullptr;
    if (!seabraid_->finish(rows, err) || rows == nullptr) {
        private_rows_lost_ = !private_lost_.empty();
        private_pending_ = false;
        std::fprintf(stderr, "strata: private Qwen helper could not finish: %s; replaying on CPU\n", err.c_str());
        disable_seabraid();
        ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return true;
    }
    const int64_t tokens = private_tokens_;
    const int64_t hidden = strata::core::kCompiledGeometry.n_embd;
    if (remote_opt_ == nullptr || !remote_opt_->active() || private_k_ != strata::core::kCompiledGeometry.n_expert_used ||
        tokens <= 0 || tokens > strata::kernels::kWindowMaxT ||
        !std::all_of(rows, rows + tokens * hidden, [](float value) { return std::isfinite(value); })) {
        err = "private Qwen helper returned malformed or non-finite weighted rows";
        private_rows_lost_ = !private_lost_.empty();
        private_pending_ = false;
        std::fprintf(stderr, "strata: %s; replaying on CPU\n", err.c_str());
        disable_seabraid();
        ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return true;
    }
    remote_opt_->accumulate(rows, *this);
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    private_lost_.clear();
    private_pending_ = false;
    return true;
#endif
}

}  // namespace strata::core
