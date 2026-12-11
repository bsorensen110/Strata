// src/kernels/loop_adapter_test.cpp - Host unit tests for LoopCD-Hidden <think> gating,
// loop cache key derivation, and T=1 vs T=N conversation-cache / spill / file isolation.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/loop_adapter_detail.hpp"
#include "strata/program/loop_batch_budget.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

strata::core::SavedConversation make_saved(std::vector<int32_t> ids, uint64_t loop_key, bool cvec = true,
                                           size_t kv_bytes = 64) {
    strata::core::SavedConversation s;
    s.cvec = cvec;
    s.loop_key = loop_key;
    s.live.ids = ids;
    s.live.gdn.resize(16, uint8_t(loop_key & 0xffu));
    strata::core::ConversationKv kv;
    kv.cells = (int64_t) ids.size();
    kv.k.resize(kv_bytes, uint8_t(loop_key & 0xffu));
    kv.v.resize(kv_bytes, uint8_t((loop_key >> 8) & 0xffu));
    s.kv.push_back(std::move(kv));
    return s;
}

void test_think_mask_semantics() {
    using namespace strata::kernels;
    constexpr int32_t TS = 248068;
    constexpr int32_t TE = 248069;
    constexpr float W = 0.75f;

    // Outside -> <think> (on) -> inside (on) -> </think> (off) -> answer (off)
    // Matches vllm_looped_qwen38 compute_thinking_token_mask(default_thinking=False, include_end_token=False).
    const std::vector<int64_t> seq = {10, 20, TS, 30, 40, TE, 50, 60, TE, TS, 70, TS, 80, TE, 90};
    const std::vector<float> want = {0.0f, 0.0f, W, W, W, 0.0f, 0.0f, 0.0f, 0.0f, W, W, W, W, 0.0f, 0.0f};
    std::vector<float> got(seq.size(), -1.0f);

    const bool end_state = loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, true, TS, TE, false, got.data());
    CHECK(!end_state);
    for (size_t i = 0; i < seq.size(); ++i) CHECK(got[i] == want[i]);
    CHECK(loop_think_state_after(seq.data(), (int64_t) seq.size(), TS, TE, false) == false);
    CHECK(loop_think_state_after(seq.data(), 4, TS, TE, false) == true);   // after [10, 20, TS, 30]
    CHECK(loop_think_state_after(seq.data(), 6, TS, TE, false) == false);  // after [..., TE]

    // Chunked prefill boundary equivalence across every chunk size 1..seq.size().
    for (size_t chunk = 1; chunk <= seq.size(); ++chunk) {
        std::vector<float> chunked(seq.size(), -1.0f);
        bool st = false;
        for (size_t pos = 0; pos < seq.size(); pos += chunk) {
            const int64_t len = (int64_t) std::min(chunk, seq.size() - pos);
            st = loop_cd_fill_omega(seq.data() + pos, len, W, true, TS, TE, st, chunked.data() + pos);
        }
        CHECK(st == end_state);
        for (size_t i = 0; i < seq.size(); ++i) CHECK(chunked[i] == want[i]);
    }

    // Speculative decode verify window accept/reject rollback semantics.
    // Suppose committed state is in_thinking=true and the drafted window is [101, </think>, 102, 103].
    const int32_t win[4] = {101, TE, 102, 103};
    float w_om[4] = {-1, -1, -1, -1};
    const bool after_all = loop_cd_fill_omega(win, 4, W, true, TS, TE, true, w_om);
    CHECK(!after_all);
    CHECK(w_om[0] == W);
    CHECK(w_om[1] == 0.0f);
    CHECK(w_om[2] == 0.0f);
    CHECK(w_om[3] == 0.0f);
    // If verifier rejects draft </think> (commit n_keep=1), thinking state stays ON.
    CHECK(loop_think_state_after(win, 1, TS, TE, true) == true);
    // If verifier accepts </think> (commit n_keep=2), thinking state turns OFF.
    CHECK(loop_think_state_after(win, 2, TS, TE, true) == false);

    // Direct (enable_thinking=false) Qwen3.8 prompt ending with <think>\n\n</think>\n\n:
    // Answer tokens after </think> all get 0.0f.
    const std::vector<int64_t> direct_prompt = {1, 2, TS, 271, TE, 271};
    const bool after_direct = loop_think_state_after(direct_prompt.data(), (int64_t) direct_prompt.size(), TS, TE, false);
    CHECK(!after_direct);
    const int32_t answer_toks[3] = {500, 501, 502};
    float ans_om[3] = {-1, -1, -1};
    CHECK(!loop_cd_fill_omega(answer_toks, 3, W, true, TS, TE, after_direct, ans_om));
    for (float v : ans_om) CHECK(v == 0.0f);

    // Unconditional legacy mode (cd_thinking=false): every token receives W.
    std::vector<float> uncond(seq.size(), -1.0f);
    CHECK(loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, false, TS, TE, false, uncond.data()) == false);
    for (float v : uncond) CHECK(v == W);

    // Invalid think IDs (equal or negative) safely fall back to unconditional / no-op transition.
    std::vector<float> bad(seq.size(), -1.0f);
    CHECK(loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, true, TS, TS, false, bad.data()) == false);
    for (float v : bad) CHECK(v == W);
    CHECK(loop_think_state_after(seq.data(), (int64_t) seq.size(), -1, TE, false) == false);
}

void test_loop_cache_keys() {
    using namespace strata::kernels;
    constexpr int32_t TS = 248068;
    constexpr int32_t TE = 248069;

    // Unloaded adapter always produces key 0.
    CHECK(loop_cache_key_for(false, 1, 0.0f, false, TS, TE) == 0);
    CHECK(loop_cache_key_for(false, 2, 1.0f, true, TS, TE) == 0);

    // Loaded adapter with T=1 bypass always produces key 1, invariant to LoopCD knobs.
    CHECK(loop_cache_key_for(true, 1, 0.0f, false, TS, TE) == 1);
    CHECK(loop_cache_key_for(true, 1, 1.5f, true, TS, TE) == 1);
    CHECK(loop_cache_key_for(true, 1, 0.5f, false, 10, 11) == 1);

    // Loaded adapter with T >= 2 produces keys >= 2, distinguishing passes, omega, thinking gating, and think IDs.
    const uint64_t k_t2_0_off = loop_cache_key_for(true, 2, 0.0f, false, TS, TE);
    const uint64_t k_t2_0_on = loop_cache_key_for(true, 2, 0.0f, true, TS, TE);
    const uint64_t k_t2_neg0 = loop_cache_key_for(true, 2, -0.0f, false, TS, TE);
    const uint64_t k_t2_cd_off = loop_cache_key_for(true, 2, 0.5f, false, TS, TE);
    const uint64_t k_t2_cd_on = loop_cache_key_for(true, 2, 0.5f, true, TS, TE);
    const uint64_t k_t2_cd_other_ids = loop_cache_key_for(true, 2, 0.5f, true, 100, 101);
    const uint64_t k_t2_cd1_on = loop_cache_key_for(true, 2, 1.0f, true, TS, TE);
    const uint64_t k_t3_0 = loop_cache_key_for(true, 3, 0.0f, false, TS, TE);

    CHECK(k_t2_0_off >= 2);
    CHECK(k_t2_0_off == k_t2_0_on);   // omega == 0 makes cd_thinking a no-op
    CHECK(k_t2_0_off == k_t2_neg0);   // -0.0f == +0.0f
    CHECK(k_t2_0_off != k_t2_cd_off);
    CHECK(k_t2_cd_off != k_t2_cd_on);
    CHECK(k_t2_cd_on != k_t2_cd_other_ids);
    CHECK(k_t2_cd_on != k_t2_cd1_on);
    CHECK(k_t2_0_off != k_t3_0);
}

void test_loop_batch_mode_and_budget() {
    using strata::kernels::LoopAdapterRole;
    using strata::kernels::prefill_loop_role;
    using strata::kernels::loop_adapter_role_index;
    using strata::kernels::loop_adapter_roles_are_distinct;
    using strata::kernels::loop_adapter_role_scratch_bytes;
    using strata::kernels::loop_adapter_contexts_are_separate;
    int verifier_context = 0, prefill_context = 0;
    CHECK(loop_adapter_role_index(LoopAdapterRole::Verifier) == 0);
    CHECK(loop_adapter_role_index(LoopAdapterRole::Prefill) == 1);
    CHECK(prefill_loop_role(false, false) == LoopAdapterRole::Verifier);
    CHECK(prefill_loop_role(false, true) == LoopAdapterRole::Verifier);
    CHECK(prefill_loop_role(true, false) == LoopAdapterRole::Verifier);
    CHECK(prefill_loop_role(true, true) == LoopAdapterRole::Prefill);
    CHECK(loop_adapter_roles_are_distinct(LoopAdapterRole::Verifier, LoopAdapterRole::Prefill));
    CHECK(loop_adapter_contexts_are_separate(&verifier_context, &prefill_context));
    CHECK(!loop_adapter_contexts_are_separate(&verifier_context, &verifier_context));
    CHECK(!loop_adapter_contexts_are_separate(nullptr, &prefill_context));
    CHECK(loop_adapter_role_scratch_bytes(4, 10240, 0) == 21237760);
    CHECK(loop_adapter_role_scratch_bytes(4, 10240, 8192) == 21237760 + 1024 * 8192);

    using strata::kernels::loop_batch_active;
    CHECK(!loop_batch_active(false, 2));
    CHECK(!loop_batch_active(true, 1));   // T=1 must select the stock batch bank even with an adapter loaded.
    CHECK(loop_batch_active(true, 2));

    using strata::program::loop_batch_layout_fits;
    CHECK(loop_batch_layout_fits(140, 40, 50, 2));
    CHECK(!loop_batch_layout_fits(139, 40, 50, 2));
    CHECK(!loop_batch_layout_fits(39, 40, 50, 0));   // late reserve can fail after the slots have already been carved
    CHECK(loop_batch_layout_fits(40, 40, 50, 0));
    CHECK(!loop_batch_layout_fits(std::numeric_limits<uint64_t>::max(), 0, (uint64_t{1} << 63), 2));
}

void test_loop_batch_think_prefixes() {
    using namespace strata::kernels;
    constexpr int32_t ts = 248068, te = 248069;
    const int32_t rows[] = {41, te, ts, 42};
    float omega[4] = {};
    CHECK(!loop_cd_fill_omega(rows, 2, 0.5f, true, ts, te, true, omega));
    CHECK(loop_cd_fill_omega(rows + 2, 2, 1.5f, true, ts, te, false, omega + 2));
    CHECK(omega[0] == 0.5f && omega[1] == 0.0f && omega[2] == 1.5f && omega[3] == 1.5f);
    // The first slot rejected its end marker; the second accepted its start marker.
    CHECK(loop_think_state_after(rows, 1, ts, te, true));
    CHECK(loop_think_state_after(rows + 2, 1, ts, te, false));
}

void test_cache_and_spill_isolation(bool batch) {
    using namespace strata::core;
    using namespace strata::kernels;

    const uint64_t stock = loop_cache_key_for(true, 1, 0.0f, false, 248068, 248069);
    const uint64_t loop = loop_cache_key_for(true, 2, 0.5f, true, 248068, 248069);
    const uint64_t k1 = batch ? loop_slot_cache_key(stock, 0) : stock;
    const uint64_t k2 = batch ? loop_slot_cache_key(loop, 0) : loop;
    const uint64_t other_slot = loop_slot_cache_key(loop, kLoopBatchSlotLimit - 1);
    const uint64_t main_slot = loop_slot_cache_key(loop, -1);

    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<int32_t> extended = prompt;
    extended.push_back(90);
    const std::vector<int64_t> extended64(extended.begin(), extended.end());

    // 1. ConversationCache RAM tier isolation.
    ConversationCache cache(4 * 1024 * 1024, 4);
    CHECK(cache.put(make_saved(prompt, k1)));
    CHECK(cache.put(make_saved(prompt, k2)));
    CHECK(cache.size() == 2);

    const auto m1 = cache.best(extended64, {}, true, k1);
    const auto m2 = cache.best(extended64, {}, true, k2);
    const auto m0 = cache.best(extended64, {}, true, 0);
    CHECK(m1.tokens == (int64_t) prompt.size());
    CHECK(m2.tokens == (int64_t) prompt.size());
    CHECK(m1.serial != m2.serial);
    CHECK(m0.tokens == 0);
    if (batch) {
        CHECK(cache.best(extended64, {}, true, other_slot).tokens == 0);
        CHECK(cache.best(extended64, {}, true, main_slot).tokens == 0);
    }

    // Dropping superseded entries for k1 must NOT drop k2.
    CHECK(cache.drop_superseded(extended, {}, {}, true, nullptr, k1) == 1);
    CHECK(cache.size() == 1);
    CHECK(cache.best(extended64, {}, true, k1).tokens == 0);
    CHECK(cache.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());

    // Retained KV reuse must NOT cross loop_key boundaries.
    auto make_kvs = [&]() {
        std::vector<ConversationKv> kvs(1);
        kvs[0].cells = (int64_t) prompt.size();
        kvs[0].k.resize(32, 0xaa);
        kvs[0].v.resize(32, 0xbb);
        return kvs;
    };
    cache.retain(make_kvs(), (int64_t) prompt.size(), {}, prompt, k1);
    CHECK(cache.has_reuse_for(prompt, k1));
    CHECK(!cache.has_reuse_for(prompt, k2));
    CHECK(cache.take_reuse_for(prompt, k2).kv.empty());
    cache.retain(make_kvs(), (int64_t) prompt.size(), {}, prompt, k1);
    CHECK(!cache.take_reuse_for(prompt, k1).kv.empty());

    // 2. Session file round-trip, including an additional pass's opaque GDN and QSA data.
    const std::filesystem::path tmp_root =
        std::filesystem::temp_directory_path() / ("strata_loop_adapter_test_" + std::to_string((long long) std::rand()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    std::filesystem::create_directories(tmp_root, ec);

    SessionFileIdentity id;
    id.model = 0x1111222233334444ull;
    id.config = 0x5555666677778888ull;
    SessionReadLimits lim;
    lim.max_file_bytes = 64ull << 20;

    for (uint64_t lk : {uint64_t(0), k1, k2}) {
        const std::filesystem::path p = tmp_root / ("sess_" + std::to_string(lk) + ".strata");
        SavedConversation out = make_saved(prompt, lk);
        if (batch && lk == k2) {
            out.live.gdn.insert(out.live.gdn.end(), 16, 0xe7);
            auto extra = out.kv.front();
            extra.k.assign(64, 0x53);
            extra.v.assign(64, 0xa6);
            out.kv.push_back(std::move(extra));
        }
        std::string err;
        size_t nbytes = 0;
        CHECK(session_file_write(p.string(), out, id, nbytes, err));
        SavedConversation in;
        size_t rbytes = 0;
        CHECK(session_file_read(p.string(), id, in, rbytes, err, lim));
        CHECK(in.loop_key == lk);
        CHECK(in.live.ids == prompt);
        CHECK(in.live.gdn == out.live.gdn);
        CHECK(in.kv.size() == out.kv.size());
        if (batch && lk == k2 && in.kv.size() == out.kv.size()) {
            CHECK(in.kv.back().k == out.kv.back().k);
            CHECK(in.kv.back().v == out.kv.back().v);
        }
    }

    // 3. ConversationSpill SSD tier isolation + persistence reopen.
    const std::filesystem::path spill_dir = tmp_root / "spill";
    std::string serr;
    {
        ConversationSpill spill;
        CHECK(spill.open(spill_dir, 16ull << 20, serr, nullptr, &id));
        CHECK(spill.put(make_saved(prompt, k1), id, serr));
        CHECK(spill.put(make_saved(prompt, k2), id, serr));
        CHECK(spill.size() == 2);

        const auto b1 = spill.best(extended64, {}, true, k1);
        const auto b2 = spill.best(extended64, {}, true, k2);
        const auto b0 = spill.best(extended64, {}, true, 0);
        CHECK(b1.tokens == (int64_t) prompt.size());
        CHECK(b2.tokens == (int64_t) prompt.size());
        CHECK(b1.serial != b2.serial);
        CHECK(b0.tokens == 0);
        spill.close();
    }
    {
        // Reopen persistent spill directory and confirm loop_key metadata survived SPM2 reload.
        ConversationSpill spill;
        size_t adopted = 0;
        CHECK(spill.open(spill_dir, 16ull << 20, serr, nullptr, &id, &adopted));
        CHECK(adopted == 2);
        CHECK(spill.best(extended64, {}, true, k1).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, 0).tokens == 0);
        if (batch) {
            CHECK(spill.best(extended64, {}, true, other_slot).tokens == 0);
            CHECK(spill.best(extended64, {}, true, main_slot).tokens == 0);
        }
        // Supersede k1 only; k2 must remain on SSD.
        CHECK(spill.drop_superseded(extended, {}, true, k1).size() == 1);
        CHECK(spill.best(extended64, {}, true, k1).tokens == 0);
        CHECK(spill.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
        spill.close();
    }

    std::filesystem::remove_all(tmp_root, ec);
}

void test_sidecar_parser() {
    using namespace strata::kernels::detail;

    // 1. Prefer loop_config fields over top-level, case-insensitive T_max/t_max.
    {
        const std::string j = R"({
            "core_start": 4,
            "t_max": 5,
            "loop_config": {
                "core_start": 16,
                "core_end": 32,
                "num_passes": 2,
                "max_passes": 8,
                "T_max": 9,
                "lora_alpha": 32.0,
                "coda_lora_layers": 8,
                "per_pass_conditioning": false,
                "mode": "gated_workspace"
            }
        })";
        LoopSidecarConfig sc;
        CHECK(parse_loop_sidecar_json(j, sc));
        CHECK(sc.core_start == 16);
        CHECK(sc.core_end == 32);
        CHECK(sc.num_passes == 2);
        CHECK(sc.max_passes == 8);
        CHECK(sc.t_max == 9);
        CHECK(sc.coda_lora_layers == 8);
        CHECK(sc.lora_alpha == 32.0f);
        CHECK(sc.per_pass_conditioning == false);
        CHECK(sc.mode == "gated_workspace");
    }

    // 2. null or missing T_max/t_max falls back to max_passes + 1 (never silently 3).
    {
        const std::string j_null = R"({"T_max": null, "loop_config": {"max_passes": 6, "t_max": null}})";
        LoopSidecarConfig sc1;
        CHECK(parse_loop_sidecar_json(j_null, sc1));
        CHECK(sc1.max_passes == 6);
        CHECK(sc1.t_max == 7);

        const std::string j_missing = R"({"loop_config": {"core_start": 12, "core_end": 28, "max_passes": 8}})";
        LoopSidecarConfig sc2;
        CHECK(parse_loop_sidecar_json(j_missing, sc2));
        CHECK(sc2.core_start == 12);
        CHECK(sc2.core_end == 28);
        CHECK(sc2.max_passes == 8);
        CHECK(sc2.t_max == 9);
    }

    // 3. Real ckpt_final.json if present on host.
    const std::string real_json = "/home/soren/scratch/looped-next-plan/ckpt/ckpt_final.json";
    std::ifstream jf(real_json);
    if (jf) {
        std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
        LoopSidecarConfig sc;
        CHECK(parse_loop_sidecar_json(jtxt, sc));
        CHECK(sc.core_start == 16);
        CHECK(sc.core_end == 32);
        CHECK(sc.num_passes == 2);
        CHECK(sc.max_passes == 8);
        CHECK(sc.t_max == 9);
        CHECK(sc.coda_lora_layers == 8);
        CHECK(sc.lora_alpha == 32.0f);
        CHECK(sc.per_pass_conditioning == true);
        CHECK(sc.mode == "gated_workspace");
        std::printf("sidecar_real_json: core=[%d,%d) passes=%d max_passes=%d t_max=%d mode=%s\n",
                    sc.core_start, sc.core_end, sc.num_passes, sc.max_passes, sc.t_max, sc.mode.c_str());
    }
}

void test_vhead_reorder() {
    using namespace strata::kernels;
    using namespace strata::kernels::detail;

    const GdnVheadGeometry geom{16, 48, 128};
    std::string err;
    CHECK(verify_vhead_reorder_selfcheck(geom, err));

    // Invalid geometry must fail selfcheck.
    {
        std::string bad_err;
        CHECK(!verify_vhead_reorder_selfcheck(GdnVheadGeometry{16, 47, 128}, bad_err));
    }

    const std::vector<int> map1 = build_vhead_reorder_map(16, 48, 1);
    const std::vector<int> map128 = build_vhead_reorder_map(16, 48, 128);
    CHECK(map1.size() == 48);
    CHECK(map128.size() == 6144);

    // Fixed-point-exactly-2 check: h=0 and h=47 stay put, 46 of 48 move.
    int fixed = 0;
    for (int h = 0; h < 48; ++h) {
        if (map1[(size_t) h] == h) ++fixed;
    }
    CHECK(fixed == 2);
    CHECK(map1[0] == 0);
    CHECK(map1[47] == 47);

    // Numeric equivalence check: HF forward -> converter v-head perm == Strata pre-reordered LoRA forward.
    auto make_vals = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = float((int32_t) (s >> 16) - 32768) / 32768.0f;
        }
        return v;
    };
    auto matvec_lora = [](const std::vector<float>& x, const std::vector<float>& a, const std::vector<float>& b,
                           const std::vector<float>& gate_scale, int in_dim, int out_dim, int rank) {
        std::vector<float> h((size_t) rank, 0.0f);
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int k = 0; k < in_dim; ++k) acc += (double) x[(size_t) k] * (double) a[(size_t) r * in_dim + k];
            h[(size_t) r] = float(acc) * gate_scale[(size_t) r];
        }
        std::vector<float> y((size_t) out_dim, 0.0f);
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) acc += (double) h[(size_t) r] * (double) b[(size_t) o * rank + r];
            y[(size_t) o] = float(acc);
        }
        return y;
    };

    constexpr int R = 16;
    constexpr int H = 2560;
    const std::vector<float> gate_scale = make_vals(R, 11u);
    const std::vector<float> x_h = make_vals(H, 22u);

    // 1. in_proj_qkv: rows [4096:10240] permuted, [0:4096) invariant, lora_a invariant.
    {
        const std::vector<float> a0 = make_vals((size_t) R * H, 101u);
        const std::vector<float> b0 = make_vals((size_t) 10240 * R, 102u);
        std::vector<float> a = a0, b = b0;
        bool reordered = false;
        CHECK(reorder_gdn_lora_for_gguf(LoopTarget::kGdnQkv, geom, R, H, 10240, a, b, err, &reordered));
        CHECK(reordered);
        CHECK(a == a0);
        for (size_t i = 0; i < (size_t) 4096 * R; ++i) CHECK(b[i] == b0[i]);
        const std::vector<float> y_hf = matvec_lora(x_h, a0, b0, gate_scale, H, 10240, R);
        const std::vector<float> y_st = matvec_lora(x_h, a, b, gate_scale, H, 10240, R);
        for (int o = 0; o < 4096; ++o) CHECK(std::fabs(y_st[(size_t) o] - y_hf[(size_t) o]) == 0.0f);
        for (int o = 0; o < 6144; ++o) {
            CHECK(std::fabs(y_st[(size_t) (4096 + o)] - y_hf[(size_t) (4096 + map128[(size_t) o])]) == 0.0f);
        }
    }

    // 2. in_proj_z: all 6144 rows permuted, lora_a invariant.
    {
        const std::vector<float> a0 = make_vals((size_t) R * H, 201u);
        const std::vector<float> b0 = make_vals((size_t) 6144 * R, 202u);
        std::vector<float> a = a0, b = b0;
        bool reordered = false;
        CHECK(reorder_gdn_lora_for_gguf(LoopTarget::kGdnZ, geom, R, H, 6144, a, b, err, &reordered));
        CHECK(reordered);
        CHECK(a == a0);
        const std::vector<float> y_hf = matvec_lora(x_h, a0, b0, gate_scale, H, 6144, R);
        const std::vector<float> y_st = matvec_lora(x_h, a, b, gate_scale, H, 6144, R);
        for (int o = 0; o < 6144; ++o) CHECK(std::fabs(y_st[(size_t) o] - y_hf[(size_t) map128[(size_t) o]]) == 0.0f);
    }

    // 3. in_proj_a & in_proj_b: all 48 rows (head_dim=1) permuted, lora_a invariant.
    for (LoopTarget tgt : {LoopTarget::kGdnA, LoopTarget::kGdnB}) {
        const std::vector<float> a0 = make_vals((size_t) R * H, 301u + (uint32_t) tgt);
        const std::vector<float> b0 = make_vals((size_t) 48 * R, 302u + (uint32_t) tgt);
        std::vector<float> a = a0, b = b0;
        bool reordered = false;
        CHECK(reorder_gdn_lora_for_gguf(tgt, geom, R, H, 48, a, b, err, &reordered));
        CHECK(reordered);
        CHECK(a == a0);
        const std::vector<float> y_hf = matvec_lora(x_h, a0, b0, gate_scale, H, 48, R);
        const std::vector<float> y_st = matvec_lora(x_h, a, b, gate_scale, H, 48, R);
        for (int o = 0; o < 48; ++o) CHECK(std::fabs(y_st[(size_t) o] - y_hf[(size_t) map1[(size_t) o]]) == 0.0f);
    }

    // 4. out_proj: all 6144 columns of lora_a permuted, lora_b invariant.
    {
        const std::vector<float> x_v_hf = make_vals(6144, 400u);
        std::vector<float> x_v_tiled(6144);
        for (int i = 0; i < 6144; ++i) x_v_tiled[(size_t) i] = x_v_hf[(size_t) map128[(size_t) i]];
        const std::vector<float> a0 = make_vals((size_t) R * 6144, 401u);
        const std::vector<float> b0 = make_vals((size_t) H * R, 402u);
        std::vector<float> a = a0, b = b0;
        bool reordered = false;
        CHECK(reorder_gdn_lora_for_gguf(LoopTarget::kGdnOut, geom, R, 6144, H, a, b, err, &reordered));
        CHECK(reordered);
        CHECK(b == b0);
        const std::vector<float> y_hf = matvec_lora(x_v_hf, a0, b0, gate_scale, 6144, H, R);
        const std::vector<float> y_st = matvec_lora(x_v_tiled, a, b, gate_scale, 6144, H, R);
        for (int o = 0; o < H; ++o) CHECK(std::fabs(y_st[(size_t) o] - y_hf[(size_t) o]) < 1e-4f);
    }

    // 5. Non-GDN targets remain bit-identical.
    for (LoopTarget tgt : {LoopTarget::kQsaQ, LoopTarget::kQsaV, LoopTarget::kMoeGate, LoopTarget::kShGate}) {
        const std::vector<float> a0 = make_vals((size_t) R * H, 501u);
        const std::vector<float> b0 = make_vals((size_t) 512 * R, 502u);
        std::vector<float> a = a0, b = b0;
        bool reordered = true;
        CHECK(reorder_gdn_lora_for_gguf(tgt, geom, R, H, 512, a, b, err, &reordered));
        CHECK(!reordered);
        CHECK(a == a0);
        CHECK(b == b0);
    }
}

void test_dflash_bridges_inventory() {
    using namespace strata::kernels::detail;
    const auto names = dflash_bridge_names();
    CHECK(names.size() == 9);
    std::set<std::string> present(names.begin(), names.end());
    CHECK(missing_dflash_bridges(present).empty());
    std::vector<std::string> all_names = names;
    all_names.push_back("unexpected.extra_tensor");
    const std::set<std::string> consumed = present;
    std::vector<std::string> bridges, other;
    partition_unread_loop_tensors(all_names, consumed, bridges, other);
    CHECK(bridges.empty());
    CHECK(other.size() == 1);
    CHECK(other[0] == "unexpected.extra_tensor");
    present.erase("dflash_bridges.layer_35.proj_b");
    const auto missing = missing_dflash_bridges(present);
    CHECK(missing.size() == 1);
    CHECK(missing[0] == "dflash_bridges.layer_35.proj_b");
    const auto message = disabled_dflash_bridges_message(missing);
    CHECK(message.find("WARN DFlash bridges disabled") != std::string::npos);
    CHECK(message.find("dflash_bridges.layer_35.proj_b") != std::string::npos);
    partition_unread_loop_tensors(all_names, {}, bridges, other);
    CHECK(bridges.size() == 9);
    log_unread_loop_tensors(bridges, other);
    CHECK(dflash_bridges_enabled(nullptr));
    CHECK(!dflash_bridges_enabled("0"));
    CHECK(dflash_bridges_enabled("1"));
}

std::vector<float> dflash_bridge_reference(const std::vector<float>& x, const std::vector<float>& norm,
                                           const std::vector<float>& a, const std::vector<float>& b) {
    constexpr int N = 2560, R = 64;
    float sum = 0.0f;
    for (float v : x) sum += v * v;
    const float inv = 1.0f / std::sqrt(sum / N + 1e-6f);
    std::vector<float> rank(R, 0.0f), out(x);
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < N; ++i)
            rank[r] += a[(size_t) r * N + i] * x[i] * inv * norm[i];
    for (int i = 0; i < N; ++i)
        for (int r = 0; r < R; ++r)
            out[i] += b[(size_t) i * R + r] * rank[r];
    return out;
}

void test_dflash_bridge_reference() {
    constexpr int N = 2560, R = 64;
    std::vector<float> x(N, 0.0f), norm(N, 1.0f), a(R * N, 0.0f), b(N * R, 0.0f);
    x[0] = 3.0f; x[1] = 4.0f;
    norm[0] = 2.0f; norm[1] = 0.5f;
    a[0] = 1.0f; a[1] = 1.0f; a[N] = -1.0f; a[63 * N + 1] = 2.0f;
    b[0] = 2.0f; b[63] = 3.0f; b[R + 1] = 5.0f; b[2 * R] = 1.0f;
    const float inv = 1.0f / std::sqrt(25.0f / N + 1e-6f);
    const auto out = dflash_bridge_reference(x, norm, a, b);
    CHECK(std::fabs(out[0] - (3.0f + 28.0f * inv)) < 1e-3f);
    CHECK(std::fabs(out[1] - (4.0f - 30.0f * inv)) < 1e-3f);
    CHECK(std::fabs(out[2] - 8.0f * inv) < 1e-3f);
    CHECK(out[3] == 0.0f);
    std::fill(x.begin(), x.end(), 0.0f);
    const auto zero = dflash_bridge_reference(x, norm, a, b);
    for (float v : zero) CHECK(v == 0.0f);
}

void test_loop_commit_map() {
    using namespace strata::kernels;
    // Construct a T=2 schedule matching Qwen3.8-Flash-Next (48 layers, qsa_interval=4, core=[16,32)):
    //   pass 0 [0,32):  GDN 0..23, QSA 0..7
    //   pass 1 [16,32): GDN 36..47, QSA 12..15
    //   pass 0 [32,48): GDN 24..35, QSA 8..11
    std::vector<LoopStep> plan;
    int64_t g = 0, q = 0;
    for (int64_t l = 0; l < 32; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if ((l % 4) == 3) s.qsa_slot = q++;
        else s.gdn_slot = g++;
        plan.push_back(s);
    }
    int64_t eg = 36, eq = 12;
    for (int64_t l = 16; l < 32; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 1;
        if ((l % 4) == 3) s.qsa_slot = eq++;
        else s.gdn_slot = eg++;
        plan.push_back(s);
    }
    for (int64_t l = 32; l < 48; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if ((l % 4) == 3) s.qsa_slot = q++;
        else s.gdn_slot = g++;
        plan.push_back(s);
    }

    const LoopCommitMap cmap = build_loop_commit_map(plan, 4, 0, 0);
    CHECK(cmap.gdn_contiguous);
    CHECK(cmap.qsa_contiguous);
    CHECK(cmap.gdn_layers.size() == 48);
    CHECK(cmap.qsa_layers.size() == 16);

    // Base 0..35 GDN and 0..11 QSA match physical layers 0..47 in order.
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < 48; ++l) {
        if ((l % 4) == 3) {
            CHECK(cmap.qsa_layers[(size_t) qi++] == l);
        } else {
            CHECK(cmap.gdn_layers[(size_t) gi++] == l);
        }
    }
    // Extra 36..47 GDN and 12..15 QSA match core [16,32) physical layers.
    int64_t xgi = 36, xqi = 12;
    for (int64_t l = 16; l < 32; ++l) {
        if ((l % 4) == 3) {
            CHECK(cmap.qsa_layers[(size_t) xqi++] == l);
        } else {
            CHECK(cmap.gdn_layers[(size_t) xgi++] == l);
        }
    }

    // Non-contiguous slots must report contiguous=false so caller falls back safely.
    std::vector<LoopStep> gap_plan = plan;
    gap_plan[0].gdn_slot = 99;
    const LoopCommitMap gap = build_loop_commit_map(gap_plan, 4, 0, 0);
    CHECK(!gap.gdn_contiguous);
    CHECK(gap.qsa_contiguous);
}

}  // namespace

int main() {
    test_think_mask_semantics();
    test_loop_cache_keys();
    test_loop_batch_mode_and_budget();
    test_loop_batch_think_prefixes();
    test_cache_and_spill_isolation(false);
    test_cache_and_spill_isolation(true);
    test_sidecar_parser();
    test_vhead_reorder();
    test_dflash_bridges_inventory();
    test_dflash_bridge_reference();
    test_loop_commit_map();
    std::printf("loop_adapter_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
