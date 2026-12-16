#include "fixture.hpp"

#include "strata/core/family_layout.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/loop_bootstrap_v2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/loop_traversal.hpp"
#include "lpb1.hpp"
#include "stg1.hpp"
#include "loop_session.hpp"
#include "../../src/mgpu/json_lite.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string_view>
#include <set>
#include <vector>

namespace strata::loop_bench {
namespace {

#include "helper_geometry_oracle.inc"

namespace fs = std::filesystem;
namespace core = strata::core;
namespace hj = seabraid::helper;
namespace json = strata::mgpu::json;
constexpr uint32_t kSeed = 0x5eab;

bool copy_host(void* dst, const void* src, size_t size, bool, void*, std::string&) {
    std::memmove(dst, src, size);
    return true;
}

bool paths_ok(const fs::path& model, const fs::path& pack, const fs::path& adapter, std::string& error) {
    std::error_code ec;
    if (model.empty() || !fs::is_regular_file(model, ec) || ec) error = "model must name a readable GGUF file";
    else if (pack.empty() || !fs::is_directory(pack, ec) || ec) error = "pack must name a directory";
    else if (adapter.empty() || !fs::is_regular_file(adapter, ec) || ec) error = "adapter must name a file";
    else if (!std::ifstream(adapter, std::ios::binary)) error = "cannot read adapter file";
    else return true;
    return false;
}

bool model_config(const fs::path& path, core::ModelGeometry& g, strata::kernels::RopeScaling& rope,
                  std::string& error) {
    try {
        strata::GgufFile f(path.string());
        error = strata::check_engine_architecture(f);
        if (!error.empty()) return false;
        int64_t top_k = 0;
        if (!core::geometry_from_gguf(f, g, top_k, error)) return false;
        error = core::compiled_geometry_mismatch(g);
        if (!error.empty()) return false;
        if (top_k > INT32_MAX / 16) { error = "expert count exceeds fixture geometry"; return false; }
        const auto* base = f.get("qwen4exp.rope.freq_base");
        const auto* scaling = f.get("qwen4exp.rope.scaling.type");
        if (base) {
            if (!base->is_num()) { error = "GGUF rope.freq_base is not numeric"; return false; }
            if (base->num() > 1.0) rope.freq_base = base->num();
        }
        if (scaling && (scaling->type != strata::MetaType::STRING || scaling->s != "none")) {
            error = "only unscaled GGUF RoPE is supported";
            return false;
        }
        if (const char* why = strata::kernels::rope_scaling_invalid(rope)) { error = why; return false; }
        return true;
    } catch (const std::exception& e) {
        error = std::string("reading GGUF metadata: ") + e.what();
        return false;
    }
}

bool write_file(const fs::path& path, const void* data, size_t size, std::string& error) {
    std::ofstream out(path, std::ios::binary);
    if (!out || (size && !out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size)))) {
        error = "cannot write " + path.string();
        return false;
    }
    out.close();
    if (!out) { error = "cannot close " + path.string(); return false; }
    return true;
}

bool read_file(const fs::path& path, size_t limit, std::vector<uint8_t>& out, std::string& error) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (ec || size > limit) { error = "missing or oversized " + path.string(); return false; }
    out.resize(static_cast<size_t>(size));
    std::ifstream in(path, std::ios::binary);
    if (!in || (size && !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size)))) {
        error = "cannot read " + path.string();
        return false;
    }
    return true;
}

bool read_text(const fs::path& path, std::string& out, std::string& error) {
    std::vector<uint8_t> bytes;
    if (!read_file(path, 16384, bytes, error)) return false;
    out.assign(bytes.begin(), bytes.end());
    return true;
}

struct HostState {
    std::vector<float> gdn;
    std::vector<uint64_t> qsa;
    std::array<core::QsaState, 16> qsa_states{};
    core::SessionState state;

    HostState() : gdn(12 * core::loop_state_bridge_detail::kGdnBytes / sizeof(float)),
                  qsa(4 * core::loop_state_bridge_detail::kQsaBytes / sizeof(uint64_t) + 1) {
        using namespace core::loop_state_bridge_detail;
        state.max_cells = 16384;
        state.layer_lo = 0; state.layer_hi = 48;
        state.gdn_ord0 = 36; state.gdn_alloc = 12; state.gdn_state = gdn.data();
        state.qsa_ord0 = 12; state.qsa_alloc = 4; state.qsa_states = qsa_states.data();
        auto* p = reinterpret_cast<uint8_t*>(qsa.data());
        for (int i = 0; i < 4; ++i) {
            auto& s = qsa_states[12 + i];
            s.k_pool = reinterpret_cast<uint16_t*>(p); p += kQsaPoolBytes;
            s.v_pool = reinterpret_cast<uint16_t*>(p); p += kQsaPoolBytes;
            s.idx_pooled = reinterpret_cast<float*>(p); p += kQsaPooledBytes;
            s.page_table = reinterpret_cast<int32_t*>(p); p += kQsaPageBytes;
            s.idx_tail = reinterpret_cast<float*>(p); p += kQsaTailBytes;
            s.idx_dead = reinterpret_cast<float*>(p); p += kQsaDeadBytes;
            s.idx_block_pos = reinterpret_cast<int32_t*>(p); p += sizeof(int32_t);
            s.max_cells = 16384; s.n_pages = 4096; s.n_slots = 4096; s.idx_pooled_rows = 4098;
            for (int j = 0; j < 4096; ++j) s.page_table[j] = j;
        }
    }
};

}  // namespace

bool make_fixture(const fs::path& dir, const fs::path& model, const fs::path& pack, const fs::path& adapter,
                  int tokens, std::string& error) {
    error.clear();
    if (tokens < 1 || tokens > 16) { error = "token count must be 1..16"; return false; }
    if (!paths_ok(model, pack, adapter, error)) return false;
    core::ModelGeometry geometry;
    strata::kernels::RopeScaling rope;
    if (!model_config(model, geometry, rope, error)) return false;
    if (geometry.n_rot != 64) { error = "unsupported RoPE width"; return false; }
    std::error_code ec;
    if (!fs::create_directory(dir, ec)) {
        error = "fixture directory must not already exist: " + dir.string() + (ec ? ": " + ec.message() : "");
        return false;
    }
    if (!fs::create_directory(dir / "inputs", ec)) { error = "cannot create inputs: " + ec.message(); return false; }
    const fs::path in = dir / "inputs";
    const auto abs_model = fs::absolute(model, ec);
    if (ec) { error = "cannot resolve model path: " + ec.message(); return false; }
    const auto abs_pack = fs::absolute(pack, ec);
    if (ec) { error = "cannot resolve pack path: " + ec.message(); return false; }
    const auto abs_adapter = fs::absolute(adapter, ec);
    if (ec) { error = "cannot resolve adapter path: " + ec.message(); return false; }
    const std::string geom = "{\"tokens\":" + std::to_string(tokens) +
        ",\"pass\":1,\"generation\":1,\"pos0\":0,\"hidden\":2560,\"expert_slots\":" +
        std::to_string(16 * geometry.n_expert_used) + "}\n";
    std::ostringstream meta;
    meta << std::setprecision(17) << "{\"model\":" << json::quote(abs_model.string())
         << ",\"pack\":" << json::quote(abs_pack.string()) << ",\"adapter\":" << json::quote(abs_adapter.string())
         << ",\"theta\":" << rope.freq_base << ",\"n_rot\":64,\"scaling\":\"none\","
         << "\"table_rows\":16384,\"position_base\":0,\"layers\":[16,32],\"seed\":" << kSeed << "}\n";
    const std::string meta_string = meta.str();
    if (!write_file(in / "geometry.json", geom.data(), geom.size(), error) ||
        !write_file(in / "bench_meta.json", meta_string.data(), meta_string.size(), error)) return false;

    std::vector<uint8_t> acts(size_t(tokens) * 2 * 4 * 2560 * 4);
    uint32_t rng = kSeed;
    for (size_t i = 0; i < acts.size(); i += 4) {
        rng = rng * 1664525u + 1013904223u;
        const float value = static_cast<float>(static_cast<int>(rng >> 16) - 32768) / 131072.0f;
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        for (int j = 0; j < 4; ++j) acts[i + j] = static_cast<uint8_t>(bits >> (j * 8));
    }
    if (!write_file(in / "activations.bin", acts.data(), acts.size(), error)) return false;

    HostState state;
    std::vector<uint8_t> image(core::loop_bootstrap_v2_bytes());
    size_t written = 0;
    if (!core::loop_bootstrap_v2_serialize(true, geometry, state.state, rope, 1, 1, image.data(), image.size(),
                                           nullptr, copy_host, written, error)) return false;
    if (written != image.size()) { error = "bootstrap serializer wrote an unexpected length"; return false; }
    const size_t rope_offset = core::kLoopBootstrapV2HeaderBytes + core::loop_state_image_bytes();
    if (!write_file(in / "state.lsb2", image.data(), image.size(), error) ||
        !write_file(in / "rope.rcp1", image.data() + rope_offset, core::kLoopRopeConfigBytes, error)) return false;
    std::array<core::LoopPositionV2, 16> positions{};
    for (int i = 0; i < tokens; ++i) positions[size_t(i)] = {static_cast<uint64_t>(i), 0};
    std::array<uint8_t, core::kLoopPositionV2HeaderBytes + 16 * core::kLoopPositionRecordBytes> pos{};
    if (!core::loop_position_v2_serialize(true, 1, 1, 0, 16384, positions.data(), uint16_t(tokens),
                                           pos.data(), pos.size(), written, error)) return false;
    return write_file(in / "positions.lph2", pos.data(), written, error);
}

bool validate_fixture(const fs::path& dir, std::string& error) {
    error.clear();
    const fs::path in = dir / "inputs";
    std::string geometry_text, meta_text;
    BenchGeometry geometry{};
    if (!read_text(in / "geometry.json", geometry_text, error) ||
        !parse_geometry_json(geometry_text, geometry, error) ||
        !read_text(in / "bench_meta.json", meta_text, error)) return false;
    if (geometry.hidden != 2560 || geometry.pass != 1) {
        error = "unsupported loop bench geometry"; return false;
    }
    json::Value meta;
    if (!json::Parser(meta_text).parse(meta, error) || meta.type != json::Value::Object) {
        if (error.empty()) error = "bench_meta.json must be an object";
        return false;
    }
    const fs::path model = meta.str_or("model", ""), pack = meta.str_or("pack", ""), adapter = meta.str_or("adapter", "");
    if (!paths_ok(model, pack, adapter, error)) return false;
    core::ModelGeometry model_geometry;
    strata::kernels::RopeScaling rope;
    if (!model_config(model, model_geometry, rope, error)) return false;
    if (geometry.expert_slots != 16 * model_geometry.n_expert_used) {
        error = "expert slots do not match model metadata"; return false;
    }
    const auto* layers = meta.get("layers");
    if (meta.num_or("theta", 0) != rope.freq_base || meta.num_or("n_rot", 0) != 64 ||
        meta.str_or("scaling", "") != "none" || meta.num_or("table_rows", 0) != 16384 ||
        meta.num_or("position_base", -1) != 0 || !layers || layers->type != json::Value::Array ||
        layers->a.size() != 2 || layers->a[0].type != json::Value::Number ||
        layers->a[1].type != json::Value::Number || layers->a[0].n != 16 || layers->a[1].n != 32) {
        error = "bench metadata does not match supported GGUF geometry"; return false;
    }
    std::vector<uint8_t> acts, image, rc, positions;
    const size_t act_bytes = size_t(geometry.tokens) * 2 * 4 * 2560 * 4;
    if (!read_file(in / "activations.bin", act_bytes, acts, error) || acts.size() != act_bytes ||
        !read_file(in / "state.lsb2", core::loop_bootstrap_v2_bytes(), image, error) ||
        image.size() != core::loop_bootstrap_v2_bytes() ||
        !read_file(in / "rope.rcp1", core::kLoopRopeConfigBytes, rc, error) ||
        rc.size() != core::kLoopRopeConfigBytes ||
        !read_file(in / "positions.lph2", 288, positions, error)) {
        if (error.empty()) error = "fixture file size mismatch";
        return false;
    }
    hj::LoopBootstrapV2View parsed{};
    if (hj::loop_parse_bootstrap_v2(image.data(), image.size(), parsed, error) != hj::LoopProtocolParseStatus::kOk ||
        parsed.rope.theta != rope.freq_base || parsed.rope.n_rot != 64 || parsed.rope.table_rows != 16384 ||
        std::memcmp(image.data() + image.size() - rc.size(), rc.data(), rc.size()) != 0 ||
        !core::loop_state_bridge_detail::validate_image(image.data() + core::kLoopBootstrapV2HeaderBytes,
                                                         core::loop_state_image_bytes(), geometry.generation,
                                                         geometry.pass, error)) {
        if (error.empty()) error = "bootstrap or rope mismatch";
        return false;
    }
    std::vector<hj::LoopPositionRecord> records;
    seabraid::LoopStatus status = seabraid::LoopStatus::kOk;
    if (!hj::loop_parse_position_v2(positions.data(), positions.size(), geometry.tokens, geometry.generation,
                                    geometry.pass, geometry.pos0, 16384, records, status, error)) return false;
    for (const auto& pos : records) {
        if (pos.position_base != 0) { error = "unsupported position base"; return false; }
    }
    return true;
}

bool run_bench(const fs::path& dir, std::string& error) {
    if (!validate_fixture(dir, error)) return false;
    const fs::path in = dir / "inputs";
    std::string geometry_text, meta_text;
    BenchGeometry geometry{};
    if (!read_text(in / "geometry.json", geometry_text, error) ||
        !parse_geometry_json(geometry_text, geometry, error) ||
        !read_text(in / "bench_meta.json", meta_text, error)) return false;
    json::Value meta;
    if (!json::Parser(meta_text).parse(meta, error) || meta.type != json::Value::Object) {
        if (error.empty()) error = "bench_meta.json must be an object";
        return false;
    }
    const fs::path model = meta.str_or("model", "");
    const fs::path pack = meta.str_or("pack", "");
    const fs::path adapter = meta.str_or("adapter", "");
    core::ModelGeometry model_geometry;
    strata::kernels::RopeScaling rope;
    if (!model_config(model, model_geometry, rope, error)) return false;

    // Production pack entries, expert layout and adapter loader, in the same
    // entry functions used by serve: WeightTable::pool_bytes,
    // cpu::expert_layout_load and loop_adapter_load.
    std::set<std::string> skip;
    uint64_t arena_bytes = 0;
    if (!core::WeightTable::index_shape_only(pack.string(), skip, error) ||
        !core::WeightTable::pool_bytes(pack.string(), arena_bytes, error,
                                        skip.empty() ? nullptr : &skip)) return false;
    std::string expert_error;
    if (!strata::kernels::cpu::expert_layout_load(pack.string(), model_geometry.n_layers,
                                                   model_geometry.n_expert_used, expert_error)) {
        error = expert_error;
        return false;
    }
    std::string summary;
    if (!strata::kernels::loop_adapter_load(adapter.string(), 2, 0.0f,
                                             model_geometry.n_layers, model_geometry.n_embd,
                                             model_geometry.hc, summary, error)) return false;

    std::vector<uint8_t> image, acts;
    if (!read_file(in / "state.lsb2", core::loop_bootstrap_v2_bytes(), image, error) ||
        image.size() != core::loop_bootstrap_v2_bytes()) return false;
    HostState state;
    if (!core::loop_state_restore(model_geometry, state.state, geometry.generation,
                                  geometry.pass,
                                  image.data() + core::kLoopBootstrapV2HeaderBytes,
                                  core::loop_state_image_bytes(), nullptr, copy_host, error))
        return false;

    const size_t act_bytes = size_t(geometry.tokens) * 2 * 4 * 2560 * 4;
    if (!read_file(in / "activations.bin", act_bytes, acts, error) ||
        acts.size() != act_bytes) return false;
    std::vector<int32_t> pos_logical((size_t) geometry.tokens);
    std::vector<int32_t> pos_rope((size_t) geometry.tokens);
    for (int i = 0; i < geometry.tokens; ++i) {
        pos_logical[(size_t) i] = i;
        pos_rope[(size_t) i] = i;
    }
    const float* act_current = reinterpret_cast<const float*>(acts.data());
    const float* act_previous = act_current + size_t(geometry.tokens) * 4 * 2560;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        error = "eager loop stream allocation failed";
        return false;
    }
    auto final_stream = [&]() { (void) cudaStreamDestroy(stream); };
    const auto plan = strata::kernels::build_loop_schedule(model_geometry.n_layers,
                                                           model_geometry.qsa_interval,
                                                           16, 32, false);
    strata::kernels::LoopRangeContext ctx;
    ctx.stream = stream;
    ctx.state = &state.state;
    ctx.act_current = act_current;
    ctx.act_previous = act_previous;
    ctx.pos_logical = pos_logical.data();
    ctx.pos_rope = pos_rope.data();
    ctx.pass = 2;
    ctx.lo = 16;
    ctx.hi = 32;
    ctx.tokens = geometry.tokens;
    auto pre = [&](size_t sidx, int) {
        const auto& step = plan[sidx];
        if (step.run_workspace_entry)
            strata::kernels::loop_workspace_entry(act_current, act_previous,
                                                  const_cast<float*>(act_current),
                                                  step.pass - 1, geometry.tokens, stream);
        if (step.run_cross_pass_mixer)
            strata::kernels::loop_cross_pass_mixer(act_current, act_previous,
                                                   const_cast<float*>(act_current),
                                                   step.pass - 1, step.core_step,
                                                   geometry.tokens, stream);
        return true;
    };
    auto post = [&](size_t, int) { return true; };
    std::string traverse_error;
    const bool traversed = strata::kernels::loop_range_traverse(ctx, plan, 1, pre, post,
                                                                traverse_error);
    if (!traversed) {
        error = traverse_error;
        final_stream();
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        error = "eager loop completion fence failed";
        final_stream();
        return false;
    }

    std::vector<uint8_t> lpb1;
    if (!encode_lpb1(geometry.generation, 2, uint16_t(geometry.tokens),
                     reinterpret_cast<const uint8_t*>(act_current),
                     size_t(geometry.tokens) * 4 * 2560 * 4,
                     lpb1, error)) {
        final_stream();
        return false;
    }
    std::vector<uint8_t> stage_records(size_t(plan.size()) * 16);
    for (size_t i = 0; i < plan.size(); ++i) {
        uint8_t* r = stage_records.data() + i * 16;
        std::memset(r, 0, 16);
        r[0] = static_cast<uint8_t>(plan[i].pass);
        std::memcpy(r + 2, &plan[i].layer, 8);
    }
    std::vector<uint8_t> stg1;
    if (!encode_stg1(geometry.generation, 2, uint16_t(plan.size()),
                     stage_records.data(), stage_records.size(), stg1, error)) {
        final_stream();
        return false;
    }
    const bool wrote_lpb1 = write_file(dir / "pass1.bin", lpb1.data(), lpb1.size(), error);
    const bool wrote_stg1 = wrote_lpb1 &&
        write_file(dir / "stages.bin", stg1.data(), stg1.size(), error);
    final_stream();
    if (!wrote_stg1) return false;
    return true;
}

}  // namespace strata::loop_bench
