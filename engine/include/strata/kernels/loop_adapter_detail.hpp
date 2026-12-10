// include/strata/kernels/loop_adapter_detail.hpp - Host-testable JSON, sidecar, and GDN v-head helpers for loop_adapter.
#pragma once

#include "strata/kernels/loop_adapter.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::detail {

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

inline bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

struct LoopSidecarConfig {
    int core_start = 16;
    int core_end = 32;
    int num_passes = 2;
    int max_passes = 8;
    int t_max = 9;
    int coda_lora_layers = 8;
    float lora_alpha = 32.0f;
    bool per_pass_conditioning = true;
    std::string mode = "gated_workspace";
};

inline bool iequals_ascii(const std::string& a, const char* b) {
    const size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline const JsonVal* find_sidecar_field(const JsonVal& jroot, const JsonVal* lc, const char* key,
                                         bool case_insensitive = false) {
    auto lookup = [&](const JsonVal& obj) -> const JsonVal* {
        if (obj.type != JsonVal::kObj) return nullptr;
        if (!case_insensitive) {
            auto it = obj.obj.find(key);
            if (it != obj.obj.end() && it->second.type != JsonVal::kNull) return &it->second;
            return nullptr;
        }
        for (const auto& [k, v] : obj.obj) {
            if (iequals_ascii(k, key) && v.type != JsonVal::kNull) return &v;
        }
        return nullptr;
    };
    if (lc != nullptr) {
        if (const JsonVal* v = lookup(*lc)) return v;
    }
    return lookup(jroot);
}

inline bool parse_loop_sidecar_json(const std::string& jtxt, LoopSidecarConfig& out) {
    JsonVal jroot;
    if (!parse_json(jtxt, jroot) || jroot.type != JsonVal::kObj) return false;
    const JsonVal* lc = nullptr;
    auto it_lc = jroot.obj.find("loop_config");
    if (it_lc != jroot.obj.end() && it_lc->second.type == JsonVal::kObj) lc = &it_lc->second;

    auto get_int = [&](const char* k, int& dst, bool ci = false) -> bool {
        if (const JsonVal* v = find_sidecar_field(jroot, lc, k, ci); v != nullptr && v->type == JsonVal::kNum) {
            dst = static_cast<int>(v->num);
            return true;
        }
        return false;
    };
    auto get_flt = [&](const char* k, float& dst) -> bool {
        if (const JsonVal* v = find_sidecar_field(jroot, lc, k); v != nullptr && v->type == JsonVal::kNum) {
            dst = static_cast<float>(v->num);
            return true;
        }
        return false;
    };
    auto get_bool = [&](const char* k, bool& dst) -> bool {
        if (const JsonVal* v = find_sidecar_field(jroot, lc, k); v != nullptr && v->type == JsonVal::kBool) {
            dst = v->b;
            return true;
        }
        return false;
    };
    auto get_str = [&](const char* k, std::string& dst) -> bool {
        if (const JsonVal* v = find_sidecar_field(jroot, lc, k); v != nullptr && v->type == JsonVal::kStr) {
            dst = v->str;
            return true;
        }
        return false;
    };

    get_int("core_start", out.core_start);
    get_int("core_end", out.core_end);
    get_int("num_passes", out.num_passes);
    get_int("max_passes", out.max_passes);
    get_int("coda_lora_layers", out.coda_lora_layers);
    get_flt("lora_alpha", out.lora_alpha);
    get_bool("per_pass_conditioning", out.per_pass_conditioning);
    get_str("mode", out.mode);

    int parsed_tmax = 0;
    if (get_int("t_max", parsed_tmax, /*ci=*/true)) {
        out.t_max = parsed_tmax;
    } else {
        out.t_max = out.max_passes + 1;
    }
    return true;
}

struct GdnVheadGeometry {
    int num_k_heads = 16;
    int num_v_heads = 48;
    int head_dim = 128;
};

// Mirrors _LinearAttentionVReorderBase._reorder_v_heads / modify_tensors in
// engine/third_party/strata-gguf-py/converter/conversion/qwen.py (~L467-476, ~L569-618).
// Returns src_of[dst] mapping HF grouped order [num_k_heads, num_v_per_k, head_dim]
// to GGUF tiled order [num_v_per_k, num_k_heads, head_dim].
inline std::vector<int> build_vhead_reorder_map(int num_k_heads, int num_v_heads, int head_dim) {
    if (num_k_heads <= 0 || num_v_heads <= 0 || head_dim <= 0 || (num_v_heads % num_k_heads) != 0) return {};
    const int num_v_per_k = num_v_heads / num_k_heads;
    const int total = num_v_heads * head_dim;
    std::vector<int> src_of(static_cast<size_t>(total));
    for (int g = 0; g < num_v_per_k; ++g) {
        for (int k = 0; k < num_k_heads; ++k) {
            for (int d = 0; d < head_dim; ++d) {
                const int dst = (g * num_k_heads + k) * head_dim + d;
                const int src = (k * num_v_per_k + g) * head_dim + d;
                src_of[static_cast<size_t>(dst)] = src;
            }
        }
    }
    return src_of;
}

inline void permute_rows_range(const std::vector<float>& src, std::vector<float>& dst, int rows, int cols,
                               int row_offset, const std::vector<int>& map) {
    (void) rows;
    dst = src;
    const int span = static_cast<int>(map.size());
    for (int r = 0; r < span; ++r) {
        const float* srow = src.data() + static_cast<size_t>(row_offset + map[static_cast<size_t>(r)]) * cols;
        float* drow = dst.data() + static_cast<size_t>(row_offset + r) * cols;
        std::memcpy(drow, srow, static_cast<size_t>(cols) * sizeof(float));
    }
}

inline void permute_cols_all(const std::vector<float>& src, std::vector<float>& dst, int rows, int cols,
                             const std::vector<int>& map) {
    dst.resize(src.size());
    for (int r = 0; r < rows; ++r) {
        const float* srow = src.data() + static_cast<size_t>(r) * cols;
        float* drow = dst.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) drow[c] = srow[map[static_cast<size_t>(c)]];
    }
}

inline bool verify_vhead_reorder_selfcheck(const GdnVheadGeometry& geom, std::string& err) {
    if (geom.num_k_heads <= 0 || geom.num_v_heads <= 0 || geom.head_dim <= 0 ||
        (geom.num_v_heads % geom.num_k_heads) != 0) {
        err = "loop_adapter: vhead selfcheck failed: invalid GDN head geometry";
        return false;
    }
    if (geom.num_k_heads == geom.num_v_heads) return true;
    const std::vector<int> map1 = build_vhead_reorder_map(geom.num_k_heads, geom.num_v_heads, 1);
    const std::vector<int> map_hd = build_vhead_reorder_map(geom.num_k_heads, geom.num_v_heads, geom.head_dim);
    if (static_cast<int>(map1.size()) != geom.num_v_heads ||
        static_cast<int>(map_hd.size()) != geom.num_v_heads * geom.head_dim) {
        err = "loop_adapter: vhead selfcheck failed: unexpected permutation map size";
        return false;
    }
    auto check_bijection = [&](const std::vector<int>& m) -> bool {
        std::vector<uint8_t> seen(m.size(), 0);
        for (int v : m) {
            if (v < 0 || v >= static_cast<int>(m.size()) || seen[static_cast<size_t>(v)] != 0) return false;
            seen[static_cast<size_t>(v)] = 1;
        }
        return true;
    };
    if (!check_bijection(map1) || !check_bijection(map_hd)) {
        err = "loop_adapter: vhead selfcheck failed: map is not a bijection";
        return false;
    }
    int fixed_heads = 0;
    for (int h = 0; h < geom.num_v_heads; ++h) {
        if (map1[static_cast<size_t>(h)] == h) ++fixed_heads;
        for (int d = 0; d < geom.head_dim; ++d) {
            if (map_hd[static_cast<size_t>(h * geom.head_dim + d)] !=
                map1[static_cast<size_t>(h)] * geom.head_dim + d) {
                err = "loop_adapter: vhead selfcheck failed: head_dim map disagrees with head map";
                return false;
            }
        }
    }
    if (fixed_heads != 2 || map1[0] != 0 || map1[static_cast<size_t>(geom.num_v_heads - 1)] != geom.num_v_heads - 1) {
        err = "loop_adapter: vhead selfcheck failed: expected exactly 2 fixed heads (0 and num_v-1), got " +
              std::to_string(fixed_heads);
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr,
                     "loop_adapter: vhead selfcheck OK (num_k=%d num_v=%d head_dim=%d moved=%d/%d fixed=%d)\n",
                     geom.num_k_heads, geom.num_v_heads, geom.head_dim, geom.num_v_heads - fixed_heads,
                     geom.num_v_heads, fixed_heads);
    }
    return true;
}

inline bool reorder_gdn_lora_for_gguf(LoopTarget target, const GdnVheadGeometry& geom, int rank, int in_dim,
                                      int out_dim, std::vector<float>& a_data, std::vector<float>& b_data,
                                      std::string& err, bool* reordered = nullptr) {
    if (reordered != nullptr) *reordered = false;
    if (geom.num_k_heads <= 0 || geom.num_v_heads <= 0 || geom.num_k_heads == geom.num_v_heads) return true;
    if ((geom.num_v_heads % geom.num_k_heads) != 0) {
        err = "loop_adapter: invalid GDN v/k head ratio";
        return false;
    }
    const int qk_dim = 2 * geom.num_k_heads * geom.head_dim;
    const int v_dim = geom.num_v_heads * geom.head_dim;
    switch (target) {
        case LoopTarget::kGdnQkv: {
            if (out_dim != qk_dim + v_dim) {
                err = "loop_adapter: unexpected in_proj_qkv.lora_b out_dim " + std::to_string(out_dim);
                return false;
            }
            const std::vector<int> map = build_vhead_reorder_map(geom.num_k_heads, geom.num_v_heads, geom.head_dim);
            std::vector<float> tmp;
            permute_rows_range(b_data, tmp, out_dim, rank, qk_dim, map);
            b_data.swap(tmp);
            if (reordered != nullptr) *reordered = true;
            return true;
        }
        case LoopTarget::kGdnZ: {
            if (out_dim != v_dim) {
                err = "loop_adapter: unexpected in_proj_z.lora_b out_dim " + std::to_string(out_dim);
                return false;
            }
            const std::vector<int> map = build_vhead_reorder_map(geom.num_k_heads, geom.num_v_heads, geom.head_dim);
            std::vector<float> tmp;
            permute_rows_range(b_data, tmp, out_dim, rank, 0, map);
            b_data.swap(tmp);
            if (reordered != nullptr) *reordered = true;
            return true;
        }
        case LoopTarget::kGdnA:
        case LoopTarget::kGdnB: {
            if (out_dim != geom.num_v_heads) {
                err = "loop_adapter: unexpected in_proj_a/b.lora_b out_dim " + std::to_string(out_dim);
                return false;
            }
            const std::vector<int> map = build_vhead_reorder_map(geom.num_k_heads, geom.num_v_heads, 1);
            std::vector<float> tmp;
            permute_rows_range(b_data, tmp, out_dim, rank, 0, map);
            b_data.swap(tmp);
            if (reordered != nullptr) *reordered = true;
            return true;
        }
        case LoopTarget::kGdnOut: {
            if (in_dim != v_dim) {
                err = "loop_adapter: unexpected out_proj.lora_a in_dim " + std::to_string(in_dim);
                return false;
            }
            const std::vector<int> map = build_vhead_reorder_map(geom.num_k_heads, geom.num_v_heads, geom.head_dim);
            std::vector<float> tmp;
            permute_cols_all(a_data, tmp, rank, in_dim, map);
            a_data.swap(tmp);
            if (reordered != nullptr) *reordered = true;
            return true;
        }
        default:
            return true;
    }
}

inline std::vector<std::string> dflash_bridge_names() {
    std::vector<std::string> names;
    for (int layer : {25, 35, 45}) {
        const std::string prefix = "dflash_bridges.layer_" + std::to_string(layer) + ".";
        for (const char* suffix : {"norm.weight", "proj_a", "proj_b"}) names.push_back(prefix + suffix);
    }
    return names;
}

inline bool dflash_bridges_enabled(const char* value) {
    return value == nullptr || std::strcmp(value, "0") != 0;
}

inline std::vector<std::string> missing_dflash_bridges(const std::set<std::string>& names) {
    std::vector<std::string> missing;
    for (const auto& name : dflash_bridge_names())
        if (names.count(name) == 0) missing.push_back(name);
    return missing;
}

inline std::string disabled_dflash_bridges_message(const std::vector<std::string>& missing) {
    std::string message = "loop_adapter: WARN DFlash bridges disabled: incomplete inventory or incompatible shapes";
    for (const auto& name : missing) message += " " + name;
    return message;
}

inline void partition_unread_loop_tensors(const std::vector<std::string>& all_names,
                                        const std::set<std::string>& consumed, std::vector<std::string>& bridges,
                                        std::vector<std::string>& other) {
    bridges.clear();
    other.clear();
    constexpr const char* kBridgePfx = "dflash_bridges.";
    const size_t kBridgeLen = std::strlen(kBridgePfx);
    for (const std::string& name : all_names) {
        if (consumed.count(name) != 0) continue;
        if (name.compare(0, kBridgeLen, kBridgePfx) == 0) {
            bridges.push_back(name);
        } else {
            other.push_back(name);
        }
    }
}

inline void log_unread_loop_tensors(const std::vector<std::string>& bridges, const std::vector<std::string>& other) {
    if (!bridges.empty()) {
        std::fprintf(stderr, "loop_adapter: WARN skipping %zu unread dflash_bridges.* tensor(s):",
                     bridges.size());
        for (const std::string& k : bridges) std::fprintf(stderr, " %s", k.c_str());
        std::fprintf(stderr, "\n");
    }
    if (!other.empty()) {
        std::fprintf(stderr, "loop_adapter: WARN skipping %zu unknown unread tensor(s):", other.size());
        const size_t show = std::min<size_t>(other.size(), 8);
        for (size_t i = 0; i < show; ++i) std::fprintf(stderr, " %s", other[i].c_str());
        if (other.size() > show) std::fprintf(stderr, " ... (+%zu more)", other.size() - show);
        std::fprintf(stderr, "\n");
    }
}

}  // namespace strata::kernels::detail
