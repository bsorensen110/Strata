// include/strata/kernels/loop_adapter_detail.hpp - Host-testable JSON & sidecar config helpers for loop_adapter.
#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <map>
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

}  // namespace strata::kernels::detail
