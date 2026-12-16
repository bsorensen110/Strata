// Copyright 2026 Saltwater Research LLC
// SPDX-License-Identifier: Apache-2.0
// Geometry parser copied from seabraid 2482847ac, helper_loop_bench.cpp:27-104.

struct BenchGeometry {
    uint16_t tokens = 0;
    uint16_t pass = 0;
    uint64_t generation = 0;
    uint64_t pos0 = 0;
    uint32_t hidden = 0;
    int32_t expert_slots = 0;
};

void skip_space(std::string_view text, size_t& at) {
    while (at < text.size() &&
           (text[at] == ' ' || text[at] == '\t' || text[at] == '\r' || text[at] == '\n'))
        ++at;
}

bool parse_geometry_json(std::string_view text, BenchGeometry& geometry, std::string& error) {
    constexpr std::string_view names[] = {
        "tokens", "pass", "generation", "pos0", "hidden", "expert_slots"};
    std::map<std::string, uint64_t> fields;
    size_t at = 0;
    skip_space(text, at);
    if (at == text.size() || text[at++] != '{') {
        error = "geometry.json must be an object";
        return false;
    }
    for (;;) {
        skip_space(text, at);
        if (at < text.size() && text[at] == '}') { ++at; break; }
        if (at == text.size() || text[at++] != '"') {
            error = "geometry.json contains a malformed field name";
            return false;
        }
        const size_t name_start = at;
        while (at < text.size() && text[at] != '"') ++at;
        if (at == text.size()) { error = "geometry.json has an unterminated field name"; return false; }
        const std::string name(text.substr(name_start, at - name_start));
        ++at;
        if (std::find(std::begin(names), std::end(names), name) == std::end(names)) {
            error = "geometry.json contains an unknown field";
            return false;
        }
        skip_space(text, at);
        if (at == text.size() || text[at++] != ':') { error = "geometry.json field lacks ':'"; return false; }
        skip_space(text, at);
        const size_t value_start = at;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') ++at;
        uint64_t value = 0;
        const auto parsed = std::from_chars(text.data() + value_start, text.data() + at, value);
        if (value_start == at || parsed.ec != std::errc() || parsed.ptr != text.data() + at ||
            !fields.emplace(name, value).second) {
            error = "geometry.json field must be a unique unsigned integer";
            return false;
        }
        skip_space(text, at);
        if (at < text.size() && text[at] == ',') { ++at; continue; }
        if (at < text.size() && text[at] == '}') { ++at; break; }
        error = "geometry.json has an invalid object separator";
        return false;
    }
    skip_space(text, at);
    if (at != text.size() || fields.size() != std::size(names)) {
        error = "geometry.json must contain exactly the six required fields";
        return false;
    }
    const auto get = [&](const char* key) { return fields.at(key); };
    if (get("tokens") == 0 || get("tokens") > 16 || get("pass") > UINT16_MAX ||
        get("generation") == 0 || get("hidden") > UINT32_MAX ||
        get("expert_slots") == 0 || get("expert_slots") > INT32_MAX) {
        error = "geometry.json values exceed loop protocol bounds";
        return false;
    }
    geometry.tokens = static_cast<uint16_t>(get("tokens"));
    geometry.pass = static_cast<uint16_t>(get("pass"));
    geometry.generation = get("generation");
    geometry.pos0 = get("pos0");
    geometry.hidden = static_cast<uint32_t>(get("hidden"));
    geometry.expert_slots = static_cast<int32_t>(get("expert_slots"));
    return true;
}
