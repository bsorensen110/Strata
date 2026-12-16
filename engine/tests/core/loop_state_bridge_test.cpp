#include "strata/core/loop_bootstrap_v2.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

#ifdef STRATA_E3B_PARSER_TEST
#include "loop_session.hpp"
#endif

namespace {

bool copy_bytes(void* dst, const void* src, size_t bytes, bool, void*, std::string&) {
    std::memmove(dst, src, bytes);
    return true;
}

int failures = 0;
void check(bool value, const char* message) {
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace strata::core;
    if (argc != 2) {
        std::fprintf(stderr, "expected helper fixture path\n");
        return 1;
    }
    std::ifstream fixture_file(argv[1]);
    std::map<std::string, std::vector<uint8_t>> fixture;
    std::string line;
    while (std::getline(fixture_file, line)) {
        const auto colon = line.find(':');
        if (line.empty() || line[0] == '#' || colon == std::string::npos) continue;
        std::istringstream input(line.substr(colon + 1));
        unsigned value;
        auto& bytes = fixture[line.substr(0, colon)];
        while (input >> std::hex >> value) bytes.push_back(static_cast<uint8_t>(value));
    }
    check(fixture_file.eof() && fixture["LSB2"].size() == 24 && fixture["RCP1"].size() == 32 &&
          fixture["LPH2"].size() == 32 &&
          fixture["LPH2-record (logical cell 7, position base 100)"].size() == 16,
          "pinned helper fixture is readable and complete");
    if (failures) return 1;
    constexpr size_t total = loop_state_image_bytes();
    constexpr size_t table = sizeof(LoopStateManifest) + 16 * sizeof(LoopStateRecord);
    std::vector<uint8_t> image(loop_bootstrap_v2_bytes(), 0);
    std::vector<uint8_t> gdn_data(12 * loop_state_bridge_detail::kGdnBytes, 0x31);
    std::vector<uint8_t> qsa_data(4 * loop_state_bridge_detail::kQsaBytes, 0x72);
    size_t cursor = 0;

    SessionState session;
    session.max_cells = 16384;
    session.layer_lo = 0;
    session.layer_hi = 48;
    session.gdn_ord0 = 36;
    session.gdn_alloc = 12;
    session.gdn_state = reinterpret_cast<float*>(gdn_data.data());
    session.qsa_ord0 = 12;
    session.qsa_alloc = 4;
    session.qsa_states = new QsaState[16]{};
    cursor = 0;
    for (int i = 0; i < 4; ++i) {
        QsaState& state = session.qsa_states[12 + i];
        state.k_pool = reinterpret_cast<uint16_t*>(qsa_data.data() + cursor);
        cursor += loop_state_bridge_detail::kQsaPoolBytes;
        state.v_pool = reinterpret_cast<uint16_t*>(qsa_data.data() + cursor);
        cursor += loop_state_bridge_detail::kQsaPoolBytes;
        state.idx_pooled = reinterpret_cast<float*>(qsa_data.data() + cursor);
        cursor += loop_state_bridge_detail::kQsaPooledBytes;
        state.page_table = reinterpret_cast<int32_t*>(qsa_data.data() + cursor);
        cursor += loop_state_bridge_detail::kQsaPageBytes;
        state.idx_tail = reinterpret_cast<float*>(qsa_data.data() + cursor);
        cursor += loop_state_bridge_detail::kQsaTailBytes;
        state.idx_dead = reinterpret_cast<float*>(qsa_data.data() + cursor);
        cursor += loop_state_bridge_detail::kQsaDeadBytes;
        state.idx_block_pos = reinterpret_cast<int32_t*>(qsa_data.data() + cursor);
        cursor += sizeof(int32_t);
        state.max_cells = 16384;
        state.n_pages = 4096;
        state.n_slots = 4096;
        state.idx_pooled_rows = 4098;
    }
    check(cursor == qsa_data.size(), "host fixture spans equal the helper parser's QSA byte count");

    const ModelGeometry geometry;
    std::string error;
    check(loop_state_serialize(geometry, session, 41, 1, image.data(), image.size(), nullptr,
                               copy_bytes, error),
          error.empty() ? "engine SessionState serializes to LST1" : error.c_str());
    LoopStateManifest manifest{};
    std::memcpy(&manifest, image.data(), sizeof(manifest));
    check(manifest.magic == 0x3154534c && manifest.version == 1 && manifest.generation == 41 &&
          manifest.pass == 1 && manifest.layer_first == 16 && manifest.layer_count == 16 &&
          manifest.record_count == 16 && manifest.total_bytes == total,
          "manifest matches the helper LoopSession bootstrap parser");
    check(image[table] == 0x31 && image[table + loop_state_bridge_detail::kGdnBytes] == 0x31 &&
          image[table + 3 * loop_state_bridge_detail::kGdnBytes] == 0x72,
          "payload is copied from canonical GDN/QSA source spans");
    size_t offset = table;
    for (uint16_t layer = 16; layer < 32; ++layer) {
        LoopStateRecord record{};
        std::memcpy(&record, image.data() + sizeof(manifest) + (layer - 16) * sizeof(record), sizeof(record));
        const bool qsa = layer % 4 == 3;
        const size_t span = qsa ? loop_state_bridge_detail::kQsaBytes : loop_state_bridge_detail::kGdnBytes;
        check(record.generation == 41 && record.pass == 1 && record.layer == layer &&
              record.tensor_kind == (qsa ? 2 : 1) && record.reserved == 0 &&
              record.offset == offset && record.bytes == span,
              "state record matches the helper parser's keyed layer/span contract");
        offset += span;
    }

    std::fill(gdn_data.begin(), gdn_data.end(), 0);
    std::fill(qsa_data.begin(), qsa_data.end(), 0);
    check(loop_state_restore(geometry, session, 41, 1, image.data(), image.size(), nullptr,
                             copy_bytes, error),
          error.empty() ? "validated helper checkpoint restores through engine state refs" : error.c_str());
    check(gdn_data.front() == 0x31 && gdn_data.back() == 0x31 &&
          qsa_data.front() == 0x72 && qsa_data.back() == 0x72,
          "restore reconstructs both GDN and QSA engine state byte-for-byte");
    strata::kernels::RopeScaling rope;
    std::array<uint8_t, 64> position_bytes{};
    LoopPositionV2 position{7, 100};
    size_t written = 99;
    image[0] = 0xa5;
    check(loop_bootstrap_v2_serialize(false, geometry, session, rope, 1, 1, image.data(), image.size(),
                                      nullptr, copy_bytes, written, error) && written == 0 && image[0] == 0xa5,
          "disabled bootstrap does not write output");
    position_bytes.fill(0xa5);
    check(loop_position_v2_serialize(false, 1, 1, 107, 16384, &position, 1, position_bytes.data(),
                                     position_bytes.size(), written, error) &&
          written == 0 && position_bytes[0] == 0xa5, "disabled position producer does not write output");
    error.clear();
    check(loop_bootstrap_v2_serialize(true, geometry, session, rope, 1, 1, image.data(), image.size(),
                                      nullptr, copy_bytes, written, error) &&
          written == loop_bootstrap_v2_bytes(), "serialize v2 bootstrap");
    check(std::memcmp(image.data(), fixture["LSB2"].data(), 24) == 0 &&
          std::memcmp(image.data() + kLoopBootstrapV2HeaderBytes + total, fixture["RCP1"].data(), 32) == 0,
          "bootstrap envelope and resolved rope bytes match helper fixture");
    check(loop_state_bridge_detail::validate_image(image.data() + kLoopBootstrapV2HeaderBytes, total, 1, 1, error),
          "embedded LST1 image is valid");
#ifdef STRATA_E3B_PARSER_TEST
    seabraid::helper::LoopBootstrapV2View parsed{};
    check(seabraid::helper::loop_parse_bootstrap_v2(image.data(), image.size(), parsed, error) ==
              seabraid::helper::LoopProtocolParseStatus::kOk &&
          parsed.rope.theta == rope.freq_base && parsed.rope.n_rot == geometry.n_rot &&
          parsed.rope.table_rows == session.max_cells, "helper parser accepts engine bootstrap bytes");
#endif
    strata::kernels::RopeScaling configured_rope;
    configured_rope.freq_base = 12345678.0;
    strata::kernels::rope_scaling_set(configured_rope);
    error.clear();
    check(loop_bootstrap_v2_serialize_resolved(true, geometry, session, 1, 1, image.data(), image.size(),
                                               nullptr, copy_bytes, written, error),
          "serialize using process-resolved rope configuration");
#ifdef STRATA_E3B_PARSER_TEST
    parsed = {};
    check(seabraid::helper::loop_parse_bootstrap_v2(image.data(), image.size(), parsed, error) ==
              seabraid::helper::LoopProtocolParseStatus::kOk &&
          parsed.rope.theta == configured_rope.freq_base, "resolved rope base reaches helper parser");
#endif
    strata::kernels::rope_scaling_set(rope);
    error.clear();
    check(loop_position_v2_serialize(true, 1, 1, 107, 16384, &position, 1, position_bytes.data(),
                                     position_bytes.size(), written, error) && written == 48 &&
          std::memcmp(position_bytes.data(), fixture["LPH2"].data(), 32) == 0 &&
          std::memcmp(position_bytes.data() + 32,
                      fixture["LPH2-record (logical cell 7, position base 100)"].data(), 16) == 0,
          "position image matches helper fixture");
#ifdef STRATA_E3B_PARSER_TEST
    std::vector<seabraid::helper::LoopPositionRecord> parsed_positions;
    seabraid::LoopStatus status = seabraid::LoopStatus::kExecution;
    check(seabraid::helper::loop_parse_position_v2(position_bytes.data(), written, 1, 1, 1, 107, 16384,
                                                    parsed_positions, status, error) &&
          parsed_positions.size() == 1 && parsed_positions[0].logical_cell == 7 &&
          parsed_positions[0].position_base == 100, "helper parser accepts engine position bytes");
#endif
    error.clear();
    check(!loop_position_v2_serialize_reply(true, 1, 1, 107, 16384, &position, 1, position_bytes.data(),
                                             position_bytes.size(), written, error) &&
          written == 0 && !error.empty(), "fixed position offset rejects a short reply region");
    const auto layout8 = seabraid::Layout::of(2560, 10, 48, 512, 0, 8);
    const auto layout16 = seabraid::Layout::of(2560, 10, 48, 512, 0, 16);
    const size_t reply8 = layout8.miss_control - layout8.loop_reply;
    const size_t reply16 = layout16.miss_control - layout16.loop_reply;
    check(reply8 < kLoopPositionReplyOffset + 48 && reply16 >= kLoopPositionReplyOffset + 48,
          "fixed position offset fits only the full window in this geometry");
    std::vector<uint8_t> reply(reply16, 0);
    error.clear();
    check(!loop_position_v2_serialize_reply(true, 1, 1, 107, 16384, &position, 1, reply.data(), reply8,
                                             written, error) && !error.empty(),
          "fixed position offset rejects the eight-row layout");
    error.clear();
    check(loop_position_v2_serialize_reply(true, 1, 1, 107, 16384, &position, 1, reply.data(), reply.size(),
                                           written, error) &&
          std::memcmp(reply.data() + kLoopPositionReplyOffset, fixture["LPH2"].data(), 32) == 0,
          "fixed position offset writes the full-window layout");
    rope.type = strata::kernels::RopeScalingType::Linear;
    error.clear();
    check(!loop_bootstrap_v2_serialize(true, geometry, session, rope, 1, 1, image.data(), image.size(),
                                       nullptr, copy_bytes, written, error) && written == 0 && !error.empty(),
          "scaled rope is rejected");
    position.position_base = 101;
    error.clear();
    check(!loop_position_v2_serialize(true, 1, 1, 107, 16384, &position, 1, position_bytes.data(),
                                      position_bytes.size(), written, error) && written == 0 && !error.empty(),
          "stale position is rejected");
    error.clear();
    check(loop_state_serialize(geometry, session, 41, 1, image.data(), total, nullptr, copy_bytes, error),
          "restore LST1 image for malformed-record test");
    ModelGeometry wrong_geometry = geometry;
    wrong_geometry.ssm_d_conv = 3;
    error.clear();
    check(!loop_state_serialize(wrong_geometry, session, 41, 1, image.data(), image.size(), nullptr,
                                copy_bytes, error) && !error.empty(),
          "serializer rejects a different GDN convolution stride");
    wrong_geometry = geometry;
    wrong_geometry.head_dim = 128;
    error.clear();
    check(!loop_state_restore(wrong_geometry, session, 41, 1, image.data(), image.size(), nullptr,
                              copy_bytes, error) && !error.empty(),
          "restore rejects an incompatible QSA pool shape");
    session.layer_hi = 40;
    error.clear();
    check(!loop_state_serialize(geometry, session, 41, 1, image.data(), image.size(), nullptr,
                                copy_bytes, error) && !error.empty(),
          "serializer rejects split-stage extra-slot ordinals");
    session.layer_hi = 48;
    LoopStateRecord bad{};
    std::memcpy(&bad, image.data() + sizeof(manifest), sizeof(bad));
    bad.layer = 17;
    std::memcpy(image.data() + sizeof(manifest), &bad, sizeof(bad));
    error.clear();
    check(!loop_state_restore(geometry, session, 41, 1, image.data(), image.size(), nullptr,
                              copy_bytes, error),
          "restore rejects a checkpoint with wrong layer identity");
    delete[] session.qsa_states;
    return failures == 0 ? 0 : 1;
}
