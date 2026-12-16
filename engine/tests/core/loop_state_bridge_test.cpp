#include "strata/core/loop_state_bridge.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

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

int main() {
    using namespace strata::core;
    constexpr size_t total = loop_state_image_bytes();
    constexpr size_t table = sizeof(LoopStateManifest) + 16 * sizeof(LoopStateRecord);
    std::vector<uint8_t> image(total, 0);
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
