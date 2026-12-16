#pragma once

#include "strata/core/session.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/seabraid/channel_layout.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

struct LoopStateManifest {
    uint32_t magic, version, header_bytes, record_bytes;
    uint64_t generation;
    uint16_t pass, layer_first, layer_count, record_count;
    uint64_t total_bytes;
};
static_assert(sizeof(LoopStateManifest) == 40);

struct LoopStateRecord {
    uint64_t generation;
    uint16_t pass, layer, tensor_kind, reserved;
    uint64_t offset, bytes;
};
static_assert(sizeof(LoopStateRecord) == 32);

using LoopStateCopy = bool (*)(void* destination, const void* source, size_t bytes, bool to_device,
                               void* stream, std::string& error);

inline constexpr size_t loop_state_image_bytes() {
    return sizeof(LoopStateManifest) + 16 * sizeof(LoopStateRecord) + seabraid::kLoopStateBankBytes;
}

namespace loop_state_bridge_detail {

inline constexpr uint32_t kMagic = 0x3154534c;
inline constexpr size_t kTableBytes = sizeof(LoopStateManifest) + 16 * sizeof(LoopStateRecord);
inline constexpr size_t kGdnBytes = seabraid::kLoopGdnStateBytes;
inline constexpr size_t kQsaBytes = seabraid::kLoopQsaStateBytes;
inline constexpr size_t kGdnRecurrentBytes = 128ull * 48 * 128 * sizeof(float);
inline constexpr size_t kGdnConvBytes = 10240ull * 3 * sizeof(float);
inline constexpr size_t kQsaPoolBytes = 4096ull * 2 * 4 * 256 * sizeof(uint16_t);
inline constexpr size_t kQsaPooledBytes = 4098ull * 128 * sizeof(float);
inline constexpr size_t kQsaPageBytes = 4096ull * sizeof(int32_t);
inline constexpr size_t kQsaTailBytes = 3ull * 128 * sizeof(float);
inline constexpr size_t kQsaDeadBytes = 128ull * sizeof(float);

struct StateRef {
    uint16_t layer;
    uint16_t kind;
    void* parts[7];
    size_t sizes[7];
    size_t count;
};

inline bool supported_geometry(const ModelGeometry& g, const SessionState& ss, std::string& error) {
    if (g.n_layers != 48 || g.qsa_interval != 4 || g.n_embd != 2560 || g.hc != 4 ||
        g.ssm_state_size != 128 || g.ssm_v_heads != 48 || g.ssm_conv_channels != 10240 ||
        g.ssm_d_conv != 4 || g.n_head_kv != 2 || g.head_dim != 256 ||
        g.idx_key_dim != 128 || g.idx_block != 4 || ss.max_cells != 16384 ||
        ss.layer_lo != 0 || ss.layer_hi != g.n_layers || ss.gdn_defer != nullptr) {
        error = "loop state bridge requires full Qwen3.8 geometry, 16384 cells, an unsplit session and non-deferred GDN";
        return false;
    }
    return true;
}

inline bool validate_image(const void* image, size_t capacity, uint64_t generation, uint16_t pass,
                           std::string& error) {
    if (image == nullptr || capacity < loop_state_image_bytes() || generation == 0 || pass == 0) {
        error = "loop state image has invalid buffer, generation or pass";
        return false;
    }
    const auto* bytes = static_cast<const uint8_t*>(image);
    LoopStateManifest manifest{};
    std::memcpy(&manifest, bytes, sizeof(manifest));
    if (manifest.magic != kMagic || manifest.version != 1 || manifest.header_bytes != sizeof(manifest) ||
        manifest.record_bytes != sizeof(LoopStateRecord) || manifest.generation != generation ||
        manifest.pass != pass || manifest.layer_first != 16 || manifest.layer_count != 16 ||
        manifest.record_count != 16 || manifest.total_bytes != loop_state_image_bytes()) {
        error = "loop state image manifest does not match v13 geometry or request key";
        return false;
    }
    size_t offset = kTableBytes;
    for (uint16_t i = 0; i < 16; ++i) {
        LoopStateRecord record{};
        std::memcpy(&record, bytes + sizeof(manifest) + i * sizeof(record), sizeof(record));
        const uint16_t layer = static_cast<uint16_t>(16 + i);
        const bool qsa = layer % 4 == 3;
        const size_t expected = qsa ? kQsaBytes : kGdnBytes;
        if (record.generation != generation || record.pass != pass || record.layer != layer ||
            record.tensor_kind != (qsa ? 2 : 1) || record.reserved != 0 ||
            record.offset != offset || record.bytes != expected) {
            error = "loop state image record does not match canonical layer order and span";
            return false;
        }
        offset += expected;
    }
    if (offset != manifest.total_bytes) {
        error = "loop state image payload does not cover its declared span";
        return false;
    }
    return true;
}

inline bool state_refs(const ModelGeometry& g, SessionState& ss, uint16_t pass,
                       std::array<StateRef, 16>& refs, std::string& error) {
    if (!supported_geometry(g, ss, error) || pass == 0) return false;
    const int64_t base_gdn = g.n_layers - g.n_layers / g.qsa_interval;
    const int64_t base_qsa = g.n_layers / g.qsa_interval;
    int64_t extra_gdn = 0, extra_qsa = 0;
    for (uint16_t layer = 16; layer < 32; ++layer) {
        const bool qsa = layer % 4 == 3;
        int64_t slot = 0;
        if (qsa) {
            slot = base_qsa + (int64_t(pass) - 1) * 4 + extra_qsa++;
            if (slot < ss.qsa_ord0 || slot >= ss.qsa_ord0 + ss.qsa_alloc || ss.qsa_states == nullptr) {
                error = "loop QSA pass state is outside the session allocation";
                return false;
            }
            const auto& st = ss.qsa_states[slot];
            if (st.kv_int8 || st.kv_q4 || st.kv_hybrid || st.kv_rot || st.kv_mode != 0 ||
                st.max_cells != 16384 || st.n_pages != 4096 || st.n_slots != 4096 ||
                st.idx_pooled_rows != 4098 || st.k_pool == nullptr || st.v_pool == nullptr ||
                st.page_table == nullptr || st.idx_pooled == nullptr || st.idx_tail == nullptr ||
                st.idx_dead == nullptr || st.idx_block_pos == nullptr) {
                error = "loop QSA state is not the resident FP16 v13 layout";
                return false;
            }
            refs[layer - 16] = {layer, 2,
                {st.k_pool, st.v_pool, st.idx_pooled, st.page_table, st.idx_tail, st.idx_dead, st.idx_block_pos},
                {kQsaPoolBytes, kQsaPoolBytes, kQsaPooledBytes, kQsaPageBytes, kQsaTailBytes, kQsaDeadBytes,
                 sizeof(int32_t)}, 7};
        } else {
            const int64_t prior_in_core = (int64_t(layer) - 16) - (int64_t(layer) - 16) / 4;
            slot = base_gdn + (int64_t(pass) - 1) * 12 + prior_in_core;
            if (slot < ss.gdn_ord0 || slot >= ss.gdn_ord0 + ss.gdn_alloc || ss.gdn_state == nullptr) {
                error = "loop GDN pass state is outside the session allocation";
                return false;
            }
            const size_t stride = size_t(g.ssm_state_size) * g.ssm_v_heads * g.ssm_state_size +
                                  size_t(g.ssm_conv_channels) * (g.ssm_d_conv - 1);
            float* state = ss.gdn_state + size_t(slot - ss.gdn_ord0) * stride;
            refs[layer - 16] = {layer, 1, {state, state + size_t(kGdnRecurrentBytes / sizeof(float))},
                                {kGdnRecurrentBytes, kGdnConvBytes}, 2};
            ++extra_gdn;
        }
    }
    if (extra_gdn != 12 || extra_qsa != 4) {
        error = "loop pass state census does not contain 12 GDN and 4 QSA records";
        return false;
    }
    return true;
}

}  // namespace loop_state_bridge_detail

inline bool loop_state_serialize(const ModelGeometry& g, SessionState& ss, uint64_t generation, uint16_t pass,
                                 void* image, size_t capacity, void* stream, LoopStateCopy copy,
                                 std::string& error) {
    using namespace loop_state_bridge_detail;
    if (copy == nullptr || image == nullptr || capacity < loop_state_image_bytes() || generation == 0 || pass == 0) {
        error = "loop state serializer received invalid buffer, generation, pass or copy operation";
        return false;
    }
    std::array<StateRef, 16> refs{};
    if (!state_refs(g, ss, pass, refs, error)) return false;
    auto* bytes = static_cast<uint8_t*>(image);
    LoopStateManifest manifest{kMagic, 1, sizeof(LoopStateManifest), sizeof(LoopStateRecord),
                               generation, pass, 16, 16, 16, loop_state_image_bytes()};
    std::memcpy(bytes, &manifest, sizeof(manifest));
    size_t offset = kTableBytes;
    for (const StateRef& ref : refs) {
        const size_t record_index = ref.layer - 16;
        LoopStateRecord record{generation, pass, ref.layer, ref.kind, 0, offset,
                               ref.kind == 1 ? kGdnBytes : kQsaBytes};
        std::memcpy(bytes + sizeof(manifest) + record_index * sizeof(record), &record, sizeof(record));
        for (size_t i = 0; i < ref.count; ++i) {
            if (!copy(bytes + offset, ref.parts[i], ref.sizes[i], false, stream, error)) return false;
            offset += ref.sizes[i];
        }
    }
    return offset == loop_state_image_bytes();
}

inline bool loop_state_restore(const ModelGeometry& g, SessionState& ss, uint64_t generation, uint16_t pass,
                              const void* image, size_t capacity, void* stream, LoopStateCopy copy,
                              std::string& error) {
    using namespace loop_state_bridge_detail;
    if (copy == nullptr || !validate_image(image, capacity, generation, pass, error)) {
        if (error.empty()) error = "loop state restore received an invalid image or copy operation";
        return false;
    }
    std::array<StateRef, 16> refs{};
    if (!state_refs(g, ss, pass, refs, error)) return false;
    const auto* bytes = static_cast<const uint8_t*>(image);
    size_t offset = kTableBytes;
    for (const StateRef& ref : refs) {
        for (size_t i = 0; i < ref.count; ++i) {
            if (!copy(ref.parts[i], bytes + offset, ref.sizes[i], true, stream, error))
                return false;
            offset += ref.sizes[i];
        }
    }
    return offset == loop_state_image_bytes();
}

}  // namespace strata::core
