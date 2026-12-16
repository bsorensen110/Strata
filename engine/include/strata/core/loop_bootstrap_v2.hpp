#pragma once

#include "strata/core/loop_state_bridge.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cmath>
#include <limits>

namespace strata::core {

inline constexpr size_t kLoopBootstrapV2HeaderBytes = 24;
inline constexpr size_t kLoopRopeConfigBytes = 32;
inline constexpr size_t kLoopPositionV2HeaderBytes = 32;
inline constexpr size_t kLoopPositionRecordBytes = 16;
inline constexpr size_t kLoopPositionReplyOffset = 16u * 4u * 2560u * sizeof(float);
inline constexpr size_t loop_bootstrap_v2_bytes() {
    return kLoopBootstrapV2HeaderBytes + loop_state_image_bytes() + kLoopRopeConfigBytes;
}

struct LoopPositionV2 {
    uint64_t logical_cell;
    uint64_t position_base;
};

namespace loop_bootstrap_v2_detail {
inline void write_le(uint8_t* dst, uint64_t value, size_t count) {
    for (size_t i = 0; i < count; ++i) dst[i] = static_cast<uint8_t>(value >> (i * 8));
}
}  // namespace loop_bootstrap_v2_detail

// The supplied rope configuration is the resolved rope_scaling() used to build the session's table.
// The caller must wait for device-to-host copies before publishing the image.
inline bool loop_bootstrap_v2_serialize(bool enabled, const ModelGeometry& geometry, SessionState& session,
                                        const strata::kernels::RopeScaling& rope, uint64_t generation, uint16_t pass,
                                        void* image, size_t capacity, void* stream, LoopStateCopy copy,
                                        size_t& written, std::string& error) {
    written = 0;
    if (!enabled) return true;
    if (!image || capacity < loop_bootstrap_v2_bytes() ||
        rope.type != strata::kernels::RopeScalingType::None ||
        strata::kernels::rope_scaling_invalid(rope) != nullptr ||
        geometry.n_rot != 64 || session.max_cells != 16384) {
        error = "loop bootstrap v2 requires an output buffer and supported unscaled RoPE geometry";
        return false;
    }
    auto* bytes = static_cast<uint8_t*>(image);
    if (!loop_state_serialize(geometry, session, generation, pass, bytes + kLoopBootstrapV2HeaderBytes,
                              loop_state_image_bytes(), stream, copy, error)) return false;
    using loop_bootstrap_v2_detail::write_le;
    write_le(bytes, 0x3242534c, 4);
    write_le(bytes + 4, 2, 2);
    write_le(bytes + 6, kLoopBootstrapV2HeaderBytes, 2);
    write_le(bytes + 8, loop_state_image_bytes(), 8);
    write_le(bytes + 16, 1, 4);
    write_le(bytes + 20, loop_bootstrap_v2_bytes(), 4);
    auto* config = bytes + kLoopBootstrapV2HeaderBytes + loop_state_image_bytes();
    write_le(config, 0x31504352, 4);
    write_le(config + 4, 1, 2);
    write_le(config + 6, kLoopRopeConfigBytes, 2);
    uint64_t theta;
    static_assert(sizeof(theta) == sizeof(rope.freq_base));
    std::memcpy(&theta, &rope.freq_base, sizeof(theta));
    write_le(config + 8, theta, 8);
    write_le(config + 16, static_cast<uint32_t>(geometry.n_rot), 4);
    write_le(config + 20, 0, 4);
    write_le(config + 24, static_cast<uint32_t>(session.max_cells), 4);
    write_le(config + 28, 0, 4);
    written = loop_bootstrap_v2_bytes();
    return true;
}

inline bool loop_bootstrap_v2_serialize_resolved(bool enabled, const ModelGeometry& geometry, SessionState& session,
                                                 uint64_t generation, uint16_t pass, void* image, size_t capacity,
                                                 void* stream, LoopStateCopy copy, size_t& written,
                                                 std::string& error) {
    if (!enabled) {
        written = 0;
        return true;
    }
    return loop_bootstrap_v2_serialize(true, geometry, session, strata::kernels::rope_scaling(), generation, pass,
                                       image, capacity, stream, copy, written, error);
}

// Writes at the start of the caller-provided reply tail, not at the start of loop_reply.
inline bool loop_position_v2_serialize(bool enabled, uint64_t generation, uint16_t pass, uint64_t absolute_pos0,
                                       uint32_t table_rows, const LoopPositionV2* positions, uint16_t count,
                                       void* tail, size_t capacity, size_t& written, std::string& error) {
    written = 0;
    if (!enabled) return true;
    const size_t size = kLoopPositionV2HeaderBytes + size_t(count) * kLoopPositionRecordBytes;
    if (!tail || !positions || generation == 0 || pass == 0 || count == 0 || count > 16 ||
        table_rows == 0 || table_rows > 16384 || capacity < size) {
        error = "loop position v2 requires a valid output, generation, pass and token geometry";
        return false;
    }
    for (uint16_t i = 0; i < count; ++i) {
        const auto& p = positions[i];
        if (p.position_base > std::numeric_limits<uint64_t>::max() - p.logical_cell ||
            absolute_pos0 > std::numeric_limits<uint64_t>::max() - i ||
            p.position_base + p.logical_cell >= table_rows ||
            p.position_base + p.logical_cell != absolute_pos0 + i ||
            (i && (p.position_base != positions[0].position_base ||
                   p.logical_cell != positions[i - 1].logical_cell + 1))) {
            error = "loop position v2 has stale, noncontiguous or out-of-range positions";
            return false;
        }
    }
    auto* bytes = static_cast<uint8_t*>(tail);
    using loop_bootstrap_v2_detail::write_le;
    write_le(bytes, 0x3248504c, 4);
    write_le(bytes + 4, 2, 2);
    write_le(bytes + 6, kLoopPositionV2HeaderBytes, 2);
    write_le(bytes + 8, kLoopPositionRecordBytes, 2);
    write_le(bytes + 10, count, 2);
    write_le(bytes + 12, generation, 8);
    write_le(bytes + 20, pass, 2);
    write_le(bytes + 22, 0, 2);
    write_le(bytes + 24, size, 4);
    write_le(bytes + 28, 0, 4);
    for (uint16_t i = 0; i < count; ++i) {
        auto* record = bytes + kLoopPositionV2HeaderBytes + size_t(i) * kLoopPositionRecordBytes;
        write_le(record, positions[i].logical_cell, 8);
        write_le(record + 8, positions[i].position_base, 8);
    }
    written = size;
    return true;
}

inline bool loop_position_v2_serialize_reply(bool enabled, uint64_t generation, uint16_t pass,
                                             uint64_t absolute_pos0, uint32_t table_rows,
                                             const LoopPositionV2* positions, uint16_t count,
                                             void* reply, size_t reply_region_bytes, size_t& written,
                                             std::string& error) {
    written = 0;
    if (!enabled) return true;
    const size_t size = kLoopPositionV2HeaderBytes + size_t(count) * kLoopPositionRecordBytes;
    if (!reply || count == 0 || count > 16 || reply_region_bytes < kLoopPositionReplyOffset ||
        size > reply_region_bytes - kLoopPositionReplyOffset) {
        error = "loop reply region does not contain the fixed v2 position tail";
        return false;
    }
    return loop_position_v2_serialize(true, generation, pass, absolute_pos0, table_rows, positions, count,
                                      static_cast<uint8_t*>(reply) + kLoopPositionReplyOffset,
                                      reply_region_bytes - kLoopPositionReplyOffset, written, error);
}

}  // namespace strata::core
