#include "strata/core/expert_cache.hpp"
#include <cstdio>
#include <vector>

int main() {
    strata::core::ExpertCache cache;
    std::string err;
    auto check = [&](bool ok) {
        if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
        return ok;
    };
    // open_sized first allocates byte slots, then grows to the largest expert.
    // Exercise that growth and repeated reuse with distinct pageable payloads.
    for (int reopen = 0; reopen < 2; ++reopen) {
        if (!check(cache.open_sized({4096, 8192, 16384}, 1, 3, err))) return 1;
        for (int round = 0; round < 8; ++round) {
            for (int slot = 0; slot < 3; ++slot) {
                std::vector<uint8_t> payload((size_t) 4096 << slot);
                for (size_t i = 0; i < payload.size(); ++i)
                    payload[i] = (uint8_t) (i * 17 + round * 11 + slot + reopen);
                if (!check(cache.fill_slot_blocking(slot, payload.data(), err, payload.size())) ||
                    !check(cache.verify_slot(slot, payload.data(), err, payload.size()))) return 1;
            }
        }
        if (cache.fill_slot_blocking(0, nullptr, err)) return 1;
        cache.close();
    }
    if (!check(cache.open(2, 1, 2, 1024, err))) return 1;
    std::vector<uint8_t> payload(1024, 73);
    if (!check(cache.fill_slot_blocking(1, payload.data(), err)) ||
        !check(cache.verify_slot(1, payload.data(), err))) return 1;

    // Exercise queued async staging ring, split-part fills, stream wait, sync, and fill_slot.
    std::vector<uint8_t> queued0(1024, 91);
    std::vector<uint8_t> part_a(384, 42);
    std::vector<uint8_t> part_b(640, 84);
    std::vector<uint8_t> combined;
    combined.insert(combined.end(), part_a.begin(), part_a.end());
    combined.insert(combined.end(), part_b.begin(), part_b.end());
    std::vector<uint8_t> async_one(1024, 55);

    const strata::core::BlobPart parts[2] = {
        {part_a.data(), part_a.size(), 0},
        {part_b.data(), part_b.size(), part_a.size()},
    };

    if (!check(cache.fill_slot_queued(0, queued0.data(), err, queued0.size())) ||
        !check(cache.fill_slot_queued_parts(1, parts, 2, err)) ||
        !check(cache.wait_queued_on(nullptr, err)) ||
        !check(cache.sync_queued(err)) ||
        !check(cache.verify_slot(0, queued0.data(), err, queued0.size())) ||
        !check(cache.verify_slot(1, combined.data(), err, combined.size())) ||
        !check(cache.fill_slot(0, async_one.data(), nullptr, err, async_one.size())) ||
        !check(cache.verify_slot(0, async_one.data(), err, async_one.size()))) return 1;

    std::puts("HIP expert staging: variable slots, repeated payloads, async ring, close/reopen passed");
    return 0;
}
