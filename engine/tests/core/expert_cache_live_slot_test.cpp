#include "strata/core/expert_cache.hpp"

#include <cstdio>

int main() {
    using strata::core::ExpertCache;
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
        failed += !ok;
    };

    check(ExpertCache::is_live_slot(0, 8), "first mapped slot is selectable");
    check(ExpertCache::is_live_slot(7, 8), "last mapped slot is selectable");
    check(!ExpertCache::is_live_slot(8, 8), "unmapped tail is not selectable");
    check(!ExpertCache::is_live_slot(-1, 8), "negative slots are not selectable");
    check(!ExpertCache::is_live_slot(0, 0), "shrink to zero exposes no slots");
    check(ExpertCache::is_live_slot(7, 16), "growing restores slots within the budget");
    check(!ExpertCache::is_live_slot(16, 16), "growth beyond the budget remains unavailable");

    ExpertCache cache;
    std::string err;
    check(!cache.valid(), "unopened cache reports invalid");
    check(!cache.async_staging_active(), "unopened cache has inactive async staging");
    check(cache.fill_stream() == nullptr, "unopened cache has null fill stream");
    check(cache.wait_queued_on(nullptr, err) && err.empty(),
          "wait_queued_on is a no-op when async staging is inactive");
    check(cache.sync_queued(err) && err.empty(),
          "sync_queued is a no-op when async staging is inactive");

    const uint8_t dummy[16] = {};
    const strata::core::BlobPart parts[1] = {{dummy, sizeof(dummy), 0}};
    check(!cache.fill_slot(0, dummy, nullptr, err, sizeof(dummy)) && !err.empty(),
          "fill_slot rejects unopened cache");
    err.clear();
    check(!cache.fill_slot_queued(0, dummy, err, sizeof(dummy)) && !err.empty(),
          "fill_slot_queued rejects unopened cache");
    err.clear();
    check(!cache.fill_slot_queued_parts(0, parts, 1, err) && !err.empty(),
          "fill_slot_queued_parts rejects unopened cache");

    cache.close();
    check(!cache.valid() && !cache.async_staging_active(),
          "close on unopened cache stays cleanly reset");

    return failed == 0 ? 0 : 1;
}
