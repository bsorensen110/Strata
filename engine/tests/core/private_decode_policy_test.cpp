#include "strata/core/private_decode_policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core::private_decode;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* expression) {
        if (!ok) {
            std::printf("FAIL: %s\n", expression);
            ++failures;
        }
    };
#define CHECK(x) check((x), #x)

    Startup valid;
    valid.serve = true;
    valid.batch_zero = true;
    valid.remote_opt = true;
    valid.explicit_slots = true;
    valid.adapter_available = true;
    CHECK(refusal(valid) == nullptr);
    Startup invalid = valid;
    invalid = valid;
    invalid.serve = false;
    CHECK(std::string(refusal(invalid)).find("--serve") != std::string::npos);
    invalid = valid;
    invalid.batch_zero = false;
    CHECK(std::string(refusal(invalid)).find("--batch 0") != std::string::npos);
    invalid = valid;
    invalid.split = true;
    CHECK(std::string(refusal(invalid)).find("layer split") != std::string::npos);
    invalid = valid;
    invalid.peer = true;
    CHECK(std::string(refusal(invalid)).find("--peer-device") != std::string::npos);
    invalid = valid;
    invalid.pipelined = true;
    CHECK(std::string(refusal(invalid)).find("--pipeline-windows") != std::string::npos);
    invalid = valid;
    invalid.remote_opt = false;
    CHECK(std::string(refusal(invalid)).find("--remote-expert-opt") != std::string::npos);
    invalid = valid;
    invalid.explicit_slots = false;
    CHECK(std::string(refusal(invalid)).find("explicit --expert-cache-device1") != std::string::npos);
    invalid = valid;
    invalid.extra_helpers = true;
    CHECK(std::string(refusal(invalid)).find("additional helper slots") != std::string::npos);
    invalid = valid;
    invalid.named_helper = true;
    CHECK(std::string(refusal(invalid)).find("SEABRAID_STRATA_SHM") != std::string::npos);
    invalid = valid;
    invalid.hot_share = true;
    CHECK(std::string(refusal(invalid)).find("HOT_SHARE") != std::string::npos);
    invalid = valid;
    invalid.hybrid = true;
    CHECK(std::string(refusal(invalid)).find("hybrid-pinned") != std::string::npos);
    invalid = valid;
    invalid.retier = true;
    CHECK(std::string(refusal(invalid)).find("--retier") != std::string::npos);
    invalid = valid;
    invalid.retier = true;
    invalid.placement = true;
    CHECK(refusal(invalid) == nullptr);
    invalid.named_helper = true;
    CHECK(std::string(refusal(invalid)).find("SEABRAID_STRATA_SHM") != std::string::npos);
    invalid = valid;
    invalid.file_moves = true;
    CHECK(std::string(refusal(invalid)).find("--retier-file-moves") != std::string::npos);

    CHECK(can_claim(-1, -1, true, true));
    CHECK(!can_claim(-1, -1, true, false));
    CHECK(!can_claim(0, -1, true, true));
    CHECK(!can_claim(-1, 0, true, true));
    CHECK(!can_claim(-1, -1, false, true));

    std::vector<std::pair<int32_t, int32_t>> ranked{{0, 0}, {0, 1}, {0, 1}, {1, 0}, {4, 9}};
    std::vector<uint8_t> primary(6, 0), claimed(6, 0);
    primary[0] = 1;
    claimed[2] = 1;
    std::vector<std::pair<int32_t, int32_t>> selected;
    std::string error;
    CHECK(select_claims(2, 3, 2, ranked, primary, claimed, selected, error));
    CHECK(selected.size() == 2 && selected[0] == std::make_pair(0, 1) && selected[1] == std::make_pair(1, 0));
    CHECK(!select_claims(2, 3, 3, ranked, primary, claimed, selected, error));
    CHECK(selected.empty());
    CHECK(!select_claims(2, 3, 1, ranked, std::vector<uint8_t>(5, 0), claimed, selected, error));
    CHECK(!select_claims(2, 3, 0, ranked, primary, claimed, selected, error));

    std::vector<uint8_t> next_claimed(6, 0), no_primary(6, 0);
    CHECK(select_claims(2, 3, 1, ranked, no_primary, next_claimed, selected, error));
    CHECK(selected.size() == 1 && selected[0] == std::make_pair(0, 0));
    next_claimed[0] = 1;
    CHECK(select_claims(2, 3, 1, ranked, no_primary, next_claimed, selected, error));
    CHECK(selected.size() == 1 && selected[0] == std::make_pair(0, 1));
    CHECK(!can_claim(-1, 0, true, true));
    CHECK(can_claim(-1, -1, true, true));
    CHECK(!can_claim(-1, -1, false, true));

    const std::vector<uint8_t> submitted{0, 1, 0, 1};
    LostMask lost;
    lost.capture(submitted);
    std::vector<uint8_t> disabled(submitted.size(), 0);
    CHECK(lost.owns(1) && lost.owns(3) && !lost.owns(0));
    disabled.clear();
    CHECK(lost.owns(1) && lost.size() == submitted.size());
    lost.clear();
    CHECK(lost.empty() && !lost.owns(1));

    if (failures == 0) {
        std::puts("private_decode_policy_test OK");
        return 0;
    }
    return 1;
}
