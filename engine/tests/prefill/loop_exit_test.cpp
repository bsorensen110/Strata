#include "strata/prefill/loop_exit.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* expression, int line) {
    if (ok) return;
    std::fprintf(stderr, "FAIL loop_exit_test:%d: %s\n", line, expression);
    ++failures;
}

#define CHECK(expression) check((expression), #expression, __LINE__)

struct FakeScorer {
    float value = 0.0f;
    int calls = 0;
};

float fake_score(const float*, const float*, std::size_t, void* context) {
    auto& fake = *static_cast<FakeScorer*>(context);
    ++fake.calls;
    return fake.value;
}

}  // namespace

int main() {
    using namespace strata::prefill;
    CHECK(loop_exit_midpoint_index(0) == -1);
    CHECK(loop_exit_midpoint_index(1) == -1);
    CHECK(loop_exit_midpoint_index(2) == 0);
    CHECK(loop_exit_midpoint_index(3) == 1);
    CHECK(loop_exit_midpoint_index(4) == 1);
    CHECK(loop_exit_midpoint_index(5) == 2);

    const float previous[] = {1.0f, 2.0f};
    const float current[] = {1.0f, 3.0f};
    FakeScorer fake{0.25f, 0};
    const LoopExitScorer scorer{&fake_score, &fake};
    LoopExitOptions options;
    float score = -1.0f;

    CHECK(loop_exit_decide(options, scorer, 1, 4, previous, current, 2, &score) == LoopExitResult::Disabled);
    CHECK(fake.calls == 0);
    options.enabled = true;
    options.threshold = 0.25f;
    CHECK(loop_exit_decide(options, scorer, 0, 4, previous, current, 2, &score) == LoopExitResult::NotMidpoint);
    CHECK(fake.calls == 0);
    CHECK(loop_exit_decide(options, scorer, 1, 4, previous, current, 2, &score) == LoopExitResult::Exit);
    CHECK(fake.calls == 1);
    CHECK(score == 0.25f);
    options.threshold = 0.24f;
    fake.value = 0.25f;
    CHECK(loop_exit_decide(options, scorer, 1, 4, previous, current, 2) == LoopExitResult::Continue);
    CHECK(fake.calls == 2);
    CHECK(loop_exit_decide(options, scorer, 2, 4, previous, current, 2) == LoopExitResult::NotMidpoint);
    CHECK(fake.calls == 2);

    const LoopExitScorer heuristic = loop_exit_heuristic_scorer();
    options.threshold = 0.71f;
    CHECK(loop_exit_decide(options, heuristic, 1, 4, previous, current, 2) == LoopExitResult::Exit);
    options.threshold = 0.70f;
    CHECK(loop_exit_decide(options, heuristic, 1, 4, previous, current, 2) == LoopExitResult::Continue);
    CHECK(loop_exit_decide(options, scorer, 1, 1, previous, current, 2) == LoopExitResult::InvalidInput);

    if (failures != 0) return 1;
    std::puts("loop_exit_test: ok");
    return 0;
}
