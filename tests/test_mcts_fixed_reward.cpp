
#include <cassert>
#include <cmath>

#define main mcts_fixed_slots_entrypoint
#include "../mcts_fixed_slots.cpp"
#undef main

int main() {
    build_opt_vals();
    const Goal target = { GoalEntry{3, 1, 4} };
    Biscuit biscuit = {
        Slot{0, OPT_LO[0]}, Slot{1, OPT_LO[1]},
        Slot{2, OPT_LO[2]}, Slot{4, OPT_LO[4]}
    };

    const float lo = OPT_LO[3], hi = OPT_HI[3];
    biscuit[0] = Slot{3, lo + 0.45f * (hi - lo)};
    assert(goal_progress(biscuit, target) == 0.0f);
    assert(std::fabs(goal_quality_progress(biscuit, target) - 0.5f) < 1e-5f);
    const float partial_reward =
        8.0f * 0.5f + std::clamp(biscuit_score(biscuit) / 200.0f, 0.0f, 1.0f) * 0.1f;
    assert(std::fabs(compute_reward(biscuit, target) - partial_reward) < 1e-4f);

    biscuit[0] = Slot{3, lo + 0.90f * (hi - lo)};
    assert(check_goal(biscuit, target));
    assert(std::fabs(goal_quality_progress(biscuit, target) - 1.0f) < 1e-5f);
    const float completed_reward =
        8.0f + 1.0f + std::clamp(biscuit_score(biscuit) / 200.0f, 0.0f, 1.0f) * 0.1f;
    assert(std::fabs(compute_reward(biscuit, target) - completed_reward) < 1e-4f);

    const Goal duplicate_target = { GoalEntry{3, 2, 4} };
    biscuit[0] = Slot{3, lo + 0.45f * (hi - lo)};
    biscuit[1] = Slot{3, lo + 0.90f * (hi - lo)};
    assert(std::fabs(goal_quality_progress(biscuit, duplicate_target) - 0.75f) < 1e-5f);

    biscuit[0] = Slot{4, OPT_LO[4]};
    biscuit[1] = Slot{4, OPT_LO[4]};
    assert(goal_quality_progress(biscuit, target) == 0.0f);
    assert(compute_reward(biscuit, target) == 0.0f);
    return 0;
}
