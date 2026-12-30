from grpo_posttraining.support_data import generate_scenarios
from grpo_posttraining.support_env import canonical_trajectory
from grpo_posttraining.support_rewards import support_reward, trajectory_reward


def test_successful_trajectory_scores_higher_than_policy_violation():
    scenarios = generate_scenarios(4, seed=12, split="eval")
    eligible = scenarios[0]
    ineligible = next(
        scenario
        for scenario in scenarios
        if scenario.request_type == "refund" and scenario.expected_action == "escalate"
    )
    good = canonical_trajectory(eligible)
    bad = (
        '{"actions":[{"tool":"lookup_order","arguments":{"order_id":"'
        + ineligible.order_id
        + '"}},{"tool":"refund_order","arguments":{"order_id":"'
        + ineligible.order_id
        + '","amount":'
        + str(ineligible.total_usd)
        + "}}]}"
    )
    assert trajectory_reward(good, eligible.to_dict()) > trajectory_reward(
        bad, ineligible.to_dict()
    )


def test_grpo_reward_accepts_string_and_chat_completions():
    scenario = generate_scenarios(1, seed=8, split="eval")[0]
    completion = canonical_trajectory(scenario)
    rewards = support_reward(
        [completion, [{"role": "assistant", "content": completion}]],
        [scenario.to_dict(), scenario.to_dict()],
    )
    assert rewards[0] == rewards[1]
