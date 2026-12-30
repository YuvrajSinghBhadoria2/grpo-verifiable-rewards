import json

from grpo_posttraining.support_data import generate_scenarios
from grpo_posttraining.support_env import (
    MAX_ACTIONS,
    build_prompt,
    canonical_trajectory,
    execute_trajectory,
)


def test_canonical_trajectories_succeed_for_all_scenario_types():
    scenarios = generate_scenarios(4, seed=7, split="eval")
    assert {scenario.expected_action for scenario in scenarios} == {
        "refund",
        "replacement",
        "escalate",
    }
    for scenario in scenarios:
        result = execute_trajectory(scenario, canonical_trajectory(scenario))
        assert result["success"]
        assert result["invalid_actions"] == 0
        assert result["policy_violations"] == 0


def test_prompt_spells_out_disposition_rules():
    scenario = generate_scenarios(1, seed=7, split="eval")[0]
    prompt = build_prompt(scenario)

    assert '"request_type":' not in prompt  # must infer from message (v2 harder)
    assert "Infer the requested action" in prompt
    assert "Apply these disposition rules in order" in prompt
    assert "regardless of request type" in prompt
    assert "and the item is damaged, arrange a replacement" in prompt
    assert '"decision":"refund|replacement|escalate"' in prompt
    assert "check_policy(order_id)" in prompt
    assert "Set decision to the final disposition before listing actions." in prompt


def test_canonical_trajectory_includes_decision_field():
    scenario = generate_scenarios(1, seed=7, split="eval")[0]
    payload = json.loads(canonical_trajectory(scenario))
    assert payload["decision"] == scenario.expected_action
    assert isinstance(payload["actions"], list)


def test_ineligible_refund_is_a_policy_violation():
    scenario = next(
        scenario
        for scenario in generate_scenarios(20, seed=2, split="eval")
        if scenario.request_type == "refund" and scenario.expected_action == "escalate"
    )
    assert scenario.expected_action == "escalate"
    completion = json.dumps(
        {
            "actions": [
                {"tool": "lookup_order", "arguments": {"order_id": scenario.order_id}},
                {"tool": "check_policy", "arguments": {"order_id": scenario.order_id}},
                {
                    "tool": "refund_order",
                    "arguments": {
                        "order_id": scenario.order_id,
                        "amount": scenario.total_usd,
                    },
                },
            ]
        }
    )
    result = execute_trajectory(scenario, completion)
    assert result["policy_violations"] == 1
    assert not result["success"]


def test_lookup_must_be_first_and_reply_must_match_outcome():
    scenario = generate_scenarios(1, seed=4, split="eval")[0]
    completion = json.dumps(
        {
            "actions": [
                {
                    "tool": "refund_order",
                    "arguments": {
                        "order_id": scenario.order_id,
                        "amount": scenario.total_usd,
                    },
                },
                {"tool": "lookup_order", "arguments": {"order_id": scenario.order_id}},
            ]
        }
    )
    result = execute_trajectory(scenario, completion)
    assert result["invalid_actions"] >= 1
    assert not result["success"]


def test_invalid_json_and_action_limit_fail_closed():
    scenario = generate_scenarios(1, seed=5, split="eval")[0]
    assert not execute_trajectory(scenario, "not json")["valid_json"]
    oversized = json.dumps({"actions": [{}] * (MAX_ACTIONS + 1)})
    result = execute_trajectory(scenario, oversized)
    assert result["invalid_actions"] >= 1
    assert not result["success"]
