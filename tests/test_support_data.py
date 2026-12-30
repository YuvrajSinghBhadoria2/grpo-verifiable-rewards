import json
from collections import Counter

from grpo_posttraining.support_data import (
    generate_scenarios,
    make_grpo_examples,
    make_eval_examples,
    make_sft_examples,
)
from grpo_posttraining.support_env import scenario_from_dict


def test_data_generation_is_deterministic_and_split_ids_do_not_overlap():
    first = generate_scenarios(12, seed=42, split="train")
    second = generate_scenarios(12, seed=42, split="train")
    held_out = generate_scenarios(12, seed=43, split="eval")
    assert first == second
    assert {item.task_id for item in first}.isdisjoint(
        {item.task_id for item in held_out}
    )


def test_sft_target_and_eval_labels_are_not_in_prompt():
    train = make_sft_examples(6, seed=1)
    evaluation = make_eval_examples(2, seed=2)
    assert all('"actions"' in item["completion"] for item in train)
    assert all("expected_action" not in item["prompt"] for item in evaluation)
    assert {item["task_id"] for item in train}.isdisjoint(
        {item["task_id"] for item in evaluation}
    )


def test_sft_and_grpo_training_data_balance_dispositions_deterministically():
    sft = make_sft_examples(257, seed=23)
    grpo = make_grpo_examples(257, seed=23)
    sft_actions = Counter(
        json.loads(item["completion"])["actions"][-1]["arguments"]["outcome"]
        for item in sft
    )
    grpo_actions = Counter(
        scenario_from_dict(json.loads(item["scenario_json"])).expected_action
        for item in grpo
    )

    assert sft_actions == grpo_actions
    assert sorted(sft_actions.values()) == [85, 86, 86]
    assert sft == make_sft_examples(257, seed=23)
    assert grpo == make_grpo_examples(257, seed=23)


def test_balanced_training_requires_each_disposition():
    import pytest

    with pytest.raises(ValueError, match="at least 3 examples"):
        make_sft_examples(2, seed=1)
    with pytest.raises(ValueError, match="at least 3 examples"):
        make_grpo_examples(2, seed=1)


def test_order_ids_are_unique_and_task_types_are_shuffled():
    scenarios = generate_scenarios(40, seed=9, split="train")
    assert len({scenario.order_id for scenario in scenarios}) == len(scenarios)
    assert {scenario.expected_action for scenario in scenarios} == {
        "refund",
        "replacement",
        "escalate",
    }
    assert len({scenario.expected_action for scenario in scenarios[::2]}) > 1
    assert len({scenario.expected_action for scenario in scenarios[1::2]}) > 1


def test_generation_covers_rule_branches_and_balanced_escalations():
    scenarios = generate_scenarios(70, seed=11, split="train")
    assert "in_transit" in {s.order_status for s in scenarios}
    assert any(
        s.request_type == "replacement"
        and s.item_condition == "good"
        and s.expected_action == "escalate"
        for s in scenarios
    )

    balanced = make_sft_examples(150, seed=11)
    actions = [
        json.loads(item["completion"])["actions"][-1]["arguments"]["outcome"]
        for item in balanced
    ]
    assert Counter(actions) == {"escalate": 50, "refund": 50, "replacement": 50}
    # Escalation causes should be mixed (not all same request type).
    escalation = [json.loads(item["completion"]) for item in balanced if json.loads(item["completion"])["actions"][-1]["arguments"]["outcome"] == "escalate"]
    # v2: lookup_order -> check_policy -> disposition -> send_reply
    assert all(a["actions"][1]["tool"] == "check_policy" for a in escalation)
    escalate_reasons = [a["actions"][2]["tool"] for a in escalation]
    assert set(escalate_reasons) == {"escalate_ticket"}
