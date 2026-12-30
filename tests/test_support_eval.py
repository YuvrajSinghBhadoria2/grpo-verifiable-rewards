import pytest

from grpo_posttraining.support_data import make_eval_examples
from grpo_posttraining.support_env import canonical_trajectory, scenario_from_dict
from grpo_posttraining.support_eval import (
    sft_is_ready_for_grpo,
    summarize_completions,
)


def test_metrics_compare_valid_and_policy_violating_trajectories():
    examples = make_eval_examples(4, seed=17)
    first_scenario = scenario_from_dict(examples[0]["scenario"])
    good = canonical_trajectory(first_scenario)
    bad = '{"actions":[]}'
    metrics, details = summarize_completions(examples[:2], [good, bad])

    assert metrics["scenario_count"] == 2
    assert metrics["success_rate"] == 0.5
    assert metrics["invalid_action_rate"] == 0.5
    assert len(details) == 2


def test_disposition_metrics_expose_always_escalate_collapse():
    examples = make_eval_examples(6, seed=17)
    escalations = [
        '{"actions":[{"tool":"lookup_order","arguments":{"order_id":"'
        + example["scenario"]["order_id"]
        + '"}},{"tool":"check_policy","arguments":{"order_id":"'
        + example["scenario"]["order_id"]
        + '"}},{"tool":"escalate_ticket","arguments":{"reason":"Needs manual review."}},'
        '{"tool":"send_reply","arguments":{"outcome":"escalate","message":"Escalated."}}]}'
        for example in examples
    ]
    metrics, details = summarize_completions(examples, escalations)

    escalate_count = sum(1 for e in examples if e["expected_action"] == "escalate")
    total = len(examples)
    assert metrics["success_rate"] == escalate_count / total
    assert metrics["disposition_accuracy"] == escalate_count / total
    assert metrics["always_escalate_baseline_success_rate"] == escalate_count / total
    assert metrics["false_escalation_rate"] == 1.0
    assert metrics["per_action"]["refund"]["recall"] == 0.0
    assert metrics["per_action"]["replacement"]["recall"] == 0.0
    assert all(item["predicted_action"] == "escalate" for item in details)


def test_invalid_completion_is_counted_as_an_invalid_action_prediction():
    examples = make_eval_examples(1, seed=1)
    metrics, details = summarize_completions(examples, ["not json"])

    assert details[0]["predicted_action"] == "invalid"
    assert metrics["confusion_matrix"][details[0]["expected_action"]]["invalid"] == 1


def test_sft_readiness_gate_requires_accuracy_and_all_action_recalls():
    metrics = {
        "success_rate": 0.8,
        "disposition_accuracy": 0.9,
        "invalid_action_rate": 0.0,
        "policy_violation_rate": 0.0,
        "per_action": {
            "refund": {"recall": 0.9},
            "replacement": {"recall": 0.9},
            "escalate": {"recall": 0.9},
        },
    }
    assert sft_is_ready_for_grpo(metrics)

    metrics["per_action"]["replacement"]["recall"] = 0.0
    assert not sft_is_ready_for_grpo(metrics)

    metrics["per_action"]["replacement"]["recall"] = 0.9
    metrics["success_rate"] = 0.0
    assert not sft_is_ready_for_grpo(metrics)


def test_metrics_reject_empty_or_mismatched_inputs():
    with pytest.raises(ValueError, match="must not be empty"):
        summarize_completions([], [])
    with pytest.raises(ValueError, match="counts must match"):
        summarize_completions(make_eval_examples(1, seed=1), [])
