from __future__ import annotations

from collections import Counter
from typing import Any

from .support_data import ACTION_LABELS
from .support_env import execute_trajectory, scenario_from_dict


PREDICTION_LABELS = (*ACTION_LABELS, "invalid")


def summarize_completions(
    examples: list[dict[str, Any]], completions: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not examples:
        raise ValueError("evaluation set must not be empty")
    if len(examples) != len(completions):
        raise ValueError("example and completion counts must match")

    details = []
    for example, completion in zip(examples, completions):
        scenario = scenario_from_dict(example["scenario"])
        result = execute_trajectory(scenario, completion)
        prediction = (
            result["outcome"]
            if result["outcome"] in ACTION_LABELS
            else "invalid"
        )
        details.append(
            {
                "task_id": scenario.task_id,
                "expected_action": scenario.expected_action,
                "scenario_cause": example.get("scenario_cause"),
                "predicted_action": prediction,
                "completion_preview": completion[:500],
                **result,
            }
        )

    count = len(details)
    expected_counts = Counter(item["expected_action"] for item in details)
    predicted_counts = Counter(item["predicted_action"] for item in details)
    confusion_matrix = {
        expected: {
            predicted: sum(
                item["expected_action"] == expected
                and item["predicted_action"] == predicted
                for item in details
            )
            for predicted in PREDICTION_LABELS
        }
        for expected in ACTION_LABELS
    }
    per_action = {}
    for action in ACTION_LABELS:
        true_positives = confusion_matrix[action][action]
        false_positives = predicted_counts[action] - true_positives
        false_negatives = expected_counts[action] - true_positives
        precision = (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives
            else 0.0
        )
        per_action[action] = {
            "support": expected_counts[action],
            "precision": precision,
            "recall": recall,
            "f1": (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            ),
        }

    eligible_count = count - expected_counts["escalate"]
    cause_metrics = {}
    for item in details:
        cause = item.get("scenario_cause")
        if not cause:
            continue
        bucket = cause_metrics.setdefault(cause, {"count": 0, "successes": 0})
        bucket["count"] += 1
        bucket["successes"] += int(item["success"])
    for bucket in cause_metrics.values():
        bucket["success_rate"] = bucket["successes"] / bucket["count"]

    metrics = {
        "scenario_count": count,
        "success_rate": sum(item["success"] for item in details) / count,
        "disposition_accuracy": sum(
            item["predicted_action"] == item["expected_action"]
            for item in details
        )
        / count,
        "always_escalate_baseline_success_rate": expected_counts["escalate"] / count,
        "false_escalation_rate": (
            sum(
                item["expected_action"] != "escalate"
                and item["predicted_action"] == "escalate"
                for item in details
            )
            / eligible_count
            if eligible_count
            else 0.0
        ),
        "invalid_action_rate": sum(
            item["invalid_actions"] > 0 for item in details
        )
        / count,
        "policy_violation_rate": sum(
            item["policy_violations"] > 0 for item in details
        )
        / count,
        "mean_tool_calls": sum(item["action_count"] for item in details) / count,
        "per_action": per_action,
        "confusion_matrix": confusion_matrix,
        "per_cause": dict(sorted(cause_metrics.items())),
    }
    return metrics, details


def sft_is_ready_for_grpo(
    metrics: dict[str, Any],
    *,
    minimum_success_rate: float = 0.6,
    minimum_disposition_accuracy: float = 0.8,
    minimum_action_recall: float = 0.6,
    maximum_invalid_action_rate: float = 0.2,
    maximum_policy_violation_rate: float = 0.2,
) -> bool:
    if (
        metrics["success_rate"] < minimum_success_rate
        or metrics["disposition_accuracy"] < minimum_disposition_accuracy
        or metrics["invalid_action_rate"] > maximum_invalid_action_rate
        or metrics["policy_violation_rate"] > maximum_policy_violation_rate
    ):
        return False
    return all(
        metrics["per_action"][action]["recall"] >= minimum_action_recall
        for action in ACTION_LABELS
    )
