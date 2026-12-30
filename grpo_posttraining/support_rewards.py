from __future__ import annotations

import json
from typing import Any

from .support_env import execute_trajectory, scenario_from_dict


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        text = []
        for message in completion:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                text.append(message["content"])
        return "\n".join(text)
    return str(completion)


def trajectory_reward(completion: str, scenario_data: dict[str, Any]) -> float:
    scenario = scenario_from_dict(scenario_data)
    result = execute_trajectory(scenario, completion)
    reward = 0.1 if result["valid_json"] else -0.2
    reward += 1.0 if result["success"] else -0.5
    reward -= min(result["invalid_actions"], 5) * 0.1
    reward -= min(result["policy_violations"], 2) * 0.75
    # Partial credit to create learning signal on hard cases:
    # reward correct disposition decision (the key failure mode), and
    # reward following the required check_policy step.
    outcome = result.get("outcome")
    predicted_action = outcome if outcome in {"refund", "replacement", "escalate"} else "invalid"
    if predicted_action == scenario.expected_action:
        reward += 0.35
    if result.get("valid_json"):
        try:
            payload = json.loads(completion)
        except Exception:
            payload = {}
        actions = payload.get("actions", []) if isinstance(payload, dict) else []
        if any(isinstance(a, dict) and a.get("tool") == "check_policy" for a in actions):
            reward += 0.05
    return reward


def support_reward(completions, scenario_json, **kwargs) -> list[float]:
    if len(completions) != len(scenario_json):
        raise ValueError("completion and scenario counts must match")
    rewards = []
    for completion, scenario in zip(completions, scenario_json):
        scenario_data = json.loads(scenario) if isinstance(scenario, str) else scenario
        rewards.append(trajectory_reward(completion_text(completion), scenario_data))
    return rewards
