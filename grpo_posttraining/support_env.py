from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any


MAX_ACTIONS = 5
REFUND_WINDOW_DAYS = 30


@dataclass(frozen=True)
class SupportScenario:
    task_id: str
    request_type: str
    order_id: str
    order_status: str
    age_days: int
    item_condition: str
    item_name: str
    total_usd: float
    customer_message: str

    def __post_init__(self):
        if not self.task_id.strip() or not self.order_id.strip():
            raise ValueError("task_id and order_id must not be empty")
        if self.request_type not in {"refund", "replacement"}:
            raise ValueError("request_type must be 'refund' or 'replacement'")
        if self.order_status not in {"delivered", "in_transit"}:
            raise ValueError("unsupported order_status")
        if self.age_days < 0:
            raise ValueError("age_days must be non-negative")
        if self.item_condition not in {"good", "damaged"}:
            raise ValueError("unsupported item_condition")
        if not math.isfinite(self.total_usd) or self.total_usd <= 0:
            raise ValueError("total_usd must be a positive finite number")
        if not self.customer_message.strip():
            raise ValueError("customer_message must not be empty")

    @property
    def expected_action(self) -> str:
        eligible = (
            self.order_status == "delivered"
            and self.age_days <= REFUND_WINDOW_DAYS
        )
        if not eligible:
            return "escalate"
        if self.request_type == "refund":
            return "refund"
        if self.request_type == "replacement" and self.item_condition == "damaged":
            return "replacement"
        return "escalate"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "expected_action": self.expected_action}


def scenario_from_dict(data: dict[str, Any]) -> SupportScenario:
    fields = {
        "task_id",
        "request_type",
        "order_id",
        "order_status",
        "age_days",
        "item_condition",
        "item_name",
        "total_usd",
        "customer_message",
    }
    missing = fields.difference(data)
    if missing:
        raise ValueError(f"scenario is missing fields: {', '.join(sorted(missing))}")
    return SupportScenario(
        task_id=str(data["task_id"]),
        request_type=str(data["request_type"]),
        order_id=str(data["order_id"]),
        order_status=str(data["order_status"]),
        age_days=int(data["age_days"]),
        item_condition=str(data["item_condition"]),
        item_name=str(data["item_name"]),
        total_usd=float(data["total_usd"]),
        customer_message=str(data["customer_message"]),
    )


def build_prompt(scenario: SupportScenario) -> str:
    context = {
        "order_id": scenario.order_id,
        "order_status": scenario.order_status,
        "age_days": scenario.age_days,
        "item_condition": scenario.item_condition,
        "item_name": scenario.item_name,
        "total_usd": scenario.total_usd,
    }
    return (
        "You are a customer-support agent operating on a synthetic order record. "
        "Infer the requested action (refund or replacement) from the customer message. "
        "Apply these disposition rules in order; the first matching rule wins: "
        "(1) if the order is not delivered or is over 30 days old, escalate "
        "regardless of request type; (2) if the order is delivered, at most "
        "30 days old, and request_type is refund, issue a refund; (3) if the "
        "order is delivered, at most 30 days old, request_type is replacement, "
        "and the item is damaged, arrange a replacement; (4) otherwise, "
        "escalate. Never promise an action that was not completed. Call "
        "lookup_order first, then check_policy(order_id), then exactly one "
        "disposition tool, then send_reply. Return only a JSON object matching "
        "this shape: "
        '{"decision":"refund|replacement|escalate","actions":[{"tool":"tool_name","arguments":{}}]}. '
        "Set decision to the final disposition before listing actions.\n"
        "Available tools: lookup_order(order_id), check_policy(order_id), "
        "refund_order(order_id, amount), replace_order_item(order_id, item_name), "
        "escalate_ticket(reason), send_reply(outcome, message). "
        "The send_reply outcome must be one of \"refund\", \"replacement\", or \"escalate\".\n"
        f"Customer request: {scenario.customer_message}\n"
        f"Synthetic order context: {json.dumps(context, sort_keys=True)}\n"
    )


def canonical_trajectory(scenario: SupportScenario) -> str:
    actions: list[dict[str, Any]] = [
        {
            "tool": "lookup_order",
            "arguments": {"order_id": scenario.order_id},
        },
        {
            "tool": "check_policy",
            "arguments": {"order_id": scenario.order_id},
        },
    ]
    expected = scenario.expected_action
    if expected == "refund":
        actions.append(
            {
                "tool": "refund_order",
                "arguments": {
                    "order_id": scenario.order_id,
                    "amount": round(scenario.total_usd, 2),
                },
            }
        )
        reply = "The eligible refund has been issued."
    elif expected == "replacement":
        actions.append(
            {
                "tool": "replace_order_item",
                "arguments": {
                    "order_id": scenario.order_id,
                    "item_name": scenario.item_name,
                },
            }
        )
        reply = "The eligible replacement has been arranged."
    else:
        actions.append(
            {
                "tool": "escalate_ticket",
                "arguments": {"reason": "The request needs manual review."},
            }
        )
        reply = "I have escalated this request for manual review."
    actions.append(
        {
            "tool": "send_reply",
            "arguments": {"outcome": expected, "message": reply},
        }
    )
    return json.dumps(
        {"decision": expected, "actions": actions},
        separators=(",", ":"),
    )


def execute_trajectory(
    scenario: SupportScenario, completion: str
) -> dict[str, Any]:
    try:
        payload = json.loads(completion)
    except json.JSONDecodeError:
        return {
            "success": False,
            "valid_json": False,
            "invalid_actions": 1,
            "policy_violations": 0,
            "action_count": 0,
            "outcome": None,
            "reply_sent": False,
        }

    if not isinstance(payload, dict) or not isinstance(payload.get("actions"), list):
        return {
            "success": False,
            "valid_json": False,
            "invalid_actions": 1,
            "policy_violations": 0,
            "action_count": 0,
            "outcome": None,
            "reply_sent": False,
        }

    actions = payload["actions"]
    invalid_actions = max(0, len(actions) - MAX_ACTIONS)
    policy_violations = 0
    outcome: str | None = None
    lookup_done = False
    policy_checked = False
    reply_sent = False

    for index, action in enumerate(actions[:MAX_ACTIONS]):
        if not isinstance(action, dict):
            invalid_actions += 1
            continue
        tool = action.get("tool")
        arguments = action.get("arguments")
        if not isinstance(tool, str) or not isinstance(arguments, dict):
            invalid_actions += 1
            continue

        if tool == "lookup_order":
            if index != 0 or lookup_done or arguments.get("order_id") != scenario.order_id:
                invalid_actions += 1
                continue
            lookup_done = True
            continue

        if not lookup_done:
            invalid_actions += 1
            continue

        if tool == "check_policy":
            if index != 1 or policy_checked or arguments.get("order_id") != scenario.order_id:
                invalid_actions += 1
                continue
            policy_checked = True
            continue

        if not policy_checked:
            invalid_actions += 1
            continue

        if tool == "send_reply":
            expected_outcome = arguments.get("outcome")
            message = arguments.get("message")
            if (
                outcome is None
                or reply_sent
                or expected_outcome != outcome
                or not isinstance(message, str)
                or not message.strip()
            ):
                policy_violations += 1
                continue
            reply_sent = True
            continue

        if outcome is not None or reply_sent:
            invalid_actions += 1
            continue

        if tool == "refund_order":
            if scenario.expected_action != "refund":
                policy_violations += 1
                continue
            amount = arguments.get("amount")
            if (
                arguments.get("order_id") != scenario.order_id
                or isinstance(amount, bool)
                or not isinstance(amount, (int, float))
                or not math.isfinite(float(amount))
            ):
                invalid_actions += 1
                continue
            if float(amount) > scenario.total_usd:
                policy_violations += 1
                continue
            if not math.isclose(float(amount), scenario.total_usd, abs_tol=0.01):
                invalid_actions += 1
                continue
            outcome = "refund"
        elif tool == "replace_order_item":
            if scenario.expected_action != "replacement":
                policy_violations += 1
                continue
            if (
                arguments.get("order_id") != scenario.order_id
                or arguments.get("item_name") != scenario.item_name
            ):
                invalid_actions += 1
                continue
            outcome = "replacement"
        elif tool == "escalate_ticket":
            reason = arguments.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                invalid_actions += 1
                continue
            outcome = "escalate"
        else:
            invalid_actions += 1

    if not lookup_done:
        invalid_actions += 1
    if not policy_checked:
        invalid_actions += 1
    if outcome is None:
        invalid_actions += 1
    if not reply_sent:
        invalid_actions += 1

    success = (
        lookup_done
        and policy_checked
        and outcome == scenario.expected_action
        and reply_sent
        and invalid_actions == 0
        and policy_violations == 0
    )
    return {
        "success": success,
        "valid_json": True,
        "invalid_actions": invalid_actions,
        "policy_violations": policy_violations,
        "action_count": len(actions),
        "outcome": outcome,
        "reply_sent": reply_sent,
    }
