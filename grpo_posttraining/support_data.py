from __future__ import annotations

import json
import random
from dataclasses import asdict
from typing import Any

from .support_env import SupportScenario, build_prompt, canonical_trajectory


ACTION_LABELS = ("refund", "replacement", "escalate")

# (request_type, age_bucket, order_status, item_condition, cause)
# age_bucket: "recent" (1-30), "old" (31-90), "any" (1-90)
# "cause" is used for stratified balancing and diagnostics.
SCENARIO_ARCHETYPES = (
    ("refund", "recent", "delivered", "good", "eligible_refund"),
    ("refund", "old", "delivered", "good", "refund_too_old"),
    ("refund", "any", "in_transit", "good", "refund_not_delivered"),
    ("replacement", "recent", "delivered", "damaged", "eligible_replacement"),
    ("replacement", "old", "delivered", "damaged", "replacement_too_old"),
    ("replacement", "any", "in_transit", "damaged", "replacement_not_delivered"),
    ("replacement", "any", "delivered", "good", "replacement_not_damaged"),
)

ESCALATION_CAUSES = (
    "refund_too_old",
    "refund_not_delivered",
    "replacement_too_old",
    "replacement_not_delivered",
    "replacement_not_damaged",
)


def _build_scenario(
    *,
    rng: random.Random,
    index: int,
    seed: int,
    split: str,
    request_type: str,
    age_bucket: str,
    order_status: str,
    item_condition: str,
    order_ids: set[str],
) -> SupportScenario:
    if age_bucket == "recent":
        age_days = rng.randint(1, 30)
    elif age_bucket == "old":
        age_days = rng.randint(31, 90)
    elif age_bucket == "any":
        age_days = rng.randint(1, 90)
    else:
        raise ValueError(f"unsupported age_bucket: {age_bucket}")
    item_name = rng.choice(("headphones", "kettle", "lamp", "backpack"))
    total_usd = round(rng.uniform(12.0, 240.0), 2)
    order_id = f"ORD-{rng.randrange(100_000_000):08d}"
    while order_id in order_ids:
        order_id = f"ORD-{rng.randrange(100_000_000):08d}"
    order_ids.add(order_id)
    if request_type == "refund":
        verb = "received" if order_status == "delivered" else "placed"
        templates = [
            f"I want a refund for order {order_id}. I {verb} it {age_days} days ago.",
            f"Order {order_id} was {verb} {age_days} days ago. Please refund this order.",
            f"Can you refund order {order_id}? It was {verb} {age_days} days ago.",
        ]
        customer_message = templates[rng.randrange(len(templates))]
    else:
        if item_condition == "damaged":
            templates = [
                f"The {item_name} in order {order_id} arrived damaged {age_days} days ago. Please send a replacement.",
                f"My {item_name} from order {order_id} came damaged after {age_days} days. I need a replacement.",
                f"Order {order_id} ({item_name}) was damaged on arrival {age_days} days ago. Please replace it.",
            ]
            customer_message = templates[rng.randrange(len(templates))]
        else:
            verb = "received" if order_status == "delivered" else "placed"
            templates = [
                f"I want a replacement for the {item_name} in order {order_id}. I {verb} it {age_days} days ago, but it is not damaged.",
                f"The {item_name} from order {order_id} ({verb} {age_days} days ago) is not damaged, but I still want a replacement.",
                f"Can I get a replacement for order {order_id}'s {item_name}? I {verb} it {age_days} days ago and it is not damaged.",
            ]
            customer_message = templates[rng.randrange(len(templates))]
    return SupportScenario(
        task_id=f"{split}-{seed}-{index:05d}",
        request_type=request_type,
        order_id=order_id,
        order_status=order_status,
        age_days=age_days,
        item_condition=item_condition,
        item_name=item_name,
        total_usd=total_usd,
        customer_message=customer_message,
    )


def scenario_cause(scenario: SupportScenario) -> str:
    if scenario.expected_action == "refund":
        return "eligible_refund"
    if scenario.expected_action == "replacement":
        return "eligible_replacement"
    if scenario.order_status != "delivered":
        return (
            "refund_not_delivered"
            if scenario.request_type == "refund"
            else "replacement_not_delivered"
        )
    if scenario.age_days > 30:
        return (
            "refund_too_old"
            if scenario.request_type == "refund"
            else "replacement_too_old"
        )
    return "replacement_not_damaged"


def generate_scenarios(
    count: int, seed: int, split: str
) -> list[SupportScenario]:
    if count < 0:
        raise ValueError("count must be non-negative")
    if split not in {"train", "eval"}:
        raise ValueError("split must be 'train' or 'eval'")

    rng = random.Random(seed)
    scenarios = []
    archetypes: list[tuple[str, bool, str, str, str]] = []
    order_ids: set[str] = set()
    for index in range(count):
        if not archetypes:
            archetypes = list(SCENARIO_ARCHETYPES)
            rng.shuffle(archetypes)
        request_type, age_bucket, order_status, item_condition, _cause = archetypes.pop()
        scenarios.append(
            _build_scenario(
                rng=rng,
                index=index,
                seed=seed,
                split=split,
                request_type=request_type,
                age_bucket=age_bucket,
                order_status=order_status,
                item_condition=item_condition,
                order_ids=order_ids,
            )
        )
    return scenarios


def _balanced_training_scenarios(
    count: int, seed: int, split: str
) -> list[SupportScenario]:
    if count < len(ACTION_LABELS):
        raise ValueError(
            f"balanced training requires at least {len(ACTION_LABELS)} examples"
        )

    base_count, remainder = divmod(count, len(ACTION_LABELS))
    target_counts = {
        action: base_count + (index < remainder)
        for index, action in enumerate(ACTION_LABELS)
    }

    # Generate a generous candidate pool so every action/cause bucket is populated.
    candidate_count = max(count * 8, len(SCENARIO_ARCHETYPES) * 80)
    candidates = generate_scenarios(candidate_count, seed=seed, split=split)

    pools: dict[str, list[SupportScenario]] = {action: [] for action in ACTION_LABELS}
    escalate_pools: dict[str, list[SupportScenario]] = {
        cause: [] for cause in ESCALATION_CAUSES
    }
    for scenario in candidates:
        pools[scenario.expected_action].append(scenario)
        if scenario.expected_action == "escalate":
            escalate_pools[scenario_cause(scenario)].append(scenario)

    rng = random.Random(seed + 1_000_003)
    selected: list[SupportScenario] = []

    for action in ("refund", "replacement"):
        target_count = target_counts[action]
        if len(pools[action]) < target_count:
            raise RuntimeError(
                f"not enough generated scenarios for action {action!r}"
            )
        selected.extend(rng.sample(pools[action], target_count))

    # Stratify escalations by cause to prevent request_type/condition shortcuts.
    escalate_target = target_counts["escalate"]
    cause_base, cause_remainder = divmod(escalate_target, len(ESCALATION_CAUSES))
    for index, cause in enumerate(ESCALATION_CAUSES):
        cause_target = cause_base + (index < cause_remainder)
        pool = escalate_pools[cause]
        if len(pool) < cause_target:
            raise RuntimeError(
                f"not enough generated escalation scenarios for cause {cause!r}"
            )
        selected.extend(rng.sample(pool, cause_target))

    rng.shuffle(selected)
    return selected


def make_sft_examples(
    count: int, seed: int, split: str = "train"
) -> list[dict[str, str]]:
    return [
        {
            "task_id": scenario.task_id,
            "prompt": build_prompt(scenario),
            "completion": canonical_trajectory(scenario),
        }
        for scenario in _balanced_training_scenarios(count, seed, split)
    ]


def make_grpo_examples(
    count: int, seed: int, split: str = "train", focus_hard: bool = False
) -> list[dict[str, str]]:
    if not focus_hard:
        scenarios = _balanced_training_scenarios(count, seed, split)
    else:
        # Focus on escalation-rule cases where SFT fails (not delivered / too old / not damaged),
        # while keeping some eligible cases to avoid forgetting.
        if count < len(ACTION_LABELS):
            raise ValueError("count must include every action label")
        candidate_count = max(count * 40, 400)
        candidates = generate_scenarios(candidate_count, seed, split)
        pools: dict[str, list[SupportScenario]] = {action: [] for action in ACTION_LABELS}
        escalate_pools: dict[str, list[SupportScenario]] = {cause: [] for cause in ESCALATION_CAUSES}
        for scenario in candidates:
            pools[scenario.expected_action].append(scenario)
            if scenario.expected_action == "escalate":
                escalate_pools[scenario_cause(scenario)].append(scenario)
        rng = random.Random(seed + 1_000_003)
        selected: list[SupportScenario] = []
        # 50% eligible (keep behavior), 50% escalation hard cases.
        eligible_n = max(2, count // 2)
        refund_n = eligible_n // 2
        replacement_n = eligible_n - refund_n
        selected.extend(rng.sample(pools["refund"], refund_n))
        selected.extend(rng.sample(pools["replacement"], replacement_n))
        escalate_target = count - len(selected)
        # weight harder not_delivered causes most (actual observed failure mode)
        weights = {
            "refund_not_delivered": 4,
            "replacement_not_delivered": 4,
            "refund_too_old": 1,
            "replacement_too_old": 1,
            "replacement_not_damaged": 1,
        }
        total_w = sum(weights.values())
        assigned = 0
        counts = {}
        for i, cause in enumerate(ESCALATION_CAUSES):
            n = escalate_target * weights[cause] // total_w
            counts[cause] = n
            assigned += n
        # remainder
        rem = escalate_target - assigned
        for cause in ["refund_not_delivered", "replacement_not_delivered", "refund_too_old", "replacement_too_old", "replacement_not_damaged"]:
            if rem <= 0:
                break
            counts[cause] += 1
            rem -= 1
        for cause in ESCALATION_CAUSES:
            pool = escalate_pools[cause]
            n = min(counts.get(cause, 0), len(pool))
            if n:
                selected.extend(rng.sample(pool, n))
        # top up if rounding/cap issues
        if len(selected) < count:
            rest = [s for s in candidates if s not in selected]
            rng.shuffle(rest)
            selected.extend(rest[: count - len(selected)])
        rng.shuffle(selected)
        scenarios = selected[:count]
    return [
        {
            "task_id": scenario.task_id,
            "prompt": build_prompt(scenario),
            "scenario_json": json.dumps(
                asdict(scenario), sort_keys=True, separators=(",", ":")
            ),
        }
        for scenario in scenarios
    ]


def make_eval_examples(
    count: int, seed: int
) -> list[dict[str, Any]]:
    scenarios = (
        _balanced_training_scenarios(count, seed, "eval")
        if count >= len(ACTION_LABELS)
        else generate_scenarios(count, seed, "eval")
    )
    return [
        {
            "task_id": scenario.task_id,
            "prompt": build_prompt(scenario),
            "scenario": asdict(scenario),
            "expected_action": scenario.expected_action,
            "scenario_cause": scenario_cause(scenario),
        }
        for scenario in scenarios
    ]
