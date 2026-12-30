import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grpo_posttraining.verifiers import (
    extract_boxed,
    normalize_number,
    math_correct,
    format_ok,
    run_code_solution,
)
from grpo_posttraining.rewards import math_reward, code_reward
from train_grpo import make_reward_fn


def test_extract_boxed():
    assert extract_boxed("The answer is \\boxed{42}.") == "42"
    assert extract_boxed("#### 3.5") == "3.5"
    assert extract_boxed("<answer> 7 </answer>") == "7"
    assert extract_boxed("no answer here") is None


def test_normalize_number():
    assert normalize_number("1,000") == 1000.0
    assert normalize_number("3.50") == 3.5
    assert normalize_number("12%") == 12.0
    assert normalize_number("abc") is None


def test_math_correct():
    assert math_correct("... so \\boxed{8}", 8)
    assert math_correct("#### 12.0", "12")
    assert math_correct("\\boxed{42}", "Reasoning steps.\n#### 42")
    assert not math_correct("#### 5", 6)
    assert math_correct("<answer>yes</answer>", "yes")


def test_format_ok():
    assert format_ok("\\boxed{1}")
    assert format_ok("#### 1")
    assert not format_ok("just text")


def test_math_reward():
    assert math_reward("\\boxed{8}", 8) >= 1.2
    assert math_reward("no answer", 8) == 0.0


def test_math_grpo_reward_handles_plain_text_completions():
    reward_fn = make_reward_fn()
    assert reward_fn(["The answer is \\boxed{42}"], ["Reasoning.\n#### 42"]) == [1.2]


def test_code_reward():
    solution = "def add(a, b):\n    return a + b\n"
    tests = (
        "assert add(2, 3) == 5\n"
        "assert add(-1, 1) == 0\n"
    )
    assert code_reward(solution, tests) == 1.0
    bad = "def add(a, b):\n    return a - b\n"
    assert code_reward(bad, tests) == 0.0


def test_run_code_solution_timeout():
    evil = "while True:\n    pass\n"
    assert run_code_solution(evil, "", timeout=1) is False
