from .verifiers import math_correct, format_ok, run_code_solution


def math_reward(completion: str, answer, format_weight: float = 0.2) -> float:
    r = 1.0 if math_correct(completion, answer) else 0.0
    if format_ok(completion):
        r += format_weight
    return r


def code_reward(solution: str, tests: str, format_weight: float = 0.0) -> float:
    return 1.0 if run_code_solution(solution, tests) else 0.0


def composite_reward(
    completion: str, answer=None, tests: str = None, kind: str = "math"
) -> float:
    if kind == "math":
        return math_reward(completion, answer)
    if kind == "code":
        return code_reward(completion, tests)
    raise ValueError(f"unknown kind: {kind}")


def reward_for_grpo(samples, answers, kind: str = "math"):
    return [composite_reward(s, a, kind=kind) for s, a in zip(samples, answers)]
