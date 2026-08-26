# GRPO with Verifiable Rewards

Group Relative Policy Optimization (GRPO) for post-training language models using
**verifiable rewards** — correctness signals computed by a programmatic verifier
rather than a learned reward model.

This repo completes the post-training stack alongside
[Fine-tuned-with_DPO](https://github.com/YuvrajSinghBhadoria2/Fine-tuned-with_DPO)
(SFT → DPO). It adds the **RL stage (GRPO)** and reuses the verifier mindset from
[terminal-bench-minimum-enclosing-ball](https://github.com/YuvrajSinghBhadoria2/terminal-bench-minimum-enclosing-ball)
(an adversarial, hidden-point verifier): here the verifier is the reward.

## Why verifiable rewards

- No reward-model drift or reward hacking: the signal is exact (answer correct? tests pass?).
- Cheap and reproducible: the verifier is pure Python, runs on CPU, and is unit-tested.
- Maps directly to the "RL with verifiable rewards" family used for math/code reasoning.

## What's inside

| File | Role |
|------|------|
| `grpo_posttraining/verifiers.py` | `math_correct`, `format_ok`, `run_code_solution` (sandboxed) |
| `grpo_posttraining/rewards.py` | reward composition for math / code tasks |
| `train_grpo.py` | TRL `GRPOTrainer` loop over a chat-template dataset |
| `tests/test_verifiers.py` | CPU-runnable unit tests (no GPU needed) |

## Verifier design

The reward combines a **correctness term** (exact match on the boxed/final answer,
or sandboxed execution of generated code against hidden tests) with an optional
**format term** (presence of `\boxed{}` / `####` / `<answer>`). The code verifier
runs each candidate in a subprocess with a timeout — the same isolation principle
as a hidden-point test harness.

## Quickstart

```bash
pip install -r requirements.txt

# CPU: validate the verifier + reward logic (no GPU)
python -m pytest tests/ -q

# GPU: run GRPO (e.g. Colab / a CUDA box)
python train_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k
```

## Notes

- Training requires a CUDA GPU (vLLM/TRL). The verifier and reward code are
  fully CPU-testable, which is how this repo is validated in CI.
- Swap `kind="code"` in `composite_reward` to train on code-generation tasks with
  hidden unit tests.
