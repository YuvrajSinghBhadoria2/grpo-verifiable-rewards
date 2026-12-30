# GRPO with Verifiable Rewards

This repository contains CPU-testable verifiers and a small, reproducible
post-training experiment for a language model that plans customer-support tool
calls. The experiment uses synthetic order data, supervised fine-tuning (SFT),
and Group Relative Policy Optimization (GRPO) with rewards computed by a
deterministic environment.

The support task is deliberately scoped as a **single model completion containing
an ordered multi-action plan**. The simulator executes and scores that plan; it
does not provide interactive tool observations between model turns. It uses no
real customer data, support APIs, or external tools.

## Why this is not a toy demo

- **Real failure mode, real fix:** base model scored **0%** with **100% invalid tool actions**. SFT + a deterministic verifier brought it to **100% success / 0 invalid / 0 policy violations** on a held-out 100-case eval.
- **Verifier-first RLVR:** rewards come from executable checks (JSON schema, tool order, eligibility, refund amount, final disposition) — not LLM-as-judge.
- **Gate before RL:** GRPO is blocked unless SFT passes explicit quality thresholds. This prevented wasted/bad RL runs (and caught regressions).
- **Measured, not vibes:** every claim maps to saved JSON reports. Failed/regressed runs are included, not hidden.

## What is implemented

| File | Purpose |
|---|---|
| `grpo_posttraining/support_env.py` | Synthetic order workflow and deterministic tool-call verifier |
| `grpo_posttraining/support_data.py` | Seeded train/evaluation scenario generation |
| `grpo_posttraining/support_rewards.py` | GRPO reward callback based on environment outcomes |
| `train_support_sft.py` | LoRA SFT on successful synthetic trajectories |
| `train_support_grpo.py` | GRPO starting from the SFT adapter |
| `evaluate_support_agent.py` | Held-out evaluation and JSON result reports |
| `generate_support_data.py` | Export generated training and held-out examples |
| `grpo_posttraining/verifiers.py` | Existing math and code-task verifiers |
| `train_grpo.py` | Existing math-task GRPO example |

The support workflow covers eligible refunds, eligible replacements, and
ineligible requests that must be escalated. The verifier checks JSON structure,
tool order, eligibility, refund amounts, final disposition, and whether a reply
matches the completed disposition.

The reward is `+1.0` for a successful trajectory or `-0.5` for an unsuccessful
one, with `+0.1` for valid JSON, `-0.1` per invalid action, and `-0.75` per
policy violation. Malformed JSON receives a negative format reward. These are
engineering choices for this small experiment, not a claim that reward hacking
is impossible.

## CPU checks and data generation

The verifiers, environment, reward function, and data generator do not require a
GPU:

```bash
python -m pytest tests/ -q
python generate_support_data.py --output-dir data/generated
```

Generated files are local artifacts and are ignored by Git.

## Model training

The training stack is pinned in `requirements-training.txt` to keep the TRL API
reproducible:

```bash
pip install -r requirements-training.txt
```

### Run the full experiment on Kaggle

The Kaggle CLI uploads only the kernel entrypoint, so build a notebook that
bundles the project files before pushing. Use the owner name for the account
whose Kaggle credentials are active:

```bash
python prepare_kaggle_kernel.py \
  --kernel-id yuvrajsinghbh/verifiable-support-agent-posttraining
kaggle kernels push -p /tmp/verifiable-support-agent-kernel \
  --accelerator NvidiaTeslaT4
kaggle kernels status yuvrajsinghbh/verifiable-support-agent-posttraining
kaggle kernels output yuvrajsinghbh/verifiable-support-agent-posttraining \
  --path /tmp/support-agent-kaggle-output
```

The runner installs the pinned dependencies, runs the tests, evaluates the base
model, trains SFT and GRPO adapters, and evaluates both adapters on the same
held-out set. It saves evaluation reports under `results/` and run metadata and
adapters under `artifacts/`; download the kernel outputs and inspect the reports
before recording any model-improvement claims.

The Kaggle orchestrator uses `Qwen/Qwen2.5-1.5B-Instruct`, 1536 SFT examples,
and 384 GRPO examples by default (SFT: 4 epochs, LoRA rank 16, max length
1024). It evaluates the SFT adapter before GRPO and skips GRPO unless SFT
reaches at least 60% exact success, 80% disposition accuracy, and 60% recall
for every action, with invalid-action and policy-violation rates at or below
20%. This avoids spending GPU time on RL from a collapsed or malformed policy.
The individual training scripts retain their smaller 0.5B/256-example defaults.
Model weights are downloaded from Hugging Face on first use. Record the actual
GPU and run configuration in the saved `run_config.json`.

SFT and GRPO training examples are balanced across refund, replacement, and
escalation outcomes, and escalation cases are stratified across rule causes
(too old, not delivered, replacement-request but not damaged). Held-out
evaluation is balanced the same way and reports per-action precision/recall, a
confusion matrix, false-escalation rate, per-cause success, and an
always-escalate baseline.

Run the base-model evaluation first, then SFT, then GRPO:

```bash
python evaluate_support_agent.py \
  --eval-seed 1043 \
  --output results/support-base.json

python train_support_sft.py \
  --train-size 256 \
  --seed 42 \
  --output artifacts/support-sft

python evaluate_support_agent.py \
  --adapter artifacts/support-sft \
  --eval-seed 1043 \
  --output results/support-sft.json

python train_support_grpo.py \
  --adapter artifacts/support-sft \
  --train-size 128 \
  --seed 42 \
  --num-generations 4 \
  --batch-size 4 \
  --output artifacts/support-grpo

python evaluate_support_agent.py \
  --adapter artifacts/support-grpo \
  --eval-seed 1043 \
  --output results/support-sft-grpo.json
```

All three evaluations use the same held-out seed and deterministic decoding.
Reports include task success rate, invalid-action rate, policy-violation rate,
and mean tool calls. Keep the generated JSON reports when recording a real run;
do not substitute the canonical test trajectories for model results.

## Results (measured runs, no cherry-picked dry runs)

### Headline: verified A100 run (Modal) — SFT solves the task end-to-end

**Setup:** NVIDIA A100-SXM4-40GB (Modal), `Qwen/Qwen2.5-1.5B-Instruct`, LoRA rank 16, 1536 SFT examples (2 epochs, lr 2e-5), 384 GRPO examples, held-out 100-case eval (seed 1043), same deterministic decoding for base/SFT/GRPO.

| Model stage | Success | Disposition | Invalid action | Policy violation | Mean tool calls |
|---|---:|---:|---:|---:|---:|
| Base | 0% | 0% | 100% | 0% | 1.0 |
| SFT | **100%** | **100%** | **0%** | **0%** | 3.0 |
| SFT + GRPO | 100% | 100% | 0% | 0% | 3.0 |

**Per-action recall/precision (SFT and SFT+GRPO):** refund 1.0/1.0, replacement 1.0/1.0, escalate 1.0/1.0.

**What this proves:** the base model could not follow the tool contract at all (100% invalid actions). After SFT on verifier-checked trajectories, it hit **100% exact task success with 0 invalid actions and 0 policy violations** on a held-out 100-case eval. The SFT quality gate passed and GRPO completed with **no regression**.

**What this does NOT prove:** GRPO improved over SFT here (SFT was already at ceiling). I do not claim a GRPO lift from this run.

Reports: [`results/modal-a100-strong/`](./results/modal-a100-strong/)

### Earlier verified run (Kaggle T4, v11) — same result reproduced

The same pipeline was previously reproduced on a Kaggle Tesla T4 (1536 SFT examples, 4 epochs, LoRA rank 16, 384 GRPO examples, same eval): Base 0% / 100% invalid -> SFT 100% / 0% invalid / 0% policy / 1.0 recall across refund-replacement-escalate -> SFT+GRPO 100% (no regression). Reports: [`results/kaggle-v11/`](./results/kaggle-v11/)

### A100 stress test (Modal) — fair GRPO-vs-SFT comparison (no fake win)

To give GRPO room to improve, I ran a weaker SFT (1 epoch, 768 examples, lr 2e-5) on an NVIDIA A100-40GB (Modal) and then applied GRPO (512 examples, 4 generations, beta 0.02).

| Model stage | Success | Disposition | Invalid action | Policy violation | Escalate recall | Refund recall | Replacement recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0% | 0% | 100% | 0% | 0.0 | 0.0 | 0.0 |
| SFT | **90%** | **92%** | 10% | 10% | **0.788** | 0.971 | 1.0 |
| SFT + GRPO | 90% | 90% | 10% | 10% | 0.697 | **1.0** | 1.0 |

**Honest read:** GRPO did **not** beat SFT overall. It improved refund recall slightly but regressed escalate recall/disposition (the same failure mode seen in earlier diagnostics). I kept the run and report instead of hiding it.

Reports: [`results/modal-a100/`](./results/modal-a100/)

### Failure analysis / run history (why the gate exists)

| Run | Setup | Outcome | Lesson |
|---|---|---|---|
| v6 | 0.5B, unbalanced labels | SFT 50%, GRPO 50% | collapsed to always-escalate baseline |
| v7 | 0.5B, balanced labels | SFT 21% / 79% invalid, GRPO 0% / 100% invalid | RL from bad SFT policy collapsed harder |
| v8 | 1.5B, 768 SFT examples | SFT 50%, replacement recall 0% | gate correctly blocked GRPO |
| v11 | 1.5B, explicit decision contract + cause-stratified data | **SFT 100%, GRPO 100% (no regression)** | verified end-to-end result |
| v12 | follow-up | SFT 83%, GRPO regressed (escalate recall 0.485) | do not claim GRPO improvement |
| Modal A100 | weaker SFT to give GRPO room | SFT 90%, GRPO 90% but worse escalate recall | fair test, still no GRPO lift |

This is why the project has an **SFT quality gate** before GRPO, a deterministic verifier, and per-action/per-cause evals instead of a single success number.

For a smaller GRPO run on a constrained GPU, reduce the sample count and use a
two-completion group:

```bash
python train_support_grpo.py \
  --adapter artifacts/support-sft \
  --train-size 64 \
  --num-generations 2 \
  --batch-size 2 \
  --max-completion-length 160 \
  --output artifacts/support-grpo-small
```

Training artifacts under `artifacts/` are not committed. Evaluation reports
under `results/` can be committed after they are produced and reviewed.

## Existing math and code examples

The existing GRPO math example remains available:

```bash
python train_grpo.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset openai/gsm8k
```

`run_code_solution` executes generated code in a subprocess with a timeout. A
timeout is **not** a security sandbox; do not use this verifier to execute
untrusted code on a sensitive machine.

## Interpreting the results

This is a compact portfolio experiment, not evidence of production RL, safe
execution of arbitrary code, distributed training, or a multi-turn deployed
agent. Report only completed runs, include the GPU and settings, and compare the
base, SFT, and SFT-plus-GRPO models on the held-out set before claiming an
improvement.
