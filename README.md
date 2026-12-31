# Verifiable Support-Agent Post-Training (RLVR)

A small, reproducible post-training project for a tool-using support agent: **supervised fine-tuning (SFT)** followed by **GRPO** with rewards from a **deterministic verifier** (no LLM judge). The task uses synthetic order data only — no real customer data, APIs, or external tools.

The model emits a single JSON plan containing ordered tool calls. The environment executes and scores that plan deterministically (not an interactive multi-turn tool loop).

## Results (measured, saved reports)

### v2 (harder env) — GRPO beats SFT on the same fixed eval ✅

v2 makes the task harder: the agent must **infer refund vs. replacement from the customer message** (`request_type` hidden from context) and follow a 4-step contract: `lookup_order → check_policy → disposition → send_reply`.

**Setup (Modal A100-SXM4-40GB):** `Qwen/Qwen2.5-1.5B-Instruct`, LoRA r=16 (alpha 32, dropout 0.05, q/k/v/o/gate/up/down proj), SFT 768 examples / 1 epoch / lr 2e-5 / max_length 1024, GRPO 384 examples / 1 epoch / lr 1e-7 / beta 0.02 / 8 generations / batch 8, fixed 100-case held-out eval (seed 1043), same deterministic decoding for base/SFT/GRPO.

| Model stage | Success | Disposition | Invalid action | Policy violation | Escalate recall | Refund recall | Replacement recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0% | 0% | 100% | 0% | 0.000 | 0.000 | 0.000 |
| SFT | 93% | 93% | 7% | 7% | 0.788 | 1.000 | 1.000 |
| SFT + GRPO | **95%** | **95%** | **5%** | **5%** | **0.848** | 1.000 | 1.000 |

**Read:** GRPO improved the SFT policy by +2 pp success/disposition on the same fixed eval, with lower invalid/policy rates and higher escalate recall, and no refund/replacement regression. The base model could not follow the tool contract (100% invalid actions).

**Honesty notes (important):**
- This is a **within-run** comparison (same SFT checkpoint → GRPO, same eval). SFT baseline varied 93–94% across v2 runs due to training randomness.
- Two earlier v2 GRPO attempts did **not** beat SFT and are logged: over-escalation from skewed sampling (`results/modal-a100-v2-grpo-focus/`, SFT 94% → GRPO 82%) and no lift with balanced low-LR update (`results/modal-a100-v2-grpo-balanced/`, SFT 94% → GRPO 93%).
- The winning run used targeted hard-case GRPO sampling (50/50 eligible + escalation-rule cases, weighted to `*_not_delivered`) and decision-shaped reward credit. Reports: [`results/modal-a100-v2-grpo-focus50/`](./results/modal-a100-v2-grpo-focus50/).

### v1 (original env) — verifier + SFT solve the task end-to-end (ceiling)

Original env exposed `request_type` in context and required 3 tool steps (`lookup_order → disposition → send_reply`). SFT reached ceiling; GRPO showed no regression (no lift claim).

| Setup | Base | SFT | SFT+GRPO | Notes |
|---|---:|---:|---:|---|
| Modal A100-40GB, Qwen2.5-1.5B, 1536 SFT / 2 ep / lr 2e-5, 384 GRPO | 0% (100% invalid) | **100%** (0 invalid, 0 policy, 1.0 recall) | 100% (no regression) | [`results/modal-a100-strong/`](./results/modal-a100-strong/) |
| Kaggle T4 (v11), same pipeline | 0% (100% invalid) | **100%** (0 invalid, 0 policy, 1.0 recall) | 100% (no regression) | [`results/kaggle-v11/`](./results/kaggle-v11/) |
| Modal A100, weaker SFT (768/1ep) stress test | 0% | 90% | 90% (escalate recall regressed 0.788→0.697) | no GRPO lift; [`results/modal-a100/`](./results/modal-a100/) |

## What this demonstrates

- **Real failure mode → measured fix:** base model scored 0% with 100% invalid tool actions; SFT + deterministic verifier produced a working policy.
- **Verifier-driven RLVR:** rewards come from executable checks (JSON schema, tool order, eligibility, refund amount, disposition, reply consistency) — not LLM-as-judge.
- **SFT quality gate before RL:** GRPO is blocked unless SFT meets explicit thresholds (prevents wasted/collapsed RL runs).
- **GRPO > SFT on a harder task:** when the env was made harder (v2), GRPO improved over SFT on the fixed eval (+2 pp, better escalate recall, no regression).
- **Honest reporting:** failed/regressed runs are kept alongside wins; no GRPO-lift claim is made where SFT was already at ceiling.

## Repository layout

| Path | Purpose |
|---|---|
| `grpo_posttraining/support_env.py` | Synthetic order workflow and deterministic tool-call verifier |
| `grpo_posttraining/support_data.py` | Seeded/balanced scenario generation (train/eval, hard-case focus) |
| `grpo_posttraining/support_rewards.py` | GRPO reward function (verifier outcome + shaped decision credit) |
| `grpo_posttraining/support_eval.py` | Metrics, per-action/per-cause reporting, SFT quality gate |
| `train_support_sft.py` | LoRA SFT on verifier-passing trajectories |
| `train_support_grpo.py` | GRPO from SFT adapter (LoRA) |
| `evaluate_support_agent.py` | Held-out evaluation → JSON report |
| `run_kaggle.py` | End-to-end pipeline (tests → base eval → SFT → gate → GRPO → eval) |
| `run_modal.py` | Modal A100 runner |
| `generate_support_data.py` | Export generated examples |
| `grpo_posttraining/verifiers.py` | Math/code verifiers (separate examples) |
| `train_grpo.py` | Math-task GRPO example |
| `tests/` | CPU tests for env, data, rewards, eval |

## Environment / verifier

The support workflow covers eligible refunds, eligible replacements, and ineligible requests that must be escalated. The deterministic verifier checks JSON structure, tool order, required `check_policy` step (v2), eligibility, refund amounts, final disposition, and reply consistency.

Reward (engineering choice for this experiment): `+1.0` success / `-0.5` failure, `+0.1` valid JSON / `-0.2` invalid JSON, `-0.1` per invalid action, `-0.75` per policy violation, plus small shaped credit for correct disposition/check step (used for GRPO signal). A timeout / verifier pass is not a security sandbox for arbitrary code.

## Reproduce

CPU checks (no GPU):

```bash
python -m pytest tests/ -q
python generate_support_data.py --output-dir data/generated
```

Install training deps (pinned):

```bash
pip install -r requirements-training.txt
```

Run the full pipeline (GPU):

```bash
python run_kaggle.py --skip-install
```

Or run stages manually (same held-out eval seed/decoding):

```bash
python evaluate_support_agent.py --eval-seed 1043 --output results/support-base.json
python train_support_sft.py --train-size 256 --seed 42 --output artifacts/support-sft
python evaluate_support_agent.py --adapter artifacts/support-sft --eval-seed 1043 --output results/support-sft.json
python train_support_grpo.py --adapter artifacts/support-sft --train-size 128 --seed 42 --num-generations 4 --batch-size 4 --output artifacts/support-grpo
python evaluate_support_agent.py --adapter artifacts/support-grpo --eval-seed 1043 --output results/support-sft-grpo.json
```

Modal (A100): see `run_modal.py` (parameters exposed for SFT/GRPO/eval).

## Run history (selected)

| Run | Setup | Outcome | Lesson |
|---|---|---|---|
| v6 | 0.5B, unbalanced labels | SFT 50%, GRPO 50% | always-escalate collapse |
| v7 | 0.5B, balanced labels | SFT 21% / 79% invalid, GRPO 0% / 100% invalid | RL from bad SFT collapsed harder |
| v8 | 1.5B, 768 SFT examples | SFT 50%, replacement recall 0% | gate correctly blocked GRPO |
| v11 | 1.5B, explicit decision contract + stratified data | SFT 100%, GRPO 100% | verified v1 ceiling |
| Modal A100 strong (v1) | A100, 1536/2ep SFT | SFT 100%, GRPO 100% | verified, no GRPO-lift claim |
| v2 (harder env) | hide request_type + require `check_policy` | SFT 93–94% | creates room for RL |
| v2 GRPO focus-hard (75/25) | 8 gens, lr 5e-7 | SFT 94% → GRPO 82% | over-escalation regression |
| v2 GRPO balanced | 8 gens, lr 2e-7 | SFT 94% → GRPO 93% | no lift |
| v2 GRPO focus 50/50 | 8 gens, lr 1e-7 | **SFT 93% → GRPO 95%** | **GRPO > SFT** (measured) |

## Scope / limitations

- Compact portfolio experiment, not a production agent or a claim about safe arbitrary-code execution.
- Single-shot plan execution scored by a simulator (no interactive tool observations between turns).
- v2 GRPO>SFT result is +2 pp on a 100-case eval; baseline has small run-to-run variance (93–94%). Report includes failed attempts.
- No claim of generalization beyond this synthetic support workflow.

## Artifacts

- `results/` — committed evaluation JSON reports (base/SFT/GRPO) for measured runs.
- `artifacts/` — local model adapters/run configs (not committed).
- `data/generated/` — local generated datasets (not committed).
