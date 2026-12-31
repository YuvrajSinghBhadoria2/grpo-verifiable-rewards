# Verifiable Support-Agent Post-Training (RLVR)

Deterministic-verifier post-training for a tool-using support agent: **SFT → GRPO** with executable rewards (no LLM judge).  
Task: emit a valid, policy-compliant JSON tool plan over synthetic order workflows (no real customer data/APIs).

## At a Glance (Measured)

| Environment | Base | SFT | SFT + GRPO | Notes |
|---|---:|---:|---:|---|
| **v2 (harder, A100)** | 0% success (100% invalid) | 93% | **95%** | GRPO > SFT on same fixed 100-case eval; escalate recall 0.788 → **0.848**, invalid/policy 7% → **5%**. [Report](./results/modal-a100-v2-grpo-focus50/) |
| **v1 (A100, strong)** | 0% (100% invalid) | **100%** | 100% | Verifier + SFT solved task end-to-end; GRPO no regression (no lift claim). [Report](./results/modal-a100-strong/) |
| **v1 (Kaggle T4, v11)** | 0% (100% invalid) | **100%** | 100% | Same result reproduced. [Report](./results/kaggle-v11/) |

> All numbers come from saved JSON reports. Failed/regressed GRPO attempts are logged (not hidden).

## v2 Result: GRPO Beats SFT (Harder Environment)

**Why v2 is harder:** the prompt hides `request_type` (model must infer refund vs. replacement from the message) and requires a 4-step contract: `lookup_order → check_policy → disposition → send_reply`.

**Setup (fixed for comparison):** Modal NVIDIA A100-SXM4-40GB · `Qwen/Qwen2.5-1.5B-Instruct` · LoRA r=16 (alpha 32, dropout 0.05, `q/k/v/o/gate/up/down_proj`) · SFT 768 examples / 1 epoch / lr 2e-5 / max_length 1024 · GRPO 384 examples / 1 epoch / lr 1e-7 / beta 0.02 / 8 generations / batch 8 · 100-case held-out eval (seed 1043) · deterministic decoding.

| Model stage | Success | Disposition | Invalid action | Policy violation | Escalate recall | Refund recall | Replacement recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0% | 0% | 100% | 0% | 0.000 | 0.000 | 0.000 |
| SFT | 93% | 93% | 7% | 7% | 0.788 | 1.000 | 1.000 |
| **SFT + GRPO** | **95%** | **95%** | **5%** | **5%** | **0.848** | 1.000 | 1.000 |

**Interpretation**
- **Measured gain:** +2 pp success/disposition, +6.0 pp escalate recall, -2 pp invalid/policy rate, no refund/replacement regression.
- **Within-run comparison:** same SFT checkpoint → GRPO, same fixed eval.
- **Honesty:** SFT baseline varied 93–94% across v2 runs (training randomness). This is not a cherry-picked ceiling claim.

**Logged attempts (v2):**

| Run | Result | Takeaway |
|---|---|---|
| `modal-a100-v2` | SFT 94%, GRPO 94% | No lift / no regression |
| `modal-a100-v2-grpo-focus` (75/25 hard-case sampling) | SFT 94% → GRPO 82% | Over-escalated (regression) |
| `modal-a100-v2-grpo-balanced` (balanced, lr 2e-7) | SFT 94% → GRPO 93% | No lift |
| **`modal-a100-v2-grpo-focus50` (50/50, lr 1e-7)** | **SFT 93% → GRPO 95%** | **GRPO > SFT** |

## v1 Baseline (Verified End-to-End)

Original env (request type visible, 3-step contract). SFT reached ceiling; GRPO did not regress.

| Setup | Base | SFT | SFT+GRPO | Report |
|---|---:|---:|---:|---|
| Modal A100-40GB, Qwen2.5-1.5B, 1536 SFT / 2 ep / lr 2e-5, 384 GRPO | 0% (100% invalid) | **100%** | 100% (no regression) | [`modal-a100-strong`](./results/modal-a100-strong/) |
| Kaggle T4 v11, same pipeline | 0% (100% invalid) | **100%** | 100% (no regression) | [`kaggle-v11`](./results/kaggle-v11/) |
| Modal A100 stress test (weaker SFT) | 0% | 90% | 90% (escalate recall regressed) | [`modal-a100`](./results/modal-a100/) |

## What This Project Shows

- **Verifier-first RLVR:** rewards come from executable checks (JSON schema, tool order, eligibility, refund amount, disposition, reply consistency), not LLM-as-judge.
- **Real failure mode fixed:** base model 0% / 100% invalid actions → trained policy executes valid, policy-compliant tool plans.
- **SFT quality gate before RL:** GRPO runs only when SFT passes explicit thresholds (prevents wasted/collapsed RL runs).
- **Measured GRPO lift on a harder task:** v2 created headroom; targeted GRPO improved over SFT on the fixed eval.
- **Auditability:** per-action/per-cause metrics, saved JSON reports, and failed runs included.

## System Design

| Component | Implementation |
|---|---|
| Environment / verifier | `grpo_posttraining/support_env.py` — deterministic tool execution + policy checks |
| Data generation | `grpo_posttraining/support_data.py` — seeded, balanced scenarios; hard-case GRPO sampling |
| Reward | `grpo_posttraining/support_rewards.py` — verifier outcome + shaped decision credit |
| Evaluation / gate | `grpo_posttraining/support_eval.py` — metrics, confusion/recall, SFT readiness gate |
| SFT training | `train_support_sft.py` — LoRA SFT on verifier-passing trajectories |
| GRPO training | `train_support_grpo.py` — GRPO from SFT adapter |
| End-to-end runner | `run_kaggle.py` (pipeline), `run_modal.py` (A100) |
| Tests | `tests/` — CPU-verifiable env/data/reward/eval checks |

**Reward (engineering choice):** `+1.0` success / `-0.5` failure, `+0.1` valid JSON / `-0.2` invalid JSON, `-0.1` per invalid action, `-0.75` per policy violation, plus small shaped credit for correct disposition and required `check_policy` step (to provide GRPO learning signal). The deterministic verifier remains the source of truth.

## Reproduce

**CPU checks (no GPU):**
```bash
python -m pytest tests/ -q
python generate_support_data.py --output-dir data/generated
```

**Install training dependencies (pinned):**
```bash
pip install -r requirements-training.txt
```

**Full pipeline (GPU):**
```bash
python run_kaggle.py --skip-install
```

**Manual stages (same fixed eval seed/decoding):**
```bash
python evaluate_support_agent.py --eval-seed 1043 --output results/support-base.json
python train_support_sft.py --train-size 256 --seed 42 --output artifacts/support-sft
python evaluate_support_agent.py --adapter artifacts/support-sft --eval-seed 1043 --output results/support-sft.json
python train_support_grpo.py --adapter artifacts/support-sft --train-size 128 --seed 42 --num-generations 4 --batch-size 4 --output artifacts/support-grpo
python evaluate_support_agent.py --adapter artifacts/support-grpo --eval-seed 1043 --output results/support-sft-grpo.json
```

**Modal A100:** `run_modal.py` exposes SFT/GRPO/eval parameters (see `--grpo-focus-hard`, `--grpo-num-generations`, etc.).

## Scope and Limitations

- Compact, auditable portfolio experiment — not a production agent.
- Single-shot JSON plan scored by a deterministic simulator (no interactive tool observations between turns).
- v2 GRPO>SFT gain is +2 pp on a 100-case fixed eval; SFT baseline shows 93–94% run-to-run variance. Failed attempts are reported.
- Synthetic support workflow only; no claim of broad generalization or safe arbitrary-code execution.

## Artifacts

- `results/` — committed JSON evaluation reports for measured runs.
- `artifacts/` — local adapters/checkpoints/run configs (not committed).
- `data/generated/` — local generated datasets (not committed).
