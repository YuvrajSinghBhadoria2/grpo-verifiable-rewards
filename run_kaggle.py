import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from grpo_posttraining.support_eval import sft_is_ready_for_grpo


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def run_stage(label: str, command: list[str]) -> None:
    print(f"\n== {label} ==", flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"{label} finished in {time.monotonic() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run the full support-agent SFT/GRPO benchmark on Kaggle GPU."
    )
    parser.add_argument("--train-size", type=int, default=768)
    parser.add_argument("--grpo-train-size", type=int, default=512)
    parser.add_argument("--eval-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=1043)
    parser.add_argument("--sft-epochs", type=float, default=2)
    parser.add_argument("--sft-learning-rate", type=float, default=2e-5)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--grpo-epochs", type=float, default=1.0)
    parser.add_argument("--grpo-learning-rate", type=float, default=1e-6)
    parser.add_argument("--grpo-beta", type=float, default=0.02)
    parser.add_argument("--grpo-num-generations", type=int, default=4)
    parser.add_argument("--grpo-batch-size", type=int, default=4)
    parser.add_argument("--grpo-focus-hard", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()
    if min(args.train_size, args.grpo_train_size, args.eval_size) <= 0:
        parser.error("dataset sizes must be positive")

    python = sys.executable
    if not args.skip_install:
        run_stage(
            "Install pinned training dependencies",
            [
                python,
                "-m",
                "pip",
                "install",
                "--quiet",
                "-r",
                str(ROOT / "requirements-training.txt"),
            ],
        )

    import torch

    print(
        f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}",
        flush=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is unavailable to the installed PyTorch build")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    run_stage("Run CPU tests", [python, "-m", "pytest", "tests/", "-q"])
    run_stage(
        "Evaluate base model",
        [
            python,
            "evaluate_support_agent.py",
            "--model",
            MODEL,
            "--eval-size",
            str(args.eval_size),
            "--eval-seed",
            str(args.eval_seed),
            "--output",
            "results/support-base.json",
        ],
    )
    run_stage(
        "Train SFT adapter",
        [
            python,
            "train_support_sft.py",
            "--model",
            MODEL,
            "--train-size",
            str(args.train_size),
            "--seed",
            str(args.seed),
            "--epochs",
            str(args.sft_epochs),
            "--learning-rate",
            str(args.sft_learning_rate),
            "--lora-rank",
            str(args.lora_rank),
            "--max-length",
            str(args.max_length),
            "--output",
            "artifacts/support-sft",
        ],
    )
    run_stage(
        "Evaluate SFT adapter",
        [
            python,
            "evaluate_support_agent.py",
            "--model",
            MODEL,
            "--adapter",
            "artifacts/support-sft",
            "--eval-size",
            str(args.eval_size),
            "--eval-seed",
            str(args.eval_seed),
            "--output",
            "results/support-sft.json",
        ],
    )
    sft_report = json.loads(Path("results/support-sft.json").read_text())
    if not sft_is_ready_for_grpo(sft_report["metrics"]):
        print(
            "\nSkipping GRPO: SFT must reach at least 60% exact success, 80% "
            "disposition accuracy, and 60% recall for every action, with "
            "invalid-action and policy-violation rates at or below 20%. "
            "Inspect results/support-sft.json "
            "before choosing the next SFT iteration.",
            flush=True,
        )
        return

    grpo_cmd = [
            python,
            "train_support_grpo.py",
            "--model",
            MODEL,
            "--adapter",
            "artifacts/support-sft",
            "--train-size",
            str(args.grpo_train_size),
            "--seed",
            str(args.seed),
            "--epochs",
            str(args.grpo_epochs),
            "--learning-rate",
            str(args.grpo_learning_rate),
            "--beta",
            str(args.grpo_beta),
            "--num-generations",
            str(args.grpo_num_generations),
            "--batch-size",
            str(args.grpo_batch_size),
            "--max-prompt-length",
            "640",
            "--max-completion-length",
            "160",
            "--output",
            "artifacts/support-grpo",
        ]
    if args.grpo_focus_hard:
        grpo_cmd.append("--focus-hard")
    run_stage("Train GRPO adapter", grpo_cmd)
    run_stage(
        "Evaluate SFT plus GRPO adapter",
        [
            python,
            "evaluate_support_agent.py",
            "--model",
            MODEL,
            "--adapter",
            "artifacts/support-grpo",
            "--eval-size",
            str(args.eval_size),
            "--eval-seed",
            str(args.eval_seed),
            "--output",
            "results/support-sft-grpo.json",
        ],
    )
    print(
        "\nBenchmark reports are in results/. "
        "Model adapters and run configs are in artifacts/.",
        flush=True,
    )


if __name__ == "__main__":
    main()
