import modal

app = modal.App("grpo-verifiable-rewards")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers==4.51.3",
        "trl==0.15.2",
        "datasets==3.5.0",
        "accelerate==1.6.0",
        "peft==0.15.2",
        "pyyaml",
        "pytest",
    )
    .add_local_dir(
        ".",
        remote_path="/root/grpo-verifiable-rewards",
        ignore=["__pycache__", "out", "out-v5", ".venv", "*.pyc", ".git"],
    )
)

volume = modal.Volume.from_name("grpo-verifiable-rewards-results", create_if_missing=True)


@app.function(
    gpu="A100-40GB",
    image=image,
    timeout=60 * 60 * 3,
    volumes={"/outputs": volume},
)
def train(
    train_size: int = 512,
    grpo_train_size: int = 384,
    eval_size: int = 100,
    seed: int = 42,
    eval_seed: int = 1043,
    sft_epochs: float = 1.0,
    sft_learning_rate: float = 1e-5,
    lora_rank: int = 8,
    max_length: int = 1024,
    grpo_epochs: float = 1.0,
    grpo_learning_rate: float = 1e-6,
    grpo_beta: float = 0.02,
    grpo_num_generations: int = 4,
    grpo_batch_size: int = 4,
    grpo_focus_hard: bool = False,
):
    import os
    import subprocess
    import sys
    import pathlib
    import shutil

    os.chdir("/root/grpo-verifiable-rewards")
    print("files:", sorted(os.listdir(".")))

    # Pull latest run script defaults into place (workspace is source of truth)
    # Ensure results/artifacts go to persistent volume too.
    for d in ["results", "artifacts"]:
        p = pathlib.Path(d)
        p.mkdir(exist_ok=True)

    cmd = [
        sys.executable,
        "run_kaggle.py",
        "--skip-install",
        "--train-size",
        str(train_size),
        "--grpo-train-size",
        str(grpo_train_size),
        "--eval-size",
        str(eval_size),
        "--seed",
        str(seed),
        "--eval-seed",
        str(eval_seed),
        "--sft-epochs",
        str(sft_epochs),
        "--sft-learning-rate",
        str(sft_learning_rate),
        "--lora-rank",
        str(lora_rank),
        "--max-length",
        str(max_length),
        "--grpo-epochs",
        str(grpo_epochs),
        "--grpo-learning-rate",
        str(grpo_learning_rate),
        "--grpo-beta",
        str(grpo_beta),
        "--grpo-num-generations",
        str(grpo_num_generations),
        "--grpo-batch-size",
        str(grpo_batch_size),
    ]
    if grpo_focus_hard:
        cmd.append("--grpo-focus-hard")
    print("\n$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd)
    if p.returncode != 0:
        # Copy partial results before failing
        if pathlib.Path("results").exists():
            shutil.copytree("results", "/outputs/results-partial", dirs_exist_ok=True)
        volume.commit()
        raise SystemExit(p.returncode)

    # Persist results/artifacts/configs
    for d in ["results", "artifacts"]:
        src = pathlib.Path(d)
        if src.exists():
            shutil.copytree(src, f"/outputs/{d}", dirs_exist_ok=True)

    # also copy any run_config json written by scripts
    for f in pathlib.Path(".").glob("**/run_config.json"):
        rel = f.relative_to(".")
        dst = pathlib.Path("/outputs") / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)

    volume.commit()
    print("\n== DONE ==")
    for root, _, files in os.walk("/outputs"):
        for f in files:
            path = os.path.join(root, f)
            print(os.path.getsize(path), path)


@app.local_entrypoint()
def main(
    train_size: int = 512,
    grpo_train_size: int = 384,
    eval_size: int = 100,
    seed: int = 42,
    eval_seed: int = 1043,
    sft_epochs: float = 1.0,
    sft_learning_rate: float = 1e-5,
    lora_rank: int = 8,
    max_length: int = 1024,
    grpo_epochs: float = 1.0,
    grpo_learning_rate: float = 1e-6,
    grpo_beta: float = 0.02,
    grpo_num_generations: int = 4,
    grpo_batch_size: int = 4,
    grpo_focus_hard: bool = False,
):
    train.remote(
        train_size=train_size,
        grpo_train_size=grpo_train_size,
        eval_size=eval_size,
        seed=seed,
        eval_seed=eval_seed,
        sft_epochs=sft_epochs,
        sft_learning_rate=sft_learning_rate,
        lora_rank=lora_rank,
        max_length=max_length,
        grpo_epochs=grpo_epochs,
        grpo_learning_rate=grpo_learning_rate,
        grpo_beta=grpo_beta,
        grpo_num_generations=grpo_num_generations,
        grpo_batch_size=grpo_batch_size,
        grpo_focus_hard=grpo_focus_hard,
    )
