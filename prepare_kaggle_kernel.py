import argparse
import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path


NOTEBOOK_NAME = "support_agent_experiment.ipynb"
PROJECT_FILES = (
    "requirements.txt",
    "requirements-training.txt",
    "run_kaggle.py",
    "train_grpo.py",
    "train_support_sft.py",
    "train_support_grpo.py",
    "evaluate_support_agent.py",
    "generate_support_data.py",
    "grpo_posttraining/__init__.py",
    "grpo_posttraining/rewards.py",
    "grpo_posttraining/support_data.py",
    "grpo_posttraining/support_env.py",
    "grpo_posttraining/support_eval.py",
    "grpo_posttraining/support_rewards.py",
    "grpo_posttraining/training_utils.py",
    "grpo_posttraining/verifiers.py",
    "tests/test_verifiers.py",
    "tests/test_support_data.py",
    "tests/test_support_env.py",
    "tests/test_support_eval.py",
    "tests/test_support_rewards.py",
)


def build_project_archive(repository_root: Path) -> bytes:
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative_path in PROJECT_FILES:
            path = repository_root / relative_path
            if not path.is_file():
                raise FileNotFoundError(f"Required project file is missing: {path}")
            archive.write(path, relative_path)
    return archive_buffer.getvalue()


def build_bootstrap_cell(project_archive: bytes) -> str:
    encoded_archive = base64.b64encode(project_archive).decode("ascii")
    wrapped_archive = "\n".join(
        f'    "{chunk}"' for chunk in textwrap.wrap(encoded_archive, 100)
    )
    return f"""import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

project_archive = (
{wrapped_archive}
)
project_root = Path("/kaggle/working/verifiable-support-agent")
project_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(project_archive))) as archive:
    archive.extractall(project_root)

subprocess.run(
    [sys.executable, str(project_root / "run_kaggle.py")],
    cwd=project_root,
    check=True,
)
"""


def prepare_kaggle_kernel(
    repository_root: Path, output_dir: Path, kernel_id: str
) -> tuple[Path, Path]:
    parts = kernel_id.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("Kernel ID must use the format <owner>/<kernel-slug>")

    output_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = output_dir / NOTEBOOK_NAME
    metadata_path = output_dir / "kernel-metadata.json"
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "run-support-agent",
                "metadata": {},
                "outputs": [],
                "source": build_bootstrap_cell(build_project_archive(repository_root)),
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    metadata = {
        "id": kernel_id,
        "title": "Verifiable Support Agent Posttraining",
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }

    notebook_path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return notebook_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a self-contained Kaggle notebook for the support-agent experiment."
    )
    parser.add_argument("--kernel-id", required=True, help="Kaggle kernel owner/slug")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/verifiable-support-agent-kernel"),
    )
    args = parser.parse_args()

    notebook_path, metadata_path = prepare_kaggle_kernel(
        Path(__file__).resolve().parent, args.output_dir, args.kernel_id
    )
    print(f"Notebook: {notebook_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
