import io
import json
import zipfile
from pathlib import Path

from prepare_kaggle_kernel import (
    NOTEBOOK_NAME,
    PROJECT_FILES,
    build_project_archive,
    prepare_kaggle_kernel,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_project_archive_contains_training_entrypoints_and_dependencies():
    with zipfile.ZipFile(io.BytesIO(build_project_archive(REPOSITORY_ROOT))) as archive:
        bundled_files = set(archive.namelist())

    assert set(PROJECT_FILES) <= bundled_files
    assert {
        "evaluate_support_agent.py",
        "train_support_sft.py",
        "train_support_grpo.py",
        "requirements-training.txt",
        "tests/test_support_env.py",
    } <= bundled_files


def test_prepared_kernel_is_valid_notebook_with_account_specific_metadata(tmp_path):
    notebook_path, metadata_path = prepare_kaggle_kernel(
        REPOSITORY_ROOT,
        tmp_path,
        "example-user/verifiable-support-agent-posttraining",
    )

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert notebook_path.name == NOTEBOOK_NAME
    assert notebook["nbformat"] == 4
    assert notebook["cells"][0]["cell_type"] == "code"
    assert "run_kaggle.py" in notebook["cells"][0]["source"]
    compile(notebook["cells"][0]["source"], NOTEBOOK_NAME, "exec")
    assert metadata["kernel_type"] == "notebook"
    assert metadata["id"] == "example-user/verifiable-support-agent-posttraining"
    assert metadata["code_file"] == NOTEBOOK_NAME
