import json
import zipfile
from pathlib import Path

import pytest

from scripts.tools.package_kaggle_submission import (
    build_submit_command,
    package_submission,
    resolve_adapter_dir,
)


def write_adapter(adapter_dir: Path, *, rank: int = 32) -> None:
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": rank,
                "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            }
        ),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake weights")


def test_package_submission_writes_root_level_files(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "run" / "adapter"
    write_adapter(adapter_dir)

    zip_path, names = package_submission(
        adapter_dir=tmp_path / "run",
        zip_path=tmp_path / "submission.zip",
        max_lora_rank=32,
        compression="stored",
        force=False,
    )

    assert names == ["adapter_config.json", "adapter_model.safetensors"]
    with zipfile.ZipFile(zip_path) as zip_file:
        assert sorted(zip_file.namelist()) == ["adapter_config.json", "adapter_model.safetensors"]


def test_package_submission_rejects_rank_over_limit(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    write_adapter(adapter_dir, rank=64)

    with pytest.raises(ValueError, match="LoRA rank"):
        package_submission(
            adapter_dir=adapter_dir,
            zip_path=tmp_path / "submission.zip",
            max_lora_rank=32,
            compression="stored",
            force=False,
        )


def test_resolve_adapter_dir_accepts_run_directory(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "run" / "adapter"
    write_adapter(adapter_dir)

    assert resolve_adapter_dir(tmp_path / "run") == adapter_dir.resolve()


def test_build_submit_command_defaults_to_uv_run_kaggle(tmp_path: Path) -> None:
    command = build_submit_command(
        kaggle_command="uv run kaggle",
        competition="nvidia-nemotron-model-reasoning-challenge",
        zip_path=tmp_path / "submission.zip",
        message="test submission",
    )

    assert command == [
        "uv",
        "run",
        "kaggle",
        "competitions",
        "submit",
        "nvidia-nemotron-model-reasoning-challenge",
        "-f",
        str(tmp_path / "submission.zip"),
        "-m",
        "test submission",
    ]
