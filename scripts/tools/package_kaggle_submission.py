#!/usr/bin/env python3
"""Nemotron LoRA adapter を Kaggle 提出用 zip にまとめ、必要なら提出する。"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

DEFAULT_COMPETITION = "nvidia-nemotron-model-reasoning-challenge"
DEFAULT_KAGGLE_COMMAND = "uv run kaggle"
REQUIRED_CONFIG = "adapter_config.json"
WEIGHT_CANDIDATES = ("adapter_model.safetensors", "adapter_model.bin")
COMPRESSION_METHODS = {
    "stored": ZIP_STORED,
    "deflated": ZIP_DEFLATED,
}


def resolve_adapter_dir(path: Path) -> Path:
    """run directory または adapter directory から実 adapter directory を返す。"""

    path = path.expanduser().resolve()
    if (path / REQUIRED_CONFIG).is_file():
        return path

    adapter_dir = path / "adapter"
    if (adapter_dir / REQUIRED_CONFIG).is_file():
        return adapter_dir

    raise FileNotFoundError(
        f"{REQUIRED_CONFIG} が見つかりません。adapter directory か run directory を指定してください: {path}"
    )


def load_adapter_config(adapter_dir: Path) -> dict[str, object]:
    """adapter_config.json を読み込む。"""

    config_path = adapter_dir / REQUIRED_CONFIG
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{config_path} が JSON として読めません。") from error


def validate_adapter(adapter_dir: Path, *, max_lora_rank: int) -> tuple[dict[str, object], Path]:
    """提出に必要な最低限のファイルと LoRA rank を検証する。"""

    config = load_adapter_config(adapter_dir)
    rank = config.get("r")
    if rank is None:
        raise ValueError(f"{adapter_dir / REQUIRED_CONFIG} に LoRA rank `r` がありません。")
    if int(rank) > max_lora_rank:
        raise ValueError(f"LoRA rank が上限を超えています: r={rank}, max={max_lora_rank}")

    for candidate in WEIGHT_CANDIDATES:
        weight_path = adapter_dir / candidate
        if weight_path.is_file():
            return config, weight_path

    expected = ", ".join(WEIGHT_CANDIDATES)
    raise FileNotFoundError(f"adapter weight が見つかりません。期待ファイル: {expected} in {adapter_dir}")


def default_zip_path(adapter_dir: Path) -> Path:
    """既定の zip 出力先を返す。"""

    run_dir = adapter_dir.parent if adapter_dir.name == "adapter" else adapter_dir
    return run_dir / "submission.zip"


def package_submission(
    *,
    adapter_dir: Path,
    zip_path: Path,
    max_lora_rank: int,
    compression: str,
    force: bool,
) -> tuple[Path, list[str]]:
    """adapter_config と adapter weight を zip root へ格納する。"""

    adapter_dir = resolve_adapter_dir(adapter_dir)
    _, weight_path = validate_adapter(adapter_dir, max_lora_rank=max_lora_rank)
    compression_method = COMPRESSION_METHODS[compression]
    zip_path = zip_path.expanduser().resolve()

    if zip_path.exists() and not force:
        raise FileExistsError(f"既存 zip を上書きしません。必要なら --force を付けてください: {zip_path}")
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    files = [adapter_dir / REQUIRED_CONFIG, weight_path]
    with ZipFile(zip_path, "w", compression_method) as zip_file:
        for file_path in files:
            zip_file.write(file_path, file_path.name)

    with ZipFile(zip_path) as zip_file:
        names = sorted(zip_file.namelist())
    if REQUIRED_CONFIG not in names:
        raise RuntimeError(f"{REQUIRED_CONFIG} が zip に含まれていません: {zip_path}")
    if not any(candidate in names for candidate in WEIGHT_CANDIDATES):
        raise RuntimeError(f"adapter weight が zip に含まれていません: {zip_path}")
    return zip_path, names


def build_submit_command(
    *,
    kaggle_command: str,
    competition: str,
    zip_path: Path,
    message: str,
) -> list[str]:
    """Kaggle CLI 提出コマンドを組み立てる。"""

    command = shlex.split(kaggle_command)
    return [
        *command,
        "competitions",
        "submit",
        competition,
        "-f",
        str(zip_path),
        "-m",
        message,
    ]


def submit_zip(
    *,
    kaggle_command: str,
    competition: str,
    zip_path: Path,
    message: str,
    dry_run: bool,
) -> int:
    """submission.zip を Kaggle CLI で提出する。"""

    command = build_submit_command(
        kaggle_command=kaggle_command,
        competition=competition,
        zip_path=zip_path,
        message=message,
    )
    print("submit command:", shlex.join(command))
    if dry_run:
        return 0
    completed = subprocess.run(command, check=False)
    return int(completed.returncode)


def build_parser() -> argparse.ArgumentParser:
    """CLI parser を作る。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "adapter_dir",
        type=Path,
        help="adapter_config.json を含む adapter directory、または outputs/sft/<experiment> の run directory。",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="出力する submission.zip の path。省略時は adapter/run directory 配下に作る。",
    )
    parser.add_argument("--force", action="store_true", help="既存 zip を上書きする。")
    parser.add_argument("--max-lora-rank", type=int, default=32, help="提出で許容する LoRA rank 上限。")
    parser.add_argument(
        "--compression",
        choices=sorted(COMPRESSION_METHODS),
        default="stored",
        help="zip 圧縮方式。safetensors は縮みにくいため既定は高速な stored。",
    )
    parser.add_argument("--submit", action="store_true", help="zip 作成後に Kaggle CLI で提出する。")
    parser.add_argument("--dry-run", action="store_true", help="提出コマンドを表示するが実行しない。")
    parser.add_argument("--competition", default=DEFAULT_COMPETITION, help="Kaggle competition slug。")
    parser.add_argument("--message", default=None, help="Kaggle submission message。--submit では必須。")
    parser.add_argument(
        "--kaggle-command",
        default=DEFAULT_KAGGLE_COMMAND,
        help="Kaggle CLI 実行コマンド。既定は `uv run kaggle`。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint。"""

    args = build_parser().parse_args(argv)
    adapter_dir = resolve_adapter_dir(args.adapter_dir)
    zip_path = args.zip_path if args.zip_path is not None else default_zip_path(adapter_dir)

    packaged_zip, names = package_submission(
        adapter_dir=adapter_dir,
        zip_path=zip_path,
        max_lora_rank=args.max_lora_rank,
        compression=args.compression,
        force=args.force,
    )
    size_mb = packaged_zip.stat().st_size / 1024 / 1024
    print(f"created: {packaged_zip} ({size_mb:.1f} MiB)")
    print("zip entries:", ", ".join(names))

    if not args.submit:
        return 0
    if not args.message:
        raise ValueError("--submit では --message が必要です。")
    return submit_zip(
        kaggle_command=args.kaggle_command,
        competition=args.competition,
        zip_path=packaged_zip,
        message=args.message,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
