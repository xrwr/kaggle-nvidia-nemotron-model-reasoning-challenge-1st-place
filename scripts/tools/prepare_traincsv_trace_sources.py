from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    _is_numeric_problem,
    _is_pure_symbol_problem,
    _parse_prompt,
)

DEFAULT_SOURCE_SPLIT_DIR = Path("data/splits/001_stratified")
DEFAULT_OUTPUT_ROOT = Path("data/derived")

DERIVED_PURE_SYMBOL_DIR = "035_equation_transformation_pure_join_train_sources"
DERIVED_NUMERIC_DIR = "036_equation_transformation_numeric_sources"
DERIVED_BIT_DIR = "077_bit_manipulation_traincsv_sources_from_033"

SPLIT_NAMES = ("train", "val")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL を record list として読む。"""

    if not path.exists():
        raise FileNotFoundError(f"入力 JSONL が見つかりません: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """record list を JSONL として書く。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    path.write_text(f"{text}\n" if text else "", encoding="utf-8")


def _clean_output_dir(path: Path, *, force: bool) -> None:
    """出力 directory を作成する。既存 directory は force 指定時だけ消す。"""

    if path.exists():
        if not force:
            raise FileExistsError(f"出力 directory が既に存在します。上書きする場合は --force を付けてください: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _normalize_trace_source_record(record: dict[str, Any], *, split_name: str, puzzle_type: str) -> dict[str, str]:
    """trace 生成に必要な列だけに揃える。"""

    return {
        "id": str(record.get("id", "")).strip(),
        "prompt": str(record.get("prompt", "")),
        "answer": str(record.get("answer", "")).strip(),
        "puzzle_type": puzzle_type,
        "split": split_name,
    }


def _is_equation_subtype(record: dict[str, Any], *, subtype: str) -> bool:
    """equation_transformation record が指定 subtype か判定する。"""

    parsed = _parse_prompt(str(record.get("prompt", "")))
    if parsed is None:
        return False
    examples, query = parsed
    if subtype == "pure_symbol":
        return _is_pure_symbol_problem(examples, query)
    if subtype == "numeric":
        return _is_numeric_problem(examples, query)
    raise ValueError(f"未対応の subtype です: {subtype}")


def _write_equation_subtype_sources(
    *,
    source_split_dir: Path,
    output_dir: Path,
    subtype: str,
) -> dict[str, Any]:
    """split 済み train.csv から equation subtype 用の trace source を作る。"""

    summary: dict[str, Any] = {
        "source_split_dir": str(source_split_dir),
        "output_dir": str(output_dir),
        "puzzle_type": "equation_transformation",
        "subtype": subtype,
        "splits": {},
    }
    for split_name in SPLIT_NAMES:
        source_path = source_split_dir / split_name / "equation_transformation.jsonl"
        source_records = _read_jsonl(source_path)
        selected_records = [
            _normalize_trace_source_record(
                record,
                split_name=split_name,
                puzzle_type="equation_transformation",
            )
            for record in source_records
            if _is_equation_subtype(record, subtype=subtype)
        ]
        output_path = output_dir / split_name / "equation_transformation.jsonl"
        _write_jsonl(output_path, selected_records)
        summary["splits"][split_name] = {
            "source_path": str(source_path),
            "output_path": str(output_path),
            "source_count": len(source_records),
            "selected_count": len(selected_records),
        }
    return summary


def _write_bit_sources(*, source_split_dir: Path, output_dir: Path) -> dict[str, Any]:
    """split 済み train.csv から bit manipulation 用の trace source を作る。"""

    summary: dict[str, Any] = {
        "source_split_dir": str(source_split_dir),
        "output_dir": str(output_dir),
        "puzzle_type": "bit_manipulation",
        "splits": {},
    }
    for split_name in SPLIT_NAMES:
        source_path = source_split_dir / split_name / "bit_manipulation.jsonl"
        source_records = _read_jsonl(source_path)
        output_records = [
            _normalize_trace_source_record(
                record,
                split_name=split_name,
                puzzle_type="bit_manipulation",
            )
            for record in source_records
        ]
        output_path = output_dir / split_name / "bit_manipulation.jsonl"
        _write_jsonl(output_path, output_records)
        summary["splits"][split_name] = {
            "source_path": str(source_path),
            "output_path": str(output_path),
            "source_count": len(source_records),
            "selected_count": len(output_records),
        }
    return summary


def prepare_traincsv_trace_sources(
    *,
    source_split_dir: Path,
    output_root: Path,
    force: bool,
) -> dict[str, Any]:
    """final mixed SFT の validation trace に必要な派生 source split を作る。"""

    derived_dirs = {
        "pure_symbol": output_root / DERIVED_PURE_SYMBOL_DIR,
        "numeric": output_root / DERIVED_NUMERIC_DIR,
        "bit_manipulation": output_root / DERIVED_BIT_DIR,
    }
    for output_dir in derived_dirs.values():
        _clean_output_dir(output_dir, force=force)

    summaries = {
        "pure_symbol": _write_equation_subtype_sources(
            source_split_dir=source_split_dir,
            output_dir=derived_dirs["pure_symbol"],
            subtype="pure_symbol",
        ),
        "numeric": _write_equation_subtype_sources(
            source_split_dir=source_split_dir,
            output_dir=derived_dirs["numeric"],
            subtype="numeric",
        ),
        "bit_manipulation": _write_bit_sources(
            source_split_dir=source_split_dir,
            output_dir=derived_dirs["bit_manipulation"],
        ),
    }

    summary_path = output_root / "traincsv_trace_sources_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_split_dir": str(source_split_dir),
        "output_root": str(output_root),
        "summary_path": str(summary_path),
        "derived_sources": summaries,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    """CLI 引数を読む。"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-split-dir", type=Path, default=DEFAULT_SOURCE_SPLIT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint。"""

    args = _parse_args()
    summary = prepare_traincsv_trace_sources(
        source_split_dir=args.source_split_dir,
        output_root=args.output_root,
        force=args.force,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
