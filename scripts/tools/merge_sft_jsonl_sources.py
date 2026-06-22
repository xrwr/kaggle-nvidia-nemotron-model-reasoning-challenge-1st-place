from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SftJsonlSource:
    """merge 対象の SFT JSONL source。"""

    name: str
    path: Path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL を dict の list として読む。"""

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """dict の list を JSONL として書く。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def _prefix_sample_id(record: dict[str, Any], source_name: str) -> dict[str, Any]:
    """source 名を sample_id に付け、混合後の ID 衝突を避ける。"""

    copied = dict(record)
    source_sample_id = str(copied.get("sample_id", copied.get("id", "")))
    copied["sample_id"] = f"{source_name}_{source_sample_id}"
    metadata = dict(copied.get("metadata", {}))
    metadata["merged_source_name"] = source_name
    metadata["merged_source_sample_id"] = source_sample_id
    copied["metadata"] = metadata
    return copied


def _parse_source_spec(value: str) -> SftJsonlSource:
    """name=path 形式の source 指定を読む。"""

    name, separator, path_text = value.partition("=")
    if not separator or not name or not path_text:
        raise ValueError(f"source は name=path 形式で指定してください: {value}")
    return SftJsonlSource(name=name, path=Path(path_text))


def _write_sources(
    *,
    split_name: str,
    output_root: Path,
    sources: list[SftJsonlSource],
) -> dict[str, Any]:
    """1 split 分の source を source 名ごとの JSONL に書く。"""

    files: dict[str, Any] = {}
    for source in sources:
        records = _read_jsonl(source.path)
        output_records = [_prefix_sample_id(record, source.name) for record in records]
        output_path = output_root / split_name / f"{source.name}.jsonl"
        _write_jsonl(output_path, output_records)
        files[str(output_path)] = {
            "source": str(source.path),
            "count": len(output_records),
            "sample_id_prefix": source.name,
        }
    return files


def merge_sft_jsonl_sources(
    *,
    output_root: Path,
    train_sources: list[SftJsonlSource],
    val_sources: list[SftJsonlSource],
) -> dict[str, Any]:
    """複数の SFT JSONL source を split ごとにまとめる。"""

    train_files = _write_sources(split_name="train", output_root=output_root, sources=train_sources)
    val_files = _write_sources(split_name="val", output_root=output_root, sources=val_sources)
    summary = {
        "name": output_root.name,
        "train_files": train_files,
        "val_files": val_files,
        "train_count": sum(details["count"] for details in train_files.values()),
        "val_count": sum(details["count"] for details in val_files.values()),
    }
    metadata_path = output_root / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    """CLI 引数を読む。"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-source", action="append", default=[])
    parser.add_argument("--val-source", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    """SFT JSONL merge CLI entrypoint。"""

    args = _parse_args()
    summary = merge_sft_jsonl_sources(
        output_root=args.output_root,
        train_sources=[_parse_source_spec(value) for value in args.train_source],
        val_sources=[_parse_source_spec(value) for value in args.val_source],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
