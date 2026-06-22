from __future__ import annotations

import json
from pathlib import Path

from scripts.tools.merge_sft_jsonl_sources import SftJsonlSource, merge_sft_jsonl_sources


def _record(sample_id: str) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "problem_type": "equation_transformation",
        "messages": [
            {"role": "user", "content": f"prompt {sample_id}"},
            {"role": "assistant", "content": "\\boxed{x}"},
        ],
        "metadata": {"source_id": sample_id},
    }


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_merge_sft_jsonl_sources_prefixes_ids_and_writes_one_file_per_source(tmp_path: Path) -> None:
    train_a = tmp_path / "a.jsonl"
    train_b = tmp_path / "b.jsonl"
    val_a = tmp_path / "val_a.jsonl"
    output_root = tmp_path / "out"
    _write_jsonl(train_a, [_record("same")])
    _write_jsonl(train_b, [_record("same")])
    _write_jsonl(val_a, [_record("same")])

    summary = merge_sft_jsonl_sources(
        output_root=output_root,
        train_sources=[
            SftJsonlSource(name="numeric_train", path=train_a),
            SftJsonlSource(name="pure_train", path=train_b),
        ],
        val_sources=[SftJsonlSource(name="numeric_val", path=val_a)],
    )

    assert [record["sample_id"] for record in _read_jsonl(output_root / "train" / "numeric_train.jsonl")] == [
        "numeric_train_same"
    ]
    assert [record["sample_id"] for record in _read_jsonl(output_root / "train" / "pure_train.jsonl")] == [
        "pure_train_same"
    ]
    assert [record["sample_id"] for record in _read_jsonl(output_root / "val" / "numeric_val.jsonl")] == [
        "numeric_val_same"
    ]
    assert summary["train_count"] == 2
    assert summary["val_count"] == 1
