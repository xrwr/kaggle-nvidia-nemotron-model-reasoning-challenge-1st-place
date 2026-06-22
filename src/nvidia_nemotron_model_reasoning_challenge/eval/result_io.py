from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def append_results_jsonl(results: pd.DataFrame, result_path: Path) -> None:
    """結果 DataFrame を JSONL へ追記する。"""

    if results.empty:
        return
    with result_path.open("a", encoding="utf-8") as file:
        for line in _build_jsonl_lines(results):
            file.write(line)
            file.write("\n")


def write_results_jsonl(results: pd.DataFrame, result_path: Path) -> None:
    """結果 DataFrame 全体を JSONL として保存する。"""

    lines = _build_jsonl_lines(results)
    text = "\n".join(lines)
    if text:
        text += "\n"
    result_path.write_text(text, encoding="utf-8")


def read_results_jsonl(result_path: Path) -> pd.DataFrame:
    """JSONL 結果ファイルを DataFrame として読む。"""

    records: list[dict[str, Any]] = []
    with result_path.open(encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return pd.DataFrame(records)


def _build_jsonl_lines(results: pd.DataFrame) -> list[str]:
    normalized = results.where(~results.isna(), None)
    lines: list[str] = []
    for record in normalized.to_dict(orient="records"):
        jsonable_record = {
            str(key): _to_jsonable_value(value)
            for key, value in record.items()
        }
        lines.append(json.dumps(jsonable_record, ensure_ascii=False))
    return lines


def _to_jsonable_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value
