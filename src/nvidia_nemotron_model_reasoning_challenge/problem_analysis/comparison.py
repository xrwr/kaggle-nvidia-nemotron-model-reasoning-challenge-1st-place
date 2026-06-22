from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_RECORD_COLUMNS = (
    "parse_status",
    "subtype",
    "difficulty_bucket",
    "mode_name",
    "example_count",
    "distinct_operator_count",
    "query_operator",
    "query_operator_in_examples",
    "same_operator_example_count",
    "prompt_order_json",
    "assignments_json",
)
RECORD_COMPARISON_FIELDS = (
    "difficulty_bucket",
    "mode_name",
    "example_count",
    "distinct_operator_count",
    "query_operator",
    "query_operator_in_examples",
    "same_operator_example_count",
    "prompt_order_json",
)


@dataclass(frozen=True, slots=True)
class EquationTransformationNumericComparisonResult:
    """train/generated の比較結果を保持する。"""

    distribution_frame: pd.DataFrame
    summary: dict[str, Any]


def load_equation_transformation_numeric_record_frame(path: str | Path) -> pd.DataFrame:
    """record_stats.csv を DataFrame として読む。"""

    return pd.read_csv(path, dtype="string").fillna("")


def build_equation_transformation_numeric_comparison(
    *,
    train_record_frame: pd.DataFrame,
    generated_record_frame: pd.DataFrame,
) -> EquationTransformationNumericComparisonResult:
    """train/generated の record_stats を比較し、分布差分を返す。"""

    train_filtered = _filter_numeric_record_frame(train_record_frame)
    generated_filtered = _filter_numeric_record_frame(generated_record_frame)
    train_expanded = _expand_distribution_rows(train_filtered)
    generated_expanded = _expand_distribution_rows(generated_filtered)
    distribution_frame = _build_distribution_comparison_frame(
        train_expanded=train_expanded,
        generated_expanded=generated_expanded,
    )

    field_metrics: dict[str, dict[str, Any]] = {}
    if not distribution_frame.empty:
        for (field_group, field), field_frame in distribution_frame.groupby(["field_group", "field"], sort=True):
            abs_rate_delta = field_frame["abs_rate_delta"]
            tvd = float(abs_rate_delta.sum() / 2.0)
            max_index = abs_rate_delta.idxmax()
            top_value = str(distribution_frame.loc[max_index, "value"])
            field_metrics[str(field)] = {
                "field_group": str(field_group),
                "num_values": int(len(field_frame)),
                "train_total": int(field_frame["train_total"].iloc[0]),
                "generated_total": int(field_frame["generated_total"].iloc[0]),
                "total_variation_distance": tvd,
                "max_abs_rate_delta": float(abs_rate_delta.max()),
                "top_drift_value": top_value,
            }

    return EquationTransformationNumericComparisonResult(
        distribution_frame=distribution_frame,
        summary={
            "train_problem_count": int(len(train_filtered)),
            "generated_problem_count": int(len(generated_filtered)),
            "field_metrics": field_metrics,
        },
    )


def write_equation_transformation_numeric_comparison(
    *,
    result: EquationTransformationNumericComparisonResult,
    output_dir: str | Path,
    train_record_file: str | Path,
    generated_record_file: str | Path,
) -> dict[str, Path]:
    """比較結果を CSV / JSON artifact として保存する。"""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    distribution_path = output_path / "distribution_comparison.csv"
    summary_path = output_path / "summary.json"
    metadata_path = output_path / "metadata.json"

    result.distribution_frame.to_csv(distribution_path, index=False)
    summary_path.write_text(json.dumps(result.summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "train_record_file": str(train_record_file),
                "generated_record_file": str(generated_record_file),
                "distribution_comparison_file": str(distribution_path),
                "summary_file": str(summary_path),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "distribution": distribution_path,
        "summary": summary_path,
        "metadata": metadata_path,
    }


def _filter_numeric_record_frame(record_frame: pd.DataFrame) -> pd.DataFrame:
    """比較対象の numeric record だけへ絞る。"""

    _validate_record_frame(record_frame)
    return record_frame[
        (record_frame["parse_status"].astype("string") == "ok")
        & (record_frame["subtype"].astype("string") == "numeric")
    ].copy()


def _validate_record_frame(record_frame: pd.DataFrame) -> None:
    """comparison に必要な columns が揃っているかを検証する。"""

    missing_columns = [column for column in REQUIRED_RECORD_COLUMNS if column not in record_frame.columns]
    if missing_columns:
        raise ValueError(f"comparison に必要な列が不足しています: {missing_columns}")


def _expand_distribution_rows(record_frame: pd.DataFrame) -> pd.DataFrame:
    """1 problem あたり複数の比較値へ展開する。"""

    rows: list[dict[str, str]] = []
    for row in record_frame.itertuples(index=False):
        for field in RECORD_COMPARISON_FIELDS:
            rows.append(
                {
                    "field_group": "record",
                    "field": field,
                    "value": _normalize_value(getattr(row, field)),
                }
            )

        assignments = _parse_json_list(row.assignments_json)
        query_assignment = _extract_query_assignment(assignments)
        rows.append(
            {
                "field_group": "query_assignment",
                "field": "query_group",
                "value": _normalize_value(query_assignment["semantic_group"]),
            }
        )
        rows.append(
            {
                "field_group": "query_assignment",
                "field": "query_rule_name",
                "value": _normalize_value(query_assignment["rule_name"]),
            }
        )
        for assignment in assignments:
            rows.append(
                {
                    "field_group": "assignment",
                    "field": "assignment_group",
                    "value": _normalize_value(assignment["semantic_group"]),
                }
            )
            rows.append(
                {
                    "field_group": "assignment",
                    "field": "assignment_rule_name",
                    "value": _normalize_value(assignment["rule_name"]),
                }
            )

    return pd.DataFrame(rows, columns=["field_group", "field", "value"])


def _build_distribution_comparison_frame(
    *,
    train_expanded: pd.DataFrame,
    generated_expanded: pd.DataFrame,
) -> pd.DataFrame:
    """展開済み rows から field/value ごとの差分表を作る。"""

    train_counts = _count_values(train_expanded)
    generated_counts = _count_values(generated_expanded)
    train_totals = _count_totals(train_expanded)
    generated_totals = _count_totals(generated_expanded)
    field_keys = sorted(set(train_totals) | set(generated_totals))

    rows: list[dict[str, Any]] = []
    for field_group, field in field_keys:
        value_keys = sorted(
            set(train_counts.get((field_group, field), {})) | set(generated_counts.get((field_group, field), {}))
        )
        train_total = train_totals.get((field_group, field), 0)
        generated_total = generated_totals.get((field_group, field), 0)
        for value in value_keys:
            train_count = int(train_counts.get((field_group, field), {}).get(value, 0))
            generated_count = int(generated_counts.get((field_group, field), {}).get(value, 0))
            train_rate = float(train_count / train_total) if train_total else 0.0
            generated_rate = float(generated_count / generated_total) if generated_total else 0.0
            rate_delta = generated_rate - train_rate
            rows.append(
                {
                    "field_group": field_group,
                    "field": field,
                    "value": value,
                    "train_total": int(train_total),
                    "generated_total": int(generated_total),
                    "train_count": train_count,
                    "generated_count": generated_count,
                    "train_rate": train_rate,
                    "generated_rate": generated_rate,
                    "rate_delta": rate_delta,
                    "abs_rate_delta": abs(rate_delta),
                }
            )

    comparison_frame = pd.DataFrame(
        rows,
        columns=[
            "field_group",
            "field",
            "value",
            "train_total",
            "generated_total",
            "train_count",
            "generated_count",
            "train_rate",
            "generated_rate",
            "rate_delta",
            "abs_rate_delta",
        ],
    )
    if comparison_frame.empty:
        return comparison_frame
    return comparison_frame.sort_values(
        by=["field_group", "field", "abs_rate_delta", "value"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


def _count_values(expanded_frame: pd.DataFrame) -> dict[tuple[str, str], dict[str, int]]:
    """field/value ごとの件数を数える。"""

    if expanded_frame.empty:
        return {}
    grouped = expanded_frame.groupby(["field_group", "field", "value"]).size()
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for (field_group, field, value), count in grouped.items():
        counts.setdefault((str(field_group), str(field)), {})[str(value)] = int(count)
    return counts


def _count_totals(expanded_frame: pd.DataFrame) -> dict[tuple[str, str], int]:
    """field ごとの total 件数を数える。"""

    if expanded_frame.empty:
        return {}
    grouped = expanded_frame.groupby(["field_group", "field"]).size()
    return {
        (str(field_group), str(field)): int(count)
        for (field_group, field), count in grouped.items()
    }


def _extract_query_assignment(assignments: list[dict[str, Any]]) -> dict[str, Any]:
    """assignment 群から query operator の assignment を 1 件取り出す。"""

    matches = [assignment for assignment in assignments if _coerce_bool(assignment["is_query_operator"])]
    if len(matches) != 1:
        raise ValueError(f"query assignment は 1 件である必要があります: {matches}")
    return matches[0]


def _parse_json_list(raw_value: object) -> list[Any]:
    """JSON 文字列または list を list として返す。"""

    if isinstance(raw_value, list):
        return raw_value
    loaded = json.loads(str(raw_value))
    if not isinstance(loaded, list):
        raise TypeError(f"list を期待しましたが {type(loaded)!r} でした。")
    return loaded


def _coerce_bool(value: object) -> bool:
    """CSV 由来の bool 値を正規化する。"""

    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"bool に解釈できない値です: {value!r}")


def _normalize_value(value: object) -> str:
    """比較用 value を文字列へそろえる。"""

    if value is None:
        return ""
    return str(value)


__all__ = [
    "EquationTransformationNumericComparisonResult",
    "build_equation_transformation_numeric_comparison",
    "load_equation_transformation_numeric_record_frame",
    "write_equation_transformation_numeric_comparison",
]
