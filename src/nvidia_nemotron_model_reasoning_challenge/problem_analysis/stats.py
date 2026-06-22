from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.problem_analysis.config import (
    ProblemAnalysisExperimentConfig,
)
from nvidia_nemotron_model_reasoning_challenge.problem_analysis.problem_types import (
    get_problem_type_analyzer,
)
from nvidia_nemotron_model_reasoning_challenge.problem_analysis.problem_types.bit_manipulation import (
    get_bit_manipulation_theoretical_exact_families,
)

TOKEN_FIELD_TO_FILENAME = {
    "example_cipher_words": "example_cipher_words.csv",
    "example_plain_words": "example_plain_words.csv",
    "query_cipher_words": "query_cipher_words.csv",
    "query_plain_words": "query_plain_words.csv",
}
SUMMARY_METRIC_COLUMNS = (
    "example_count",
    "search_depth_used",
    "num_candidate_programs",
    "example_cipher_word_count",
    "example_plain_word_count",
    "distinct_operator_count",
    "query_word_count",
    "query_unique_word_count",
    "query_character_count",
    "same_operator_example_count",
    "direct_lookup_word_count",
    "direct_lookup_unique_word_count",
    "unresolved_query_char_count",
    "unresolved_query_unique_char_count",
    "answer_decimal_places",
    "query_decimal_places",
    "factor_min",
    "factor_max",
    "factor_mean",
    "factor_median",
    "factor_spread",
    "k_min",
    "k_max",
    "k_mean",
    "k_median",
    "k_spread",
    "g_min",
    "g_max",
    "g_median",
    "answer_length",
    "example_has_subtractive_count",
    "ones_digit",
    "tens_digit",
)
SUMMARY_DISTRIBUTION_COLUMNS = (
    *SUMMARY_METRIC_COLUMNS,
    "parse_status",
    "mapping_status",
    "subtype",
    "difficulty_bucket",
    "depth_bucket",
    "mode_name",
    "solver_status",
    "is_correct",
    "structural_family",
    "parametric_family",
    "source_transform_family",
    "query_operator",
    "query_operator_in_examples",
    "query_range_bucket",
    "query_number_bucket",
    "answer_format",
    "has_subtractive",
    "query_in_example_values",
    "answer_in_example_outputs",
    "example_input_decimal_places_json",
    "example_output_decimal_places_json",
    "example_time_decimal_places_json",
    "example_distance_decimal_places_json",
)


def write_problem_analysis_stats(
    frame: pd.DataFrame,
    experiment: ProblemAnalysisExperimentConfig,
) -> dict[str, Path | dict[str, Path]]:
    """problem_analysis 用の統計 artifact を family ごとに出力する。"""

    if "puzzle_type" not in frame.columns:
        raise ValueError("problem_analysis stats には puzzle_type 列が必要です。")

    output_dir = Path(experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "experiment_name": experiment.name,
        "analysis_source_file": experiment.analysis_source_file,
        "problem_types": {},
    }
    metadata = {
        "experiment_name": experiment.name,
        "analysis_source_file": experiment.analysis_source_file,
        "problem_type_order": experiment.problem_type_order,
        "max_top_words": experiment.max_top_words,
    }
    artifact_paths: dict[str, Path | dict[str, Path]] = {}
    problem_type_dirs: dict[str, Path] = {}

    prepared = frame.copy()
    prepared["puzzle_type"] = prepared["puzzle_type"].astype("string")
    for problem_type in experiment.problem_type_order:
        subset = prepared[prepared["puzzle_type"] == problem_type]
        if subset.empty:
            continue

        analyzer = get_problem_type_analyzer(problem_type)
        problem_dir = output_dir / problem_type
        frequency_dir = problem_dir / "frequencies"
        problem_dir.mkdir(parents=True, exist_ok=True)
        frequency_dir.mkdir(parents=True, exist_ok=True)

        counters = {field_name: Counter() for field_name in TOKEN_FIELD_TO_FILENAME}
        records: list[dict[str, Any]] = []
        for row in subset.itertuples(index=False):
            analyzed = analyzer(
                prompt=str(row.prompt),
                answer=str(getattr(row, "answer", "") or ""),
            )
            record = {"source_id": str(row.id)}
            for key, value in analyzed.items():
                if key in counters:
                    counters[key].update(value)
                    continue
                record[key] = value
            records.append(record)

        records_frame = pd.DataFrame(records).sort_values("source_id").reset_index(drop=True)
        record_stats_path = problem_dir / "record_stats.csv"
        records_frame.to_csv(record_stats_path, index=False)
        _write_problem_specific_artifacts(records_frame=records_frame, problem_dir=problem_dir)

        for field_name, filename in TOKEN_FIELD_TO_FILENAME.items():
            frequency_frame = _build_frequency_frame(counters[field_name])
            frequency_frame.to_csv(frequency_dir / filename, index=False)

        max_top_words = experiment.problem_types[problem_type].max_top_words
        if max_top_words is None:
            max_top_words = experiment.max_top_words
        summary["problem_types"][problem_type] = _build_problem_type_summary(
            records_frame=records_frame,
            counters=counters,
            max_top_words=max_top_words,
        )
        problem_type_dirs[problem_type] = problem_dir

    summary_path = output_dir / "summary.json"
    metadata_path = output_dir / "metadata.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    artifact_paths["summary"] = summary_path
    artifact_paths["metadata"] = metadata_path
    artifact_paths["problem_types"] = problem_type_dirs
    return artifact_paths


def _build_problem_type_summary(
    *,
    records_frame: pd.DataFrame,
    counters: dict[str, Counter[str]],
    max_top_words: int,
) -> dict[str, Any]:
    """problem_type 単位の summary を組み立てる。"""

    metrics = {
        column: _describe_numeric_series(records_frame[column])
        for column in SUMMARY_METRIC_COLUMNS
        if column in records_frame.columns
    }
    distributions = {
        column: _build_distribution(records_frame[column])
        for column in SUMMARY_DISTRIBUTION_COLUMNS
        if column in records_frame.columns
    }
    top_words = {
        field_name.removesuffix("_words"): _build_top_words(counter, limit=max_top_words)
        for field_name, counter in counters.items()
    }
    return {
        "num_problems": int(len(records_frame)),
        "metrics": metrics,
        "distributions": distributions,
        "top_words": top_words,
    }


def _describe_numeric_series(series: pd.Series) -> dict[str, int | float]:
    """numeric series の min/max/mean を返す。"""

    numeric = pd.to_numeric(series, errors="raise")
    mean_value = float(numeric.mean())
    if mean_value.is_integer():
        mean: int | float = int(mean_value)
    else:
        mean = round(mean_value, 4)
    return {
        "min": _format_numeric_stat(float(numeric.min())),
        "max": _format_numeric_stat(float(numeric.max())),
        "mean": mean,
    }


def _format_numeric_stat(value: float) -> int | float:
    """整数なら int、小数なら丸めた float として返す。"""

    if value.is_integer():
        return int(value)
    return round(value, 8)


def _build_distribution(series: pd.Series) -> dict[str, int]:
    """value counts を JSON 互換 dict へ変換する。"""

    counts = series.value_counts(dropna=False).sort_index()
    return {str(index): int(count) for index, count in counts.items()}


def _build_top_words(counter: Counter[str], *, limit: int) -> list[dict[str, int | str]]:
    """頻度上位単語の preview を返す。"""

    return [
        {
            "word": word,
            "count": count,
        }
        for word, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def _build_frequency_frame(counter: Counter[str]) -> pd.DataFrame:
    """Counter から frequency table DataFrame を作る。"""

    rows = [
        {
            "word": word,
            "count": count,
        }
        for word, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    ]
    return pd.DataFrame(rows, columns=["word", "count"])


def _write_problem_specific_artifacts(
    *,
    records_frame: pd.DataFrame,
    problem_dir: Path,
) -> None:
    """problem_type ごとの追加 artifact を必要に応じて出力する。"""

    required_columns = {"parametric_family", "source_transform_family"}
    if not required_columns.issubset(records_frame.columns):
        return

    usable_records = records_frame.copy()
    for column in required_columns:
        usable_records = usable_records[usable_records[column].astype("string").fillna("").ne("")]
    if "is_correct" in usable_records.columns:
        usable_records = usable_records[usable_records["is_correct"]]

    exact_columns = [
        "parametric_family",
        "source_transform_family",
        "count",
        "rate_within_parametric",
    ]
    summary_columns = [
        "parametric_family",
        "total_count",
        "observed_exact_variants",
        "theoretical_exact_variants",
        "observed_to_theoretical_ratio",
        "top1_exact",
        "top1_count",
        "top1_share",
        "top3_share",
        "hhi",
        "effective_num_exact",
    ]

    if usable_records.empty:
        pd.DataFrame(columns=exact_columns).to_csv(problem_dir / "exact_within_parametric.csv", index=False)
        pd.DataFrame(columns=summary_columns).to_csv(problem_dir / "parametric_exact_summary.csv", index=False)
        return

    exact_counts = (
        usable_records.groupby(["parametric_family", "source_transform_family"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    total_counts = (
        exact_counts.groupby("parametric_family", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "total_count"})
    )
    exact_within_parametric = exact_counts.merge(total_counts, on="parametric_family", how="left")
    exact_within_parametric["rate_within_parametric"] = (
        exact_within_parametric["count"] / exact_within_parametric["total_count"]
    ).round(6)
    exact_within_parametric = exact_within_parametric.sort_values(
        ["parametric_family", "count", "source_transform_family"],
        ascending=[True, False, True],
    )
    exact_within_parametric[exact_columns].to_csv(
        problem_dir / "exact_within_parametric.csv",
        index=False,
    )

    summary_rows: list[dict[str, Any]] = []
    theoretical_exact_families = get_bit_manipulation_theoretical_exact_families()
    for parametric_family, group in exact_within_parametric.groupby("parametric_family", sort=True):
        counts = [int(count) for count in group["count"]]
        total_count = int(sum(counts))
        top1_exact = str(group.iloc[0]["source_transform_family"])
        top1_count = int(group.iloc[0]["count"])
        observed_exact_variants = int(len(group))
        theoretical_exact_variants = len(theoretical_exact_families.get(str(parametric_family), ()))
        hhi = sum((count / total_count) ** 2 for count in counts)
        summary_rows.append(
            {
                "parametric_family": str(parametric_family),
                "total_count": total_count,
                "observed_exact_variants": observed_exact_variants,
                "theoretical_exact_variants": theoretical_exact_variants,
                "observed_to_theoretical_ratio": (
                    round(observed_exact_variants / theoretical_exact_variants, 6)
                    if theoretical_exact_variants > 0
                    else 0.0
                ),
                "top1_exact": top1_exact,
                "top1_count": top1_count,
                "top1_share": round(top1_count / total_count, 6),
                "top3_share": round(sum(counts[:3]) / total_count, 6),
                "hhi": round(hhi, 6),
                "effective_num_exact": round(1 / hhi, 6) if hhi > 0 else 0.0,
            }
        )

    pd.DataFrame(summary_rows, columns=summary_columns).to_csv(
        problem_dir / "parametric_exact_summary.csv",
        index=False,
    )


__all__ = ["write_problem_analysis_stats"]
