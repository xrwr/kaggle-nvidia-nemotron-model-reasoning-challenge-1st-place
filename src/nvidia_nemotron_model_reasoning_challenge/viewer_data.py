from __future__ import annotations

import json
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from nvidia_nemotron_model_reasoning_challenge.eval.metric import extract_final_answer
from nvidia_nemotron_model_reasoning_challenge.sft import read_sft_frame, select_sft_source_records
from nvidia_nemotron_model_reasoning_challenge.solver import classify_puzzle
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    _is_numeric_problem,
    _is_pure_symbol_problem,
    _parse_prompt,
)

PROBLEM_REQUIRED_COLUMNS = {"id", "prompt"}
RESULT_FILE_SUFFIXES = {".csv", ".json", ".jsonl", ".parquet"}
SFT_DATA_FILE_SUFFIXES = {".csv", ".jsonl"}
AUXILIARY_RESULT_FILENAMES = {"summary.csv", "metadata.json"}
PRIMARY_RESULT_FILENAME = "results.jsonl"
SFT_RESOLVED_CONFIG_FILENAME = "resolved_config.yaml"
IGNORED_RESULT_DISCOVERY_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".hydra",
    "adapter",
    "artifacts",
    "checkpoints",
    "eval_inputs",
    "hydra",
    "log",
    "logs",
    "wandb",
}
IGNORED_RESULT_DISCOVERY_FILENAMES = {
    "all_results.json",
    "run_metadata.json",
    "train_results.json",
    "wandb-metadata.json",
    "wandb-summary.json",
}
PREDICTION_ALIASES = [
    "prediction",
    "pred",
    "predicted_answer",
    "extracted_answer",
    "model_answer",
    "submission_answer",
    "answer",
]
RAW_OUTPUT_ALIASES = [
    "raw_output",
    "output_text",
    "response",
    "completion",
    "generated_text",
    "raw_text",
]
SOLVER_ALIASES = ["solver", "model", "run_name", "experiment", "name"]
CORRECTNESS_ALIASES = ["is_correct", "correct", "matched", "is_match"]
ANSWER_ALIASES = ["ground_truth", "target", "expected_answer", "label"]
APPLICABILITY_ALIASES = ["is_applicable", "applicable"]

_DISCOVERED_RESULT_FILE_CACHE: dict[tuple[str, tuple[Any, ...]], list[Path]] = {}
_RESULT_IDENTIFIER_CACHE: dict[tuple[str, int, int], bool] = {}
_PROBLEM_SCHEMA_CACHE: dict[tuple[str, int, int], bool] = {}
_RESULT_FRAME_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}
_PROBLEM_FRAME_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}
_SFT_CORPUS_FRAME_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}


def _build_path_cache_key(path: Path) -> tuple[str, int, int]:
    resolved_path = path.resolve()
    stat = resolved_path.stat()
    return (str(resolved_path), stat.st_mtime_ns, stat.st_size)


def _copy_cached_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.copy(deep=True)


def _build_result_root_cache_key(result_root: Path) -> tuple[str, tuple[Any, ...]]:
    resolved_root = result_root.resolve()
    if not resolved_root.exists():
        return str(resolved_root), ()
    if resolved_root.is_file():
        return str(resolved_root), (("file",), _build_path_cache_key(resolved_root))

    snapshot: list[Any] = []
    for current_root, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = [
            directory_name
            for directory_name in sorted(dirnames)
            if directory_name not in IGNORED_RESULT_DISCOVERY_DIR_NAMES
        ]
        current_directory = Path(current_root)
        relative_directory = str(current_directory.relative_to(resolved_root))
        directory_stat = current_directory.stat()
        snapshot.append(("dir", relative_directory, directory_stat.st_mtime_ns))
        for filename in sorted(filenames):
            file_path = current_directory / filename
            try:
                file_stat = file_path.stat()
            except FileNotFoundError:
                continue
            snapshot.append(
                (
                    "file",
                    str(file_path.relative_to(resolved_root)),
                    file_stat.st_mtime_ns,
                    file_stat.st_size,
                )
            )
    return str(resolved_root), tuple(snapshot)


def discover_problem_files(data_root: Path) -> list[Path]:
    """`data/` 配下から問題 CSV を検出する。"""

    if not data_root.exists():
        return []

    discovered_paths: list[Path] = []
    for path in sorted(data_root.rglob("*.csv")):
        try:
            header = pd.read_csv(path, nrows=0)
        except Exception:
            continue
        if PROBLEM_REQUIRED_COLUMNS.issubset(header.columns):
            discovered_paths.append(path)
    return discovered_paths


def discover_result_files(result_roots: list[Path]) -> list[Path]:
    """結果ファイルを再帰探索して返す。"""

    discovered_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for result_root in result_roots:
        if not result_root.exists():
            continue
        for path in _iter_result_candidate_files(result_root):
            if path in seen_paths:
                continue
            discovered_paths.append(path)
            seen_paths.add(path)
    return sorted(discovered_paths)


def discover_result_directories(result_roots: list[Path]) -> list[Path]:
    """viewer で選択可能な結果ディレクトリを返す。"""

    discovered_directories: list[Path] = []
    seen_directories: set[Path] = set()
    for result_root in result_roots:
        if not result_root.exists():
            continue
        for result_path in _iter_result_candidate_files(result_root):
            directory = _select_result_directory(result_path, result_root)
            if directory in seen_directories:
                continue
            discovered_directories.append(directory)
            seen_directories.add(directory)
        for run_directory in _iter_sft_run_directories(result_root):
            if run_directory in seen_directories:
                continue
            discovered_directories.append(run_directory)
            seen_directories.add(run_directory)
    return sorted(discovered_directories)


def resolve_result_file(result_directory: Path) -> Path | None:
    """viewer が読む主結果ファイルを 1 件返す。"""

    result_paths = resolve_result_files(result_directory)
    if not result_paths:
        return None
    return result_paths[0]


def resolve_result_files(result_directory: Path) -> list[Path]:
    """結果ディレクトリ配下で viewer が読む結果ファイル一覧を返す。"""

    if result_directory.is_file():
        return [result_directory] if _is_discoverable_result_file(result_directory) else []
    if not result_directory.exists() or not result_directory.is_dir():
        return []

    primary_result_path = result_directory / PRIMARY_RESULT_FILENAME
    if primary_result_path.exists() and _is_discoverable_result_file(primary_result_path):
        return [primary_result_path]

    direct_result_paths = _collect_direct_result_files(result_directory)
    if direct_result_paths:
        return direct_result_paths

    eval_result_paths = _collect_eval_result_files(result_directory / "eval")
    if eval_result_paths:
        return eval_result_paths

    return discover_result_files([result_directory])


def resolve_problem_files_from_results(result_paths: list[Path]) -> list[Path]:
    """結果ファイル群に付随する metadata から problem file を解決する。"""

    discovered_problem_paths: list[Path] = []
    seen_problem_paths: set[Path] = set()
    for result_path in result_paths:
        metadata_path = result_path.parent / "metadata.json"
        if not metadata_path.exists():
            continue
        try:
            with metadata_path.open(encoding="utf-8") as file:
                payload = json.load(file)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        raw_problem_file = payload.get("problem_file")
        if not isinstance(raw_problem_file, str) or not raw_problem_file.strip():
            continue

        problem_path = _resolve_problem_file_path(metadata_path, raw_problem_file)
        if not problem_path.exists() or problem_path in seen_problem_paths:
            continue
        discovered_problem_paths.append(problem_path)
        seen_problem_paths.add(problem_path)
    return discovered_problem_paths


def resolve_sft_run_metadata_path(path: Path) -> Path | None:
    """result dir から親方向に SFT run metadata を探す。"""

    resolved_path = path.resolve()
    search_roots = [resolved_path]
    search_roots.extend(resolved_path.parents)
    for candidate in search_roots:
        metadata_path = candidate / "run_metadata.json"
        if metadata_path.exists() and metadata_path.is_file():
            return metadata_path
    return None


def resolve_sft_resolved_config_path(path: Path) -> Path | None:
    """result dir から親方向に SFT resolved config を探す。"""

    resolved_path = path.resolve()
    search_roots = [resolved_path]
    search_roots.extend(resolved_path.parents)
    for candidate in search_roots:
        config_path = candidate / SFT_RESOLVED_CONFIG_FILENAME
        if config_path.exists() and config_path.is_file():
            return config_path
    return None


def load_sft_corpus_frame(path: Path) -> pd.DataFrame:
    """SFT run metadata から viewer 用 corpus frame を組み立てる。"""

    metadata_path = resolve_sft_run_metadata_path(path)
    config_path = None if metadata_path is not None else resolve_sft_resolved_config_path(path)
    source_path = metadata_path or config_path
    if source_path is None:
        raise FileNotFoundError(f"SFT run metadata が見つかりません: {path}")

    cache_key = _build_path_cache_key(source_path)
    cached_frame = _SFT_CORPUS_FRAME_CACHE.get(cache_key)
    if cached_frame is not None:
        return _copy_cached_frame(cached_frame)

    if metadata_path is not None:
        payload = _load_sft_run_metadata_payload(metadata_path)
        payload_base_path = metadata_path
    else:
        payload = _load_sft_resolved_config_payload(config_path)
        payload_base_path = config_path

    raw_train_files = payload.get("train_files")
    raw_train_dataset_names = payload.get("train_dataset_names")
    raw_source_files = payload.get("source_files") or []
    raw_source_dataset_names = payload.get("source_dataset_names") or []

    source_file_map = {
        str(dataset_name): _resolve_problem_file_path(payload_base_path, str(source_file))
        for dataset_name, source_file in zip(raw_source_dataset_names, raw_source_files, strict=True)
    }

    corpus_rows: list[dict[str, Any]] = []
    corpus_index = 0
    for dataset_name, raw_train_file in zip(raw_train_dataset_names, raw_train_files, strict=True):
        normalized_dataset_name = str(dataset_name).strip()
        train_path = _resolve_problem_file_path(payload_base_path, str(raw_train_file))
        selected_frame = read_sft_frame(train_path)
        if normalized_dataset_name in source_file_map:
            selected_frame = select_sft_source_records(
                selection_frame=selected_frame,
                source_frame=read_sft_frame(source_file_map[normalized_dataset_name]),
            )

        for row in selected_frame.to_dict(orient="records"):
            corpus_rows.append(
                _build_sft_corpus_row(
                    row=row,
                    dataset_name=normalized_dataset_name,
                    corpus_index=corpus_index,
                )
            )
            corpus_index += 1

    corpus_frame = pd.DataFrame(corpus_rows)
    if corpus_frame.empty:
        corpus_frame = pd.DataFrame(
            columns=[
                "corpus_id",
                "dataset_name",
                "corpus_index",
                "sample_id",
                "source_id",
                "problem_type",
                "problem_subtype",
                "prompt",
                "answer",
                "template",
                "assistant_reasoning",
                "assistant_answer",
            ]
        )
    _SFT_CORPUS_FRAME_CACHE[cache_key] = _copy_cached_frame(corpus_frame)
    return corpus_frame


def paginate_frame(
    frame: pd.DataFrame,
    *,
    page: int,
    page_size: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """DataFrame を固定件数でページ分割する。"""

    normalized_page_size = max(1, int(page_size))
    total_count = len(frame)
    page_count = max(1, (total_count + normalized_page_size - 1) // normalized_page_size)
    normalized_page = min(max(int(page), 1), page_count)
    start_offset = (normalized_page - 1) * normalized_page_size
    end_offset = min(start_offset + normalized_page_size, total_count)
    if total_count == 0:
        page_frame = frame.iloc[0:0].copy()
        start_index = 0
        end_index = 0
    else:
        page_frame = frame.iloc[start_offset:end_offset].reset_index(drop=True)
        start_index = start_offset + 1
        end_index = end_offset
    return page_frame, {
        "page": normalized_page,
        "page_count": page_count,
        "page_size": normalized_page_size,
        "total_count": total_count,
        "start_index": start_index,
        "end_index": end_index,
    }


def load_problem_frame(problem_path: Path) -> pd.DataFrame:
    """問題ファイルを読み込み、表示に必要な列を補う。"""

    cache_key = _build_path_cache_key(problem_path)
    cached_frame = _PROBLEM_FRAME_CACHE.get(cache_key)
    if cached_frame is not None:
        return _copy_cached_frame(cached_frame)

    problem_frame = _read_problem_frame(problem_path)
    if not PROBLEM_REQUIRED_COLUMNS.issubset(problem_frame.columns):
        raise ValueError(f"問題ファイルに必要列がありません: {problem_path}")

    prepared = problem_frame.copy()
    prepared["id"] = prepared["id"].astype("string").str.strip()
    prepared["prompt"] = prepared["prompt"].astype("string")
    if "answer" not in prepared.columns:
        prepared["answer"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["answer"] = prepared["answer"].astype("string").replace("", pd.NA)
    prepared["puzzle_type"] = prepared["prompt"].map(classify_puzzle)
    prepared["puzzle_subtype"] = prepared.apply(
        lambda row: _classify_problem_subtype(str(row["prompt"]), str(row["puzzle_type"])),
        axis=1,
    ).astype("string")
    _PROBLEM_FRAME_CACHE[cache_key] = _copy_cached_frame(prepared)
    return prepared


def _read_problem_frame(problem_path: Path) -> pd.DataFrame:
    """問題ファイルを suffix に応じて読み分ける。"""

    if problem_path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with problem_path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
        return pd.json_normalize(records, sep=".").fillna("")

    return pd.read_csv(
        problem_path,
        dtype={"id": "string", "prompt": "string", "answer": "string"},
        keep_default_na=False,
    )


def load_result_frame(result_path: Path) -> pd.DataFrame:
    """評価結果ファイルを共通スキーマへ正規化する。"""

    cache_key = _build_path_cache_key(result_path)
    cached_frame = _RESULT_FRAME_CACHE.get(cache_key)
    if cached_frame is not None:
        return _copy_cached_frame(cached_frame)

    raw_frame = _read_result_frame(result_path)
    if "id" not in raw_frame.columns:
        raise ValueError(f"結果ファイルに id 列がありません: {result_path}")

    prediction_column = _find_first_existing_column(raw_frame, PREDICTION_ALIASES)
    raw_output_column = _find_first_existing_column(raw_frame, RAW_OUTPUT_ALIASES)
    solver_column = _find_first_existing_column(raw_frame, SOLVER_ALIASES)
    correctness_column = _find_first_existing_column(raw_frame, CORRECTNESS_ALIASES)
    answer_column = _find_first_existing_column(raw_frame, ANSWER_ALIASES)
    applicability_column = _find_first_existing_column(raw_frame, APPLICABILITY_ALIASES)

    normalized = pd.DataFrame(index=raw_frame.index)
    normalized["id"] = raw_frame["id"].astype("string").str.strip()
    normalized["solver"] = _normalize_text_series(
        raw_frame[solver_column] if solver_column is not None else pd.Series(result_path.stem, index=raw_frame.index)
    ).fillna(result_path.stem)
    normalized["prediction"] = _normalize_text_series(
        raw_frame[prediction_column] if prediction_column is not None else pd.Series(pd.NA, index=raw_frame.index)
    )
    normalized["raw_output"] = _normalize_text_series(
        raw_frame[raw_output_column] if raw_output_column is not None else pd.Series(pd.NA, index=raw_frame.index)
    )
    normalized["answer"] = _normalize_text_series(
        raw_frame[answer_column] if answer_column is not None else pd.Series(pd.NA, index=raw_frame.index)
    )
    normalized["is_correct"] = _normalize_boolean_series(
        raw_frame[correctness_column] if correctness_column is not None else pd.Series(pd.NA, index=raw_frame.index)
    )
    normalized["is_applicable"] = _normalize_boolean_series(
        raw_frame[applicability_column] if applicability_column is not None else pd.Series(True, index=raw_frame.index)
    ).fillna(True)
    normalized["completion_token_count"] = pd.Series(
        raw_frame["completion_token_count"] if "completion_token_count" in raw_frame.columns else pd.NA,
        index=raw_frame.index,
        dtype="Int64",
    )
    normalized["completion_avg_logprob"] = pd.Series(
        raw_frame["completion_avg_logprob"] if "completion_avg_logprob" in raw_frame.columns else pd.NA,
        index=raw_frame.index,
        dtype="Float64",
    )
    normalized["completion_min_logprob"] = pd.Series(
        raw_frame["completion_min_logprob"] if "completion_min_logprob" in raw_frame.columns else pd.NA,
        index=raw_frame.index,
        dtype="Float64",
    )
    normalized["raw_trace_path"] = _normalize_text_series(
        raw_frame["raw_trace_path"] if "raw_trace_path" in raw_frame.columns else pd.Series(pd.NA, index=raw_frame.index)
    )
    normalized["source_path"] = str(result_path)
    _RESULT_FRAME_CACHE[cache_key] = _copy_cached_frame(normalized)
    return normalized


def build_solver_summary(problem_frame: pd.DataFrame, result_frame: pd.DataFrame) -> pd.DataFrame:
    """solver ごとの coverage と accuracy を集計する。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    prepared_results = _prepare_result_frame(result_frame, prepared_problems)
    total_problems = len(prepared_problems)
    if total_problems == 0 or prepared_results.empty:
        return pd.DataFrame(
            columns=[
                "solver",
                "num_predictions",
                "num_correct",
                "coverage",
                "accuracy",
                "answered_accuracy",
            ]
        )

    grouped = prepared_results.groupby("solver", sort=True, dropna=False)
    summary = grouped.agg(
        num_predictions=("prediction_present", "sum"),
        num_correct=("effective_is_correct", "sum"),
    ).reset_index()
    summary["coverage"] = summary["num_predictions"] / total_problems
    summary["accuracy"] = summary["num_correct"] / total_problems
    summary["answered_accuracy"] = summary.apply(
        lambda row: row["num_correct"] / row["num_predictions"] if row["num_predictions"] else 0.0,
        axis=1,
    )
    return summary.sort_values(["num_correct", "solver"], ascending=[False, True], ignore_index=True)


def build_problem_status_frame(problem_frame: pd.DataFrame, result_frame: pd.DataFrame) -> pd.DataFrame:
    """問題ごとの solver 正誤行列を作る。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    prepared_results = _prepare_result_frame(result_frame, prepared_problems)

    status_base = prepared_problems.loc[:, ["id", "puzzle_type", "puzzle_subtype", "answer", "prompt"]].copy()
    if prepared_results.empty:
        status_base["num_solvers_correct"] = 0
        status_base["num_applicable_solvers"] = 0
        status_base["solved_by_any"] = False
        return status_base

    prepared_results = prepared_results.copy()
    prepared_results["status"] = "missing"
    prepared_results.loc[~prepared_results["is_applicable"], "status"] = "not_applicable"
    prepared_results["status"] = prepared_results["prediction_present"].map({True: "incorrect", False: "missing"})
    prepared_results.loc[~prepared_results["is_applicable"], "status"] = "not_applicable"
    prepared_results.loc[prepared_results["effective_is_correct"], "status"] = "correct"
    status_matrix = (
        prepared_results.pivot_table(
            index="id",
            columns="solver",
            values="status",
            aggfunc="last",
            fill_value="missing",
        )
        .reset_index()
        .rename_axis(columns=None)
    )

    merged = status_base.merge(status_matrix, on="id", how="left")
    solver_columns = [
        column
        for column in merged.columns
        if column not in {"id", "puzzle_type", "puzzle_subtype", "answer", "prompt"}
    ]
    for solver_column in solver_columns:
        merged[solver_column] = merged[solver_column].fillna("missing")
    merged["num_solvers_correct"] = (
        merged[solver_columns].eq("correct").sum(axis=1) if solver_columns else pd.Series(0, index=merged.index)
    )
    merged["num_applicable_solvers"] = (
        merged[solver_columns].ne("not_applicable").sum(axis=1) if solver_columns else pd.Series(0, index=merged.index)
    )
    merged["solved_by_any"] = merged["num_solvers_correct"] > 0
    ordered_columns = [
        "id",
        "puzzle_type",
        "puzzle_subtype",
        "answer",
        "prompt",
        "num_solvers_correct",
        "num_applicable_solvers",
        "solved_by_any",
        *solver_columns,
    ]
    return merged.loc[:, ordered_columns]


def collapse_result_frame_to_experiment(
    problem_frame: pd.DataFrame,
    result_frame: pd.DataFrame,
    experiment_name: str,
) -> pd.DataFrame:
    """結果 DataFrame を実験単位の 1 問題 1 行へ潰す。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    prepared_results = _prepare_result_frame(result_frame, prepared_problems)
    if prepared_results.empty:
        return pd.DataFrame(
            columns=[
                "id",
                "solver",
                "prediction",
                "raw_output",
                "answer",
                "is_correct",
                "is_applicable",
                "completion_token_count",
                "completion_avg_logprob",
                "completion_min_logprob",
                "raw_trace_path",
                "source_path",
            ]
        )

    collapsed_rows: list[dict[str, Any]] = []
    for problem_id, group in prepared_results.groupby("id", sort=False, dropna=False):
        representative = _select_experiment_representative_row(group)
        collapsed_rows.append(
            {
                "id": str(problem_id),
                "solver": experiment_name,
                "prediction": representative.get("prediction"),
                "raw_output": representative.get("raw_output"),
                "answer": representative.get("effective_answer"),
                "is_correct": bool(group["effective_is_correct"].astype(bool).any()),
                "is_applicable": bool(group["is_applicable"].astype(bool).any()),
                "completion_token_count": representative.get("completion_token_count"),
                "completion_avg_logprob": representative.get("completion_avg_logprob"),
                "completion_min_logprob": representative.get("completion_min_logprob"),
                "raw_trace_path": representative.get("raw_trace_path"),
                "source_path": representative.get("source_path"),
            }
        )

    return pd.DataFrame(collapsed_rows)


def collapse_result_frame_to_problem(
    problem_frame: pd.DataFrame,
    result_frame: pd.DataFrame,
    experiment_name: str,
    problem_id: str,
) -> dict[str, Any] | None:
    """1 問だけを対象に、実験単位の代表結果を返す。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    selected_problem = prepared_problems.loc[prepared_problems["id"] == str(problem_id)]
    if selected_problem.empty:
        return None

    prepared_results = _prepare_result_frame(result_frame, selected_problem)
    if prepared_results.empty:
        return None

    representative = _select_experiment_representative_row(prepared_results)
    return {
        "id": str(problem_id),
        "solver": experiment_name,
        "prediction": representative.get("prediction"),
        "raw_output": representative.get("raw_output"),
        "answer": representative.get("effective_answer"),
        "is_correct": bool(prepared_results["effective_is_correct"].astype(bool).any()),
        "is_applicable": bool(prepared_results["is_applicable"].astype(bool).any()),
        "completion_token_count": representative.get("completion_token_count"),
        "completion_avg_logprob": representative.get("completion_avg_logprob"),
        "completion_min_logprob": representative.get("completion_min_logprob"),
        "raw_trace_path": representative.get("raw_trace_path"),
        "source_path": representative.get("source_path"),
    }


def build_baseline_compare_problem_frame(
    status_frame: pd.DataFrame,
    baseline_solver: str,
    target_solver: str,
) -> pd.DataFrame:
    """baseline の問題集合を保ったまま target との 4 分類状態を付与する。"""

    _validate_compare_solver_columns(status_frame, baseline_solver, [target_solver])

    compared = status_frame.copy()
    compared["baseline_status"] = compared[baseline_solver].fillna("missing")
    compared["target_status"] = compared[target_solver].fillna("missing")
    compared["compare_status"] = compared.apply(
        lambda row: _classify_baseline_compare_status(
            baseline_status=str(row["baseline_status"]),
            target_status=str(row["target_status"]),
        ),
        axis=1,
    )
    compared["solved_by_any"] = compared["compare_status"].isin(
        ["both_correct", "baseline_only_correct", "target_only_correct"]
    )
    return compared.reset_index(drop=True)


def build_baseline_compare_summary(
    status_frame: pd.DataFrame,
    baseline_solver: str,
    target_solvers: list[str],
) -> pd.DataFrame:
    """baseline 比較サマリーを target ごとに返す。"""

    if not target_solvers:
        return pd.DataFrame(
            columns=[
                "solver",
                "accuracy",
                "delta",
                "num_both_correct",
                "num_baseline_only_correct",
                "num_target_only_correct",
                "num_both_wrong",
            ]
        )

    _validate_compare_solver_columns(status_frame, baseline_solver, target_solvers)
    summary_rows: list[dict[str, Any]] = []
    for target_solver in target_solvers:
        compared = build_baseline_compare_problem_frame(status_frame, baseline_solver, target_solver)
        common_total = len(compared)
        compare_counts = compared["compare_status"].value_counts().to_dict()
        baseline_accuracy = float(compared["baseline_status"].eq("correct").astype(float).mean()) if common_total else 0.0
        target_accuracy = float(compared["target_status"].eq("correct").astype(float).mean()) if common_total else 0.0
        summary_rows.append(
            {
                "solver": target_solver,
                "accuracy": target_accuracy,
                "delta": target_accuracy - baseline_accuracy,
                "num_both_correct": int(compare_counts.get("both_correct", 0)),
                "num_baseline_only_correct": int(compare_counts.get("baseline_only_correct", 0)),
                "num_target_only_correct": int(compare_counts.get("target_only_correct", 0)),
                "num_both_wrong": int(compare_counts.get("both_wrong", 0)),
            }
        )

    return pd.DataFrame(summary_rows)


def _prepare_problem_frame(problem_frame: pd.DataFrame) -> pd.DataFrame:
    prepared = problem_frame.copy()
    if "id" not in prepared.columns or "prompt" not in prepared.columns:
        raise ValueError("問題 DataFrame には id と prompt が必要です。")

    prepared["id"] = prepared["id"].astype("string").str.strip()
    prepared["prompt"] = prepared["prompt"].astype("string")
    if "answer" not in prepared.columns:
        prepared["answer"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["answer"] = prepared["answer"].astype("string").replace("", pd.NA)
    if "puzzle_type" not in prepared.columns:
        prepared["puzzle_type"] = prepared["prompt"].map(classify_puzzle)
    if "puzzle_subtype" not in prepared.columns:
        prepared["puzzle_subtype"] = prepared.apply(
            lambda row: _classify_problem_subtype(str(row["prompt"]), str(row["puzzle_type"])),
            axis=1,
        ).astype("string")
    else:
        prepared["puzzle_subtype"] = prepared["puzzle_subtype"].astype("string").fillna("")
    return prepared


def _classify_problem_subtype(prompt: str, puzzle_type: str) -> str:
    """viewer 表示用の problem subtype を返す。"""

    if puzzle_type != "equation_transformation":
        return ""
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return ""
    examples, query = parsed
    if _is_numeric_problem(examples, query):
        family = "numeric"
    elif _is_pure_symbol_problem(examples, query):
        family = "pure_symbol"
    else:
        return ""

    query_operator = _extract_equation_transformation_operator(query)
    if query_operator is None:
        return ""
    example_operators = {
        operator
        for lhs, _ in examples
        if (operator := _extract_equation_transformation_operator(lhs)) is not None
    }
    reasoning_kind = "deduce" if query_operator in example_operators else "guess"
    return f"{family}_{reasoning_kind}"


def _extract_equation_transformation_operator(expression: str) -> str | None:
    """equation transformation の `ab?cd` 形式から operator を取り出す。"""

    if len(expression) != 5:
        return None
    return expression[2]


def _prepare_result_frame(result_frame: pd.DataFrame, problem_frame: pd.DataFrame) -> pd.DataFrame:
    if result_frame.empty:
        return pd.DataFrame(
            columns=[
                "id",
                "solver",
                "prediction",
                "raw_output",
                "answer",
                "effective_is_correct",
                "is_applicable",
                "completion_token_count",
                "completion_avg_logprob",
                "completion_min_logprob",
                "raw_trace_path",
                "source_path",
            ]
        )

    prepared = result_frame.copy()
    if "id" not in prepared.columns or "solver" not in prepared.columns:
        raise ValueError("結果 DataFrame には id と solver が必要です。")

    prepared["id"] = prepared["id"].astype("string").str.strip()
    prepared["solver"] = prepared["solver"].astype("string").str.strip()
    if "prediction" not in prepared.columns:
        prepared["prediction"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["prediction"] = _normalize_text_series(prepared["prediction"])
    if "raw_output" not in prepared.columns:
        prepared["raw_output"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["raw_output"] = _normalize_text_series(prepared["raw_output"])
    if "answer" not in prepared.columns:
        prepared["answer"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["answer"] = _normalize_text_series(prepared["answer"])
    if "is_correct" not in prepared.columns:
        prepared["is_correct"] = pd.Series(pd.NA, index=prepared.index, dtype="boolean")
    else:
        prepared["is_correct"] = _normalize_boolean_series(prepared["is_correct"])
    if "is_applicable" not in prepared.columns:
        prepared["is_applicable"] = pd.Series(True, index=prepared.index, dtype="boolean")
    else:
        prepared["is_applicable"] = _normalize_boolean_series(prepared["is_applicable"]).fillna(True)
    if "completion_token_count" not in prepared.columns:
        prepared["completion_token_count"] = pd.Series(pd.NA, index=prepared.index, dtype="Int64")
    else:
        prepared["completion_token_count"] = pd.Series(prepared["completion_token_count"], dtype="Int64")
    if "completion_avg_logprob" not in prepared.columns:
        prepared["completion_avg_logprob"] = pd.Series(pd.NA, index=prepared.index, dtype="Float64")
    else:
        prepared["completion_avg_logprob"] = pd.Series(prepared["completion_avg_logprob"], dtype="Float64")
    if "completion_min_logprob" not in prepared.columns:
        prepared["completion_min_logprob"] = pd.Series(pd.NA, index=prepared.index, dtype="Float64")
    else:
        prepared["completion_min_logprob"] = pd.Series(prepared["completion_min_logprob"], dtype="Float64")
    if "raw_trace_path" not in prepared.columns:
        prepared["raw_trace_path"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["raw_trace_path"] = _normalize_text_series(prepared["raw_trace_path"])
    if "source_path" not in prepared.columns:
        prepared["source_path"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["source_path"] = _normalize_text_series(prepared["source_path"])

    deduplicated = prepared.drop_duplicates(subset=["id", "solver"], keep="last")
    merged = deduplicated.merge(
        problem_frame.loc[:, ["id", "answer", "puzzle_type", "prompt"]],
        on="id",
        how="right",
        suffixes=("_result", "_problem"),
    )
    merged["solver"] = merged["solver"].astype("string")
    merged = merged.dropna(subset=["solver"]).copy()
    merged["effective_answer"] = merged["answer_result"].combine_first(merged["answer_problem"])
    merged["prediction_present"] = merged["prediction"].notna()
    merged["derived_is_correct"] = merged.apply(
        lambda row: _answers_match(row["prediction"], row["effective_answer"]) if row["prediction_present"] else False,
        axis=1,
    )
    merged["effective_is_correct"] = merged["is_correct"].fillna(merged["derived_is_correct"]).astype(bool)
    merged["is_applicable"] = merged["is_applicable"].fillna(True).astype(bool)
    return merged


def _read_result_frame(result_path: Path) -> pd.DataFrame:
    suffix = result_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(result_path, keep_default_na=False, dtype={"id": "string"})
    if suffix == ".jsonl":
        records = []
        with result_path.open(encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
        return pd.DataFrame(records)
    if suffix == ".json":
        with result_path.open(encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            if "records" in payload and isinstance(payload["records"], list):
                return pd.DataFrame(payload["records"])
            return pd.DataFrame([payload])
        raise ValueError(f"未対応の JSON 形式です: {result_path}")
    if suffix == ".parquet":
        return pd.read_parquet(result_path)
    raise ValueError(f"未対応の結果ファイル形式です: {result_path}")


def _select_experiment_representative_row(group: pd.DataFrame) -> pd.Series:
    correct_rows = group.loc[group["effective_is_correct"].astype(bool)]
    if not correct_rows.empty:
        return correct_rows.iloc[-1]

    answered_rows = group.loc[group["prediction_present"].astype(bool)]
    if not answered_rows.empty:
        return answered_rows.iloc[-1]

    applicable_rows = group.loc[group["is_applicable"].astype(bool)]
    if not applicable_rows.empty:
        return applicable_rows.iloc[-1]

    return group.iloc[-1]


def _classify_baseline_compare_status(*, baseline_status: str, target_status: str) -> str:
    baseline_correct = baseline_status == "correct"
    target_correct = target_status == "correct"
    if baseline_correct and target_correct:
        return "both_correct"
    if baseline_correct:
        return "baseline_only_correct"
    if target_correct:
        return "target_only_correct"
    return "both_wrong"


def _validate_compare_solver_columns(
    status_frame: pd.DataFrame,
    baseline_solver: str,
    target_solvers: list[str],
) -> None:
    required_columns = {baseline_solver, *target_solvers}
    missing_columns = [column for column in required_columns if column not in status_frame.columns]
    if missing_columns:
        raise ValueError(f"比較対象の solver 列が status_frame にありません: {missing_columns}")


def _is_discoverable_result_file(path: Path) -> bool:
    if path.name in AUXILIARY_RESULT_FILENAMES or path.name in IGNORED_RESULT_DISCOVERY_FILENAMES:
        return False
    if _has_problem_schema(path):
        return False

    primary_result_path = path.parent / PRIMARY_RESULT_FILENAME
    if primary_result_path.exists():
        return path == primary_result_path and _has_result_identifier(path)

    return _has_result_identifier(path)


def _has_result_identifier(path: Path) -> bool:
    cache_key = _build_path_cache_key(path)
    cached_value = _RESULT_IDENTIFIER_CACHE.get(cache_key)
    if cached_value is not None:
        return cached_value

    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            header = pd.read_csv(path, nrows=0)
            result = "id" in header.columns
            _RESULT_IDENTIFIER_CACHE[cache_key] = result
            return result
        if suffix == ".jsonl":
            with path.open(encoding="utf-8") as file:
                for line in file:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    result = isinstance(record, dict) and "id" in record
                    _RESULT_IDENTIFIER_CACHE[cache_key] = result
                    return result
            _RESULT_IDENTIFIER_CACHE[cache_key] = False
            return False
        if suffix == ".json":
            with path.open(encoding="utf-8") as file:
                payload = json.load(file)
            result = _json_payload_has_identifier(payload)
            _RESULT_IDENTIFIER_CACHE[cache_key] = result
            return result
        if suffix == ".parquet":
            result = "id" in pd.read_parquet(path, columns=["id"]).columns
            _RESULT_IDENTIFIER_CACHE[cache_key] = result
            return result
    except Exception:
        _RESULT_IDENTIFIER_CACHE[cache_key] = False
        return False
    _RESULT_IDENTIFIER_CACHE[cache_key] = False
    return False


def _has_problem_schema(path: Path) -> bool:
    cache_key = _build_path_cache_key(path)
    cached_value = _PROBLEM_SCHEMA_CACHE.get(cache_key)
    if cached_value is not None:
        return cached_value

    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            header = pd.read_csv(path, nrows=0)
            result = PROBLEM_REQUIRED_COLUMNS.issubset(header.columns)
            _PROBLEM_SCHEMA_CACHE[cache_key] = result
            return result
        if suffix == ".jsonl":
            with path.open(encoding="utf-8") as file:
                for line in file:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    result = isinstance(record, dict) and PROBLEM_REQUIRED_COLUMNS.issubset(record)
                    _PROBLEM_SCHEMA_CACHE[cache_key] = result
                    return result
            _PROBLEM_SCHEMA_CACHE[cache_key] = False
            return False
        if suffix == ".json":
            with path.open(encoding="utf-8") as file:
                payload = json.load(file)
            result = _json_payload_has_problem_schema(payload)
            _PROBLEM_SCHEMA_CACHE[cache_key] = result
            return result
        if suffix == ".parquet":
            columns = pd.read_parquet(path).columns
            result = PROBLEM_REQUIRED_COLUMNS.issubset(columns)
            _PROBLEM_SCHEMA_CACHE[cache_key] = result
            return result
    except Exception:
        _PROBLEM_SCHEMA_CACHE[cache_key] = False
        return False
    _PROBLEM_SCHEMA_CACHE[cache_key] = False
    return False


def _iter_result_candidate_files(result_root: Path) -> list[Path]:
    cache_key = _build_result_root_cache_key(result_root)
    cached_paths = _DISCOVERED_RESULT_FILE_CACHE.get(cache_key)
    if cached_paths is not None:
        return list(cached_paths)

    if result_root.is_file():
        if _is_supported_result_file(result_root) and _is_discoverable_result_file(result_root):
            _DISCOVERED_RESULT_FILE_CACHE[cache_key] = [result_root]
            return [result_root]
        _DISCOVERED_RESULT_FILE_CACHE[cache_key] = []
        return []

    discovered_paths: list[Path] = []
    for current_root, dirnames, filenames in os.walk(result_root):
        dirnames[:] = [
            directory_name
            for directory_name in sorted(dirnames)
            if directory_name not in IGNORED_RESULT_DISCOVERY_DIR_NAMES
        ]
        current_directory = Path(current_root)
        primary_result_path = current_directory / PRIMARY_RESULT_FILENAME
        if primary_result_path.exists() and _is_discoverable_result_file(primary_result_path):
            discovered_paths.append(primary_result_path)
            continue

        for filename in sorted(filenames):
            if filename in AUXILIARY_RESULT_FILENAMES or filename in IGNORED_RESULT_DISCOVERY_FILENAMES:
                continue
            path = current_directory / filename
            if not _is_supported_result_file(path):
                continue
            if _is_discoverable_result_file(path):
                discovered_paths.append(path)
    _DISCOVERED_RESULT_FILE_CACHE[cache_key] = list(discovered_paths)
    return discovered_paths


def _iter_sft_run_directories(result_root: Path) -> list[Path]:
    if result_root.is_file() or not result_root.exists() or not result_root.is_dir():
        return []

    discovered_directories: list[Path] = []
    for current_root, dirnames, filenames in os.walk(result_root):
        dirnames[:] = [
            directory_name
            for directory_name in sorted(dirnames)
            if directory_name not in IGNORED_RESULT_DISCOVERY_DIR_NAMES
        ]
        run_directory = Path(current_root)
        if "run_metadata.json" in filenames:
            metadata_path = run_directory / "run_metadata.json"
            if _is_sft_run_metadata_path(metadata_path):
                discovered_directories.append(run_directory)
                continue
        config_path = run_directory / SFT_RESOLVED_CONFIG_FILENAME
        if SFT_RESOLVED_CONFIG_FILENAME in filenames and _is_sft_resolved_config_path(config_path):
            discovered_directories.append(run_directory)
    return discovered_directories


def _is_supported_result_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in RESULT_FILE_SUFFIXES


def _collect_direct_result_files(directory: Path) -> list[Path]:
    direct_result_paths: list[Path] = []
    for path in sorted(directory.iterdir()):
        if not _is_supported_result_file(path):
            continue
        if _is_discoverable_result_file(path):
            direct_result_paths.append(path)
    return direct_result_paths


def _collect_eval_result_files(eval_directory: Path) -> list[Path]:
    if not eval_directory.exists() or not eval_directory.is_dir():
        return []

    primary_result_path = eval_directory / PRIMARY_RESULT_FILENAME
    if primary_result_path.exists() and _is_discoverable_result_file(primary_result_path):
        return [primary_result_path]

    direct_result_paths = _collect_direct_result_files(eval_directory)
    if direct_result_paths:
        return direct_result_paths

    nested_result_paths: list[Path] = []
    for path in sorted(eval_directory.iterdir()):
        if not path.is_dir() or path.name in IGNORED_RESULT_DISCOVERY_DIR_NAMES:
            continue
        nested_primary_result_path = path / PRIMARY_RESULT_FILENAME
        if nested_primary_result_path.exists() and _is_discoverable_result_file(nested_primary_result_path):
            nested_result_paths.append(nested_primary_result_path)
            continue
        nested_result_paths.extend(_collect_direct_result_files(path))
    return nested_result_paths


def _select_result_directory(result_path: Path, result_root: Path) -> Path:
    """結果ファイルから viewer で選択させるディレクトリを決める。"""

    try:
        relative_parts = result_path.relative_to(result_root).parts
    except ValueError:
        return result_path.parent

    eval_indices = [index for index, part in enumerate(relative_parts[:-1]) if part == "eval" and index > 0]
    if eval_indices:
        return result_root.joinpath(*relative_parts[: eval_indices[-1]])

    if relative_parts and relative_parts[0] == "eval":
        if result_root.name not in {"outputs", "eval"}:
            return result_root
        if len(relative_parts) >= 3:
            return result_root.joinpath(*relative_parts[:2])

    return result_path.parent


def _resolve_problem_file_path(metadata_path: Path, raw_problem_file: str) -> Path:
    problem_path = Path(raw_problem_file).expanduser()
    if problem_path.is_absolute():
        return problem_path.resolve()

    metadata_relative_path = (metadata_path.parent / problem_path).resolve()
    if metadata_relative_path.exists():
        return metadata_relative_path
    return (Path.cwd() / problem_path).resolve()


def _is_sft_run_metadata_path(metadata_path: Path) -> bool:
    try:
        _load_sft_run_metadata_payload(metadata_path)
    except Exception:
        return False
    return True


def _is_sft_resolved_config_path(config_path: Path) -> bool:
    try:
        _load_sft_resolved_config_payload(config_path)
    except Exception:
        return False
    return True


def _load_sft_run_metadata_payload(metadata_path: Path) -> dict[str, Any]:
    with metadata_path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"run_metadata.json の形式が不正です: {metadata_path}")

    raw_train_files = payload.get("train_files")
    raw_train_dataset_names = payload.get("train_dataset_names")
    raw_source_files = payload.get("source_files") or []
    raw_source_dataset_names = payload.get("source_dataset_names") or []
    if not isinstance(raw_train_files, list) or not isinstance(raw_train_dataset_names, list):
        raise ValueError(f"train_files / train_dataset_names が不正です: {metadata_path}")
    if len(raw_train_files) != len(raw_train_dataset_names):
        raise ValueError(f"train_files と train_dataset_names の件数が一致しません: {metadata_path}")
    if not isinstance(raw_source_files, list) or not isinstance(raw_source_dataset_names, list):
        raise ValueError(f"source_files / source_dataset_names が不正です: {metadata_path}")
    if len(raw_source_files) != len(raw_source_dataset_names):
        raise ValueError(f"source_files と source_dataset_names の件数が一致しません: {metadata_path}")
    return payload


def _load_sft_resolved_config_payload(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"resolved_config.yaml の形式が不正です: {config_path}")

    data_config = payload.get("data")
    if not isinstance(data_config, dict):
        raise ValueError(f"resolved_config.yaml に data 設定がありません: {config_path}")

    train_paths = _resolve_sft_config_data_paths(
        config_path=config_path,
        data_config=data_config,
        file_key="train_file",
        dir_key="train_dir",
    )
    source_paths = _resolve_sft_config_data_paths(
        config_path=config_path,
        data_config=data_config,
        file_key="source_file",
        dir_key="source_dir",
        required=False,
        selected_names=[path.stem for path in train_paths],
    )
    return {
        "train_files": [str(path) for path in train_paths],
        "train_dataset_names": [path.stem for path in train_paths],
        "source_files": [str(path) for path in source_paths],
        "source_dataset_names": [path.stem for path in source_paths],
    }


def _resolve_sft_config_data_paths(
    *,
    config_path: Path,
    data_config: dict[str, Any],
    file_key: str,
    dir_key: str,
    required: bool = True,
    selected_names: list[str] | None = None,
) -> list[Path]:
    raw_file = data_config.get(file_key)
    raw_dir = data_config.get(dir_key)
    if raw_file:
        return [_resolve_problem_file_path(config_path, str(raw_file))]

    if not raw_dir:
        if required:
            raise ValueError(f"{file_key} / {dir_key} が resolved_config.yaml にありません: {config_path}")
        return []

    data_dir = _resolve_problem_file_path(config_path, str(raw_dir))
    if not data_dir.exists() or not data_dir.is_dir():
        if required:
            raise FileNotFoundError(f"SFT data directory が見つかりません: {data_dir}")
        return []

    raw_subset_names = selected_names if selected_names is not None else data_config.get("subset_names")
    if raw_subset_names is None:
        return sorted(path for path in data_dir.iterdir() if path.is_file() and path.suffix in SFT_DATA_FILE_SUFFIXES)
    if not isinstance(raw_subset_names, list):
        raise ValueError(f"subset_names の形式が不正です: {config_path}")

    data_paths: list[Path] = []
    for raw_subset_name in raw_subset_names:
        subset_name = str(raw_subset_name).strip()
        if not subset_name:
            continue
        for suffix in (".jsonl", ".csv"):
            candidate_path = data_dir / f"{subset_name}{suffix}"
            if candidate_path.exists() and candidate_path.is_file():
                data_paths.append(candidate_path)
                break
    if required and not data_paths:
        raise FileNotFoundError(f"SFT data file が見つかりません: {data_dir}")
    return data_paths


def _json_payload_has_identifier(payload: Any) -> bool:
    if isinstance(payload, list):
        if not payload:
            return False
        first_record = payload[0]
        return isinstance(first_record, dict) and "id" in first_record
    if isinstance(payload, dict):
        if "records" in payload and isinstance(payload["records"], list):
            return _json_payload_has_identifier(payload["records"])
        return "id" in payload
    return False


def _json_payload_has_problem_schema(payload: Any) -> bool:
    if isinstance(payload, list):
        if not payload:
            return False
        first_record = payload[0]
        return isinstance(first_record, dict) and PROBLEM_REQUIRED_COLUMNS.issubset(first_record)
    if isinstance(payload, dict):
        if "records" in payload and isinstance(payload["records"], list):
            return _json_payload_has_problem_schema(payload["records"])
        return PROBLEM_REQUIRED_COLUMNS.issubset(payload)
    return False


def _find_first_existing_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def _normalize_text_series(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip()
    return normalized.replace("", pd.NA)


def _normalize_boolean_series(series: pd.Series) -> pd.Series:
    mapping: dict[Any, Any] = {
        True: True,
        False: False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        1: True,
        0: False,
        "yes": True,
        "no": False,
    }
    normalized = series.map(lambda value: mapping.get(value, mapping.get(str(value).strip().lower(), pd.NA)))
    return pd.Series(normalized, index=series.index, dtype="boolean")


def _answers_match(prediction: Any, answer: Any) -> bool:
    prediction_text = _normalize_answer_text(prediction)
    answer_text = _normalize_answer_text(answer)
    if prediction_text is None or answer_text is None:
        return False
    if prediction_text == answer_text:
        return True

    prediction_decimal = _parse_decimal(prediction_text)
    answer_decimal = _parse_decimal(answer_text)
    if prediction_decimal is None or answer_decimal is None:
        return False
    if answer_decimal == 0:
        return prediction_decimal == 0
    relative_error = abs(prediction_decimal - answer_decimal) / abs(answer_decimal)
    return relative_error <= Decimal("1e-4")


def _normalize_answer_text(value: Any) -> str | None:
    if value is None or value is pd.NA:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def _parse_decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except (InvalidOperation, ValueError):
        return None


def _build_sft_corpus_row(
    *,
    row: dict[str, Any],
    dataset_name: str,
    corpus_index: int,
) -> dict[str, Any]:
    prompt, assistant_reasoning, assistant_answer = _extract_sft_messages_payload(row)
    source_id = _resolve_sft_source_id(row)
    sample_id = _resolve_sft_sample_id(row)
    answer = _resolve_sft_answer(row, assistant_answer)
    template = _resolve_sft_template(row)
    problem_type = str(row.get("problem_type", "")).strip() or classify_puzzle(prompt)
    problem_subtype = _classify_problem_subtype(prompt, problem_type)

    return {
        "corpus_id": f"{dataset_name}:{corpus_index}",
        "dataset_name": dataset_name,
        "corpus_index": corpus_index,
        "sample_id": sample_id,
        "source_id": source_id,
        "problem_type": problem_type,
        "problem_subtype": problem_subtype,
        "prompt": prompt,
        "answer": answer,
        "template": template,
        "assistant_reasoning": assistant_reasoning,
        "assistant_answer": assistant_answer,
    }


def _extract_sft_messages_payload(row: dict[str, Any]) -> tuple[str, str | None, str | None]:
    messages = row.get("messages")
    if isinstance(messages, list):
        prompt = ""
        assistant_reasoning: str | None = None
        assistant_answer: str | None = None
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).strip()
            content = _normalize_optional_text(message.get("content"))
            if role == "user" and not prompt and content is not None:
                prompt = content
            if role == "assistant":
                if assistant_reasoning is None:
                    assistant_reasoning = _normalize_optional_text(message.get("reasoning_content"))
                if assistant_answer is None:
                    assistant_answer = content
        return prompt, assistant_reasoning, assistant_answer

    prompt = _normalize_optional_text(row.get("prompt")) or _normalize_optional_text(row.get("question")) or ""
    assistant_reasoning = _normalize_optional_text(row.get("reasoning"))
    assistant_answer = _normalize_optional_text(row.get("completion")) or _normalize_optional_text(row.get("answer"))
    if not prompt:
        prompt = _normalize_optional_text(row.get("text")) or ""
    return prompt, assistant_reasoning, assistant_answer


def _resolve_sft_source_id(row: dict[str, Any]) -> str:
    candidate_values = [
        row.get("source_id"),
        row.get("metadata.source_id"),
        row.get("sample_id"),
        row.get("id"),
    ]
    for raw_value in candidate_values:
        normalized_value = _normalize_optional_text(raw_value)
        if normalized_value is None:
            continue
        if raw_value == row.get("sample_id"):
            sample_source_id = _normalize_sft_sample_id_to_source_id(normalized_value)
            if sample_source_id:
                return sample_source_id
        return normalized_value
    return ""


def _resolve_sft_sample_id(row: dict[str, Any]) -> str | None:
    return _normalize_optional_text(row.get("sample_id"))


def _resolve_sft_answer(row: dict[str, Any], assistant_answer: str | None) -> str | None:
    explicit_answer = _normalize_optional_text(row.get("answer"))
    if explicit_answer is not None:
        return explicit_answer
    if assistant_answer is None:
        return None
    extracted_answer = extract_final_answer(assistant_answer)
    if extracted_answer == "NOT_FOUND":
        return assistant_answer
    return extracted_answer


def _resolve_sft_template(row: dict[str, Any]) -> str | None:
    return _normalize_optional_text(row.get("metadata.template")) or _normalize_optional_text(row.get("template"))


def _normalize_optional_text(value: Any) -> str | None:
    if value is None or value is pd.NA:
        return None
    text = str(value).strip()
    return text or None


def _normalize_sft_sample_id_to_source_id(sample_id: str) -> str:
    _, separator, suffix = sample_id.partition("_")
    if separator and suffix:
        return suffix
    return sample_id


__all__ = [
    "build_baseline_compare_problem_frame",
    "build_baseline_compare_summary",
    "build_problem_status_frame",
    "build_solver_summary",
    "collapse_result_frame_to_experiment",
    "collapse_result_frame_to_problem",
    "discover_problem_files",
    "discover_result_directories",
    "discover_result_files",
    "load_sft_corpus_frame",
    "load_problem_frame",
    "load_result_frame",
    "paginate_frame",
    "resolve_problem_files_from_results",
    "resolve_result_file",
    "resolve_result_files",
    "resolve_sft_resolved_config_path",
    "resolve_sft_run_metadata_path",
]
