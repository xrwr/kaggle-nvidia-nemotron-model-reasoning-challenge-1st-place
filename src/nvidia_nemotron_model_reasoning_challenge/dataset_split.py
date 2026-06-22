from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.solver import classify_puzzle
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import solve_bit_manipulation_details
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    NUMERIC_EXPRESSION_PATTERN,
    _build_numeric_examples,
    _find_matching_numeric_operations,
    _get_same_center_examples,
    _is_numeric_problem,
    _parse_numeric_expression,
    _parse_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import (
    TEXT_CIPHER_QUERY_PATTERN,
    _build_partial_substitution_maps,
)

DEFAULT_INPUT_PATH = Path("data/nvidia-nemotron-model-reasoning-challenge/train.csv")
DEFAULT_OUTPUT_DIR = Path("data/splits/001_stratified")

REQUIRED_INPUT_COLUMNS = ("id", "prompt", "answer")
MANIFEST_COLUMNS = [
    "id",
    "puzzle_type",
    "subtype",
    "difficulty_bucket",
    "raw_stratum_key",
    "stratum_key",
    "stratum_level",
    "split",
    "split_order",
    "train_order_in_stratum",
    "train_size_in_stratum",
]

MATERIALIZED_COLUMNS = [
    "id",
    "prompt",
    "answer",
    "puzzle_type",
    "subtype",
    "difficulty_bucket",
    "raw_stratum_key",
    "stratum_key",
    "stratum_level",
    "split",
    "split_order",
    "train_order_in_stratum",
    "train_size_in_stratum",
]


def read_problem_frame(csv_path: Path) -> pd.DataFrame:
    """split 用の問題 CSV を文字列主体で読む。"""

    return pd.read_csv(csv_path, dtype="string").fillna("")


def build_split_manifest(
    frame: pd.DataFrame,
    *,
    val_fraction: float,
    seed: int,
    min_stratum_size: int,
) -> pd.DataFrame:
    """固定 val と nested train subset 用の manifest を構築する。"""

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction は 0 より大きく 1 未満にしてください。")
    if min_stratum_size < 1:
        raise ValueError("min_stratum_size は 1 以上にしてください。")

    prepared = _prepare_problem_features(frame)
    prepared = _assign_stratum_keys(prepared, min_stratum_size=min_stratum_size)
    prepared = _assign_split_columns(prepared, val_fraction=val_fraction, seed=seed)
    return prepared.loc[:, MANIFEST_COLUMNS].sort_values("id", ignore_index=True)


def materialize_split_records(  # noqa: C901
    frame: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    split: str,
    train_fraction: float | None,
    train_count: int | None,
    puzzle_types: list[str] | None,
) -> pd.DataFrame:
    """manifest に基づいて train / val JSONL 用の行を切り出す。"""

    split = _normalize_split_label(split)
    if split not in {"train", "val"}:
        raise ValueError("split は `train` または `val` を指定してください。")
    if split == "val" and (train_fraction is not None or train_count is not None):
        raise ValueError("val を materialize する場合は train_fraction / train_count を指定できません。")
    if train_fraction is not None and train_count is not None:
        raise ValueError("train_fraction と train_count は同時に指定できません。")
    if train_fraction is not None and not 0 < train_fraction <= 1:
        raise ValueError("train_fraction は 0 より大きく 1 以下にしてください。")
    if train_count is not None and train_count < 1:
        raise ValueError("train_count は 1 以上にしてください。")

    prepared = _prepare_base_problem_frame(frame)
    merged = prepared.merge(
        manifest.loc[:, MANIFEST_COLUMNS],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(frame):
        missing_ids = sorted(set(prepared["id"]) - set(merged["id"]))
        raise ValueError(f"manifest に含まれない id があります: {missing_ids[:5]}")

    if puzzle_types:
        allowed = set(puzzle_types)
        merged = merged[merged["puzzle_type"].isin(allowed)].copy()
    else:
        merged = merged.copy()

    selected = merged[merged["split"] == split].copy()
    if split == "val" or selected.empty:
        selected = selected.loc[:, [*MATERIALIZED_COLUMNS, "_source_index"]]
        return _sort_materialized_records(selected)

    if train_fraction is not None:
        target_counts = _compute_fraction_targets(selected, train_fraction=train_fraction)
    elif train_count is not None:
        if train_count > len(selected):
            raise ValueError(
                f"train_count={train_count} は利用可能な train 件数 {len(selected)} を超えています。"
            )
        target_counts = _compute_count_targets(selected, train_count=train_count)
    else:
        target_counts = selected.groupby("stratum_key").size().to_dict()

    selected = selected[
        selected.apply(
            lambda row: int(row["train_order_in_stratum"]) < target_counts.get(str(row["stratum_key"]), 0),
            axis=1,
        )
    ].copy()
    selected = selected.loc[:, [*MATERIALIZED_COLUMNS, "_source_index"]]
    return _sort_materialized_records(selected)


def read_problem_jsonl(path: Path) -> pd.DataFrame:
    """JSONL 形式の問題データを DataFrame として読む。"""

    if path.suffix != ".jsonl":
        raise ValueError(f"問題 JSONL の suffix が不正です: {path}")
    return pd.read_json(path, orient="records", lines=True, dtype="string").fillna("")


def read_materialized_split_dir(split_dir: Path) -> pd.DataFrame:
    """materialized split ディレクトリ配下の JSONL 群を連結して読む。"""

    jsonl_paths = sorted(split_dir.glob("*.jsonl"))
    if not jsonl_paths:
        return pd.DataFrame(columns=MATERIALIZED_COLUMNS)

    frame = pd.concat(
        [read_problem_jsonl(jsonl_path) for jsonl_path in jsonl_paths],
        ignore_index=True,
    )
    for column in MATERIALIZED_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame.loc[:, MATERIALIZED_COLUMNS].fillna("")


def augment_train_records(
    train_records: pd.DataFrame,
    *,
    extra_problem_frames_by_type: dict[str, list[pd.DataFrame]],
    shuffle_seed: int,
) -> pd.DataFrame:
    """synthetic 問題を train にだけ加えて固定 seed で並べ替える。"""

    base_records = train_records.copy()
    if "_source_index" not in base_records.columns:
        base_records["_source_index"] = range(len(base_records))

    extra_frames: list[pd.DataFrame] = []
    for puzzle_type, frames in extra_problem_frames_by_type.items():
        for frame in frames:
            extra_frames.append(_normalize_augmented_problem_frame(frame, puzzle_type=puzzle_type))

    if not extra_frames:
        return base_records

    augmented = pd.concat(
        [base_records.loc[:, [*MATERIALIZED_COLUMNS]], *extra_frames],
        ignore_index=True,
    )
    augmented["_shuffle_key"] = augmented["id"].map(
        lambda record_id: _stable_sort_key(shuffle_seed, "train_augment", str(record_id))
    )
    augmented = augmented.sort_values(["_shuffle_key", "id"], kind="stable", ignore_index=True)
    augmented = augmented.drop(columns=["_shuffle_key"])
    augmented["_source_index"] = range(len(augmented))
    return augmented


def build_augmented_manifest(
    source_manifest: pd.DataFrame,
    *,
    extra_problem_frames_by_type: dict[str, list[pd.DataFrame]],
) -> pd.DataFrame:
    """既存 manifest に synthetic train 行を追加した augmented manifest を返す。"""

    manifest = source_manifest.loc[:, MANIFEST_COLUMNS].copy()
    extra_rows: list[pd.DataFrame] = []
    for puzzle_type, frames in extra_problem_frames_by_type.items():
        for frame in frames:
            normalized = _normalize_augmented_problem_frame(frame, puzzle_type=puzzle_type)
            extra_rows.append(normalized.loc[:, MANIFEST_COLUMNS].copy())

    if not extra_rows:
        return manifest.sort_values("id", ignore_index=True)
    return pd.concat([manifest, *extra_rows], ignore_index=True).sort_values("id", ignore_index=True)


def write_split_artifacts(
    frame: pd.DataFrame | None,
    manifest: pd.DataFrame,
    *,
    output_dir: Path,
    input_file: Path,
    val_fraction: float,
    seed: int,
    min_stratum_size: int,
    num_rows: int | None = None,
    train_records: pd.DataFrame | None = None,
    val_records: pd.DataFrame | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """manifest とデフォルト materialized split を保存する。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    summary_path = output_dir / "summary.csv"
    metadata_path = output_dir / "metadata.json"
    manifest.sort_values("id", ignore_index=True).to_csv(manifest_path, index=False)
    build_split_summary(manifest).to_csv(summary_path, index=False)
    metadata = {
        "input_file": str(input_file),
        "output_dir": str(output_dir),
        "val_fraction": val_fraction,
        "seed": seed,
        "min_stratum_size": min_stratum_size,
        "num_rows": int(num_rows if num_rows is not None else len(frame) if frame is not None else len(manifest)),
    }
    if extra_metadata is not None:
        metadata.update(extra_metadata)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    resolved_train_records = train_records
    if resolved_train_records is None:
        if frame is None:
            raise ValueError("train_records 未指定で frame も無い場合は train split を materialize できません。")
        resolved_train_records = materialize_split_records(
            frame,
            manifest,
            split="train",
            train_fraction=None,
            train_count=None,
            puzzle_types=None,
        )
    resolved_val_records = val_records
    if resolved_val_records is None:
        if frame is None:
            raise ValueError("val_records 未指定で frame も無い場合は val split を materialize できません。")
        resolved_val_records = materialize_split_records(
            frame,
            manifest,
            split="val",
            train_fraction=None,
            train_count=None,
            puzzle_types=None,
        )
    output_paths = write_materialized_split_files(
        output_dir=output_dir,
        train_records=resolved_train_records,
        val_records=resolved_val_records,
    )
    return {
        "manifest": manifest_path,
        "summary": summary_path,
        "metadata": metadata_path,
        "train_dir": output_paths["train_dir"],
        "val_dir": output_paths["val_dir"],
    }


def read_split_metadata(output_dir: Path) -> dict[str, Any]:
    """build 済み split ディレクトリから metadata を読む。"""

    metadata_path = output_dir / "metadata.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def write_materialized_split_files(
    *,
    output_dir: Path,
    train_records: pd.DataFrame,
    val_records: pd.DataFrame,
) -> dict[str, Path]:
    """train / val ディレクトリへ問題種別別 CSV を保存する。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_materialized_artifacts(output_dir)

    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    _write_puzzle_type_splits(train_records, train_dir)
    _write_puzzle_type_splits(val_records, val_dir)

    return {
        "train_dir": train_dir,
        "val_dir": val_dir,
    }


def build_split_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """manifest の strata 分布サマリを返す。"""

    summary = (
        manifest.groupby(
            ["puzzle_type", "subtype", "difficulty_bucket", "raw_stratum_key", "stratum_key", "split"],
            dropna=False,
        )
        .size()
        .rename("count")
        .reset_index()
        .sort_values(
            ["puzzle_type", "subtype", "difficulty_bucket", "stratum_key", "split"],
            ignore_index=True,
        )
    )
    return summary


def _prepare_problem_features(frame: pd.DataFrame) -> pd.DataFrame:
    """問題 DataFrame に split 用の feature を付与する。"""

    prepared = _prepare_base_problem_frame(frame)
    prepared["puzzle_type"] = prepared["prompt"].map(classify_puzzle)

    subtype_list: list[str] = []
    difficulty_list: list[str] = []
    for row in prepared.itertuples(index=False):
        subtype, difficulty_bucket = _describe_prompt(
            puzzle_type=str(row.puzzle_type),
            prompt=str(row.prompt),
            answer=str(row.answer),
        )
        subtype_list.append(subtype)
        difficulty_list.append(difficulty_bucket)

    prepared["subtype"] = subtype_list
    prepared["difficulty_bucket"] = difficulty_list
    prepared["raw_stratum_key"] = prepared.apply(
        lambda row: f"{row['puzzle_type']}|{row['subtype']}|{row['difficulty_bucket']}",
        axis=1,
    )
    return prepared


def _prepare_base_problem_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """materialize に必要な基本列だけを正規化する。"""

    _validate_problem_frame(frame)
    prepared = frame.loc[:, REQUIRED_INPUT_COLUMNS].copy()
    prepared["_source_index"] = range(len(prepared))
    prepared["id"] = prepared["id"].map(lambda value: str(value).strip())
    prepared["prompt"] = prepared["prompt"].map(lambda value: str(value))
    prepared["answer"] = prepared["answer"].map(lambda value: str(value).strip())
    return prepared


def _normalize_augmented_problem_frame(frame: pd.DataFrame, *, puzzle_type: str) -> pd.DataFrame:
    """synthetic 問題 frame を materialized train と同じ列へ正規化する。"""

    _validate_problem_frame(frame)
    prepared = frame.loc[:, REQUIRED_INPUT_COLUMNS].copy()
    if "puzzle_type" in frame.columns:
        normalized_puzzle_type = frame["puzzle_type"].map(lambda value: str(value).strip())
    elif "problem_type" in frame.columns:
        normalized_puzzle_type = frame["problem_type"].map(lambda value: str(value).strip())
    else:
        normalized_puzzle_type = pd.Series([puzzle_type] * len(frame), index=frame.index, dtype="string")
    normalized_puzzle_type = normalized_puzzle_type.map(lambda value: value or puzzle_type)

    prepared["id"] = prepared["id"].map(lambda value: str(value).strip())
    prepared["prompt"] = prepared["prompt"].map(lambda value: str(value))
    prepared["answer"] = prepared["answer"].map(lambda value: str(value).strip())
    prepared["puzzle_type"] = normalized_puzzle_type
    prepared["subtype"] = "synthetic"
    prepared["difficulty_bucket"] = "synthetic"
    prepared["raw_stratum_key"] = prepared["puzzle_type"].map(lambda value: f"{value}|synthetic|synthetic")
    prepared["stratum_key"] = prepared["raw_stratum_key"]
    prepared["stratum_level"] = "synthetic"
    prepared["split"] = "train"
    prepared["split_order"] = pd.NA
    prepared["train_order_in_stratum"] = pd.NA
    prepared["train_size_in_stratum"] = pd.NA
    return prepared.loc[:, MATERIALIZED_COLUMNS]


def _write_puzzle_type_splits(frame: pd.DataFrame, output_dir: Path) -> None:
    """問題種別ごとの JSONL を出力し、古い結果を残さないようにする。"""

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        return

    for puzzle_type, subset in frame.groupby("puzzle_type", sort=True, dropna=False):
        subset_path = output_dir / f"{puzzle_type}.jsonl"
        if "_source_index" in subset.columns:
            ordered = subset.sort_values("_source_index", kind="stable")
        else:
            ordered = subset.reset_index(drop=True)
        ordered.to_json(
            subset_path,
            orient="records",
            lines=True,
            force_ascii=False,
        )


def _remove_stale_materialized_artifacts(output_dir: Path) -> None:
    """旧形式の train.csv / val.csv と旧ディレクトリ名を削除する。"""

    stale_paths = [
        output_dir / "train.csv",
        output_dir / "val.csv",
        output_dir / "train_by_puzzle_type",
        output_dir / "val_by_puzzle_type",
        output_dir / "materialized",
    ]
    for stale_path in stale_paths:
        if stale_path.is_dir():
            shutil.rmtree(stale_path)
        elif stale_path.exists():
            stale_path.unlink()


def _validate_problem_frame(frame: pd.DataFrame) -> None:
    """入力 DataFrame の必須列を確認する。"""

    missing_columns = [column for column in REQUIRED_INPUT_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"問題 DataFrame に必須列が不足しています: {missing_columns}")


def _describe_prompt(*, puzzle_type: str, prompt: str, answer: str) -> tuple[str, str]:
    """puzzle_type ごとの subtype / difficulty bucket を返す。"""

    if puzzle_type == "text_cipher":
        return "substitution", _describe_text_cipher_difficulty(prompt)
    if puzzle_type == "bit_manipulation":
        return "bit_program", _describe_bit_manipulation_difficulty(prompt)
    if puzzle_type == "equation_transformation":
        return _describe_equation_transformation(prompt)
    return "default", "default"


def _describe_text_cipher_difficulty(prompt: str) -> str:
    """text cipher の未解決文字数から difficulty bucket を決める。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return "unresolved_chars_unknown"

    query_text = query_match.group(1).strip()
    cipher_to_plain, _ = _build_partial_substitution_maps(prompt)
    unresolved_chars = sum(
        1
        for character in query_text.replace(" ", "")
        if character.isalpha() and character not in (cipher_to_plain or {})
    )
    if unresolved_chars <= 0:
        return "unresolved_chars_0"
    if unresolved_chars == 1:
        return "unresolved_chars_1"
    return "unresolved_chars_2plus"


def _describe_bit_manipulation_difficulty(prompt: str) -> str:
    """bit manipulation solver の探索結果を easy / hard / unsolved へ潰す。"""

    result = solve_bit_manipulation_details(prompt)
    if result.status == "no_match":
        return "unsolved"
    if result.status == "solved_unique" and result.search_depth_used <= 2:
        return "easy"
    return "hard"


def _describe_equation_transformation(prompt: str) -> tuple[str, str]:
    """equation transformation を numeric / pure_symbol とその難易度へ分ける。"""

    parsed = _parse_prompt(prompt)
    if parsed is None:
        return "unknown", "unknown"
    examples, query = parsed
    if _is_numeric_problem(examples, query):
        return "numeric", _describe_numeric_equation_transformation(examples, query)
    return "pure_symbol", _describe_pure_equation_transformation(examples, query)


def _describe_numeric_equation_transformation(
    examples: list[tuple[str, str]],
    query: str,
) -> str:
    """numeric equation transformation の difficulty bucket を返す。"""

    if NUMERIC_EXPRESSION_PATTERN.fullmatch(query) is None:
        return "unknown"
    query_operator, query_operands = _parse_numeric_expression(query)
    numeric_examples = [
        example
        for example in _build_numeric_examples(examples)
        if example.operator == query_operator
    ]
    if not numeric_examples:
        return "no_local_evidence"

    operations = _find_matching_numeric_operations(numeric_examples)
    if not operations:
        return "complex"

    best_cost = min(operation.cost for operation in operations)
    best_outputs = {
        operation.apply(query_operands)
        for operation in operations
        if operation.cost == best_cost and operation.apply(query_operands) is not None
    }
    if len(best_outputs) == 1:
        return "simple"
    return "complex"


def _describe_pure_equation_transformation(
    examples: list[tuple[str, str]],
    query: str,
) -> str:
    """pure symbol の中心記号一致数から difficulty bucket を返す。"""

    same_center_count = len(_get_same_center_examples(examples, query))
    if same_center_count <= 0:
        return "same_center_0"
    if same_center_count == 1:
        return "same_center_1"
    return "same_center_2plus"


def _assign_stratum_keys(
    prepared: pd.DataFrame,
    *,
    min_stratum_size: int,
) -> pd.DataFrame:
    """稀な raw stratum を subtype / puzzle_type fallback へマージする。"""

    out = prepared.copy()
    out["subtype_stratum_key"] = out.apply(
        lambda row: f"{row['puzzle_type']}|{row['subtype']}|all",
        axis=1,
    )
    out["puzzle_stratum_key"] = out["puzzle_type"].map(lambda value: f"{value}|all|all")

    raw_counts = out["raw_stratum_key"].value_counts().to_dict()
    subtype_counts = out["subtype_stratum_key"].value_counts().to_dict()

    stratum_keys: list[str] = []
    levels: list[str] = []
    for row in out.itertuples(index=False):
        raw_key = str(row.raw_stratum_key)
        subtype_key = str(row.subtype_stratum_key)
        puzzle_key = str(row.puzzle_stratum_key)
        if raw_counts.get(raw_key, 0) >= min_stratum_size:
            stratum_keys.append(raw_key)
            levels.append("raw")
        elif subtype_counts.get(subtype_key, 0) >= min_stratum_size:
            stratum_keys.append(subtype_key)
            levels.append("subtype")
        else:
            stratum_keys.append(puzzle_key)
            levels.append("puzzle_type")

    out["stratum_key"] = stratum_keys
    out["stratum_level"] = levels
    return out


def _assign_split_columns(
    prepared: pd.DataFrame,
    *,
    val_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """stratum ごとに固定 val を割り当て、train 内順序も付与する。"""

    parts: list[pd.DataFrame] = []
    for stratum_key, group in prepared.groupby("stratum_key", sort=True):
        ordered = group.copy()
        stratum_key_text = str(stratum_key)
        ordered["_split_sort_key"] = ordered["id"].map(
            lambda record_id, *, stratum_key_text=stratum_key_text: _stable_sort_key(
                seed,
                "split",
                stratum_key_text,
                str(record_id),
            )
        )
        ordered = ordered.sort_values(["_split_sort_key", "id"], ignore_index=True)

        val_count = _compute_split_val_count(len(ordered), val_fraction=val_fraction)
        ordered["split_order"] = range(len(ordered))
        ordered["split"] = ["val" if index < val_count else "train" for index in range(len(ordered))]

        train_mask = ordered["split"] == "train"
        train_size = int(train_mask.sum())
        train_orders: list[int | pd._libs.missing.NAType] = [pd.NA] * len(ordered)
        train_sizes: list[int | pd._libs.missing.NAType] = [pd.NA] * len(ordered)
        train_indices = list(ordered.index[train_mask])
        for order, row_index in enumerate(train_indices):
            train_orders[row_index] = order
            train_sizes[row_index] = train_size

        ordered["train_order_in_stratum"] = train_orders
        ordered["train_size_in_stratum"] = train_sizes
        parts.append(ordered.drop(columns=["_split_sort_key"]))

    return pd.concat(parts, ignore_index=True)


def _compute_split_val_count(size: int, *, val_fraction: float) -> int:
    """各 stratum に割り当てる val 件数を返す。"""

    if size <= 1:
        return 0
    proposed = int(round(size * val_fraction))
    return min(size - 1, max(1, proposed))


def _compute_fraction_targets(
    frame: pd.DataFrame,
    *,
    train_fraction: float,
) -> dict[str, int]:
    """train stratum ごとの fraction ベース target 件数を返す。"""

    targets: dict[str, int] = {}
    for stratum_key, group in frame.groupby("stratum_key", sort=True):
        targets[str(stratum_key)] = int(round(len(group) * train_fraction))
    return targets


def _compute_count_targets(
    frame: pd.DataFrame,
    *,
    train_count: int,
) -> dict[str, int]:
    """train stratum ごとの exact count target を largest remainder で割り当てる。"""

    group_sizes = frame.groupby("stratum_key", sort=True).size().to_dict()
    total_size = int(sum(group_sizes.values()))
    if total_size == 0:
        return {}

    base_counts: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for stratum_key, size in group_sizes.items():
        scaled = size * train_count / total_size
        base = min(size, int(math.floor(scaled)))
        base_counts[str(stratum_key)] = base
        assigned += base
        remainders.append((scaled - base, str(stratum_key)))

    remaining = train_count - assigned
    for _, stratum_key in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if remaining <= 0:
            break
        if base_counts[stratum_key] >= group_sizes[stratum_key]:
            continue
        base_counts[stratum_key] += 1
        remaining -= 1
    return base_counts


def _sort_materialized_records(frame: pd.DataFrame) -> pd.DataFrame:
    """materialized train / val を元の CSV 順に並べ直す。"""

    ordered = frame.sort_values("_source_index", ignore_index=True)
    return ordered.drop(columns=["_source_index"])


def _stable_sort_key(seed: int, *parts: str) -> str:
    """seed と key 文字列群から deterministic な擬似乱数ソートキーを作る。"""

    payload = "||".join([str(seed), *parts]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_split_label(split: str) -> str:
    """旧 `fit` を含む split 名を正規化する。"""

    normalized = str(split).strip()
    if normalized == "fit":
        return "train"
    return normalized
