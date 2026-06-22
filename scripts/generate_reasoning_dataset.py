from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from nvidia_nemotron_model_reasoning_challenge.generate.easy_reasoning import (
    GenerateExperimentConfig,
    ProblemTypeConfig,
    write_easy_reasoning_dataset,
)

SUPPORTED_GENERATE_SOURCE_SUFFIXES = (".jsonl", ".csv")


def _require_generate_experiment_name(cfg: DictConfig) -> str:
    """generate 実行に必須の experiment 名を返す。"""

    experiment_cfg = cfg.get("experiment")
    experiment_name = None if experiment_cfg is None else experiment_cfg.get("name")
    if experiment_name in {None, ""}:
        raise ValueError(
            "generate では experiment=003_structured_reasoning のように experiment override が必要です。"
        )
    return str(experiment_name)


def _read_generate_source_frame(data_path: Path) -> pd.DataFrame:
    """generate 入力の JSONL / CSV を DataFrame として読む。"""

    if data_path.suffix == ".jsonl":
        return _normalize_generate_source_columns(
            pd.read_json(data_path, orient="records", lines=True, dtype="string").fillna(""),
            fallback_puzzle_type=data_path.stem,
        )
    if data_path.suffix == ".csv":
        return _normalize_generate_source_columns(
            pd.read_csv(data_path, dtype="string").fillna(""),
            fallback_puzzle_type=data_path.stem,
        )
    raise ValueError(f"未対応の generate 入力形式です: {data_path}")


def _normalize_generate_source_columns(frame: pd.DataFrame, *, fallback_puzzle_type: str) -> pd.DataFrame:
    """problem_generation 由来の `problem_type` を generate 用 `puzzle_type` へ揃える。"""

    normalized = frame.copy()
    if "puzzle_type" not in normalized.columns:
        if "problem_type" in normalized.columns:
            normalized["puzzle_type"] = normalized["problem_type"]
        else:
            normalized["puzzle_type"] = fallback_puzzle_type
    return normalized


def _read_generate_source_directory(data_dir: Path) -> pd.DataFrame:
    """directory 直下の JSONL / CSV を train split としてまとめて読む。"""

    data_paths = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix in SUPPORTED_GENERATE_SOURCE_SUFFIXES
    )
    if not data_paths:
        raise FileNotFoundError(f"generate 用 data file が見つかりません: {data_dir}")

    frames: list[pd.DataFrame] = []
    for data_path in data_paths:
        frame = _read_generate_source_frame(data_path)
        if "split" not in frame.columns:
            frame["split"] = "train"
        if "puzzle_type" not in frame.columns:
            frame["puzzle_type"] = data_path.stem
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _limit_source_rows(frame: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """source row を先頭 N 件に絞る。`None` ならそのまま返す。"""

    if limit is None:
        return frame
    return frame.head(limit).copy()


def _load_generate_source_frame(experiment: GenerateExperimentConfig) -> pd.DataFrame:
    """split directory または単一 file から generate 元データを読む。"""

    frames: list[pd.DataFrame] = []
    if experiment.source_split_dir is not None:
        source_split_dir = Path(experiment.source_split_dir)
        for split_name in experiment.source_split_names or ["train", "val"]:
            split_dir = source_split_dir / split_name
            if not split_dir.exists():
                raise FileNotFoundError(f"generate 用 split directory が存在しません: {split_dir}")
            data_paths = sorted(
                path
                for path in split_dir.iterdir()
                if path.is_file() and path.suffix in SUPPORTED_GENERATE_SOURCE_SUFFIXES
            )
            if not data_paths:
                raise FileNotFoundError(f"generate 用 split data が見つかりません: {split_dir}")
            for data_path in data_paths:
                frame = _read_generate_source_frame(data_path)
                if "split" not in frame.columns:
                    frame["split"] = split_name
                if "puzzle_type" not in frame.columns:
                    frame["puzzle_type"] = data_path.stem
                frames.append(frame)
    elif experiment.problem_file is None:
        raise ValueError("generate では source_split_dir または problem_file のどちらかが必要です。")
    else:
        problem_path = Path(experiment.problem_file)
        if problem_path.is_dir():
            problem_frame = _read_generate_source_directory(problem_path)
        else:
            problem_frame = _read_generate_source_frame(problem_path)
            if "split" not in problem_frame.columns:
                problem_frame["split"] = "train"
        frames.append(_limit_source_rows(problem_frame, experiment.problem_file_limit))

    remaining_extra_train_rows = experiment.extra_train_problem_limit
    for extra_path_text in experiment.extra_train_problem_files:
        if remaining_extra_train_rows is not None and remaining_extra_train_rows <= 0:
            break
        extra_path = Path(extra_path_text)
        extra_frame = _read_generate_source_frame(extra_path)
        extra_frame["split"] = "train"
        if "puzzle_type" not in extra_frame.columns:
            extra_frame["puzzle_type"] = extra_path.stem
        if remaining_extra_train_rows is not None:
            extra_frame = extra_frame.head(remaining_extra_train_rows).copy()
            remaining_extra_train_rows -= len(extra_frame)
        frames.append(extra_frame)
    return pd.concat(frames, ignore_index=True)


def _normalize_generate_experiment_paths(experiment: GenerateExperimentConfig) -> None:
    """Hydra から来た相対 path を実行用の絶対 path に正規化する。"""

    for key, value in experiment.problem_types.items():
        if not isinstance(value, ProblemTypeConfig):
            raise TypeError(f"problem_types[{key}] の型が不正です: {type(value)!r}")
        if value.template_path is not None:
            value.template_path = to_absolute_path(value.template_path)
        value.subtype_template_paths = {
            subtype: to_absolute_path(path)
            for subtype, path in value.subtype_template_paths.items()
        }

    if experiment.problem_file is not None:
        experiment.problem_file = to_absolute_path(experiment.problem_file)
    if experiment.source_split_dir is not None:
        experiment.source_split_dir = to_absolute_path(experiment.source_split_dir)
    experiment.extra_train_problem_files = [
        to_absolute_path(path)
        for path in experiment.extra_train_problem_files
    ]
    experiment.dataset_output_dir = to_absolute_path(experiment.dataset_output_dir)
    experiment.runtime_output_dir = to_absolute_path(experiment.runtime_output_dir)
    if experiment.simple_template_path is not None:
        experiment.simple_template_path = to_absolute_path(experiment.simple_template_path)


@hydra.main(version_base=None, config_path="../configs/generate", config_name="config")
def main(cfg: DictConfig) -> int:
    """Hydra config から easy reasoning dataset を生成する。"""

    _require_generate_experiment_name(cfg)
    experiment = instantiate(cfg.experiment)
    if not isinstance(experiment, GenerateExperimentConfig):
        raise TypeError(f"experiment config の型が不正です: {type(experiment)!r}")

    _normalize_generate_experiment_paths(experiment)

    frame = _load_generate_source_frame(experiment)
    artifact_paths = write_easy_reasoning_dataset(frame, experiment)

    for name, value in artifact_paths.items():
        if isinstance(value, dict):
            for problem_type, path in value.items():
                print(f"{name}/{problem_type}: {path}")
            continue
        print(f"{name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
