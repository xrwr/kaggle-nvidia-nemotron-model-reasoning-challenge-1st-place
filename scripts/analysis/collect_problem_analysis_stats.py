from __future__ import annotations

from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from nvidia_nemotron_model_reasoning_challenge.problem_analysis.config import (
    ProblemAnalysisExperimentConfig,
    ProblemAnalysisProblemTypeConfig,
    resolve_problem_analysis_path,
)
from nvidia_nemotron_model_reasoning_challenge.problem_analysis.stats import (
    write_problem_analysis_stats,
)
from nvidia_nemotron_model_reasoning_challenge.solver import classify_puzzle

SUPPORTED_SOURCE_SUFFIXES = (".jsonl", ".csv")


def _require_problem_analysis_experiment_name(cfg: DictConfig) -> str:
    """problem_analysis 実行に必須の experiment 名を返す。"""

    experiment_name = cfg.get("name")
    if experiment_name in {None, ""}:
        raise ValueError(
            "problem_analysis では experiment=001_text_cipher_train_stats のような experiment override が必要です。"
        )
    return str(experiment_name)


def _read_problem_analysis_source_frame(data_path: Path) -> pd.DataFrame:
    """problem_analysis 入力の JSONL / CSV を DataFrame として読む。"""

    if data_path.suffix == ".jsonl":
        return pd.read_json(data_path, orient="records", lines=True, dtype="string").fillna("")
    if data_path.suffix == ".csv":
        return pd.read_csv(data_path, dtype="string").fillna("")
    raise ValueError(f"未対応の problem_analysis 入力形式です: {data_path}")


@hydra.main(version_base=None, config_path="../../configs/problem_analysis", config_name="config")
def main(cfg: DictConfig) -> int:
    """Hydra config から problem_analysis 用 stats を生成する。"""

    _require_problem_analysis_experiment_name(cfg)
    experiment = instantiate(cfg)
    if not isinstance(experiment, ProblemAnalysisExperimentConfig):
        raise TypeError(f"experiment config の型が不正です: {type(experiment)!r}")

    if experiment.analysis_source_file is None:
        raise ValueError("collect_problem_analysis_stats では analysis_source_file が必要です。")
    experiment.analysis_source_file = str(resolve_problem_analysis_path(experiment.analysis_source_file))
    experiment.output_dir = to_absolute_path(experiment.output_dir)

    for key, value in experiment.problem_types.items():
        if not isinstance(value, ProblemAnalysisProblemTypeConfig):
            raise TypeError(f"problem_types[{key}] の型が不正です: {type(value)!r}")

    source_path = Path(experiment.analysis_source_file)
    if source_path.suffix not in SUPPORTED_SOURCE_SUFFIXES:
        raise ValueError(f"未対応の problem_analysis 入力形式です: {source_path}")
    frame = _read_problem_analysis_source_frame(source_path)
    if "puzzle_type" not in frame.columns:
        frame["puzzle_type"] = frame["prompt"].map(classify_puzzle)

    artifact_paths = write_problem_analysis_stats(frame, experiment)
    for name, value in artifact_paths.items():
        if isinstance(value, dict):
            for problem_type, path in value.items():
                print(f"{name}/{problem_type}: {path}")
            continue
        print(f"{name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
