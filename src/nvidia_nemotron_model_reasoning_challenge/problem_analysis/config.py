from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig

from nvidia_nemotron_model_reasoning_challenge.problem_generation.config import (
    resolve_problem_generation_path,
)


def _to_plain_python(value: Any) -> Any:
    """OmegaConf の値を plain python へ変換する。"""

    if isinstance(value, DictConfig):
        return {str(key): _to_plain_python(item) for key, item in value.items()}
    if isinstance(value, ListConfig):
        return [_to_plain_python(item) for item in value]
    return value


def _normalize_optional_string(value: object) -> str | None:
    """空文字を `None` へ正規化する。"""

    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


@dataclass(slots=True)
class ProblemAnalysisProblemTypeConfig:
    """problem_analysis の family 単位設定。"""

    problem_type: str
    max_top_words: int | None = None

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を正規化する。"""

        if self.max_top_words is not None:
            self.max_top_words = int(self.max_top_words)


@dataclass(slots=True)
class ProblemAnalysisExperimentConfig:
    """problem_analysis 実験設定。"""

    name: str
    analysis_source_file: str | None = None
    output_dir: str = "outputs/problem_analysis"
    max_top_words: int = 100
    problem_type_order: list[str] = field(default_factory=list)
    problem_types: dict[str, ProblemAnalysisProblemTypeConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を plain python へ正規化する。"""

        self.analysis_source_file = _normalize_optional_string(self.analysis_source_file)
        self.output_dir = str(self.output_dir)
        self.max_top_words = int(self.max_top_words)
        self.problem_type_order = list(_to_plain_python(self.problem_type_order))
        raw_problem_types = _to_plain_python(self.problem_types)
        self.problem_types = {
            key: value if isinstance(value, ProblemAnalysisProblemTypeConfig) else ProblemAnalysisProblemTypeConfig(**value)
            for key, value in raw_problem_types.items()
        }


def resolve_problem_analysis_path(path: str | Path) -> Path:
    """共有 repo も見ながら path を解決する。"""

    return resolve_problem_generation_path(path)


__all__ = [
    "ProblemAnalysisExperimentConfig",
    "ProblemAnalysisProblemTypeConfig",
    "resolve_problem_analysis_path",
]
