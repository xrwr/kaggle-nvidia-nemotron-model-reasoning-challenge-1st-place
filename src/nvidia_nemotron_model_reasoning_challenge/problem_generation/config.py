from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig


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
class ProblemGenerationProblemTypeConfig:
    """problem_generation の family 単位設定。"""

    problem_type: str
    generator_key: str | None = None
    max_top_words: int | None = None
    prior_path: str | None = None
    train_source_file: str | None = None
    difficulty_prior: dict[str, int] | None = None
    require_solver_consistency: bool = False
    generate_count: int | None = None
    max_attempts: int = 64
    example_candidate_pool_size: int = 64
    random_seed: int = 0
    n_jobs: int = 1

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を正規化する。"""

        self.prior_path = _normalize_optional_string(self.prior_path)
        self.generator_key = _normalize_optional_string(self.generator_key)
        self.train_source_file = _normalize_optional_string(self.train_source_file)
        raw_difficulty_prior = _to_plain_python(self.difficulty_prior)
        if raw_difficulty_prior is None or raw_difficulty_prior == "":
            self.difficulty_prior = None
        elif isinstance(raw_difficulty_prior, dict):
            self.difficulty_prior = {
                str(key): int(value)
                for key, value in raw_difficulty_prior.items()
                if int(value) > 0
            }
        else:
            raise TypeError(f"difficulty_prior の型が不正です: {type(raw_difficulty_prior)!r}")
        self.require_solver_consistency = bool(self.require_solver_consistency)
        if self.max_top_words is not None:
            self.max_top_words = int(self.max_top_words)
        if self.generate_count is not None:
            self.generate_count = int(self.generate_count)
        self.max_attempts = int(self.max_attempts)
        self.example_candidate_pool_size = int(self.example_candidate_pool_size)
        self.random_seed = int(self.random_seed)
        self.n_jobs = int(self.n_jobs)
        if self.n_jobs == 0:
            raise ValueError("n_jobs=0 は指定できません。")


@dataclass(slots=True)
class ProblemGenerationExperimentConfig:
    """problem_generation 実験設定。"""

    name: str
    analysis_source_file: str | None = None
    output_dir: str = "outputs/problem_generation"
    dataset_dir: str = "data/problem_generation"
    max_top_words: int = 100
    problem_type_order: list[str] = field(default_factory=list)
    problem_types: dict[str, ProblemGenerationProblemTypeConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を plain python へ正規化する。"""

        self.analysis_source_file = _normalize_optional_string(self.analysis_source_file)
        self.output_dir = str(self.output_dir)
        self.dataset_dir = str(self.dataset_dir)
        self.max_top_words = int(self.max_top_words)
        self.problem_type_order = list(_to_plain_python(self.problem_type_order))
        raw_problem_types = _to_plain_python(self.problem_types)
        self.problem_types = {
            key: value if isinstance(value, ProblemGenerationProblemTypeConfig) else ProblemGenerationProblemTypeConfig(**value)
            for key, value in raw_problem_types.items()
        }


def resolve_problem_generation_path(path: str | Path) -> Path:
    """worktree でも main repo の共有 `data/` を引けるように path を解決する。"""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate

    worktree_root = Path(__file__).resolve().parents[3]
    worktree_candidate = worktree_root / candidate
    if worktree_candidate.exists():
        return worktree_candidate

    shared_root = _resolve_shared_repo_root(worktree_root)
    if shared_root is not None:
        shared_candidate = shared_root / candidate
        if shared_candidate.exists():
            return shared_candidate
    return worktree_candidate


def _resolve_shared_repo_root(worktree_root: Path) -> Path | None:
    """git worktree から共有 repo root をたどる。"""

    git_entry = worktree_root / ".git"
    if git_entry.is_dir():
        return worktree_root
    if not git_entry.is_file():
        return None

    prefix = "gitdir: "
    raw = git_entry.read_text(encoding="utf-8").strip()
    if not raw.startswith(prefix):
        return None

    gitdir = Path(raw[len(prefix) :].strip())
    if not gitdir.is_absolute():
        gitdir = (worktree_root / gitdir).resolve()
    if gitdir.parent.name == "worktrees":
        return gitdir.parent.parent.parent
    if gitdir.name == ".git":
        return gitdir.parent
    return None
