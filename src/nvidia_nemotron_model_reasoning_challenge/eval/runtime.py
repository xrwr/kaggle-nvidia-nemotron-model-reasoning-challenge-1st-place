from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from nvidia_nemotron_model_reasoning_challenge.eval.generic import (
    PromptTemplateConfig,
    SolverBackendConfig,
    SolverLogTemplateConfig,
    VllmBackendConfig,
    write_configured_evaluation,
)


@dataclass(slots=True)
class ResolvedEvalDataset:
    """評価対象 dataset の解決済み設定。"""

    name: str
    problem_path: Path


@dataclass(slots=True)
class ResolvedEvalTarget:
    """評価結果の保存先とラベルの解決済み設定。"""

    output_dir: Path
    solver_name: str
    artifact_dir: Path | None = None


def resolve_eval_datasets(
    data_config: DictConfig,
    *,
    to_absolute_path_fn: Callable[[str], str],
) -> list[ResolvedEvalDataset]:
    """評価対象の dataset 設定を検証し、名前と絶対パスへ正規化する。"""

    datasets = data_config.get("datasets")
    if not datasets:
        raise ValueError("data.datasets が未設定です。`data=train` のように指定してください。")

    resolved: list[ResolvedEvalDataset] = []
    seen_names: set[str] = set()
    for dataset in datasets:
        name = str(dataset.get("name", "") or "").strip()
        problem_file = str(dataset.get("problem_file", "") or "").strip()
        if not name:
            raise ValueError("data.datasets[*].name が空です。")
        if not problem_file:
            raise ValueError(f"data.datasets[{name}].problem_file が空です。")
        if name in seen_names:
            raise ValueError(f"data.datasets に重複した name があります: {name}")
        seen_names.add(name)
        resolved.append(
            ResolvedEvalDataset(
                name=name,
                problem_path=Path(to_absolute_path_fn(problem_file)),
            )
        )
    return resolved


def resolve_eval_target(
    target_config: DictConfig,
    *,
    to_absolute_path_fn: Callable[[str], str],
) -> ResolvedEvalTarget:
    """評価結果の保存先とラベルを解決する。"""

    output_dir = str(target_config.get("output_dir", "") or "").strip()
    label = str(target_config.get("label", "") or "").strip()
    artifact_dir_value = target_config.get("artifact_dir")

    if not output_dir:
        raise ValueError("target.output_dir が空です。")
    if not label:
        raise ValueError("target.label が空です。")

    artifact_dir: Path | None = None
    if artifact_dir_value not in {None, ""}:
        artifact_dir_text = str(artifact_dir_value).strip()
        if artifact_dir_text:
            artifact_dir = Path(to_absolute_path_fn(artifact_dir_text))

    return ResolvedEvalTarget(
        output_dir=Path(to_absolute_path_fn(output_dir)),
        solver_name=label,
        artifact_dir=artifact_dir,
    )


def apply_eval_target_defaults_to_backend(
    backend_config: SolverBackendConfig | VllmBackendConfig,
    target: ResolvedEvalTarget,
) -> SolverBackendConfig | VllmBackendConfig:
    """target に応じて backend の既定値を補う。"""

    if not isinstance(backend_config, VllmBackendConfig):
        return backend_config
    if backend_config.adapter_path is not None:
        return backend_config
    if target.artifact_dir is None:
        return backend_config
    return replace(backend_config, adapter_path=str(target.artifact_dir))


def resolve_dataset_output_dir(output_dir: Path, *, dataset_name: str, num_datasets: int) -> Path:
    """dataset 数に応じて保存先ディレクトリを決める。"""

    if num_datasets <= 1:
        return output_dir
    return output_dir / dataset_name


def run_configured_evaluations(
    *,
    datasets: list[ResolvedEvalDataset],
    target: ResolvedEvalTarget,
    prompt_template: PromptTemplateConfig,
    solver_log_template: SolverLogTemplateConfig | None,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    resume: bool,
) -> list[tuple[str, dict[str, Path]]]:
    """複数 dataset に対して共通設定で評価を実行する。"""

    artifact_list: list[tuple[str, dict[str, Path]]] = []
    for dataset in datasets:
        dataset_output_dir = resolve_dataset_output_dir(
            target.output_dir,
            dataset_name=dataset.name,
            num_datasets=len(datasets),
        )
        artifact_paths = write_configured_evaluation(
            problem_path=dataset.problem_path,
            output_dir=dataset_output_dir,
            solver_name=target.solver_name,
            prompt_template=prompt_template,
            solver_log_template=solver_log_template,
            backend_config=backend_config,
            resume=resume,
        )
        artifact_list.append((dataset.name, artifact_paths))
    return artifact_list


def load_named_eval_components(
    *,
    config_root: Path,
    data_name: str,
    to_absolute_path_fn: Callable[[str], str],
    prompt_name: str = "submission_compatible",
    log_name: str = "default",
    backend_name: str = "vllm",
    model_name: str = "nemotron_30b",
) -> tuple[
    list[ResolvedEvalDataset],
    PromptTemplateConfig,
    SolverLogTemplateConfig,
    SolverBackendConfig | VllmBackendConfig,
]:
    """eval config group 名から評価用 component を読み込む。"""

    prompt_config, backend_config = load_named_eval_prompt_and_backend(
        config_root=config_root,
        prompt_name=prompt_name,
        backend_name=backend_name,
        model_name=model_name,
    )
    log_config = load_named_eval_log_template(
        config_root=config_root,
        log_name=log_name,
    )
    data_config = OmegaConf.load(config_root / "data" / f"{data_name}.yaml")
    datasets = resolve_eval_datasets(data_config, to_absolute_path_fn=to_absolute_path_fn)
    return datasets, prompt_config, log_config, backend_config


def load_named_eval_log_template(
    *,
    config_root: Path,
    log_name: str = "default",
) -> SolverLogTemplateConfig:
    """eval config group 名から solver log template を読み込む。"""

    log_config = instantiate(OmegaConf.load(config_root / "log" / f"{log_name}.yaml"))
    if not isinstance(log_config, SolverLogTemplateConfig):
        raise TypeError(f"log config の型が不正です: {type(log_config)!r}")
    return log_config


def load_named_eval_prompt_and_backend(
    *,
    config_root: Path,
    prompt_name: str = "submission_compatible",
    backend_name: str = "vllm",
    model_name: str = "nemotron_30b",
) -> tuple[PromptTemplateConfig, SolverBackendConfig | VllmBackendConfig]:
    """eval config group 名から prompt / backend だけを読み込む。"""

    prompt_config = instantiate(OmegaConf.load(config_root / "prompt" / f"{prompt_name}.yaml"))
    numeric24_priority_profile_config = OmegaConf.load(
        config_root / "numeric24_priority_profile" / "default.yaml"
    )
    backend_root = OmegaConf.create(
        {
            "model": OmegaConf.load(config_root / "model" / f"{model_name}.yaml"),
            "numeric24_priority_profile": numeric24_priority_profile_config,
            "backend": OmegaConf.load(config_root / "backend" / f"{backend_name}.yaml"),
        }
    )
    backend_config = instantiate(backend_root.backend)

    if not isinstance(prompt_config, PromptTemplateConfig):
        raise TypeError(f"prompt config の型が不正です: {type(prompt_config)!r}")
    if not isinstance(backend_config, SolverBackendConfig | VllmBackendConfig):
        raise TypeError(f"backend config の型が不正です: {type(backend_config)!r}")
    return prompt_config, backend_config


def run_default_attached_evaluation(
    *,
    task_name: str,
    experiment_name: str,
    experiment_output_dir: Path,
    artifact_dir: Path,
    config_root: Path,
    to_absolute_path_fn: Callable[[str], str],
    data_name: str = "train",
    resume: bool = True,
    prompt_name: str = "submission_compatible",
    log_name: str = "default",
    backend_name: str = "vllm",
    model_name: str = "nemotron_30b",
    backend_model_name_or_path: str | None = None,
    attach_artifact_adapter: bool = True,
) -> list[tuple[str, dict[str, Path]]]:
    """task 実験配下に標準評価を出力する。"""

    datasets, prompt_config, log_config, backend_config = load_named_eval_components(
        config_root=config_root,
        data_name=data_name,
        to_absolute_path_fn=to_absolute_path_fn,
        prompt_name=prompt_name,
        log_name=log_name,
        backend_name=backend_name,
        model_name=model_name,
    )
    target = ResolvedEvalTarget(
        output_dir=experiment_output_dir / "eval",
        solver_name=experiment_name,
        artifact_dir=artifact_dir,
    )
    resolved_backend_config = _resolve_attached_backend_config(
        backend_config,
        target=target,
        backend_model_name_or_path=backend_model_name_or_path,
        attach_artifact_adapter=attach_artifact_adapter,
    )
    return run_configured_evaluations(
        datasets=datasets,
        target=target,
        prompt_template=prompt_config,
        solver_log_template=log_config,
        backend_config=resolved_backend_config,
        resume=resume,
    )


def run_attached_evaluation_for_datasets(
    *,
    experiment_name: str,
    experiment_output_dir: Path,
    artifact_dir: Path,
    config_root: Path,
    datasets: list[ResolvedEvalDataset],
    resume: bool = True,
    prompt_name: str = "submission_compatible",
    log_name: str = "default",
    backend_name: str = "vllm",
    model_name: str = "nemotron_30b",
    backend_model_name_or_path: str | None = None,
    attach_artifact_adapter: bool = True,
) -> list[tuple[str, dict[str, Path]]]:
    """明示した dataset 一覧に対して task 実験配下へ attached eval を出力する。"""

    prompt_config, backend_config = load_named_eval_prompt_and_backend(
        config_root=config_root,
        prompt_name=prompt_name,
        backend_name=backend_name,
        model_name=model_name,
    )
    log_config = load_named_eval_log_template(
        config_root=config_root,
        log_name=log_name,
    )
    target = ResolvedEvalTarget(
        output_dir=experiment_output_dir / "eval",
        solver_name=experiment_name,
        artifact_dir=artifact_dir,
    )
    resolved_backend_config = _resolve_attached_backend_config(
        backend_config,
        target=target,
        backend_model_name_or_path=backend_model_name_or_path,
        attach_artifact_adapter=attach_artifact_adapter,
    )
    return run_configured_evaluations(
        datasets=datasets,
        target=target,
        prompt_template=prompt_config,
        solver_log_template=log_config,
        backend_config=resolved_backend_config,
        resume=resume,
    )


def _resolve_attached_backend_config(
    backend_config: SolverBackendConfig | VllmBackendConfig,
    *,
    target: ResolvedEvalTarget,
    backend_model_name_or_path: str | None,
    attach_artifact_adapter: bool,
) -> SolverBackendConfig | VllmBackendConfig:
    """attached eval 用に backend の model / adapter 指定を確定する。"""

    resolved_backend_config = backend_config
    if isinstance(resolved_backend_config, VllmBackendConfig):
        if backend_model_name_or_path is not None:
            resolved_backend_config = replace(
                resolved_backend_config,
                model_name_or_path=str(backend_model_name_or_path),
                adapter_path=None,
            )
        elif not attach_artifact_adapter:
            resolved_backend_config = replace(resolved_backend_config, adapter_path=None)

    if attach_artifact_adapter:
        return apply_eval_target_defaults_to_backend(resolved_backend_config, target)
    return resolved_backend_config
