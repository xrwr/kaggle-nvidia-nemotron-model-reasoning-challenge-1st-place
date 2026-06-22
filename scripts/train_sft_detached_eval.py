from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from nvidia_nemotron_model_reasoning_challenge.eval import (
    run_attached_evaluation_for_datasets,
    run_default_attached_evaluation,
)
from nvidia_nemotron_model_reasoning_challenge.sft import (
    SftPreparedPostEvalArtifact,
    SftDataConfig,
    SftEvalConfig,
    SftExperimentConfig,
    build_sft_post_eval_request,
    cleanup_sft_post_eval_artifact,
    load_sft_datasets,
    normalize_sft_experiment_config,
    prepare_sft_post_eval_artifact,
    preserve_sft_post_eval_artifact_metadata,
    resolve_sft_adapter_dir,
    resolve_sft_data_files,
)

SFT_CONFIG_ROOT = REPO_ROOT / "configs" / "sft"
EVAL_CONFIG_ROOT = REPO_ROOT / "configs" / "eval"
DETACHED_EVAL_CHILD_ENV_VAR = "NEMOTRON_SFT_DETACHED_EVAL_CHILD"
POST_EVAL_ONLY_ARG = "--post-eval-only"
DEFAULT_PROJECT_ENV_DIR = REPO_ROOT / ".venv"
REQUIRED_POST_EVAL_MODULES = (
    "hydra",
    "omegaconf",
    "datasets",
    "pandas",
    "safetensors",
    "torch",
    "vllm",
)


@dataclass(slots=True)
class DetachedEvalContext:
    """detached eval wrapper が後続処理で使う文脈。"""

    data_config: SftDataConfig
    eval_config: SftEvalConfig
    experiment_config: SftExperimentConfig
    output_dir: Path
    adapter_dir: Path


def _instantiate_sft_configs(cfg: DictConfig):
    """`train_sft.py` 側の config instantiate helper を遅延 import する。"""

    from scripts.train_sft import _instantiate_sft_configs as instantiate_sft_configs

    return instantiate_sft_configs(cfg)


def _materialize_current_val_post_eval_inputs(
    *,
    output_dir: Path,
    eval_dataset,
):
    """`train_sft.py` 側の current-val materialize helper を遅延 import する。"""

    from scripts.train_sft import (
        _materialize_current_val_post_eval_inputs as materialize_current_val_post_eval_inputs,
    )

    return materialize_current_val_post_eval_inputs(
        output_dir=output_dir,
        eval_dataset=eval_dataset,
    )


def _resolve_project_path(path_str: str | Path) -> Path:
    """repo root 基準で path を絶対化する。"""

    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    return (REPO_ROOT / candidate).resolve()


def _replace_override(overrides: list[str], *, key: str, value: str) -> list[str]:
    """指定 key の override を置き換える。"""

    prefix = f"{key}="
    replaced = [override for override in overrides if not override.startswith(prefix)]
    replaced.append(f"{key}={value}")
    return replaced


def _compose_sft_cfg(overrides: list[str]) -> DictConfig:
    """override 一覧から SFT Hydra config を compose する。"""

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(SFT_CONFIG_ROOT)):
        return compose(config_name="config", overrides=overrides)


def _resolve_wrapper_context(cfg: DictConfig) -> DetachedEvalContext:
    """wrapper が使う SFT config を解決する。"""

    data_config, eval_config, _, _, _, _, experiment_config = _instantiate_sft_configs(cfg)
    normalized_experiment_config = normalize_sft_experiment_config(experiment_config)
    output_dir = _resolve_project_path(normalized_experiment_config.output_dir)
    normalized_experiment_config.output_dir = str(output_dir)
    adapter_dir = resolve_sft_adapter_dir(output_dir)
    return DetachedEvalContext(
        data_config=data_config,
        eval_config=eval_config,
        experiment_config=normalized_experiment_config,
        output_dir=output_dir,
        adapter_dir=adapter_dir,
    )


def _build_train_command(
    *,
    python_executable: str,
    train_script_path: Path,
    overrides: list[str],
) -> list[str]:
    """train child process 用 command を組み立てる。"""

    detached_train_overrides = _replace_override(overrides, key="eval.enabled", value="false")
    return [
        python_executable,
        str(train_script_path),
        *detached_train_overrides,
    ]


def _resolve_eval_python_executable(python_executable: str | None) -> Path | None:
    """post-eval 用 Python executable を repo root 基準で解決する。"""

    if python_executable is None:
        return None
    stripped = python_executable.strip()
    if not stripped:
        return None
    candidate = Path(stripped)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def _build_post_eval_command(
    *,
    python_executable: Path,
    overrides: list[str],
) -> list[str]:
    """post-eval child process 用 command を組み立てる。"""

    return [
        str(python_executable),
        str(REPO_ROOT / "scripts" / "train_sft_detached_eval.py"),
        POST_EVAL_ONLY_ARG,
        *overrides,
    ]


def _run_training_subprocess(
    overrides: list[str],
    *,
    python_executable: str,
    train_script_path: Path,
    child_env_var: str,
) -> subprocess.CompletedProcess[bytes]:
    """train_sft.py を eval 無効で別プロセス実行する。"""
    command = _build_train_command(
        python_executable=python_executable,
        train_script_path=train_script_path,
        overrides=overrides,
    )
    env = os.environ.copy()
    env[child_env_var] = "1"
    return subprocess.run(command, cwd=REPO_ROOT, check=False, env=env)


def _run_post_eval_subprocess(
    overrides: list[str],
    *,
    python_executable: Path,
) -> subprocess.CompletedProcess[bytes]:
    """post-eval を評価用 Python で別プロセス実行する。"""

    _ensure_post_eval_python_environment(python_executable)
    command = _build_post_eval_command(
        python_executable=python_executable,
        overrides=overrides,
    )
    env = os.environ.copy()
    env[DETACHED_EVAL_CHILD_ENV_VAR] = "1"
    return subprocess.run(command, cwd=REPO_ROOT, check=False, env=env)


def _ensure_post_eval_python_environment(python_executable: Path) -> None:
    """post-eval 用 Python で必要 module を import できる状態にする。"""

    if not python_executable.exists():
        raise FileNotFoundError(
            f"post-eval 用 Python executable が存在しません: {python_executable}\n"
            "先に `uv sync` を実行してください。"
        )
    check_result = _check_post_eval_python_environment(python_executable)
    if check_result.returncode != 0:
        modules = ", ".join(REQUIRED_POST_EVAL_MODULES)
        stderr = check_result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"post-eval 用 Python で必須 module を import できません: {python_executable}\n"
            f"required_modules: {modules}, vllm.LLM, vllm.lora.request.LoRARequest\n"
            "修復する場合は `uv sync` で .venv を作り直してください。\n"
            f"stderr:\n{stderr}"
        )


def _check_post_eval_python_environment(python_executable: Path) -> subprocess.CompletedProcess[bytes]:
    """post-eval 用 Python の必須 import を検査する。"""

    module_imports = "; ".join(f"import {module_name}" for module_name in REQUIRED_POST_EVAL_MODULES)
    vllm_imports = "from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest"
    return subprocess.run(
        [str(python_executable), "-c", f"{module_imports}; {vllm_imports}"],
        cwd=REPO_ROOT,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _is_default_project_python(python_executable: Path) -> bool:
    """repo 標準の仮想環境を指しているか判定する。"""

    return python_executable.absolute() == (DEFAULT_PROJECT_ENV_DIR / "bin" / "python").absolute()


def _run_detached_post_eval(
    context: DetachedEvalContext,
    *,
    prepared_artifact: SftPreparedPostEvalArtifact | None = None,
) -> list[tuple[str, dict[str, Path]]]:
    """学習完了後に wrapper 側で attached eval 相当を実行する。"""

    if prepared_artifact is None:
        prepared_artifact = _prepare_post_eval_artifact(context)
    post_eval_request = build_sft_post_eval_request(
        experiment_name=context.experiment_config.name,
        output_dir=context.output_dir,
        artifact_dir=prepared_artifact.artifact_dir,
        config=context.eval_config,
    )
    if post_eval_request is None:
        return []

    if post_eval_request.data_name is None:
        resolved_data_files = resolve_sft_data_files(
            context.data_config,
            to_absolute_path_fn=lambda path_str: str(_resolve_project_path(path_str)),
        )
        _, eval_dataset = load_sft_datasets(
            context.data_config,
            resolved_data_files=resolved_data_files,
        )
        current_val_datasets = _materialize_current_val_post_eval_inputs(
            output_dir=context.output_dir,
            eval_dataset=eval_dataset,
        )
        artifacts = run_attached_evaluation_for_datasets(
            experiment_name=post_eval_request.experiment_name,
            experiment_output_dir=post_eval_request.output_dir,
            artifact_dir=post_eval_request.artifact_dir,
            config_root=EVAL_CONFIG_ROOT,
            datasets=current_val_datasets,
            resume=post_eval_request.resume,
            prompt_name=post_eval_request.prompt_name,
            log_name=post_eval_request.log_name,
            backend_name=post_eval_request.backend_name,
            model_name=post_eval_request.model_name,
            backend_model_name_or_path=prepared_artifact.backend_model_name_or_path,
            attach_artifact_adapter=prepared_artifact.attach_artifact_adapter,
        )
        _finalize_post_eval_artifact(context, prepared_artifact=prepared_artifact)
        return artifacts

    artifacts = run_default_attached_evaluation(
        task_name=post_eval_request.task_name,
        experiment_name=post_eval_request.experiment_name,
        experiment_output_dir=post_eval_request.output_dir,
        artifact_dir=post_eval_request.artifact_dir,
        config_root=EVAL_CONFIG_ROOT,
        to_absolute_path_fn=lambda path_str: str(_resolve_project_path(path_str)),
        data_name=post_eval_request.data_name,
        resume=post_eval_request.resume,
        prompt_name=post_eval_request.prompt_name,
        log_name=post_eval_request.log_name,
        backend_name=post_eval_request.backend_name,
        model_name=post_eval_request.model_name,
        backend_model_name_or_path=prepared_artifact.backend_model_name_or_path,
        attach_artifact_adapter=prepared_artifact.attach_artifact_adapter,
    )
    _finalize_post_eval_artifact(context, prepared_artifact=prepared_artifact)
    return artifacts


def _prepare_post_eval_artifact(context: DetachedEvalContext) -> SftPreparedPostEvalArtifact:
    """post-eval に渡す artifact を用意する。"""

    return prepare_sft_post_eval_artifact(
        eval_config=context.eval_config,
        output_dir=context.output_dir,
        adapter_dir=context.adapter_dir,
        eval_config_root=EVAL_CONFIG_ROOT,
    )


def _finalize_post_eval_artifact(
    context: DetachedEvalContext,
    *,
    prepared_artifact: SftPreparedPostEvalArtifact,
) -> None:
    """post-eval 後に一時 artifact の metadata 退避と削除を行う。"""

    preserve_sft_post_eval_artifact_metadata(
        prepared_artifact=prepared_artifact,
        eval_output_dir=context.output_dir / "eval",
    )
    cleanup_sft_post_eval_artifact(prepared_artifact)


def _update_run_metadata_for_detached_post_eval(
    *,
    output_dir: Path,
    artifact_dir: Path,
    backend_model_name_or_path: str | None,
    attach_artifact_adapter: bool,
    source: str,
    data_name: str | None,
    resume: bool,
    eval_config: SftEvalConfig,
    python_executable: str | None,
    artifacts: list[tuple[str, dict[str, Path]]],
) -> Path:
    """run_metadata.json に detached eval 結果を追記する。"""

    metadata_path = output_dir / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata["post_eval"] = {
        "enabled": True,
        "source": source,
        "data_name": data_name,
        "resume": resume,
        "backend_name": eval_config.backend_name,
        "model_name": eval_config.model_name,
        "prompt_name": eval_config.prompt_name,
        "log_name": eval_config.log_name,
        "python_executable": python_executable,
        "artifact_dir": str(artifact_dir),
        "backend_model_name_or_path": backend_model_name_or_path,
        "attach_artifact_adapter": attach_artifact_adapter,
        "merge_adapter_for_vllm_eval": eval_config.merge_adapter_for_vllm_eval,
        "remove_merged_model_after_eval": eval_config.remove_merged_model_after_eval,
        "detached": True,
        "artifacts": [
            {
                "dataset_name": dataset_name,
                "results": str(artifact_paths["results"]),
                "summary": str(artifact_paths["summary"]),
                "metadata": str(artifact_paths["metadata"]),
            }
            for dataset_name, artifact_paths in artifacts
        ],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata_path


def _print_post_eval_artifacts(artifacts: list[tuple[str, dict[str, Path]]]) -> None:
    """post-eval artifact path を標準出力へ表示する。"""

    for dataset_name, artifact_paths in artifacts:
        if len(artifacts) > 1:
            print(f"[post_eval:{dataset_name}]")
        print(f"post_eval_results: {artifact_paths['results']}")
        print(f"post_eval_summary: {artifact_paths['summary']}")
        print(f"post_eval_metadata: {artifact_paths['metadata']}")


def _run_post_eval_only(overrides: list[str]) -> int:
    """評価用 Python process 内で post-eval だけを実行する。"""

    resolved_cfg = _compose_sft_cfg(overrides)
    context = _resolve_wrapper_context(resolved_cfg)
    prepared_artifact = _prepare_post_eval_artifact(context)
    artifacts = _run_detached_post_eval(context, prepared_artifact=prepared_artifact)
    _update_run_metadata_for_detached_post_eval(
        output_dir=context.output_dir,
        artifact_dir=prepared_artifact.artifact_dir,
        backend_model_name_or_path=prepared_artifact.backend_model_name_or_path,
        attach_artifact_adapter=prepared_artifact.attach_artifact_adapter,
        source="named_dataset" if context.eval_config.data_name is not None else "current_val",
        data_name=context.eval_config.data_name,
        resume=context.eval_config.resume,
        eval_config=context.eval_config,
        python_executable=context.eval_config.python_executable,
        artifacts=artifacts,
    )
    _print_post_eval_artifacts(artifacts)
    return 0


def run_train_sft_detached(
    argv: list[str],
    *,
    python_executable: str,
    train_script_path: Path,
    child_env_var: str = DETACHED_EVAL_CHILD_ENV_VAR,
    cfg: DictConfig | None = None,
) -> int:
    """SFT train を child process で走らせ、その後 detached eval を実行する。"""

    resolved_argv = list(argv)
    resolved_cfg = cfg if cfg is not None else _compose_sft_cfg(resolved_argv)
    context = _resolve_wrapper_context(resolved_cfg)

    train_result = _run_training_subprocess(
        resolved_argv,
        python_executable=python_executable,
        train_script_path=train_script_path,
        child_env_var=child_env_var,
    )
    if train_result.returncode != 0:
        return int(train_result.returncode)

    if context.eval_config.enabled:
        eval_python_executable = _resolve_eval_python_executable(context.eval_config.python_executable)
        if eval_python_executable is not None:
            post_eval_result = _run_post_eval_subprocess(
                resolved_argv,
                python_executable=eval_python_executable,
            )
            return int(post_eval_result.returncode)

        prepared_artifact = _prepare_post_eval_artifact(context)
        artifacts = _run_detached_post_eval(context, prepared_artifact=prepared_artifact)
        _update_run_metadata_for_detached_post_eval(
            output_dir=context.output_dir,
            artifact_dir=prepared_artifact.artifact_dir,
            backend_model_name_or_path=prepared_artifact.backend_model_name_or_path,
            attach_artifact_adapter=prepared_artifact.attach_artifact_adapter,
            source="named_dataset" if context.eval_config.data_name is not None else "current_val",
            data_name=context.eval_config.data_name,
            resume=context.eval_config.resume,
            eval_config=context.eval_config,
            python_executable=context.eval_config.python_executable,
            artifacts=artifacts,
        )
        _print_post_eval_artifacts(artifacts)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint から detached eval wrapper を実行する。"""

    resolved_argv = list(sys.argv[1:] if argv is None else argv)
    if resolved_argv and resolved_argv[0] == POST_EVAL_ONLY_ARG:
        _ensure_post_eval_python_environment(Path(sys.executable))
        return _run_post_eval_only(resolved_argv[1:])
    return run_train_sft_detached(
        resolved_argv,
        python_executable=sys.executable,
        train_script_path=REPO_ROOT / "scripts" / "train_sft.py",
    )


if __name__ == "__main__":
    raise SystemExit(main())
