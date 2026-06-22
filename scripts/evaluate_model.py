from __future__ import annotations

import hydra
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from nvidia_nemotron_model_reasoning_challenge.eval import (
    PromptTemplateConfig,
    SolverLogTemplateConfig,
    SolverBackendConfig,
    VllmBackendConfig,
    apply_eval_target_defaults_to_backend,
    resolve_eval_datasets,
    resolve_eval_target,
    run_configured_evaluations,
)


@hydra.main(version_base=None, config_path="../configs/eval", config_name="config")
def main(cfg: DictConfig) -> int:
    """Hydra config から汎用評価を実行する。"""

    prompt_config = instantiate(cfg.prompt)
    log_config = instantiate(cfg.log)
    backend_config = instantiate(cfg.backend)

    if not isinstance(prompt_config, PromptTemplateConfig):
        raise TypeError(f"prompt config の型が不正です: {type(prompt_config)!r}")
    if not isinstance(log_config, SolverLogTemplateConfig):
        raise TypeError(f"log config の型が不正です: {type(log_config)!r}")
    if not isinstance(backend_config, SolverBackendConfig | VllmBackendConfig):
        raise TypeError(f"backend config の型が不正です: {type(backend_config)!r}")

    target = resolve_eval_target(cfg.target, to_absolute_path_fn=to_absolute_path)

    experiment_name = str(cfg.get("experiment_name", "") or "").strip()
    if target.artifact_dir is None and not experiment_name:
        raise ValueError(
            "standalone eval では experiment_name が必要です。`experiment=003_nemotron` のように指定してください。"
        )

    dataset_specs = resolve_eval_datasets(cfg.data, to_absolute_path_fn=to_absolute_path)
    resolved_backend_config = apply_eval_target_defaults_to_backend(backend_config, target)
    artifact_list = run_configured_evaluations(
        datasets=dataset_specs,
        target=target,
        prompt_template=prompt_config,
        solver_log_template=log_config,
        backend_config=resolved_backend_config,
        resume=bool(cfg.resume),
    )

    for dataset_name, artifact_paths in artifact_list:
        if len(artifact_list) > 1:
            print(f"[{dataset_name}]")
        print(f"results: {artifact_paths['results']}")
        print(f"summary: {artifact_paths['summary']}")
        print(f"metadata: {artifact_paths['metadata']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
