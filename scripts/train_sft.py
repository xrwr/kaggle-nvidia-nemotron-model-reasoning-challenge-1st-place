from __future__ import annotations

from collections.abc import Callable
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

from datasets import Dataset
import hydra
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf, open_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_sft_detached_eval import (
    DETACHED_EVAL_CHILD_ENV_VAR,
    run_train_sft_detached,
)

from nvidia_nemotron_model_reasoning_challenge.eval import (
    ResolvedEvalDataset,
    extract_final_answer,
    run_attached_evaluation_for_datasets,
    run_default_attached_evaluation,
)
from nvidia_nemotron_model_reasoning_challenge.sft import (
    SftDataConfig,
    SftEvalConfig,
    SftExperimentConfig,
    SftLoraConfig,
    SftModelConfig,
    SftPreparedPostEvalArtifact,
    SftPostEvalRequest,
    SftResolvedDataFiles,
    SftTrainerConfig,
    SftWandbConfig,
    build_sft_dataset_sizes,
    build_sft_compute_loss_func,
    build_sft_post_eval_request,
    build_trainer_callbacks,
    build_trainer_arguments,
    build_wandb_env,
    count_sft_examples,
    compute_model_linear_causal_lm_loss,
    cleanup_sft_post_eval_artifact,
    load_model_and_tokenizer,
    load_sft_datasets,
    load_resume_adapter_checkpoint,
    normalize_sft_experiment_config,
    prepare_sft_post_eval_artifact,
    preserve_sft_post_eval_artifact_metadata,
    resolve_resume_checkpoint,
    resolve_sft_adapter_dir,
    resolve_sft_checkpoint_dir,
    resolve_sft_data_files,
    resolve_wandb_run_id,
    verify_resume_adapter_checkpoint,
)


def _instantiate_sft_configs(
    cfg: DictConfig,
) -> tuple[
    SftDataConfig,
    SftEvalConfig,
    SftModelConfig,
    SftLoraConfig,
    SftTrainerConfig,
    SftWandbConfig,
    SftExperimentConfig,
]:
    """Hydra config を instantiate し、期待する dataclass 型として返す。"""

    data_config = instantiate(cfg.data)
    eval_config = instantiate(cfg.eval)
    model_config = instantiate(cfg.model)
    lora_config = instantiate(cfg.lora)
    trainer_config = instantiate(cfg.trainer)
    wandb_config = instantiate(cfg.wandb)
    experiment_name = str(cfg.get("experiment_name") or "").strip()
    if not experiment_name:
        raise ValueError("experiment config が未指定です。experiment=<name> または experiment_name=<name> を指定してください。")
    experiment_output_dir = cfg.get("experiment_output_dir")
    experiment_run_name = cfg.get("experiment_run_name")
    experiment_config = SftExperimentConfig(
        name=experiment_name,
        output_dir=str(experiment_output_dir) if experiment_output_dir is not None else None,
        run_name=str(experiment_run_name) if experiment_run_name is not None else None,
    )

    expected_types = {
        "data": (data_config, SftDataConfig),
        "eval": (eval_config, SftEvalConfig),
        "model": (model_config, SftModelConfig),
        "lora": (lora_config, SftLoraConfig),
        "trainer": (trainer_config, SftTrainerConfig),
        "wandb": (wandb_config, SftWandbConfig),
    }
    for config_name, (config_value, expected_type) in expected_types.items():
        if not isinstance(config_value, expected_type):
            raise TypeError(f"{config_name} config の型が不正です: {type(config_value)!r}")
    if not isinstance(experiment_config, SftExperimentConfig):
        raise TypeError(f"experiment config の型が不正です: {type(experiment_config)!r}")

    return (
        data_config,
        eval_config,
        model_config,
        lora_config,
        trainer_config,
        wandb_config,
        experiment_config,
    )


def _prepare_output_dir(cfg: DictConfig, experiment_config: SftExperimentConfig) -> tuple[Path, Path]:
    """出力先ディレクトリと解決済み config を保存する。"""

    experiment_config = normalize_sft_experiment_config(experiment_config)
    output_dir = Path(to_absolute_path(experiment_config.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    resolve_sft_checkpoint_dir(output_dir).mkdir(parents=True, exist_ok=True)
    resolve_sft_adapter_dir(output_dir).mkdir(parents=True, exist_ok=True)
    (output_dir / "wandb").mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    experiment_config.output_dir = str(output_dir)

    with open_dict(cfg):
        cfg.experiment_name = experiment_config.name
        cfg.experiment_output_dir = experiment_config.output_dir
        cfg.experiment_run_name = experiment_config.run_name

    resolved_config_path = output_dir / "resolved_config.yaml"
    resolved_config_path.write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")
    return output_dir, resolved_config_path


def _resolve_data_paths(data_config: SftDataConfig) -> SftResolvedDataFiles:
    """学習と評価に使う data source 一覧を絶対 path で解決する。"""

    return resolve_sft_data_files(
        data_config,
        to_absolute_path_fn=to_absolute_path,
    )


def _resolve_resume_checkpoint_path(
    trainer_config: SftTrainerConfig,
    *,
    output_dir: Path,
) -> Path | None:
    """再開対象 checkpoint を決める。"""

    explicit_resume = (
        str(Path(to_absolute_path(trainer_config.resume_from_checkpoint)))
        if trainer_config.resume_from_checkpoint is not None
        else None
    )
    resume_checkpoint = resolve_resume_checkpoint(
        output_dir=output_dir,
        resume_from_checkpoint=explicit_resume,
        auto_resume=trainer_config.auto_resume_from_checkpoint,
    )
    if resume_checkpoint is not None and not resume_checkpoint.exists():
        raise FileNotFoundError(f"resume checkpoint が存在しません: {resume_checkpoint}")
    return resume_checkpoint


def _build_run_metadata(
    *,
    output_dir: Path,
    checkpoint_dir: Path,
    adapter_dir: Path,
    model_config: SftModelConfig,
    model_type: str,
    wandb_config: SftWandbConfig,
    wandb_run_id: str,
    data_files: SftResolvedDataFiles,
    train_examples: int,
    eval_examples: int,
    eval_examples_by_dataset: dict[str, int],
    resume_checkpoint: Path | None,
    eval_config: SftEvalConfig,
) -> dict[str, object]:
    """学習 run の再現に必要な metadata を組み立てる。"""

    return {
        "model_name_or_path": model_config.model_name_or_path,
        "model_type": model_type,
        "backend": model_config.backend,
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "adapter_dir": str(adapter_dir),
        "wandb_project": wandb_config.project,
        "wandb_dir": str(output_dir / "wandb"),
        "wandb_run_id": wandb_run_id,
        "wandb_run_id_file": str(output_dir / wandb_config.run_id_file),
        "train_source_kind": data_files.train_source_kind,
        "eval_source_kind": data_files.eval_source_kind,
        "source_kind": data_files.source_kind,
        "train_dataset_names": list(data_files.train_dataset_names),
        "train_files": [str(train_file) for train_file in data_files.train_files],
        "eval_files": [str(eval_file) for eval_file in data_files.eval_files],
        "eval_dataset_names": list(data_files.eval_dataset_names),
        "source_files": [str(source_file) for source_file in data_files.source_files],
        "source_dataset_names": list(data_files.source_dataset_names),
        "train_examples": train_examples,
        "eval_examples": eval_examples,
        "eval_examples_by_dataset": eval_examples_by_dataset,
        "resume_from_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
        "post_eval": {
            "enabled": eval_config.enabled,
            "source": "named_dataset" if eval_config.data_name is not None else "current_val",
            "data_name": eval_config.data_name,
            "resume": eval_config.resume,
            "backend_name": eval_config.backend_name,
            "model_name": eval_config.model_name,
            "prompt_name": eval_config.prompt_name,
            "log_name": eval_config.log_name,
            "python_executable": eval_config.python_executable,
            "artifact_dir": str(adapter_dir),
            "backend_model_name_or_path": None,
            "attach_artifact_adapter": True,
            "merge_adapter_for_vllm_eval": eval_config.merge_adapter_for_vllm_eval,
            "remove_merged_model_after_eval": eval_config.remove_merged_model_after_eval,
            "artifacts": [],
        },
    }


def _write_run_metadata(output_dir: Path, metadata: dict[str, object]) -> Path:
    """run metadata を JSON で保存する。"""

    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata_path


def _write_trainer_state(output_dir: Path, *, trainer) -> Path:
    """trainer state を experiment root に保存する。"""

    state_path = output_dir / "trainer_state.json"
    trainer.state.save_to_json(str(state_path))
    return state_path


def _write_train_metrics(output_dir: Path, metrics: dict[str, object]) -> tuple[Path, Path]:
    """train metrics を experiment root に保存する。"""

    train_results_path = output_dir / "train_results.json"
    train_results_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    all_results = dict(metrics)
    all_results_path = output_dir / "all_results.json"
    all_results_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return train_results_path, all_results_path


def _collect_peak_reserved_memory_mb() -> int | None:
    """torch から GPU の peak reserved memory を MB 単位で取得する。"""

    try:
        import torch
    except ImportError:
        return None

    if not torch.cuda.is_available():
        return None

    peak_reserved_memory_bytes = torch.cuda.max_memory_reserved()
    return int(round(peak_reserved_memory_bytes / 1024 / 1024))


def _bytes_to_mb(value: int) -> int:
    """byte 値を MB に丸めて変換する。"""

    return int(round(value / 1024 / 1024))


def _parse_nvidia_smi_csv_rows(stdout: str) -> list[list[str]]:
    """nvidia-smi の CSV 出力を行配列へ変換する。"""

    rows: list[list[str]] = []
    for raw_line in stdout.splitlines():
        stripped_line = raw_line.strip()
        if not stripped_line:
            continue
        rows.append([part.strip() for part in stripped_line.split(",")])
    return rows


def _parse_optional_int(raw_value: str) -> int | None:
    """整数へ変換できる値だけを受け付ける。"""

    stripped_value = raw_value.strip()
    if not stripped_value:
        return None
    try:
        return int(stripped_value)
    except ValueError:
        return None


def _collect_gpu_memory_snapshot(stage: str) -> dict[str, object]:
    """cleanup 前後の GPU メモリ状態を収集する。"""

    snapshot: dict[str, object] = {
        "stage": stage,
        "pid": os.getpid(),
    }

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and torch.cuda.is_available():
        device_index = int(torch.cuda.current_device())
        free_memory_bytes, total_memory_bytes = torch.cuda.mem_get_info()
        snapshot["torch"] = {
            "device_index": device_index,
            "memory_allocated_mb": _bytes_to_mb(int(torch.cuda.memory_allocated())),
            "memory_reserved_mb": _bytes_to_mb(int(torch.cuda.memory_reserved())),
            "max_memory_reserved_mb": _bytes_to_mb(int(torch.cuda.max_memory_reserved())),
            "free_memory_mb": _bytes_to_mb(int(free_memory_bytes)),
            "total_memory_mb": _bytes_to_mb(int(total_memory_bytes)),
        }

        gpu_summary_result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        gpu_summary_rows = _parse_nvidia_smi_csv_rows(gpu_summary_result.stdout)
        if gpu_summary_result.returncode == 0 and gpu_summary_rows:
            total_memory_mb = _parse_optional_int(gpu_summary_rows[0][0])
            used_memory_mb = _parse_optional_int(gpu_summary_rows[0][1])
            free_memory_mb = _parse_optional_int(gpu_summary_rows[0][2])
            if total_memory_mb is None or used_memory_mb is None or free_memory_mb is None:
                return snapshot
            nvidia_smi_snapshot: dict[str, object] = {
                "memory_total_mb": total_memory_mb,
                "memory_used_mb": used_memory_mb,
                "memory_free_mb": free_memory_mb,
            }

            compute_process_result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={device_index}",
                    "--query-compute-apps=pid,process_name,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            compute_process_rows = _parse_nvidia_smi_csv_rows(compute_process_result.stdout)
            processes: list[dict[str, object]] = []
            for row in compute_process_rows:
                if len(row) != 3:
                    continue
                process_pid = _parse_optional_int(row[0])
                if process_pid is None:
                    continue
                process_entry = {
                    "pid": process_pid,
                    "process_name": row[1],
                    "used_gpu_memory_mb": _parse_optional_int(row[2]),
                }
                processes.append(process_entry)
            current_process_used_memory_values = [
                int(process["used_gpu_memory_mb"])
                for process in processes
                if int(process["pid"]) == int(snapshot["pid"]) and process["used_gpu_memory_mb"] is not None
            ]
            nvidia_smi_snapshot["current_process_used_memory_mb"] = (
                sum(current_process_used_memory_values) if current_process_used_memory_values else None
            )
            nvidia_smi_snapshot["processes"] = processes
            snapshot["nvidia_smi"] = nvidia_smi_snapshot

    return snapshot


def _record_gpu_memory_snapshot(
    stage: str,
    *,
    snapshots: list[dict[str, object]],
) -> None:
    """GPU メモリスナップショットを保存し、ログへ出力する。"""

    snapshot = _collect_gpu_memory_snapshot(stage)
    snapshots.append(snapshot)
    print(f"[post_eval_gpu_memory] {json.dumps(snapshot, ensure_ascii=False, sort_keys=True)}")


def _release_training_resources_for_post_eval(
    *,
    trainer: object,
    model: object,
    tokenizer: object,
    stage_callback: Callable[[str], None] | None = None,
) -> tuple[None, None, None]:
    """attached eval の前に学習時の参照と CUDA キャッシュを解放する。"""

    optimizer = getattr(trainer, "optimizer", None)
    lr_scheduler = getattr(trainer, "lr_scheduler", None)
    accelerator = getattr(trainer, "accelerator", None)

    if accelerator is not None and hasattr(accelerator, "free_memory"):
        accelerator.free_memory(model, optimizer, lr_scheduler)
    if stage_callback is not None:
        stage_callback("after_accelerator_free_memory")

    callback_handler = getattr(trainer, "callback_handler", None)
    if callback_handler is not None:
        for attr_name in [
            "model",
            "processing_class",
            "optimizer",
            "lr_scheduler",
            "train_dataloader",
            "eval_dataloader",
        ]:
            if hasattr(callback_handler, attr_name):
                setattr(callback_handler, attr_name, None)

    for attr_name in [
        "model",
        "model_wrapped",
        "optimizer",
        "lr_scheduler",
        "train_dataset",
        "eval_dataset",
        "processing_class",
        "tokenizer",
        "data_collator",
        "accelerator",
    ]:
        if hasattr(trainer, attr_name):
            setattr(trainer, attr_name, None)
    if stage_callback is not None:
        stage_callback("after_reference_clear")

    trainer = None
    model = None

    gc.collect()
    if stage_callback is not None:
        stage_callback("after_gc_collect")

    try:
        import torch
    except ImportError:
        if stage_callback is not None:
            stage_callback("after_cuda_cache_clear")
        return None, None, None

    if not torch.cuda.is_available():
        if stage_callback is not None:
            stage_callback("after_cuda_cache_clear")
        return None, None, None

    torch.cuda.empty_cache()
    ipc_collect = getattr(torch.cuda, "ipc_collect", None)
    if callable(ipc_collect):
        ipc_collect()
    if stage_callback is not None:
        stage_callback("after_cuda_cache_clear")
    return None, None, None


def _run_post_eval_if_enabled(
    *,
    experiment_config: SftExperimentConfig,
    output_dir: Path,
    artifact_dir: Path,
    eval_config: SftEvalConfig,
    eval_dataset: Dataset | dict[str, Dataset] | None,
) -> list[tuple[str, dict[str, Path]]]:
    """必要な場合だけ attached eval を実行する。"""

    if not eval_config.enabled:
        return []
    config_root = Path(to_absolute_path("configs/eval"))
    prepared_artifact = prepare_sft_post_eval_artifact(
        eval_config=eval_config,
        output_dir=output_dir,
        adapter_dir=artifact_dir,
        eval_config_root=config_root,
    )
    post_eval_request = build_sft_post_eval_request(
        experiment_name=experiment_config.name,
        output_dir=output_dir,
        artifact_dir=prepared_artifact.artifact_dir,
        config=eval_config,
    )
    if post_eval_request is None:
        return []
    if not isinstance(post_eval_request, SftPostEvalRequest):
        raise TypeError(f"post_eval request の型が不正です: {type(post_eval_request)!r}")

    if post_eval_request.data_name is None:
        current_val_datasets = _materialize_current_val_post_eval_inputs(
            output_dir=output_dir,
            eval_dataset=eval_dataset,
        )
        artifacts = run_attached_evaluation_for_datasets(
            experiment_name=post_eval_request.experiment_name,
            experiment_output_dir=post_eval_request.output_dir,
            artifact_dir=post_eval_request.artifact_dir,
            config_root=config_root,
            datasets=current_val_datasets,
            resume=post_eval_request.resume,
            prompt_name=post_eval_request.prompt_name,
            log_name=post_eval_request.log_name,
            backend_name=post_eval_request.backend_name,
            model_name=post_eval_request.model_name,
            backend_model_name_or_path=prepared_artifact.backend_model_name_or_path,
            attach_artifact_adapter=prepared_artifact.attach_artifact_adapter,
        )
        _finalize_post_eval_artifact(
            output_dir=output_dir,
            prepared_artifact=prepared_artifact,
        )
        return artifacts

    artifacts = run_default_attached_evaluation(
        task_name=post_eval_request.task_name,
        experiment_name=post_eval_request.experiment_name,
        experiment_output_dir=post_eval_request.output_dir,
        artifact_dir=post_eval_request.artifact_dir,
        config_root=config_root,
        to_absolute_path_fn=to_absolute_path,
        data_name=post_eval_request.data_name,
        resume=post_eval_request.resume,
        prompt_name=post_eval_request.prompt_name,
        log_name=post_eval_request.log_name,
        backend_name=post_eval_request.backend_name,
        model_name=post_eval_request.model_name,
        backend_model_name_or_path=prepared_artifact.backend_model_name_or_path,
        attach_artifact_adapter=prepared_artifact.attach_artifact_adapter,
    )
    _finalize_post_eval_artifact(
        output_dir=output_dir,
        prepared_artifact=prepared_artifact,
    )
    return artifacts


def _finalize_post_eval_artifact(
    *,
    output_dir: Path,
    prepared_artifact: SftPreparedPostEvalArtifact,
) -> None:
    """post-eval 後に一時 artifact の metadata 退避と削除を行う。"""

    preserve_sft_post_eval_artifact_metadata(
        prepared_artifact=prepared_artifact,
        eval_output_dir=output_dir / "eval",
    )
    cleanup_sft_post_eval_artifact(prepared_artifact)


def _materialize_current_val_post_eval_inputs(
    *,
    output_dir: Path,
    eval_dataset: Dataset | dict[str, Dataset] | None,
) -> list[ResolvedEvalDataset]:
    """学習時の current val から attached eval 用 JSONL を生成する。"""

    if eval_dataset is None:
        raise ValueError("current val を使った post-eval には eval_dataset が必要です。")

    eval_input_dir = output_dir / "eval_inputs" / "current_val"
    eval_input_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in eval_input_dir.glob("*.jsonl"):
        stale_path.unlink()

    if isinstance(eval_dataset, dict):
        dataset_items = list(eval_dataset.items())
    else:
        dataset_items = [("current_val", eval_dataset)]

    resolved_datasets: list[ResolvedEvalDataset] = []
    for dataset_name, split_dataset in dataset_items:
        records = [_build_post_eval_problem_record(record) for record in split_dataset]
        output_path = eval_input_dir / f"{dataset_name}.jsonl"
        output_path.write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
            encoding="utf-8",
        )
        resolved_datasets.append(
            ResolvedEvalDataset(
                name=str(dataset_name),
                problem_path=output_path,
            )
        )
    return resolved_datasets


def _build_post_eval_problem_record(record: dict[str, object]) -> dict[str, str]:
    """SFT eval record から attached eval 用の `id/prompt/answer` を復元する。"""

    record_id = str(record.get("id", "") or "").strip()
    if not record_id:
        raise ValueError("post-eval 用 record の id が空です。")

    if "messages" in record and record["messages"] is not None:
        messages = record["messages"]
        prompt = _extract_post_eval_prompt_from_messages(messages, record_id=record_id, field_name="messages")
        answer = _extract_post_eval_answer_from_messages(messages, record_id=record_id, field_name="messages")
    elif "prompt" in record and "completion" in record:
        prompt = _extract_post_eval_prompt_value(record["prompt"], record_id=record_id)
        answer = _extract_post_eval_answer_value(record["completion"], record_id=record_id)
    else:
        raise ValueError(f"id={record_id} の record から post-eval 用 prompt/answer を復元できません。")

    if not answer:
        raise ValueError(f"id={record_id} の post-eval answer を復元できません。")
    return {
        "id": record_id,
        "prompt": prompt,
        "answer": answer,
    }


def _extract_post_eval_prompt_value(raw_prompt: object, *, record_id: str) -> str:
    """prompt field から評価用 prompt 文字列を取り出す。"""

    if isinstance(raw_prompt, list):
        return _extract_post_eval_prompt_from_messages(raw_prompt, record_id=record_id, field_name="prompt")

    prompt = str(raw_prompt).strip()
    if not prompt:
        raise ValueError(f"id={record_id} の prompt が空です。")
    return prompt


def _extract_post_eval_answer_value(raw_completion: object, *, record_id: str) -> str | None:
    """completion field から評価用正解 answer を取り出す。"""

    if isinstance(raw_completion, list):
        return _extract_post_eval_answer_from_messages(
            raw_completion,
            record_id=record_id,
            field_name="completion",
        )

    completion_text = str(raw_completion).strip()
    if not completion_text:
        return None
    extracted_answer = extract_final_answer(completion_text)
    if extracted_answer == "NOT_FOUND":
        return None
    return extracted_answer


def _extract_post_eval_prompt_from_messages(
    messages: object,
    *,
    record_id: str,
    field_name: str,
) -> str:
    """message list から user prompt を取り出す。"""

    if not isinstance(messages, list):
        raise ValueError(f"id={record_id} の {field_name} は message list である必要があります。")

    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "")).strip() != "user":
            continue
        content = str(message.get("content", "") or "").strip()
        if content:
            return content
    raise ValueError(f"id={record_id} の {field_name} から user prompt を取り出せません。")


def _extract_post_eval_answer_from_messages(
    messages: object,
    *,
    record_id: str,
    field_name: str,
) -> str | None:
    """message list から assistant の最終 answer を取り出す。"""

    if not isinstance(messages, list):
        raise ValueError(f"id={record_id} の {field_name} は message list である必要があります。")

    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "")).strip() != "assistant":
            continue
        content = str(message.get("content", "") or "").strip()
        if content:
            extracted_answer = extract_final_answer(content)
            if extracted_answer == "NOT_FOUND":
                return None
            return extracted_answer
    return None


def _print_run_artifacts(
    *,
    output_dir: Path,
    checkpoint_dir: Path,
    adapter_dir: Path,
    resolved_config_path: Path,
    metadata_path: Path,
    resume_checkpoint: Path | None,
    post_eval_artifacts: list[tuple[str, dict[str, Path]]],
) -> None:
    """主要な成果物パスを標準出力へ表示する。"""

    print(f"output_dir: {output_dir}")
    print(f"checkpoint_dir: {checkpoint_dir}")
    print(f"adapter_dir: {adapter_dir}")
    print(f"resolved_config: {resolved_config_path}")
    print(f"metadata: {metadata_path}")
    if resume_checkpoint is not None:
        print(f"resumed_from: {resume_checkpoint}")
    for dataset_name, artifact_paths in post_eval_artifacts:
        if len(post_eval_artifacts) > 1:
            print(f"[post_eval:{dataset_name}]")
        print(f"post_eval_results: {artifact_paths['results']}")
        print(f"post_eval_summary: {artifact_paths['summary']}")
        print(f"post_eval_metadata: {artifact_paths['metadata']}")


def _format_unsloth_sft_example(example: dict[str, object], tokenizer) -> list[str]:
    """Unsloth SFTTrainer 用に 1 record を学習文字列へ整形する。"""

    if "messages" in example and isinstance(example["messages"], list) and example["messages"]:
        first_message = example["messages"][0]
        if isinstance(first_message, list):
            return [
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                for messages in example["messages"]
            ]

    if "text" in example and example["text"] is not None:
        text_value = example["text"]
        if isinstance(text_value, list):
            return [str(value) for value in text_value]
        return [str(text_value)]

    if "messages" in example and example["messages"] is not None:
        messages = example["messages"]
    elif "prompt" in example and "completion" in example:
        prompt = example["prompt"]
        completion = example["completion"]
        if isinstance(prompt, list) and isinstance(completion, list):
            messages = [*prompt, *completion]
        elif isinstance(prompt, list):
            messages = [*prompt, {"role": "assistant", "content": str(completion)}]
        elif isinstance(completion, list):
            messages = [{"role": "user", "content": str(prompt)}, *completion]
        else:
            messages = [
                {"role": "user", "content": str(prompt)},
                {"role": "assistant", "content": str(completion)},
            ]
    else:
        raise ValueError(f"Unsloth 用の整形に未対応の record schema です: columns={sorted(example.keys())}")

    return [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)]


def _build_sft_trainer_kwargs(
    *,
    model_config: SftModelConfig,
    trainer_config: SftTrainerConfig,
    tokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset | dict[str, Dataset] | None,
    peft_config,
    trainer_callbacks: list[object],
) -> dict[str, object]:
    """backend 差分を吸収して SFTTrainer の kwargs を組み立てる。"""

    trainer_kwargs: dict[str, object] = {
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
        "peft_config": peft_config,
        "callbacks": trainer_callbacks,
    }
    if model_config.backend == "unsloth":
        trainer_kwargs["formatting_func"] = lambda example: _format_unsloth_sft_example(example, tokenizer)
    compute_loss_func = build_sft_compute_loss_func(trainer_config)
    if compute_loss_func is not None:
        trainer_kwargs["compute_loss_func"] = compute_loss_func
    return trainer_kwargs


def _normalize_linear_ce_loss_for_gradient_accumulation(trainer, loss, num_items_in_batch):
    """Trainer 側で GA 正規化されない linear_ce loss だけを現在の GA step 数で割る。"""

    trainer_will_normalize = (
        (not bool(getattr(trainer, "model_accepts_loss_kwargs", False)) or num_items_in_batch is None)
        and getattr(trainer, "compute_loss_func", None) is None
    )
    if trainer_will_normalize:
        return loss

    current_gradient_accumulation_steps = getattr(trainer, "current_gradient_accumulation_steps", None)
    if current_gradient_accumulation_steps is None:
        args = getattr(trainer, "args", None)
        current_gradient_accumulation_steps = getattr(args, "gradient_accumulation_steps", 1)

    current_gradient_accumulation_steps = int(current_gradient_accumulation_steps)
    if current_gradient_accumulation_steps <= 1:
        return loss
    return loss / current_gradient_accumulation_steps


def _build_sft_trainer_class(trainer_config: SftTrainerConfig):
    """loss_mode に応じて SFTTrainer class を選択する。"""

    from trl import SFTTrainer

    loss_mode = str(trainer_config.loss_mode).strip().lower()
    base_trainer_class = SFTTrainer

    if loss_mode == "linear_ce":

        class LinearCeSFTTrainer(SFTTrainer):
            """remote causal LM の full logits forward を避ける SFTTrainer。"""

            def __init__(
                self,
                *args,
                linear_ce_chunk_size: int,
                linear_ce_checkpoint_chunks: bool,
                token_weighting: str,
                infosft_p_bar: float,
                infosft_eps: float,
                trace_marker_default_weight: float,
                trace_marker_weight: float,
                trace_marker_targets: list[str],
                d0_branch_default_weight: float,
                d0_branch_weight: float,
                **kwargs,
            ) -> None:
                super().__init__(*args, **kwargs)
                self.linear_ce_chunk_size = int(linear_ce_chunk_size)
                self.linear_ce_checkpoint_chunks = bool(linear_ce_checkpoint_chunks)
                self.token_weighting = str(token_weighting)
                self.infosft_p_bar = float(infosft_p_bar)
                self.infosft_eps = float(infosft_eps)
                self.trace_marker_default_weight = float(trace_marker_default_weight)
                self.trace_marker_weight = float(trace_marker_weight)
                self.trace_marker_targets = list(trace_marker_targets)
                self.d0_branch_default_weight = float(d0_branch_default_weight)
                self.d0_branch_weight = float(d0_branch_weight)

            def compute_loss(
                self,
                model,
                inputs,
                return_outputs: bool = False,
                num_items_in_batch=None,
            ):
                _ = num_items_in_batch
                loss = compute_model_linear_causal_lm_loss(
                    model,
                    inputs,
                    chunk_size=self.linear_ce_chunk_size,
                    checkpoint_chunks=self.linear_ce_checkpoint_chunks,
                    token_weighting=self.token_weighting,
                    infosft_p_bar=self.infosft_p_bar,
                    infosft_eps=self.infosft_eps,
                    tokenizer=getattr(self, "processing_class", None),
                    trace_marker_default_weight=self.trace_marker_default_weight,
                    trace_marker_weight=self.trace_marker_weight,
                    trace_marker_targets=self.trace_marker_targets,
                    d0_branch_default_weight=self.d0_branch_default_weight,
                    d0_branch_weight=self.d0_branch_weight,
                )
                loss = _normalize_linear_ce_loss_for_gradient_accumulation(self, loss, num_items_in_batch)
                if return_outputs:
                    return loss, {"loss": loss}
                return loss

        base_trainer_class = LinearCeSFTTrainer

    class ResumeVerifiedSFTTrainer(base_trainer_class):
        """checkpoint resume 後に adapter 復元を検証する SFTTrainer。"""

        def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None):
            result = super()._load_from_checkpoint(resume_from_checkpoint, model=model)
            resume_model = model if model is not None else self.model
            if bool(trainer_config.resume_force_load_adapter_checkpoint):
                load_resume_adapter_checkpoint(
                    resume_model,
                    checkpoint_dir=Path(resume_from_checkpoint),
                )
                print(f"resume_adapter_force_loaded: {resume_from_checkpoint}")
            if bool(trainer_config.resume_verify_adapter_checkpoint):
                verify_resume_adapter_checkpoint(
                    resume_model,
                    checkpoint_dir=Path(resume_from_checkpoint),
                    max_tensors=trainer_config.resume_verify_adapter_max_tensors,
                )
                print(f"resume_adapter_verified: {resume_from_checkpoint}")
            return result

    return ResumeVerifiedSFTTrainer


def _maybe_enable_train_on_responses_only(
    *,
    trainer,
    model_config: SftModelConfig,
    trainer_config: SftTrainerConfig,
):
    """Unsloth backend だけ response-only loss を有効化する。"""

    if model_config.backend != "unsloth":
        return trainer
    if not trainer_config.train_on_responses_only:
        return trainer

    from unsloth.chat_templates import train_on_responses_only

    return train_on_responses_only(
        trainer,
        instruction_part=trainer_config.instruction_part,
        response_part=trainer_config.response_part,
        num_proc=trainer_config.dataset_num_proc,
    )


def _run_training_main(cfg: DictConfig) -> int:
    """Hydra config から LoRA SFT を実行する。"""

    (
        data_config,
        eval_config,
        model_config,
        lora_config,
        trainer_config,
        wandb_config,
        experiment_config,
    ) = _instantiate_sft_configs(cfg)

    output_dir, resolved_config_path = _prepare_output_dir(cfg, experiment_config)
    checkpoint_dir = resolve_sft_checkpoint_dir(output_dir)
    adapter_dir = resolve_sft_adapter_dir(output_dir)
    data_files = _resolve_data_paths(data_config)
    train_dataset, eval_dataset = load_sft_datasets(
        data_config,
        resolved_data_files=data_files,
    )

    model, tokenizer, peft_config, model_type = load_model_and_tokenizer(
        model_config=model_config,
        lora_config=lora_config,
        max_length=trainer_config.max_length,
        seed=trainer_config.seed,
        gradient_checkpointing=trainer_config.gradient_checkpointing,
        gradient_checkpointing_mode=trainer_config.gradient_checkpointing_mode,
    )

    trainer_args = build_trainer_arguments(
        trainer_config=trainer_config,
        experiment_config=experiment_config,
        has_eval_dataset=eval_dataset is not None,
    )

    resume_checkpoint = _resolve_resume_checkpoint_path(
        trainer_config,
        output_dir=output_dir,
    )

    wandb_run_id = resolve_wandb_run_id(
        output_dir=output_dir,
        resume_checkpoint=resume_checkpoint,
        run_id_file=wandb_config.run_id_file,
    )

    os.environ.update(
        build_wandb_env(
            output_dir=output_dir,
            config=wandb_config,
            experiment_name=experiment_config.name,
            run_name=experiment_config.run_name or experiment_config.name,
            run_id=wandb_run_id,
            resume="allow",
        )
    )

    trainer_callbacks = build_trainer_callbacks(
        trainer_config=trainer_config,
        eval_dataset=eval_dataset,
        output_dir=output_dir,
    )
    trainer_kwargs = _build_sft_trainer_kwargs(
        model_config=model_config,
        trainer_config=trainer_config,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        trainer_callbacks=trainer_callbacks,
    )
    trainer_class = _build_sft_trainer_class(trainer_config)
    if str(trainer_config.loss_mode).strip().lower() == "linear_ce":
        trainer_kwargs["linear_ce_chunk_size"] = int(trainer_config.loss_chunk_size)
        trainer_kwargs["linear_ce_checkpoint_chunks"] = bool(trainer_config.loss_checkpoint_chunks)
        trainer_kwargs["token_weighting"] = str(trainer_config.token_weighting)
        trainer_kwargs["infosft_p_bar"] = float(trainer_config.infosft_p_bar)
        trainer_kwargs["infosft_eps"] = float(trainer_config.infosft_eps)
        trainer_kwargs["trace_marker_default_weight"] = float(trainer_config.trace_marker_default_weight)
        trainer_kwargs["trace_marker_weight"] = float(trainer_config.trace_marker_weight)
        trainer_kwargs["trace_marker_targets"] = list(trainer_config.trace_marker_targets)
        trainer_kwargs["d0_branch_default_weight"] = float(trainer_config.d0_branch_default_weight)
        trainer_kwargs["d0_branch_weight"] = float(trainer_config.d0_branch_weight)
    trainer = trainer_class(
        model=model,
        args=trainer_args,
        **trainer_kwargs,
    )
    trainer = _maybe_enable_train_on_responses_only(
        trainer=trainer,
        model_config=model_config,
        trainer_config=trainer_config,
    )

    train_result = trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint is not None else None
    )
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    _write_trainer_state(output_dir, trainer=trainer)

    metrics = dict(train_result.metrics)
    metrics["train_examples"] = len(train_dataset)
    metrics["eval_examples"] = count_sft_examples(eval_dataset)
    peak_reserved_memory_mb = _collect_peak_reserved_memory_mb()
    if peak_reserved_memory_mb is not None:
        metrics["peak_reserved_memory_mb"] = peak_reserved_memory_mb
    trainer.log_metrics("train", metrics)
    _write_train_metrics(output_dir, metrics)

    metadata = _build_run_metadata(
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        adapter_dir=adapter_dir,
        model_config=model_config,
        model_type=model_type,
        wandb_config=wandb_config,
        wandb_run_id=wandb_run_id,
        data_files=data_files,
        train_examples=len(train_dataset),
        eval_examples=count_sft_examples(eval_dataset),
        eval_examples_by_dataset=build_sft_dataset_sizes(eval_dataset),
        resume_checkpoint=resume_checkpoint,
        eval_config=eval_config,
    )
    post_eval_gpu_memory_snapshots: list[dict[str, object]] = []
    if eval_config.enabled:
        metadata["post_eval"]["gpu_memory_snapshots"] = post_eval_gpu_memory_snapshots
    metadata_path = _write_run_metadata(output_dir, metadata)

    if eval_config.enabled:
        _record_gpu_memory_snapshot(
            "before_release",
            snapshots=post_eval_gpu_memory_snapshots,
        )
        trainer, model, tokenizer = _release_training_resources_for_post_eval(
            trainer=trainer,
            model=model,
            tokenizer=tokenizer,
            stage_callback=lambda stage: _record_gpu_memory_snapshot(
                stage,
                snapshots=post_eval_gpu_memory_snapshots,
            ),
        )
        _record_gpu_memory_snapshot(
            "before_attached_eval",
            snapshots=post_eval_gpu_memory_snapshots,
        )
        metadata_path = _write_run_metadata(output_dir, metadata)

    post_eval_artifacts = _run_post_eval_if_enabled(
        experiment_config=experiment_config,
        output_dir=output_dir,
        artifact_dir=adapter_dir,
        eval_config=eval_config,
        eval_dataset=eval_dataset,
    )
    if post_eval_artifacts:
        metadata["post_eval"]["artifacts"] = [
            {
                "dataset_name": dataset_name,
                "results": str(artifact_paths["results"]),
                "summary": str(artifact_paths["summary"]),
                "metadata": str(artifact_paths["metadata"]),
            }
            for dataset_name, artifact_paths in post_eval_artifacts
        ]
    metadata_path = _write_run_metadata(output_dir, metadata)

    _print_run_artifacts(
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        adapter_dir=adapter_dir,
        resolved_config_path=resolved_config_path,
        metadata_path=metadata_path,
        resume_checkpoint=resume_checkpoint,
        post_eval_artifacts=post_eval_artifacts,
    )
    return 0


def _main_impl(cfg: DictConfig) -> int:
    """post-eval 有効時は detached eval wrapper へ委譲する。"""

    eval_node = cfg.get("eval")
    eval_enabled = bool(eval_node.get("enabled", False)) if eval_node is not None else False
    if eval_enabled and os.environ.get(DETACHED_EVAL_CHILD_ENV_VAR) != "1":
        return run_train_sft_detached(
            list(sys.argv[1:]),
            python_executable=sys.executable,
            train_script_path=Path(__file__).resolve(),
            child_env_var=DETACHED_EVAL_CHILD_ENV_VAR,
            cfg=cfg,
        )
    return _run_training_main(cfg)


@hydra.main(version_base=None, config_path="../configs/sft", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra config から LoRA SFT を実行する。"""

    raise SystemExit(_main_impl(cfg))


if __name__ == "__main__":
    main()
