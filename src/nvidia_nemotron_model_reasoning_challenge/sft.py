from __future__ import annotations

import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from datasets import Dataset

if TYPE_CHECKING:
    from transformers import TrainerCallback

DEFAULT_SFT_OUTPUT_ROOT = Path("outputs/sft")
DEFAULT_SFT_RUN_NAME_PREFIX = "sft"
DEFAULT_SFT_BEST_MODEL_METRIC = "weighted_loss"
DEFAULT_SFT_CHECKPOINT_DIRNAME = "checkpoints"
DEFAULT_SFT_ADAPTER_DIRNAME = "adapter"
DEFAULT_PEFT_ADAPTER_CONFIG_FILENAME = "adapter_config.json"

SUPPORTED_SFT_FILE_SUFFIXES = (".jsonl", ".csv")
SFT_ID_COLUMN = "id"
SFT_SOURCE_ID_COLUMN = "source_id"
SFT_SAMPLE_ID_COLUMN = "sample_id"
SFT_MESSAGES_COLUMN = "messages"
SFT_TEXT_COLUMN = "text"
SFT_PROMPT_COLUMN = "prompt"
SFT_COMPLETION_COLUMN = "completion"
SFT_QUESTION_COLUMN = "question"
SFT_REASONING_COLUMN = "reasoning"
SFT_ANSWER_COLUMN = "answer"
SFT_TRACE_STEP_RULE_PATTERN = re.compile(r"^\s*Step\d+:\s+(?P<step_marker>\S+\s+\S+)\s*$")
SFT_TRACE_KEEP_MARKER_PATTERN = re.compile(r"^\s*(?P<marker>\S+)keep\s*$")
SFT_D0_BRANCH_HEADER_PATTERN = re.compile(r"^\s*D0\s+eq\S+\s+branches\s+\d+(?:\s+first\s+\d+)?\s*$")
SFT_D0_BRANCH_INDEX_PATTERN = re.compile(r"^\s*idx\s+rule\s+\S+\s+\S+\s*$")
SFT_D0_BRANCH_ROW_PATTERN = re.compile(
    r"^\s*\d+\s+(?P<rule>\S+)\s+(?P<assignment>\S+)\s+\S+\s*$"
)
SFT_EXPLICIT_SPAN_TOKEN_WEIGHTING_MODES = {"trace_markers", "d0_branch_rule_assignment"}


@dataclass(slots=True)
class SftDataConfig:
    """SFT 用データ整形設定。"""

    train_file: str | None = None
    eval_file: str | None = None
    train_dir: str | None = "data/generated/003_structured_reasoning/train"
    eval_dir: str | None = "data/generated/003_structured_reasoning/val"
    source_dir: str | None = None
    subset_names: list[str] | None = None
    validation_size: float | int | None = None
    shuffle_seed: int = 3407


@dataclass(slots=True)
class SftExperimentConfig:
    """学習 run の出力設定。"""

    name: str = "001_baseline"
    output_dir: str | None = None
    run_name: str | None = None


@dataclass(slots=True)
class SftEvalConfig:
    """SFT 完了後の自動評価設定。"""

    enabled: bool = True
    data_name: str | None = None
    resume: bool = True
    backend_name: str = "vllm"
    model_name: str = "nemotron_30b"
    prompt_name: str = "submission_compatible"
    log_name: str = "default"
    python_executable: str | None = ".venv/bin/python"
    convert_native_adapter_to_remote: bool = False
    converted_adapter_dirname: str = "adapter_remote_converted"
    merge_adapter_for_vllm_eval: bool = False
    merged_model_dirname: str = "merged_for_vllm_eval"
    merged_model_attn_implementation: str = "eager"
    merged_model_max_shard_size: str = "5GB"
    remove_merged_model_after_eval: bool = True


@dataclass(slots=True)
class SftPostEvalRequest:
    """SFT run に紐づく評価要求。"""

    task_name: str
    experiment_name: str
    output_dir: Path
    artifact_dir: Path
    data_name: str | None
    resume: bool
    backend_name: str
    model_name: str
    prompt_name: str
    log_name: str


@dataclass(slots=True)
class SftPreparedPostEvalArtifact:
    """post-eval に渡す adapter/full-model artifact。"""

    artifact_dir: Path
    backend_model_name_or_path: str | None = None
    attach_artifact_adapter: bool = True
    cleanup_dir: Path | None = None
    metadata_path: Path | None = None


@dataclass(slots=True)
class SftResolvedDataFiles:
    """SFT 入力として解決した train/eval の source 一覧。"""

    train_files: list[Path]
    train_dataset_names: list[str] = field(default_factory=list)
    eval_files: list[Path] = field(default_factory=list)
    eval_dataset_names: list[str] = field(default_factory=list)
    source_files: list[Path] = field(default_factory=list)
    source_dataset_names: list[str] = field(default_factory=list)
    train_source_kind: str = "file"
    eval_source_kind: str = "none"
    source_kind: str = "none"


@dataclass(slots=True)
class SftModelConfig:
    """モデル読み込み設定。"""

    model_name_or_path: str = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    tokenizer_name_or_path: str | None = None
    backend: str = "trl"
    trust_remote_code: bool = True
    torch_dtype: str | None = "bfloat16"
    attn_implementation: str | None = None
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    low_cpu_mem_usage: bool = True
    device_map: str | None = None
    use_fast_tokenizer: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    unsloth_force_compile: bool = False
    remote_moe_fastpath: str | None = None
    remote_moe_fastpath_validate: bool = False


@dataclass(slots=True)
class SftLoraConfig:
    """LoRA adapter 設定。"""

    r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj",
            "out_proj",
        ]
    )
    modules_to_save: list[str] | None = None
    target_parameters: list[str] | None = None
    use_rslora: bool = False
    trainable_dtype: str | None = None


@dataclass(slots=True)
class SftTrainerConfig:
    """TRL SFTTrainer に渡す学習設定。"""

    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 2.0
    max_steps: int = -1
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    lr_scheduler_kwargs: dict[str, Any] | None = None
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_grad_norm: float = 0.3
    logging_steps: int | float = 10
    save_steps: float = 0.25
    eval_steps: float = 0.25
    save_only_model: bool = False
    save_total_limit: int = 2
    logging_strategy: str = "steps"
    save_strategy: str = "steps"
    eval_strategy: str = "steps"
    load_best_model_at_end: bool = True
    metric_for_best_model: str | None = DEFAULT_SFT_BEST_MODEL_METRIC
    greater_is_better: bool = False
    early_stopping_patience: int | None = 2
    early_stopping_threshold: float = 0.0
    gradient_checkpointing: bool = True
    gradient_checkpointing_mode: str = "unsloth"
    gradient_checkpointing_kwargs: dict[str, Any] = field(default_factory=lambda: {"use_reentrant": False})
    bf16: bool = True
    fp16: bool = False
    torch_empty_cache_steps: int | None = None
    torch_compile: bool = False
    torch_compile_backend: str | None = None
    torch_compile_mode: str | None = None
    max_length: int = 8192
    packing: bool = False
    train_on_responses_only: bool = True
    instruction_part: str = "<|im_start|>user\n"
    response_part: str = "<|im_start|>assistant\n"
    dataset_num_proc: int | None = 4
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    seed: int = 3407
    optim: str = "adamw_bnb_8bit"
    loss_mode: str = "model"
    loss_chunk_size: int = 512
    loss_checkpoint_chunks: bool = True
    token_weighting: str = "none"
    infosft_p_bar: float = 0.93
    infosft_eps: float = 1.0e-6
    trace_marker_default_weight: float = 1.0
    trace_marker_weight: float = 3.0
    trace_marker_targets: list[str] = field(default_factory=lambda: ["step", "keep"])
    d0_branch_default_weight: float = 1.0
    d0_branch_weight: float = 3.0
    prediction_loss_only: bool = True
    report_to: list[str] = field(default_factory=list)
    resume_from_checkpoint: str | None = None
    auto_resume_from_checkpoint: bool = True
    resume_force_load_adapter_checkpoint: bool = True
    resume_verify_adapter_checkpoint: bool = True
    resume_verify_adapter_max_tensors: int = 256
    step_telemetry_enabled: bool = False
    step_telemetry_interval: int = 1
    step_telemetry_nvidia_smi: bool = True
    step_telemetry_reset_peak_memory: bool = False
    step_telemetry_moe_routing: bool = False
    step_empty_cache_enabled: bool = False
    step_empty_cache_interval: int = 0
    step_empty_cache_offset: int = 0


@dataclass(slots=True)
class SftWandbConfig:
    """Weights & Biases 設定。"""

    project: str = "nvidia-nemotron-model-reasoning-challenge"
    entity: str | None = None
    group: str | None = "sft"
    job_type: str = "train"
    tags: list[str] = field(default_factory=lambda: ["sft", "lora"])
    mode: str | None = None
    run_id_file: str = "wandb_run_id.txt"


def resolve_sft_output_dir(*, experiment_name: str, output_dir: str | None) -> str:
    """experiment 名から既定の出力先を解決する。"""

    stripped_output_dir = (output_dir or "").strip()
    if stripped_output_dir:
        return stripped_output_dir
    return str(DEFAULT_SFT_OUTPUT_ROOT / experiment_name)


def resolve_sft_run_name(*, experiment_name: str, run_name: str | None) -> str:
    """experiment 名から既定の run 名を解決する。"""

    stripped_run_name = (run_name or "").strip()
    if stripped_run_name:
        return stripped_run_name
    return f"{DEFAULT_SFT_RUN_NAME_PREFIX}_{experiment_name}"


def resolve_sft_checkpoint_dir(output_dir: Path) -> Path:
    """実験 root 配下の checkpoint 保存先を返す。"""

    return output_dir / DEFAULT_SFT_CHECKPOINT_DIRNAME


def resolve_sft_adapter_dir(output_dir: Path) -> Path:
    """最終 LoRA adapter と tokenizer の保存先を返す。"""

    return output_dir / DEFAULT_SFT_ADAPTER_DIRNAME


def normalize_sft_experiment_config(config: SftExperimentConfig) -> SftExperimentConfig:
    """省略可能な experiment 設定を実行時の具体値へ正規化する。"""

    experiment_name = config.name.strip()
    if not experiment_name:
        raise ValueError("experiment.name は空にできません。")

    config.name = experiment_name
    config.output_dir = resolve_sft_output_dir(
        experiment_name=experiment_name,
        output_dir=config.output_dir,
    )
    config.run_name = resolve_sft_run_name(
        experiment_name=experiment_name,
        run_name=config.run_name,
    )
    return config


def build_sft_post_eval_request(
    *,
    experiment_name: str,
    output_dir: Path,
    artifact_dir: Path,
    config: SftEvalConfig,
) -> SftPostEvalRequest | None:
    """SFT 後の自動評価要求を構築する。"""

    if not config.enabled:
        return None
    return SftPostEvalRequest(
        task_name="sft",
        experiment_name=experiment_name,
        output_dir=output_dir,
        artifact_dir=artifact_dir,
        data_name=config.data_name,
        resume=config.resume,
        backend_name=config.backend_name,
        model_name=config.model_name,
        prompt_name=config.prompt_name,
        log_name=config.log_name,
    )


def prepare_sft_post_eval_artifact(
    *,
    eval_config: SftEvalConfig,
    output_dir: Path,
    adapter_dir: Path,
    eval_config_root: Path,
) -> SftPreparedPostEvalArtifact:
    """post-eval 用に adapter または merged full model を用意する。"""

    if bool(eval_config.merge_adapter_for_vllm_eval) and bool(eval_config.convert_native_adapter_to_remote):
        raise ValueError("eval.merge_adapter_for_vllm_eval と eval.convert_native_adapter_to_remote は併用できません。")

    if bool(eval_config.merge_adapter_for_vllm_eval):
        if not is_eval_backend_vllm(config_root=eval_config_root, backend_name=eval_config.backend_name):
            raise ValueError(
                "eval.merge_adapter_for_vllm_eval=true は VllmBackendConfig の backend_name のときだけ使えます。"
            )
        merged_dirname = str(eval_config.merged_model_dirname or "").strip()
        if not merged_dirname:
            raise ValueError("eval.merged_model_dirname は空にできません。")
        merged_model_dir = output_dir / merged_dirname
        base_model_name_or_path = resolve_eval_model_name_or_path(
            config_root=eval_config_root,
            model_name=eval_config.model_name,
        )
        merge_peft_adapter_for_vllm_eval(
            base_model_name_or_path=base_model_name_or_path,
            adapter_dir=adapter_dir,
            output_dir=merged_model_dir,
            tokenizer_name_or_path=str(adapter_dir),
            attn_implementation=str(eval_config.merged_model_attn_implementation or "eager"),
            max_shard_size=str(eval_config.merged_model_max_shard_size or "5GB"),
            force=True,
        )
        return SftPreparedPostEvalArtifact(
            artifact_dir=merged_model_dir,
            backend_model_name_or_path=str(merged_model_dir),
            attach_artifact_adapter=False,
            cleanup_dir=merged_model_dir if bool(eval_config.remove_merged_model_after_eval) else None,
            metadata_path=merged_model_dir / "merge_metadata.json",
        )

    if not bool(eval_config.convert_native_adapter_to_remote):
        return SftPreparedPostEvalArtifact(artifact_dir=adapter_dir)

    converted_dirname = str(eval_config.converted_adapter_dirname or "").strip()
    if not converted_dirname:
        raise ValueError("eval.converted_adapter_dirname は空にできません。")
    converted_dir = output_dir / converted_dirname
    from nvidia_nemotron_model_reasoning_challenge.lora_conversion import (
        convert_native_nemotron_lora_adapter_to_remote,
    )

    result = convert_native_nemotron_lora_adapter_to_remote(
        input_dir=adapter_dir,
        output_dir=converted_dir,
        force=True,
    )
    print(
        "[post_eval_adapter_conversion] "
        f"{result.input_dir} -> {result.output_dir} "
        f"({result.input_tensors} tensors -> {result.output_tensors} tensors)"
    )
    return SftPreparedPostEvalArtifact(artifact_dir=result.output_dir)


def resolve_eval_model_name_or_path(*, config_root: Path, model_name: str) -> str:
    """eval model config から model_name_or_path を読む。"""

    from omegaconf import OmegaConf

    config_path = config_root / "model" / f"{model_name}.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"eval model config が存在しません: {config_path}")
    model_config = OmegaConf.load(config_path)
    model_name_or_path = str(model_config.get("model_name_or_path", "") or "").strip()
    if not model_name_or_path:
        raise ValueError(f"eval model config に model_name_or_path がありません: {config_path}")
    return model_name_or_path


def is_eval_backend_vllm(*, config_root: Path, backend_name: str) -> bool:
    """eval backend config が vLLM backend かを判定する。"""

    from omegaconf import OmegaConf

    backend_config_path = config_root / "backend" / f"{backend_name}.yaml"
    if not backend_config_path.is_file():
        raise FileNotFoundError(f"eval backend config が存在しません: {backend_config_path}")
    backend_config = OmegaConf.load(backend_config_path)
    target = str(backend_config.get("_target_", "") or "")
    kind = str(backend_config.get("kind", "") or "")
    return target.endswith(".VllmBackendConfig") or kind == "vllm"


def preserve_sft_post_eval_artifact_metadata(
    *,
    prepared_artifact: SftPreparedPostEvalArtifact,
    eval_output_dir: Path,
) -> Path | None:
    """一時 merged model の metadata を eval 出力下に退避する。"""

    if prepared_artifact.metadata_path is None or not prepared_artifact.metadata_path.is_file():
        return None
    import shutil

    eval_output_dir.mkdir(parents=True, exist_ok=True)
    destination = eval_output_dir / "merged_model_metadata.json"
    shutil.copy2(prepared_artifact.metadata_path, destination)
    return destination


def cleanup_sft_post_eval_artifact(prepared_artifact: SftPreparedPostEvalArtifact) -> None:
    """post-eval 後に不要な一時 artifact を削除する。"""

    if prepared_artifact.cleanup_dir is None:
        return
    import shutil

    shutil.rmtree(prepared_artifact.cleanup_dir, ignore_errors=True)


def build_sft_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """学習用 DataFrame を text / messages / prompt-completion 形式へ変換する。"""

    normalized = _normalize_sft_frame_columns(frame)
    record_mode = _detect_sft_record_mode(normalized)

    records: list[dict[str, Any]] = []
    for row in normalized.itertuples(index=False):
        row_dict = row._asdict()
        record_id = _resolve_sft_record_id(row_dict)

        if not record_id:
            raise ValueError("空の id は許可されません。")

        if record_mode == "text":
            text = str(row_dict[SFT_TEXT_COLUMN]).strip()
            if not text:
                raise ValueError(f"id={record_id} の text が空です。")
            records.append({"id": record_id, "text": text})
            continue

        if record_mode == "messages":
            messages = _normalize_sft_messages_value(
                row_dict[SFT_MESSAGES_COLUMN],
                field_name=SFT_MESSAGES_COLUMN,
                record_id=record_id,
            )
            if not messages:
                raise ValueError(f"id={record_id} の messages が空です。")
            records.append({"id": record_id, "messages": messages})
            continue

        if record_mode == "prompt_completion":
            prompt = _normalize_sft_prompt_completion_value(
                row_dict[SFT_PROMPT_COLUMN],
                field_name=SFT_PROMPT_COLUMN,
                record_id=record_id,
            )
            completion = _normalize_sft_prompt_completion_value(
                row_dict[SFT_COMPLETION_COLUMN],
                field_name=SFT_COMPLETION_COLUMN,
                record_id=record_id,
            )
        else:
            prompt = str(row_dict[SFT_QUESTION_COLUMN]).strip()
            reasoning = str(row_dict[SFT_REASONING_COLUMN]).strip()
            answer = str(row_dict[SFT_ANSWER_COLUMN]).strip()
            completion_parts = [part for part in (reasoning, answer) if part]
            completion = "\n\n".join(completion_parts).strip()

        if _is_empty_sft_value(prompt):
            raise ValueError(f"id={record_id} の prompt が空です。")
        if _is_empty_sft_value(completion):
            raise ValueError(f"id={record_id} の completion が空です。")

        records.append({"id": record_id, "prompt": prompt, "completion": completion})
    return records


def split_sft_records(
    records: Sequence[dict[str, Any]],
    *,
    validation_size: float | int | None,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """validation 設定に応じて train/eval を分割する。"""

    copied_records = [dict(record) for record in records]
    if validation_size is None:
        return copied_records, []
    if isinstance(validation_size, (int, float)) and validation_size <= 0:
        return copied_records, []
    if len(copied_records) < 2:
        return copied_records, []

    eval_count: int
    if isinstance(validation_size, float):
        if validation_size >= 1:
            raise ValueError("validation_size を float で指定する場合は 0 より大きく 1 未満にしてください。")
        eval_count = max(1, int(round(len(copied_records) * validation_size)))
    elif isinstance(validation_size, int):
        eval_count = validation_size
    else:
        raise TypeError(f"未対応の validation_size 型です: {type(validation_size)!r}")

    if eval_count <= 0 or eval_count >= len(copied_records):
        raise ValueError("validation_size により train が空、または eval が全件になるため分割できません。")

    indices = list(range(len(copied_records)))
    random.Random(seed).shuffle(indices)
    eval_index_set = set(indices[:eval_count])

    train_records = [record for index, record in enumerate(copied_records) if index not in eval_index_set]
    eval_records = [record for index, record in enumerate(copied_records) if index in eval_index_set]
    return train_records, eval_records


def read_sft_frame(data_path: Path) -> pd.DataFrame:
    """SFT 用 CSV / JSONL を文字列主体で読み込む。"""

    if data_path.suffix == ".csv":
        return pd.read_csv(data_path, dtype="string").fillna("")
    if data_path.suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with data_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped_line = line.strip()
                if not stripped_line:
                    continue
                records.append(json.loads(stripped_line))
        if not records:
            return pd.DataFrame()
        return pd.json_normalize(records, sep=".").fillna("")
    raise ValueError(f"未対応の SFT データ形式です: {data_path}")


def _normalize_optional_path_string(path_value: str | None) -> str | None:
    """空文字を `None` とみなして path 文字列を正規化する。"""

    if path_value is None:
        return None
    stripped_path = str(path_value).strip()
    return stripped_path or None


def _normalize_subset_names(subset_names: list[str] | None) -> list[str] | None:
    """subset 名一覧を空白除去しつつ検証する。"""

    if subset_names is None:
        return None

    normalized: list[str] = []
    for raw_name in subset_names:
        subset_name = str(raw_name).strip()
        if not subset_name:
            raise ValueError("subset_names に空文字は指定できません。")
        normalized.append(subset_name)

    if len(set(normalized)) != len(normalized):
        raise ValueError(f"subset_names に重複があります: {normalized}")
    return normalized


def _normalize_optional_string_list(values: Sequence[str] | None, *, field_name: str) -> list[str] | None:
    """Hydra 由来の list 設定を plain list に正規化する。"""

    if values is None:
        return None

    normalized: list[str] = []
    for raw_value in values:
        normalized_value = str(raw_value).strip()
        if not normalized_value:
            raise ValueError(f"{field_name} に空文字は指定できません。")
        normalized.append(normalized_value)
    return normalized


def _resolve_sft_path(
    path_value: str,
    *,
    to_absolute_path_fn: Callable[[str], str] | None,
) -> Path:
    """必要なら絶対 path に変換して `Path` にする。"""

    if to_absolute_path_fn is None:
        return Path(path_value)
    return Path(to_absolute_path_fn(path_value))


def _resolve_sft_directory_files(
    *,
    directory: Path,
    subset_names: list[str] | None,
) -> dict[str, Path]:
    """directory 内の SFT データ一覧または指定 subset を解決する。"""

    if not directory.exists():
        raise FileNotFoundError(f"SFT 用ディレクトリが存在しません: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"SFT 用ディレクトリではありません: {directory}")

    if subset_names is None:
        data_paths = sorted(
            path for path in directory.iterdir() if path.is_file() and path.suffix in SUPPORTED_SFT_FILE_SUFFIXES
        )
    else:
        data_paths = []
        for subset_name in subset_names:
            candidate_path = _resolve_subset_data_path(directory=directory, subset_name=subset_name)
            data_paths.append(candidate_path)

    if not data_paths:
        raise FileNotFoundError(f"SFT 用データが見つかりません: {directory}")

    resolved_paths: dict[str, Path] = {}
    for data_path in data_paths:
        dataset_name = data_path.stem
        if dataset_name in resolved_paths:
            raise ValueError(f"同名 dataset が重複しています: {dataset_name}")
        resolved_paths[dataset_name] = data_path
    return resolved_paths


def _resolve_subset_data_path(*, directory: Path, subset_name: str) -> Path:
    """subset 名から JSONL 優先で実ファイルを解決する。"""

    raw_candidate = directory / subset_name
    if raw_candidate.is_file():
        return raw_candidate

    for suffix in SUPPORTED_SFT_FILE_SUFFIXES:
        candidate_path = directory / f"{subset_name}{suffix}"
        if candidate_path.is_file():
            return candidate_path
    raise FileNotFoundError(f"subset に対応するデータが存在しません: {directory / subset_name}")


def resolve_sft_data_files(
    data_config: SftDataConfig,
    *,
    to_absolute_path_fn: Callable[[str], str] | None = None,
) -> SftResolvedDataFiles:
    """SFT data config から実際に使う source files を解決する。"""

    train_file = _normalize_optional_path_string(data_config.train_file)
    eval_file = _normalize_optional_path_string(data_config.eval_file)
    train_dir = _normalize_optional_path_string(data_config.train_dir)
    eval_dir = _normalize_optional_path_string(data_config.eval_dir)
    source_dir = _normalize_optional_path_string(data_config.source_dir)
    subset_names = _normalize_subset_names(data_config.subset_names)

    if train_file is None and train_dir is None:
        raise ValueError("train_file または train_dir のどちらか一方は必須です。")
    if (eval_file is not None or eval_dir is not None) and data_config.validation_size is not None:
        raise ValueError("eval_file または eval_dir を使う場合は validation_size を null にしてください。")

    if train_file is not None:
        resolved_train_files = [_resolve_sft_path(train_file, to_absolute_path_fn=to_absolute_path_fn)]
        train_dataset_names = [resolved_train_files[0].stem]
        train_source_kind = "file"
    else:
        train_file_map = _resolve_sft_directory_files(
            directory=_resolve_sft_path(train_dir, to_absolute_path_fn=to_absolute_path_fn),
            subset_names=subset_names,
        )
        train_dataset_names = list(train_file_map.keys())
        resolved_train_files = list(train_file_map.values())
        train_source_kind = "directory"

    if eval_file is not None:
        resolved_eval_files = [_resolve_sft_path(eval_file, to_absolute_path_fn=to_absolute_path_fn)]
        eval_dataset_names = [resolved_eval_files[0].stem]
        eval_source_kind = "file"
    elif eval_dir is not None:
        eval_file_map = _resolve_sft_directory_files(
            directory=_resolve_sft_path(eval_dir, to_absolute_path_fn=to_absolute_path_fn),
            subset_names=subset_names,
        )
        eval_dataset_names = list(eval_file_map.keys())
        resolved_eval_files = list(eval_file_map.values())
        eval_source_kind = "directory"
    else:
        resolved_eval_files = []
        eval_dataset_names = []
        eval_source_kind = "split"

    if source_dir is None:
        resolved_source_files: list[Path] = []
        source_dataset_names: list[str] = []
        source_kind = "none"
    else:
        requested_source_names = list(dict.fromkeys([*train_dataset_names, *eval_dataset_names]))
        source_file_map = _resolve_sft_directory_files(
            directory=_resolve_sft_path(source_dir, to_absolute_path_fn=to_absolute_path_fn),
            subset_names=requested_source_names,
        )
        source_dataset_names = list(source_file_map.keys())
        resolved_source_files = list(source_file_map.values())
        source_kind = "directory"

    return SftResolvedDataFiles(
        train_files=resolved_train_files,
        train_dataset_names=train_dataset_names,
        eval_files=resolved_eval_files,
        eval_dataset_names=eval_dataset_names,
        source_files=resolved_source_files,
        source_dataset_names=source_dataset_names,
        train_source_kind=train_source_kind,
        eval_source_kind=eval_source_kind,
        source_kind=source_kind,
    )


def shuffle_sft_records(records: Sequence[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    """train 用 record を seed 固定で shuffle する。"""

    shuffled_records = [dict(record) for record in records]
    random.Random(seed).shuffle(shuffled_records)
    return shuffled_records


def _concatenate_sft_frames(data_paths: Sequence[Path]) -> pd.DataFrame:
    """複数 SFT データを 1 つの DataFrame にまとめる。"""

    frames = [read_sft_frame(data_path) for data_path in data_paths]
    return _concatenate_sft_frame_objects(frames)


def _concatenate_sft_frame_objects(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """複数の DataFrame を 1 つにまとめる。"""

    if not frames:
        raise ValueError("train 用データが 1 件もありません。")
    if len(frames) == 1:
        return frames[0].copy()
    return pd.concat(frames, ignore_index=True)


def load_sft_datasets(
    data_config: SftDataConfig,
    *,
    resolved_data_files: SftResolvedDataFiles | None = None,
    to_absolute_path_fn: Callable[[str], str] | None = None,
) -> tuple[Dataset, Dataset | dict[str, Dataset] | None]:
    """設定に基づき train/eval Dataset を構築する。"""

    data_files = resolved_data_files or resolve_sft_data_files(
        data_config,
        to_absolute_path_fn=to_absolute_path_fn,
    )

    source_file_map = {
        dataset_name: data_path
        for dataset_name, data_path in zip(data_files.source_dataset_names, data_files.source_files, strict=True)
    }

    if source_file_map:
        train_frame = _concatenate_sft_frame_objects(
            [
                _select_sft_source_records(
                    selection_frame=read_sft_frame(selection_path),
                    source_frame=read_sft_frame(source_file_map[dataset_name]),
                )
                for dataset_name, selection_path in zip(
                    data_files.train_dataset_names,
                    data_files.train_files,
                    strict=True,
                )
            ]
        )
    else:
        train_frame = _concatenate_sft_frames(data_files.train_files)
    train_records = build_sft_records(train_frame)

    if data_files.eval_source_kind == "file":
        if source_file_map:
            eval_frame = _select_sft_source_records(
                selection_frame=read_sft_frame(data_files.eval_files[0]),
                source_frame=read_sft_frame(source_file_map[data_files.eval_dataset_names[0]]),
            )
        else:
            eval_frame = read_sft_frame(data_files.eval_files[0])
        eval_records = build_sft_records(eval_frame)
        train_records = shuffle_sft_records(train_records, seed=data_config.shuffle_seed)
        eval_dataset: Dataset | dict[str, Dataset] | None = Dataset.from_list(eval_records)
    elif data_files.eval_source_kind == "directory":
        train_records = shuffle_sft_records(train_records, seed=data_config.shuffle_seed)
        if source_file_map:
            eval_dataset = {
                dataset_name: Dataset.from_list(
                    build_sft_records(
                        _select_sft_source_records(
                            selection_frame=read_sft_frame(selection_path),
                            source_frame=read_sft_frame(source_file_map[dataset_name]),
                        ),
                    )
                )
                for dataset_name, selection_path in zip(
                    data_files.eval_dataset_names,
                    data_files.eval_files,
                    strict=True,
                )
            }
        else:
            eval_dataset = {
                dataset_name: Dataset.from_list(build_sft_records(csv_path_frame))
                for dataset_name, csv_path_frame in (
                    (dataset_name, read_sft_frame(csv_path))
                    for dataset_name, csv_path in zip(
                        data_files.eval_dataset_names,
                        data_files.eval_files,
                        strict=True,
                    )
                )
            }
    else:
        train_records, eval_records = split_sft_records(
            train_records,
            validation_size=data_config.validation_size,
            seed=data_config.shuffle_seed,
        )
        train_records = shuffle_sft_records(train_records, seed=data_config.shuffle_seed)
        eval_dataset = Dataset.from_list(eval_records) if eval_records else None

    train_dataset = Dataset.from_list(train_records)
    return train_dataset, eval_dataset


def count_sft_examples(dataset: Dataset | dict[str, Dataset] | None) -> int:
    """Dataset または dataset dict の総件数を返す。"""

    if dataset is None:
        return 0
    if isinstance(dataset, dict):
        return sum(len(split_dataset) for split_dataset in dataset.values())
    return len(dataset)


def build_sft_dataset_sizes(dataset: Dataset | dict[str, Dataset] | None) -> dict[str, int]:
    """Dataset ごとの件数を辞書で返す。"""

    if dataset is None:
        return {}
    if isinstance(dataset, dict):
        return {dataset_name: len(split_dataset) for dataset_name, split_dataset in dataset.items()}
    return {"default": len(dataset)}


def compute_sft_weighted_eval_loss(
    metrics: dict[str, Any],
    *,
    dataset_sizes: dict[str, int],
) -> float | None:
    """eval metrics から ES 用の weighted loss を計算する。"""

    eval_loss = metrics.get("eval_loss")
    if eval_loss is not None:
        return float(eval_loss)

    weighted_loss_sum = 0.0
    total_weight = 0
    for dataset_name, dataset_size in dataset_sizes.items():
        if dataset_size <= 0:
            continue
        metric_key = f"eval_{dataset_name}_loss"
        if metric_key not in metrics:
            continue
        weighted_loss_sum += float(metrics[metric_key]) * dataset_size
        total_weight += dataset_size

    if total_weight == 0:
        return None
    return weighted_loss_sum / total_weight


def _build_weighted_eval_loss_callback(
    *,
    dataset_sizes: dict[str, int],
    metric_name: str = DEFAULT_SFT_BEST_MODEL_METRIC,
) -> "TrainerCallback":
    """`transformers` の eager import を避けつつ weighted loss callback を構築する。"""

    from transformers import TrainerCallback

    class SftWeightedEvalLossCallback(TrainerCallback):
        """split eval loss を 1 本の weighted loss に集約する callback。"""

        def __init__(self) -> None:
            normalized_metric_name = str(metric_name).strip()
            if not normalized_metric_name:
                raise ValueError("weighted eval loss 用の metric 名は空にできません。")

            self.dataset_sizes = {
                str(dataset_name): int(dataset_size) for dataset_name, dataset_size in dataset_sizes.items()
            }
            if normalized_metric_name.startswith("eval_"):
                self.metric_key = normalized_metric_name
            else:
                self.metric_key = f"eval_{normalized_metric_name}"

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            weighted_loss = compute_sft_weighted_eval_loss(
                metrics,
                dataset_sizes=self.dataset_sizes,
            )
            if weighted_loss is not None:
                metrics[self.metric_key] = weighted_loss
            return control

    return SftWeightedEvalLossCallback()


def _build_step_telemetry_callback(
    *,
    output_path: Path,
    interval: int,
    include_nvidia_smi: bool,
    reset_peak_memory: bool,
    include_moe_routing: bool,
) -> "TrainerCallback":
    """optimizer step ごとの軽量 telemetry を CSV に保存する callback を構築する。"""

    from transformers import TrainerCallback

    class SftStepTelemetryCallback(TrainerCallback):
        """step time と GPU メモリ / nvidia-smi の状態を記録する callback。"""

        fieldnames = [
            "global_step",
            "epoch",
            "step_wall_time_s",
            "torch_device_index",
            "torch_memory_allocated_mb",
            "torch_memory_reserved_mb",
            "torch_max_memory_allocated_mb",
            "torch_max_memory_reserved_mb",
            "torch_step_peak_memory_allocated_mb",
            "torch_step_peak_memory_reserved_mb",
            "torch_free_memory_mb",
            "torch_total_memory_mb",
            "moe_route_calls",
            "moe_route_rows_sum",
            "moe_route_rows_max",
            "moe_route_active_experts_min",
            "moe_route_active_experts_max",
            "moe_route_max_expert_count_max",
            "moe_route_zero_experts_max",
            "gpu_power_w",
            "gpu_util_percent",
            "gpu_memory_util_percent",
            "gpu_memory_used_mb",
            "gpu_memory_total_mb",
        ]

        def __init__(self) -> None:
            self.output_path = output_path
            self.interval = max(1, int(interval))
            self.include_nvidia_smi = bool(include_nvidia_smi)
            self.reset_peak_memory = bool(reset_peak_memory)
            self.include_moe_routing = bool(include_moe_routing)
            self.step_started_at: float | None = None
            self.step_profiler_dir: Path | None = None
            self.step_profiler_steps: set[int] = set()
            self.step_profiler_record_shapes = False
            self.step_profiler_with_stack = False
            self.step_profiler_with_modules = False
            self.step_profiler_export_chrome_trace = False
            self.step_profiler_export_memory_timeline = False
            self.step_profiler = None
            self.step_profiler_step: int | None = None

        def on_train_begin(self, args, state, control, **kwargs):
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.output_path.exists():
                with self.output_path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
                    writer.writeheader()
            self._configure_moe_memory_probe()
            self._configure_step_profiler_from_env()
            if self.include_moe_routing:
                self._set_moe_routing_telemetry_enabled(True)
            return control

        def on_step_begin(self, args, state, control, **kwargs):
            self.step_started_at = time.perf_counter()
            step = int(getattr(state, "global_step", 0) or 0) + 1
            self._set_moe_memory_probe_step(step)
            if self.reset_peak_memory:
                self._reset_torch_peak_memory()
            if self.include_moe_routing:
                self._reset_moe_routing_telemetry()
            self._maybe_start_step_profiler(step)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            step = int(getattr(state, "global_step", 0) or 0)
            finished_profiler = self._maybe_stop_step_profiler(step)
            if step <= 0 or step % self.interval != 0:
                self._export_finished_step_profiler(finished_profiler, step)
                return control

            now = time.perf_counter()
            step_wall_time_s = None
            if self.step_started_at is not None:
                step_wall_time_s = round(now - self.step_started_at, 6)

            row: dict[str, object] = {
                "global_step": step,
                "epoch": getattr(state, "epoch", None),
                "step_wall_time_s": step_wall_time_s,
            }
            row.update(self._collect_torch_memory())
            if self.include_moe_routing:
                row.update(self._collect_moe_routing_telemetry())
            if self.include_nvidia_smi:
                row.update(self._collect_nvidia_smi(row.get("torch_device_index")))

            with self.output_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
                writer.writerow({field_name: row.get(field_name) for field_name in self.fieldnames})
            self._export_finished_step_profiler(finished_profiler, step)
            return control

        def on_train_end(self, args, state, control, **kwargs):
            finished_profiler = self._maybe_stop_step_profiler(self.step_profiler_step)
            self._export_finished_step_profiler(finished_profiler, self.step_profiler_step)
            self._set_moe_memory_probe_step(None)
            if self.include_moe_routing:
                self._set_moe_routing_telemetry_enabled(False)
            return control

        def _collect_torch_memory(self) -> dict[str, object]:
            try:
                import torch
            except ImportError:
                return {}

            if not torch.cuda.is_available():
                return {}

            device_index = int(torch.cuda.current_device())
            free_memory_bytes, total_memory_bytes = torch.cuda.mem_get_info(device_index)
            max_allocated_mb = int(round(torch.cuda.max_memory_allocated(device_index) / 1024 / 1024))
            max_reserved_mb = int(round(torch.cuda.max_memory_reserved(device_index) / 1024 / 1024))
            return {
                "torch_device_index": device_index,
                "torch_memory_allocated_mb": int(round(torch.cuda.memory_allocated(device_index) / 1024 / 1024)),
                "torch_memory_reserved_mb": int(round(torch.cuda.memory_reserved(device_index) / 1024 / 1024)),
                "torch_max_memory_allocated_mb": max_allocated_mb,
                "torch_max_memory_reserved_mb": max_reserved_mb,
                "torch_step_peak_memory_allocated_mb": max_allocated_mb if self.reset_peak_memory else None,
                "torch_step_peak_memory_reserved_mb": max_reserved_mb if self.reset_peak_memory else None,
                "torch_free_memory_mb": int(round(int(free_memory_bytes) / 1024 / 1024)),
                "torch_total_memory_mb": int(round(int(total_memory_bytes) / 1024 / 1024)),
            }

        def _reset_torch_peak_memory(self) -> None:
            try:
                import torch
            except ImportError:
                return
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(int(torch.cuda.current_device()))

        def _set_moe_routing_telemetry_enabled(self, enabled: bool) -> None:
            try:
                from nvidia_nemotron_model_reasoning_challenge.remote_moe_fastpath import (
                    set_remote_moe_fastpath_telemetry_enabled,
                )
            except ImportError:
                return
            set_remote_moe_fastpath_telemetry_enabled(enabled)

        def _reset_moe_routing_telemetry(self) -> None:
            try:
                from nvidia_nemotron_model_reasoning_challenge.remote_moe_fastpath import (
                    reset_remote_moe_fastpath_telemetry,
                )
            except ImportError:
                return
            reset_remote_moe_fastpath_telemetry()

        def _collect_moe_routing_telemetry(self) -> dict[str, object]:
            try:
                from nvidia_nemotron_model_reasoning_challenge.remote_moe_fastpath import (
                    collect_remote_moe_fastpath_telemetry,
                )
            except ImportError:
                return {}
            return collect_remote_moe_fastpath_telemetry()

        def _configure_moe_memory_probe(self) -> None:
            try:
                from nvidia_nemotron_model_reasoning_challenge.remote_moe_fastpath import (
                    configure_remote_moe_fastpath_memory_probe_from_env,
                )
            except ImportError:
                return
            configure_remote_moe_fastpath_memory_probe_from_env()

        def _set_moe_memory_probe_step(self, step: int | None) -> None:
            try:
                from nvidia_nemotron_model_reasoning_challenge.remote_moe_fastpath import (
                    set_remote_moe_fastpath_memory_probe_step,
                )
            except ImportError:
                return
            set_remote_moe_fastpath_memory_probe_step(step)

        def _configure_step_profiler_from_env(self) -> None:
            profiler_dir = os.environ.get("NM_STEP_PROFILER_DIR")
            if not profiler_dir:
                self.step_profiler_dir = None
                self.step_profiler_steps = set()
                return
            steps = self._parse_step_set_env("NM_STEP_PROFILER_STEPS")
            if not steps:
                raise ValueError("NM_STEP_PROFILER_DIR を指定する場合は NM_STEP_PROFILER_STEPS も指定してください。")
            self.step_profiler_dir = Path(profiler_dir)
            self.step_profiler_dir.mkdir(parents=True, exist_ok=True)
            self.step_profiler_steps = steps
            self.step_profiler_record_shapes = self._parse_bool_env("NM_STEP_PROFILER_RECORD_SHAPES", default=False)
            self.step_profiler_with_stack = self._parse_bool_env("NM_STEP_PROFILER_WITH_STACK", default=False)
            self.step_profiler_with_modules = self._parse_bool_env("NM_STEP_PROFILER_WITH_MODULES", default=False)
            self.step_profiler_export_chrome_trace = self._parse_bool_env(
                "NM_STEP_PROFILER_EXPORT_CHROME_TRACE",
                default=False,
            )
            self.step_profiler_export_memory_timeline = self._parse_bool_env(
                "NM_STEP_PROFILER_EXPORT_MEMORY_TIMELINE",
                default=False,
            )
            config = {
                "steps": sorted(self.step_profiler_steps),
                "record_shapes": self.step_profiler_record_shapes,
                "with_stack": self.step_profiler_with_stack,
                "with_modules": self.step_profiler_with_modules,
                "export_chrome_trace": self.step_profiler_export_chrome_trace,
                "export_memory_timeline": self.step_profiler_export_memory_timeline,
            }
            (self.step_profiler_dir / "step_profiler_config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        @staticmethod
        def _parse_bool_env(name: str, *, default: bool) -> bool:
            value = os.environ.get(name)
            if value is None:
                return default
            return value.strip().lower() in {"1", "true", "yes", "on"}

        @staticmethod
        def _parse_step_set_env(name: str) -> set[int]:
            raw_value = os.environ.get(name)
            if raw_value is None or not raw_value.strip():
                return set()
            steps: set[int] = set()
            for part in raw_value.split(","):
                stripped = part.strip()
                if not stripped:
                    continue
                steps.add(int(stripped))
            return steps

        def _maybe_start_step_profiler(self, step: int) -> None:
            if self.step_profiler_dir is None or step not in self.step_profiler_steps:
                return
            if self.step_profiler is not None:
                raise RuntimeError(f"step profiler がすでに active です: step={self.step_profiler_step}")
            try:
                import torch
            except ImportError:
                return
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                torch.cuda.synchronize(int(torch.cuda.current_device()))
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler = torch.profiler.profile(
                activities=activities,
                profile_memory=True,
                record_shapes=self.step_profiler_record_shapes,
                with_stack=self.step_profiler_with_stack,
                with_modules=self.step_profiler_with_modules,
            )
            profiler.__enter__()
            self.step_profiler = profiler
            self.step_profiler_step = step

        def _maybe_stop_step_profiler(self, step: int | None):
            if self.step_profiler is None:
                return None
            if step is not None and self.step_profiler_step is not None and step < self.step_profiler_step:
                return None
            profiler = self.step_profiler
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize(int(torch.cuda.current_device()))
            profiler.__exit__(None, None, None)
            finished = (self.step_profiler_step, profiler)
            self.step_profiler = None
            self.step_profiler_step = None
            return finished

        def _export_finished_step_profiler(self, finished_profiler, step: int | None) -> None:
            if finished_profiler is None or self.step_profiler_dir is None:
                return
            profiled_step, profiler = finished_profiler
            if profiled_step is None:
                profiled_step = step
            if profiled_step is None:
                return
            prefix = self.step_profiler_dir / f"step_{int(profiled_step):06d}"
            chrome_trace_path = prefix.with_suffix(".chrome_trace.json")
            table_path = prefix.with_suffix(".key_averages.txt")
            summary_path = prefix.with_suffix(".key_averages.json")
            memory_timeline_path = prefix.with_suffix(".memory_timeline.html")

            export_errors: list[str] = []
            if self.step_profiler_export_chrome_trace:
                try:
                    profiler.export_chrome_trace(str(chrome_trace_path))
                except Exception as error:  # noqa: BLE001
                    export_errors.append(f"export_chrome_trace: {error}")

            try:
                table_path.write_text(
                    profiler.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=200) + "\n",
                    encoding="utf-8",
                )
            except Exception as error:  # noqa: BLE001
                export_errors.append(f"key_averages_table: {error}")

            try:
                summary_path.write_text(
                    json.dumps(self._build_profiler_key_average_summary(profiler), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            except Exception as error:  # noqa: BLE001
                export_errors.append(f"key_averages_json: {error}")

            if self.step_profiler_export_memory_timeline and hasattr(profiler, "export_memory_timeline"):
                try:
                    profiler.export_memory_timeline(str(memory_timeline_path))
                except Exception as error:  # noqa: BLE001
                    export_errors.append(f"export_memory_timeline: {error}")

            marker = {
                "step": int(profiled_step),
                "chrome_trace_path": str(chrome_trace_path) if chrome_trace_path.exists() else None,
                "key_averages_table_path": str(table_path),
                "key_averages_summary_path": str(summary_path),
                "memory_timeline_path": str(memory_timeline_path) if memory_timeline_path.exists() else None,
                "export_errors": export_errors,
            }
            prefix.with_suffix(".profiler_marker.json").write_text(
                json.dumps(marker, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        @staticmethod
        def _build_profiler_key_average_summary(profiler) -> list[dict[str, object]]:
            rows: list[dict[str, object]] = []
            for event in profiler.key_averages():
                row = {
                    "key": getattr(event, "key", None),
                    "count": getattr(event, "count", None),
                    "cpu_time_total_us": getattr(event, "cpu_time_total", None),
                    "self_cpu_time_total_us": getattr(event, "self_cpu_time_total", None),
                    "cuda_time_total_us": getattr(event, "cuda_time_total", None),
                    "self_cuda_time_total_us": getattr(event, "self_cuda_time_total", None),
                    "cpu_memory_usage_bytes": getattr(event, "cpu_memory_usage", None),
                    "self_cpu_memory_usage_bytes": getattr(event, "self_cpu_memory_usage", None),
                    "cuda_memory_usage_bytes": getattr(event, "cuda_memory_usage", None),
                    "self_cuda_memory_usage_bytes": getattr(event, "self_cuda_memory_usage", None),
                    "device_memory_usage_bytes": getattr(event, "device_memory_usage", None),
                    "self_device_memory_usage_bytes": getattr(event, "self_device_memory_usage", None),
                }
                rows.append(row)
            rows.sort(
                key=lambda row: int(row.get("self_cuda_memory_usage_bytes") or row.get("self_device_memory_usage_bytes") or 0),
                reverse=True,
            )
            return rows

        def _collect_nvidia_smi(self, device_index: object) -> dict[str, object]:
            if device_index is None:
                return {}
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={int(device_index)}",
                    "--query-gpu=power.draw,utilization.gpu,utilization.memory,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if result.returncode != 0 or not rows:
                return {}
            values = [part.strip() for part in rows[0].split(",")]
            if len(values) != 5:
                return {}
            return {
                "gpu_power_w": values[0],
                "gpu_util_percent": values[1],
                "gpu_memory_util_percent": values[2],
                "gpu_memory_used_mb": values[3],
                "gpu_memory_total_mb": values[4],
            }

    return SftStepTelemetryCallback()


def _build_step_empty_cache_callback(
    *,
    interval: int,
    offset: int,
) -> "TrainerCallback":
    """optimizer step 終了時に torch.cuda.empty_cache() を実行する callback を構築する。"""

    from transformers import TrainerCallback

    class SftStepEmptyCacheCallback(TrainerCallback):
        """診断用に empty_cache の周期と offset を制御する callback。"""

        def __init__(self) -> None:
            self.interval = max(1, int(interval))
            self.offset = int(offset)

        def on_step_end(self, args, state, control, **kwargs):
            step = int(getattr(state, "global_step", 0) or 0)
            if step <= 0 or (step - self.offset) % self.interval != 0:
                return control
            try:
                import torch
            except ImportError:
                return control
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return control

    return SftStepEmptyCacheCallback()


def build_trainer_callbacks(
    *,
    trainer_config: SftTrainerConfig,
    eval_dataset: Dataset | dict[str, Dataset] | None,
    output_dir: Path | None = None,
) -> list["TrainerCallback"]:
    """SFTTrainer に渡す callback 一覧を構築する。"""

    callbacks: list["TrainerCallback"] = []

    if trainer_config.step_telemetry_enabled:
        if output_dir is None:
            raise ValueError("step telemetry を有効にする場合は output_dir が必要です。")
        callbacks.append(
            _build_step_telemetry_callback(
                output_path=output_dir / "logs" / "step_telemetry.csv",
                interval=trainer_config.step_telemetry_interval,
                include_nvidia_smi=trainer_config.step_telemetry_nvidia_smi,
                reset_peak_memory=trainer_config.step_telemetry_reset_peak_memory,
                include_moe_routing=trainer_config.step_telemetry_moe_routing,
            )
        )

    if trainer_config.step_empty_cache_enabled:
        callbacks.append(
            _build_step_empty_cache_callback(
                interval=trainer_config.step_empty_cache_interval,
                offset=trainer_config.step_empty_cache_offset,
            )
        )

    if eval_dataset is None:
        return callbacks

    callbacks.append(
        _build_weighted_eval_loss_callback(
            dataset_sizes=build_sft_dataset_sizes(eval_dataset),
            metric_name=DEFAULT_SFT_BEST_MODEL_METRIC,
        )
    )

    early_stopping_patience = trainer_config.early_stopping_patience
    if early_stopping_patience is not None and early_stopping_patience > 0:
        if not trainer_config.load_best_model_at_end:
            raise ValueError("early stopping を使う場合は load_best_model_at_end=true が必要です。")

        from transformers import EarlyStoppingCallback

        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=trainer_config.early_stopping_threshold,
            )
        )

    return callbacks


def _normalize_sft_frame_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """record 解決で使う補助列を補完する。"""

    normalized = frame.copy()

    if SFT_SOURCE_ID_COLUMN not in normalized.columns:
        metadata_source_column = f"metadata.{SFT_SOURCE_ID_COLUMN}"
        if metadata_source_column in normalized.columns:
            normalized[SFT_SOURCE_ID_COLUMN] = normalized[metadata_source_column]
        elif "metadata.source_id" in normalized.columns:
            normalized[SFT_SOURCE_ID_COLUMN] = normalized["metadata.source_id"]
        elif SFT_SAMPLE_ID_COLUMN in normalized.columns:
            normalized[SFT_SOURCE_ID_COLUMN] = normalized[SFT_SAMPLE_ID_COLUMN].map(_normalize_sample_id_to_source_id)

    if SFT_ID_COLUMN not in normalized.columns and SFT_SOURCE_ID_COLUMN in normalized.columns:
        normalized[SFT_ID_COLUMN] = normalized[SFT_SOURCE_ID_COLUMN]

    return normalized.fillna("")


def _normalize_sample_id_to_source_id(sample_id: object) -> str:
    """`train_<source_id>` 形式の sample_id から source_id を復元する。"""

    normalized = str(sample_id).strip()
    if not normalized:
        return ""
    _, separator, suffix = normalized.partition("_")
    if separator and suffix:
        return suffix
    return normalized


def _detect_sft_record_mode(frame: pd.DataFrame) -> str:
    """DataFrame から利用可能な record 形式を判定する。"""

    if SFT_MESSAGES_COLUMN in frame.columns:
        return "messages"
    if SFT_PROMPT_COLUMN in frame.columns and SFT_COMPLETION_COLUMN in frame.columns:
        return "prompt_completion"
    if SFT_TEXT_COLUMN in frame.columns:
        return "text"
    legacy_columns = {SFT_QUESTION_COLUMN, SFT_REASONING_COLUMN, SFT_ANSWER_COLUMN}
    if legacy_columns.issubset(frame.columns):
        return "legacy_reasoning"

    if SFT_PROMPT_COLUMN in frame.columns and SFT_ANSWER_COLUMN in frame.columns:
        raise ValueError(
            "prompt/answer だけの raw データは SFT 既定値では扱いません。"
            " 整形済み prompt/completion か text を用意するか、source_dir を指定してください。"
        )

    raise ValueError(
        "SFT 用データに必要な列が不足しています。"
        f" messages、prompt/completion、text、互換用 question/reasoning/answer のいずれかが必要です。"
        f" columns={sorted(frame.columns)}"
    )


def _normalize_sft_messages_value(
    raw_value: Any,
    *,
    field_name: str,
    record_id: str,
) -> list[dict[str, Any]]:
    """messages 用 field を message list として正規化する。"""

    if not isinstance(raw_value, list):
        raise ValueError(f"id={record_id} の {field_name} は message list である必要があります。")
    if not raw_value:
        raise ValueError(f"id={record_id} の {field_name} が空 list です。")

    normalized_messages: list[dict[str, Any]] = []
    for index, message in enumerate(raw_value):
        if not isinstance(message, dict):
            raise ValueError(f"id={record_id} の {field_name}[{index}] は message dict である必要があります。")
        if "role" not in message or "content" not in message:
            raise ValueError(f"id={record_id} の {field_name}[{index}] に role/content がありません。")
        normalized_messages.append(dict(message))
    return normalized_messages


def _normalize_sft_prompt_completion_value(
    raw_value: Any,
    *,
    field_name: str,
    record_id: str,
) -> str | list[dict[str, Any]]:
    """prompt/completion 用 field を文字列または message list として正規化する。"""

    if isinstance(raw_value, list):
        if not raw_value:
            raise ValueError(f"id={record_id} の {field_name} が空 list です。")
        normalized_messages: list[dict[str, Any]] = []
        for index, message in enumerate(raw_value):
            if not isinstance(message, dict):
                raise ValueError(f"id={record_id} の {field_name}[{index}] は message dict である必要があります。")
            if "role" not in message or "content" not in message:
                raise ValueError(f"id={record_id} の {field_name}[{index}] に role/content がありません。")
            normalized_messages.append(dict(message))
        return normalized_messages

    normalized_text = str(raw_value).strip()
    if not normalized_text:
        raise ValueError(f"id={record_id} の {field_name} が空です。")
    return normalized_text


def _is_empty_sft_value(value: Any) -> bool:
    """文字列または message list の空判定を返す。"""

    if isinstance(value, list):
        return len(value) == 0
    return not str(value).strip()


def _resolve_sft_record_id(row_dict: dict[str, Any]) -> str:
    """1 record の id を優先順位つきで解決する。"""

    candidate_keys = [
        SFT_ID_COLUMN,
        SFT_SOURCE_ID_COLUMN,
        SFT_SAMPLE_ID_COLUMN,
    ]
    for key in candidate_keys:
        if key not in row_dict:
            continue
        candidate_value = str(row_dict[key]).strip()
        if candidate_value:
            return candidate_value
    return ""


def _select_sft_source_records(
    *,
    selection_frame: pd.DataFrame,
    source_frame: pd.DataFrame,
) -> pd.DataFrame:
    """split 側 id で source records を切り出す。"""

    normalized_selection = _normalize_sft_frame_columns(selection_frame)
    normalized_source = _normalize_sft_frame_columns(source_frame)

    if SFT_ID_COLUMN not in normalized_selection.columns:
        raise ValueError(f"selection data に id 列がありません: column={SFT_ID_COLUMN}")

    join_column = SFT_SOURCE_ID_COLUMN if SFT_SOURCE_ID_COLUMN in normalized_source.columns else SFT_ID_COLUMN
    if join_column not in normalized_source.columns:
        raise ValueError(f"source data に join 用の id 列がありません。 tried={[SFT_SOURCE_ID_COLUMN, SFT_ID_COLUMN]}")

    selection_ids = [
        str(raw_id).strip() for raw_id in normalized_selection[SFT_ID_COLUMN].tolist() if str(raw_id).strip()
    ]
    order_map = {selection_id: index for index, selection_id in enumerate(selection_ids)}
    selected = normalized_source[normalized_source[join_column].astype("string").isin(selection_ids)].copy()

    if selected[join_column].astype("string").duplicated().any():
        raise ValueError(f"source data の join key が重複しています: column={join_column}")

    found_ids = {str(found_id).strip() for found_id in selected[join_column].tolist()}
    missing_ids = [selection_id for selection_id in selection_ids if selection_id not in found_ids]
    if missing_ids:
        raise ValueError(f"split id に対応する source data が不足しています: missing={missing_ids[:5]}")

    selected["_selection_order"] = selected[join_column].map(order_map)
    selected = selected.sort_values("_selection_order", kind="stable").drop(columns="_selection_order")
    if SFT_ID_COLUMN not in selected.columns:
        selected[SFT_ID_COLUMN] = selected[join_column]
    return selected.reset_index(drop=True)


def select_sft_source_records(
    *,
    selection_frame: pd.DataFrame,
    source_frame: pd.DataFrame,
) -> pd.DataFrame:
    """viewer などから使う source record 切り出し helper。"""

    return _select_sft_source_records(
        selection_frame=selection_frame,
        source_frame=source_frame,
    )


def resolve_resume_checkpoint(
    *,
    output_dir: Path,
    resume_from_checkpoint: str | None,
    auto_resume: bool,
) -> Path | None:
    """再開用 checkpoint を明示指定または output_dir から解決する。"""

    if resume_from_checkpoint is not None:
        return Path(resume_from_checkpoint)
    if not auto_resume or not output_dir.exists():
        return None

    checkpoint_roots = [
        resolve_sft_checkpoint_dir(output_dir),
        output_dir,
    ]
    for checkpoint_root in checkpoint_roots:
        if not checkpoint_root.exists():
            continue
        checkpoint_dirs = [
            path for path in checkpoint_root.iterdir() if path.is_dir() and path.name.startswith("checkpoint-")
        ]
        if checkpoint_dirs:
            return max(checkpoint_dirs, key=_checkpoint_sort_key)
    return None


def _resolve_active_adapter_name(model: Any, adapter_name: str | None) -> str:
    if adapter_name:
        return adapter_name
    active_adapters = getattr(model, "active_adapters", None)
    if callable(active_adapters):
        active_adapters = active_adapters()
    if active_adapters:
        return str(list(active_adapters)[0])
    active_adapter = getattr(model, "active_adapter", None)
    if callable(active_adapter):
        active_adapter = active_adapter()
    if active_adapter:
        return str(active_adapter)
    return "default"


def _checkpoint_key_to_model_key(checkpoint_key: str, *, adapter_name: str) -> str:
    replacements = {
        ".lora_A.weight": f".lora_A.{adapter_name}.weight",
        ".lora_B.weight": f".lora_B.{adapter_name}.weight",
        ".lora_embedding_A.weight": f".lora_embedding_A.{adapter_name}.weight",
        ".lora_embedding_B.weight": f".lora_embedding_B.{adapter_name}.weight",
    }
    for source, target in replacements.items():
        if checkpoint_key.endswith(source):
            return checkpoint_key[: -len(source)] + target
    return checkpoint_key


def _adapter_checkpoint_key_sort_key(key: str) -> tuple[int, str]:
    if ".lora_B." in key or key.endswith(".lora_B.weight"):
        return (0, key)
    if "lm_head" in key:
        return (1, key)
    return (2, key)


def verify_resume_adapter_checkpoint(
    model: Any,
    *,
    checkpoint_dir: Path,
    adapter_name: str | None = None,
    max_tensors: int | None = 256,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """resume checkpoint の PEFT adapter 重みが現在の model に反映済みか検証する。"""

    adapter_path = checkpoint_dir / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"resume adapter checkpoint が存在しません: {adapter_path}")

    from safetensors import safe_open
    import torch

    resolved_adapter_name = _resolve_active_adapter_name(model, adapter_name)
    model_state = model.state_dict()

    with safe_open(adapter_path, framework="pt", device="cpu") as handle:
        checkpoint_keys = [
            key
            for key in handle.keys()
            if ".lora_A." in key or ".lora_B." in key or key.endswith(".lora_A.weight") or key.endswith(".lora_B.weight")
        ]
        checkpoint_keys.sort(key=_adapter_checkpoint_key_sort_key)
        if max_tensors is not None:
            checkpoint_keys = checkpoint_keys[: max(1, int(max_tensors))]

        checked = 0
        mismatches: list[str] = []
        for checkpoint_key in checkpoint_keys:
            model_key = _checkpoint_key_to_model_key(checkpoint_key, adapter_name=resolved_adapter_name)
            if model_key not in model_state:
                mismatches.append(f"{checkpoint_key} -> {model_key}: model state に存在しません")
                continue
            expected = handle.get_tensor(checkpoint_key)
            actual = model_state[model_key].detach().to(device="cpu", dtype=expected.dtype)
            if actual.shape != expected.shape:
                mismatches.append(f"{checkpoint_key}: shape mismatch checkpoint={tuple(expected.shape)} model={tuple(actual.shape)}")
                continue
            checked += 1
            if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                max_abs_diff = float((actual.float() - expected.float()).abs().max().item())
                mismatches.append(f"{checkpoint_key}: max_abs_diff={max_abs_diff:.6g}")
            if len(mismatches) >= 5:
                break

    if checked == 0:
        mismatches.append("検証対象の LoRA tensor を 1 つも照合できませんでした")
    if mismatches:
        detail = "; ".join(mismatches)
        raise ValueError(
            "resume adapter checkpoint の復元検証に失敗しました。"
            f"checkpoint={checkpoint_dir}, adapter={resolved_adapter_name}, detail={detail}"
        )


def load_resume_adapter_checkpoint(
    model: Any,
    *,
    checkpoint_dir: Path,
    adapter_name: str | None = None,
) -> Any:
    """resume checkpoint の PEFT adapter 重みを明示的に model へ反映する。"""

    adapter_path = checkpoint_dir / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"resume adapter checkpoint が存在しません: {adapter_path}")

    from safetensors import safe_open
    import torch

    resolved_adapter_name = _resolve_active_adapter_name(model, adapter_name)
    model_state = model.state_dict()
    loaded = 0
    missing: list[str] = []

    with torch.no_grad(), safe_open(adapter_path, framework="pt", device="cpu") as handle:
        for checkpoint_key in handle.keys():
            model_key = _checkpoint_key_to_model_key(checkpoint_key, adapter_name=resolved_adapter_name)
            if model_key not in model_state:
                missing.append(f"{checkpoint_key} -> {model_key}")
                continue
            target = model_state[model_key]
            source = handle.get_tensor(checkpoint_key)
            if target.shape != source.shape:
                missing.append(f"{checkpoint_key}: shape mismatch checkpoint={tuple(source.shape)} model={tuple(target.shape)}")
                continue
            target.copy_(source.to(device=target.device, dtype=target.dtype))
            loaded += 1

    if loaded == 0:
        detail = "; ".join(missing[:5]) if missing else "adapter tensor がありません"
        raise ValueError(f"resume adapter checkpoint を 1 tensor も復元できませんでした: {detail}")
    return {"loaded_tensors": loaded, "missing_tensors": len(missing)}


def build_wandb_env(
    *,
    output_dir: Path,
    config: SftWandbConfig,
    experiment_name: str,
    run_name: str,
    run_id: str,
    resume: str,
) -> dict[str, str]:
    """wandb を experiment 出力配下へ集約する env を返す。"""

    env = {
        "WANDB_PROJECT": config.project,
        "WANDB_DIR": str(output_dir / "wandb"),
        "WANDB_NAME": run_name,
        "WANDB_RUN_GROUP": config.group or experiment_name,
        "WANDB_JOB_TYPE": config.job_type,
        "WANDB_RUN_ID": run_id,
        "WANDB_RESUME": resume,
    }
    if config.entity is not None:
        env["WANDB_ENTITY"] = config.entity
    if config.tags:
        env["WANDB_TAGS"] = ",".join(config.tags)
    if config.mode is not None:
        env["WANDB_MODE"] = config.mode
    return env


def resolve_wandb_run_id(
    *,
    output_dir: Path,
    resume_checkpoint: Path | None,
    generated_run_id: str | None = None,
    run_id_file: str = "wandb_run_id.txt",
) -> str:
    """checkpoint 再開時は保存済み run ID を再利用し、fresh run は新しい ID を保存する。"""

    run_id_path = output_dir / run_id_file
    if resume_checkpoint is not None and run_id_path.exists():
        saved_run_id = run_id_path.read_text(encoding="utf-8").strip()
        if saved_run_id:
            return saved_run_id

    if generated_run_id is None:
        generated_run_id = uuid.uuid4().hex
    run_id_path.write_text(generated_run_id + "\n", encoding="utf-8")
    return generated_run_id


def ensure_backend_supported(*, backend: str, model_type: str) -> None:
    """backend 名の基本整合性を検証する。詳細な model 対応判定は backend 本体に委ねる。"""

    _ = model_type
    if backend not in {"trl", "unsloth"}:
        raise ValueError(f"未対応の backend です: {backend}")


def _resolve_model_config_name_or_path(model_name_or_path: str) -> str:
    """model_type 解決用の config 参照先を返す。"""

    if not _is_local_peft_adapter_path(model_name_or_path):
        return model_name_or_path

    adapter_config_path = Path(model_name_or_path).expanduser() / DEFAULT_PEFT_ADAPTER_CONFIG_FILENAME
    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    base_model_name_or_path = str(adapter_config.get("base_model_name_or_path") or "").strip()
    if not base_model_name_or_path:
        raise ValueError(f"adapter_config.json に base_model_name_or_path がありません: {adapter_config_path}")
    return base_model_name_or_path


def resolve_model_type(model_config: SftModelConfig) -> str:
    """Hugging Face config から model_type を解決する。"""

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        _resolve_model_config_name_or_path(model_config.model_name_or_path),
        trust_remote_code=model_config.trust_remote_code,
    )
    return str(config.model_type)


def resolve_torch_dtype(dtype_name: str | None):
    """文字列から torch.dtype を解決する。"""

    if dtype_name is None:
        return None
    import torch

    try:
        return getattr(torch, dtype_name)
    except AttributeError as error:
        raise ValueError(f"未対応の torch dtype です: {dtype_name}") from error


def cast_trainable_parameters_dtype(model: Any, dtype: Any | None) -> int:
    """trainable parameter だけを指定 dtype に変換する。"""

    if dtype is None:
        return 0

    converted = 0
    for parameter in model.parameters():
        if not parameter.requires_grad or not parameter.is_floating_point() or parameter.dtype == dtype:
            continue
        parameter.data = parameter.data.to(dtype=dtype)
        converted += 1
    return converted


def _extract_causal_lm_logits(outputs: Any) -> Any:
    """Trainer の model output から logits tensor を取り出す。"""

    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, dict):
        return outputs["logits"]
    if isinstance(outputs, (list, tuple)) and outputs:
        return outputs[0]
    raise ValueError("model output から logits を取得できません。")


def compute_chunked_causal_lm_loss(
    outputs: Any,
    labels: Any,
    *,
    chunk_size: int,
    ignore_index: int = -100,
) -> Any:
    """標準 causal LM CE と同じ損失を sequence chunk ごとに計算する。"""

    if labels is None:
        raise ValueError("chunked_external loss には labels が必要です。")
    if chunk_size <= 0:
        raise ValueError("loss_chunk_size は 1 以上である必要があります。")

    import torch
    import torch.nn.functional as F

    logits = _extract_causal_lm_logits(outputs)
    if logits.ndim < 3:
        raise ValueError(f"logits は [batch, seq, vocab] 形状を想定しています: shape={tuple(logits.shape)}")
    if labels.shape[-1] != logits.shape[-2]:
        raise ValueError(f"labels と logits の sequence 長が一致しません: labels={tuple(labels.shape)}, logits={tuple(logits.shape)}")

    vocab_size = logits.size(-1)
    sequence_length = logits.size(-2)
    total_loss = logits.new_zeros(())
    total_count = torch.zeros((), device=logits.device, dtype=torch.long)

    for start in range(0, sequence_length - 1, chunk_size):
        end = min(start + chunk_size, sequence_length - 1)
        chunk_logits = logits[..., start:end, :].contiguous().view(-1, vocab_size)
        chunk_labels = labels[..., start + 1 : end + 1].contiguous().view(-1)
        valid_count = chunk_labels.ne(ignore_index).sum()
        if int(valid_count.item()) == 0:
            continue
        total_loss = total_loss + F.cross_entropy(
            chunk_logits,
            chunk_labels,
            ignore_index=ignore_index,
            reduction="sum",
        )
        total_count = total_count + valid_count

    return total_loss / total_count.clamp_min(1)


def _normalize_token_weighting(token_weighting: str | None) -> str:
    """token-wise loss の重み付け mode 名を正規化する。"""

    mode = str(token_weighting or "none").strip().lower()
    if mode in {"", "none", "sft", "standard"}:
        return "none"
    if mode in {"dft", "infosft"}:
        return mode
    if mode in {"trace_marker", "trace_markers"}:
        return "trace_markers"
    if mode in {"d0_branch_rule_assignment", "d0_branch_rule_assignments", "d0_branch_assignment"}:
        return "d0_branch_rule_assignment"
    raise ValueError(f"未対応の trainer.token_weighting です: {token_weighting!r}")


def _normalize_trace_marker_targets(marker_targets: Sequence[str] | str | None) -> set[str]:
    """trace marker weighting の対象名を正規化する。"""

    raw_targets: Sequence[str]
    if marker_targets is None:
        raw_targets = ("step", "keep")
    elif isinstance(marker_targets, str):
        raw_targets = [target for target in re.split(r"[,\s]+", marker_targets) if target]
    else:
        raw_targets = marker_targets
    targets = {str(target).strip().lower() for target in raw_targets if str(target).strip()}
    unknown_targets = targets - {"step", "keep"}
    if unknown_targets:
        raise ValueError(f"未対応の trace marker target です: {sorted(unknown_targets)}")
    if not targets:
        raise ValueError("trace_marker_targets は 1 つ以上指定してください。")
    return targets


def _iter_trace_marker_loss_spans(line: str, *, marker_targets: set[str]) -> Sequence[tuple[int, int]]:
    """1 行内で高重みにする char span を返す。"""

    if not line.strip():
        return []
    marker_spans: list[tuple[int, int]] = []
    if "step" in marker_targets:
        step_match = SFT_TRACE_STEP_RULE_PATTERN.match(line)
        if step_match is not None:
            marker_spans.append(step_match.span("step_marker"))
    if "keep" in marker_targets:
        keep_match = SFT_TRACE_KEEP_MARKER_PATTERN.match(line)
        if keep_match is not None:
            marker_spans.append(keep_match.span("marker"))
    return marker_spans


def _iter_text_line_spans(text: str) -> Sequence[tuple[int, int, str]]:
    """改行を除いた行本文の char span を列挙する。"""

    line_spans: list[tuple[int, int, str]] = []
    cursor = 0
    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        line_spans.append((cursor, cursor + len(line), line))
        cursor += len(raw_line)
    if text and (not text.endswith("\n") and not text.endswith("\r")):
        return line_spans
    return line_spans


def _iter_d0_branch_rule_assignment_loss_spans(text: str) -> Sequence[tuple[int, int]]:
    """D0 branch table の rule + assignment 部分だけを char span として返す。"""

    spans: list[tuple[int, int]] = []
    in_d0_table = False
    waiting_for_index_line = False
    for line_start, _line_end, line in _iter_text_line_spans(text):
        if SFT_D0_BRANCH_HEADER_PATTERN.match(line):
            in_d0_table = False
            waiting_for_index_line = True
            continue
        if waiting_for_index_line:
            if SFT_D0_BRANCH_INDEX_PATTERN.match(line):
                in_d0_table = True
                waiting_for_index_line = False
            else:
                waiting_for_index_line = False
            continue
        if not in_d0_table:
            continue
        if not line.strip():
            in_d0_table = False
            continue
        row_match = SFT_D0_BRANCH_ROW_PATTERN.match(line)
        if row_match is None:
            in_d0_table = False
            continue
        spans.append((line_start + row_match.start("rule"), line_start + row_match.end("assignment")))
    return spans


def _decode_single_token_piece(tokenizer: Any, token_id: int) -> str:
    """tokenizer から 1 token 分の表示文字列を復元する。"""

    try:
        return str(
            tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        return str(tokenizer.decode([int(token_id)]))


def _decode_token_pieces_with_offsets(token_ids: Sequence[int], tokenizer: Any) -> tuple[str, list[tuple[int, int]]]:
    """token ごとの復元文字列を連結し、連結文字列上の token span を返す。"""

    pieces: list[str] = []
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token_id in token_ids:
        piece = _decode_single_token_piece(tokenizer, int(token_id))
        pieces.append(piece)
        next_cursor = cursor + len(piece)
        offsets.append((cursor, next_cursor))
        cursor = next_cursor
    return "".join(pieces), offsets


def build_trace_marker_token_loss_weights(
    *,
    input_ids: Any,
    labels: Any,
    tokenizer: Any,
    default_weight: float = 1.0,
    marker_weight: float = 3.0,
    marker_targets: Sequence[str] | str | None = None,
    ignore_index: int = -100,
) -> Any:
    """Step marker / keep marker の指定部分だけを重くする token-wise loss weight を作る。"""

    if tokenizer is None:
        raise ValueError("trace_markers weighting には tokenizer が必要です。")
    if float(default_weight) < 0.0 or float(marker_weight) < 0.0:
        raise ValueError("trace marker の loss weight は 0 以上にしてください。")
    normalized_marker_targets = _normalize_trace_marker_targets(marker_targets)

    import torch

    if input_ids.shape != labels.shape:
        raise ValueError(f"input_ids と labels の shape が一致しません: input_ids={tuple(input_ids.shape)}, labels={tuple(labels.shape)}")

    labels_device = labels.device
    labels_cpu = labels.detach().cpu()
    valid_mask_cpu = labels_cpu.ne(ignore_index)
    weights = torch.zeros(labels_cpu.shape, dtype=torch.float32)
    weights[valid_mask_cpu] = float(default_weight)

    input_ids_cpu = input_ids.detach().cpu()
    for row_index, row_token_ids in enumerate(input_ids_cpu.tolist()):
        text, token_offsets = _decode_token_pieces_with_offsets(row_token_ids, tokenizer)
        marker_ranges = []
        for start, end, line in _iter_text_line_spans(text):
            if start >= end:
                continue
            marker_ranges.extend(
                (start + marker_start, start + marker_end)
                for marker_start, marker_end in _iter_trace_marker_loss_spans(line, marker_targets=normalized_marker_targets)
            )
        if not marker_ranges:
            continue
        for token_index, (token_start, token_end) in enumerate(token_offsets):
            if token_start == token_end:
                continue
            if not bool(valid_mask_cpu[row_index, token_index].item()):
                continue
            if any(token_start < marker_end and token_end > marker_start for marker_start, marker_end in marker_ranges):
                weights[row_index, token_index] = float(marker_weight)
    return weights.to(labels_device)


def _build_explicit_span_token_loss_weights(
    *,
    input_ids: Any,
    labels: Any,
    tokenizer: Any,
    default_weight: float,
    span_weight: float,
    span_builder: Callable[[str], Sequence[tuple[int, int]]],
    mode_label: str,
    ignore_index: int = -100,
) -> Any:
    """decode した text 上の char span を token-wise loss weight に変換する。"""

    if tokenizer is None:
        raise ValueError(f"{mode_label} weighting には tokenizer が必要です。")
    if float(default_weight) < 0.0 or float(span_weight) < 0.0:
        raise ValueError(f"{mode_label} の loss weight は 0 以上にしてください。")

    import torch

    if input_ids.shape != labels.shape:
        raise ValueError(f"input_ids と labels の shape が一致しません: input_ids={tuple(input_ids.shape)}, labels={tuple(labels.shape)}")

    labels_device = labels.device
    labels_cpu = labels.detach().cpu()
    valid_mask_cpu = labels_cpu.ne(ignore_index)
    weights = torch.zeros(labels_cpu.shape, dtype=torch.float32)
    weights[valid_mask_cpu] = float(default_weight)

    input_ids_cpu = input_ids.detach().cpu()
    for row_index, row_token_ids in enumerate(input_ids_cpu.tolist()):
        text, token_offsets = _decode_token_pieces_with_offsets(row_token_ids, tokenizer)
        marker_ranges = list(span_builder(text))
        if not marker_ranges:
            continue
        for token_index, (token_start, token_end) in enumerate(token_offsets):
            if token_start == token_end:
                continue
            if not bool(valid_mask_cpu[row_index, token_index].item()):
                continue
            if any(token_start < marker_end and token_end > marker_start for marker_start, marker_end in marker_ranges):
                weights[row_index, token_index] = float(span_weight)
    return weights.to(labels_device)


def build_d0_branch_rule_assignment_token_loss_weights(
    *,
    input_ids: Any,
    labels: Any,
    tokenizer: Any,
    default_weight: float = 1.0,
    branch_weight: float = 3.0,
    ignore_index: int = -100,
) -> Any:
    """D0 branch row の rule + assignment token だけを重くする loss weight を作る。"""

    return _build_explicit_span_token_loss_weights(
        input_ids=input_ids,
        labels=labels,
        tokenizer=tokenizer,
        default_weight=default_weight,
        span_weight=branch_weight,
        span_builder=_iter_d0_branch_rule_assignment_loss_spans,
        mode_label="d0_branch_rule_assignment",
        ignore_index=ignore_index,
    )


def _compute_token_weight(
    token_loss: Any,
    *,
    token_weighting: str,
    infosft_p_bar: float,
    infosft_eps: float,
) -> Any:
    """CE から stop-gradient の token weight を計算する。"""

    import torch
    import torch.nn.functional as F

    mode = _normalize_token_weighting(token_weighting)
    if mode == "none" or mode in SFT_EXPLICIT_SPAN_TOKEN_WEIGHTING_MODES:
        return torch.ones_like(token_loss)

    if not 0.0 < float(infosft_eps) < 0.5:
        raise ValueError(f"infosft_eps は 0 < eps < 0.5 である必要があります: {infosft_eps}")
    q = torch.exp(-token_loss.detach()).clamp(min=float(infosft_eps), max=1.0 - float(infosft_eps))
    if mode == "dft":
        return q

    p_bar = torch.as_tensor(float(infosft_p_bar), dtype=token_loss.dtype, device=token_loss.device)
    p_bar = p_bar.clamp(min=float(infosft_eps), max=1.0 - float(infosft_eps))
    logit_p_bar = torch.logit(p_bar)
    logit_q = torch.logit(q)
    return q * F.relu(logit_p_bar - logit_q)


def _compute_aligned_token_weighted_loss_sum(
    logits: Any,
    labels: Any,
    *,
    token_weighting: str,
    infosft_p_bar: float,
    infosft_eps: float,
    ignore_index: int,
    token_loss_weights: Any | None = None,
) -> tuple[Any, Any]:
    """位置合わせ済み logits / labels から weighted loss sum と valid 数を返す。"""

    import torch.nn.functional as F

    valid_mask = labels.ne(ignore_index)
    valid_count = valid_mask.sum()
    flat_loss = F.cross_entropy(
        logits.contiguous().view(-1, logits.size(-1)),
        labels.contiguous().view(-1),
        ignore_index=ignore_index,
        reduction="none",
    )
    token_loss = flat_loss.view_as(labels)
    token_weight = _compute_token_weight(
        token_loss,
        token_weighting=token_weighting,
        infosft_p_bar=infosft_p_bar,
        infosft_eps=infosft_eps,
    )
    if token_loss_weights is not None:
        if token_loss_weights.shape != labels.shape:
            raise ValueError(
                f"token_loss_weights と labels の shape が一致しません: "
                f"token_loss_weights={tuple(token_loss_weights.shape)}, labels={tuple(labels.shape)}"
            )
        token_weight = token_weight * token_loss_weights.to(dtype=token_loss.dtype, device=token_loss.device)
        return (token_loss * token_weight * valid_mask).sum(), (token_weight * valid_mask).sum()
    return (token_loss * token_weight * valid_mask).sum(), valid_count


def compute_token_weighted_causal_lm_loss(
    outputs: Any,
    labels: Any,
    *,
    chunk_size: int,
    token_weighting: str = "none",
    infosft_p_bar: float = 0.93,
    infosft_eps: float = 1.0e-6,
    token_loss_weights: Any | None = None,
    ignore_index: int = -100,
) -> Any:
    """token-wise CE に DFT / InfoSFT の stop-gradient weight を掛けて計算する。"""

    if labels is None:
        raise ValueError("token weighted loss には labels が必要です。")
    if chunk_size <= 0:
        raise ValueError("loss_chunk_size は 1 以上である必要があります。")

    logits = _extract_causal_lm_logits(outputs)
    if logits.ndim < 3:
        raise ValueError(f"logits は [batch, seq, vocab] 形状を想定しています: shape={tuple(logits.shape)}")
    if labels.shape[-1] != logits.shape[-2]:
        raise ValueError(f"labels と logits の sequence 長が一致しません: labels={tuple(labels.shape)}, logits={tuple(logits.shape)}")

    mode = _normalize_token_weighting(token_weighting)
    if mode in SFT_EXPLICIT_SPAN_TOKEN_WEIGHTING_MODES and token_loss_weights is None:
        raise ValueError(f"{mode} weighting には token_loss_weights が必要です。")
    vocab_size = logits.size(-1)
    sequence_length = logits.size(-2)
    total_loss = logits.new_zeros(())
    total_count = logits.new_zeros(())

    for start in range(0, sequence_length - 1, chunk_size):
        end = min(start + chunk_size, sequence_length - 1)
        chunk_logits = logits[..., start:end, :].contiguous().view(-1, vocab_size)
        chunk_labels = labels[..., start + 1 : end + 1]
        chunk_token_loss_weights = token_loss_weights[..., start + 1 : end + 1] if token_loss_weights is not None else None
        valid_count = chunk_labels.ne(ignore_index).sum()
        if int(valid_count.item()) == 0:
            continue

        chunk_loss_sum, normalizer = _compute_aligned_token_weighted_loss_sum(
            chunk_logits,
            chunk_labels,
            token_weighting=mode,
            infosft_p_bar=infosft_p_bar,
            infosft_eps=infosft_eps,
            ignore_index=ignore_index,
            token_loss_weights=chunk_token_loss_weights,
        )
        total_loss = total_loss + chunk_loss_sum
        total_count = total_count + normalizer

    return total_loss / total_count.clamp_min(1.0)


def _linear_causal_lm_loss_chunk(
    hidden_states: Any,
    labels: Any,
    *,
    lm_head: Any,
    ignore_index: int,
    token_weighting: str,
    infosft_p_bar: float,
    infosft_eps: float,
    token_loss_weights: Any | None = None,
) -> Any:
    """1 chunk 分の hidden states から causal LM CE の sum loss を計算する。"""

    logits = lm_head(hidden_states.to(lm_head.weight.dtype)).float()
    loss_sum, _ = _compute_aligned_token_weighted_loss_sum(
        logits,
        labels,
        token_weighting=token_weighting,
        infosft_p_bar=infosft_p_bar,
        infosft_eps=infosft_eps,
        ignore_index=ignore_index,
        token_loss_weights=token_loss_weights,
    )
    return loss_sum


def compute_linear_causal_lm_loss_from_hidden_states(
    hidden_states: Any,
    labels: Any,
    *,
    lm_head: Any,
    chunk_size: int,
    checkpoint_chunks: bool,
    token_weighting: str = "none",
    infosft_p_bar: float = 0.93,
    infosft_eps: float = 1.0e-6,
    token_loss_weights: Any | None = None,
    ignore_index: int = -100,
) -> Any:
    """full logits を保持せず、hidden states と lm_head から causal LM CE を計算する。"""

    if labels is None:
        raise ValueError("linear_ce loss には labels が必要です。")
    if chunk_size <= 0:
        raise ValueError("loss_chunk_size は 1 以上である必要があります。")
    if hidden_states.ndim < 3:
        raise ValueError(f"hidden_states は [batch, seq, hidden] 形状を想定しています: shape={tuple(hidden_states.shape)}")
    if labels.shape[-1] != hidden_states.shape[-2]:
        raise ValueError(
            f"labels と hidden_states の sequence 長が一致しません: labels={tuple(labels.shape)}, "
            f"hidden_states={tuple(hidden_states.shape)}"
        )

    from torch.utils.checkpoint import checkpoint

    sequence_length = hidden_states.size(-2)
    mode = _normalize_token_weighting(token_weighting)
    if mode in SFT_EXPLICIT_SPAN_TOKEN_WEIGHTING_MODES and token_loss_weights is None:
        raise ValueError(f"{mode} weighting には token_loss_weights が必要です。")
    if token_loss_weights is not None and token_loss_weights.shape != labels.shape:
        raise ValueError(
            f"token_loss_weights と labels の shape が一致しません: "
            f"token_loss_weights={tuple(token_loss_weights.shape)}, labels={tuple(labels.shape)}"
        )
    total_loss = hidden_states.new_zeros(())
    total_count = hidden_states.new_zeros(())

    for start in range(0, sequence_length - 1, chunk_size):
        end = min(start + chunk_size, sequence_length - 1)
        chunk_hidden_states = hidden_states[..., start:end, :]
        chunk_labels = labels[..., start + 1 : end + 1]
        chunk_token_loss_weights = token_loss_weights[..., start + 1 : end + 1] if token_loss_weights is not None else None
        valid_count = chunk_labels.ne(ignore_index).sum()
        if int(valid_count.item()) == 0:
            continue

        if checkpoint_chunks:
            def checkpointed_chunk_loss(
                chunk: Any,
                *,
                bound_labels: Any = chunk_labels,
                bound_token_loss_weights: Any | None = chunk_token_loss_weights,
            ) -> Any:
                return _linear_causal_lm_loss_chunk(
                    chunk,
                    bound_labels,
                    lm_head=lm_head,
                    ignore_index=ignore_index,
                    token_weighting=mode,
                    infosft_p_bar=infosft_p_bar,
                    infosft_eps=infosft_eps,
                    token_loss_weights=bound_token_loss_weights,
                )

            chunk_loss = checkpoint(
                checkpointed_chunk_loss,
                chunk_hidden_states,
                use_reentrant=False,
            )
        else:
            chunk_loss = _linear_causal_lm_loss_chunk(
                chunk_hidden_states,
                chunk_labels,
                lm_head=lm_head,
                ignore_index=ignore_index,
                token_weighting=mode,
                infosft_p_bar=infosft_p_bar,
                infosft_eps=infosft_eps,
                token_loss_weights=chunk_token_loss_weights,
            )
        total_loss = total_loss + chunk_loss
        if chunk_token_loss_weights is None:
            total_count = total_count + valid_count
        else:
            total_count = total_count + (
                chunk_token_loss_weights.to(dtype=hidden_states.dtype, device=hidden_states.device) * chunk_labels.ne(ignore_index)
            ).sum()

    return total_loss / total_count.clamp_min(1.0)


def _iter_unwrapped_model_candidates(model: Any) -> list[Any]:
    """PEFT/DDP wrapper を薄くほどいた causal LM 候補を列挙する。"""

    candidates: list[Any] = []
    stack = [model]
    seen: set[int] = set()
    while stack:
        candidate = stack.pop(0)
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        candidates.append(candidate)

        for attr_name in ("module", "base_model", "model"):
            child = getattr(candidate, attr_name, None)
            if child is not None and id(child) not in seen:
                stack.append(child)

        get_base_model = getattr(candidate, "get_base_model", None)
        if callable(get_base_model):
            try:
                child = get_base_model()
            except TypeError:
                child = None
            if child is not None and id(child) not in seen:
                stack.append(child)
    return candidates


def resolve_linear_ce_causal_lm_model(model: Any) -> Any:
    """linear_ce loss で使う `backbone` と `lm_head` を持つ remote causal LM を見つける。"""

    for candidate in _iter_unwrapped_model_candidates(model):
        if hasattr(candidate, "backbone") and hasattr(candidate, "lm_head"):
            return candidate
    candidate_types = ", ".join(type(candidate).__name__ for candidate in _iter_unwrapped_model_candidates(model)[:8])
    raise ValueError(
        "trainer.loss_mode=linear_ce は backbone/lm_head を直接持つ remote causal LM を必要とします。"
        f" 候補: {candidate_types}"
    )


def compute_model_linear_causal_lm_loss(
    model: Any,
    inputs: dict[str, Any],
    *,
    chunk_size: int,
    checkpoint_chunks: bool,
    token_weighting: str = "none",
    infosft_p_bar: float = 0.93,
    infosft_eps: float = 1.0e-6,
    tokenizer: Any | None = None,
    trace_marker_default_weight: float = 1.0,
    trace_marker_weight: float = 3.0,
    trace_marker_targets: Sequence[str] | str | None = None,
    d0_branch_default_weight: float = 1.0,
    d0_branch_weight: float = 3.0,
) -> Any:
    """remote causal LM の full logits 経路を避け、backbone hidden states から CE を計算する。"""

    labels = inputs.get("labels")
    if labels is None:
        raise ValueError("linear_ce loss には inputs['labels'] が必要です。")

    causal_lm = resolve_linear_ce_causal_lm_model(model)
    backbone_inputs = {
        key: inputs[key]
        for key in (
            "input_ids",
            "inputs_embeds",
            "position_ids",
            "cache_params",
            "cache_position",
            "attention_mask",
        )
        if key in inputs and inputs[key] is not None
    }
    if "input_ids" not in backbone_inputs and "inputs_embeds" not in backbone_inputs:
        raise ValueError("linear_ce loss には input_ids または inputs_embeds が必要です。")

    backbone_outputs = causal_lm.backbone(
        **backbone_inputs,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    hidden_states = getattr(backbone_outputs, "last_hidden_state", None)
    if hidden_states is None:
        hidden_states = backbone_outputs[0]

    mode = _normalize_token_weighting(token_weighting)
    token_loss_weights = None
    if mode in SFT_EXPLICIT_SPAN_TOKEN_WEIGHTING_MODES:
        input_ids = inputs.get("input_ids")
        if input_ids is None:
            raise ValueError(f"{mode} weighting には inputs['input_ids'] が必要です。")
        if mode == "trace_markers":
            token_loss_weights = build_trace_marker_token_loss_weights(
                input_ids=input_ids,
                labels=labels,
                tokenizer=tokenizer,
                default_weight=trace_marker_default_weight,
                marker_weight=trace_marker_weight,
                marker_targets=trace_marker_targets,
            )
        elif mode == "d0_branch_rule_assignment":
            token_loss_weights = build_d0_branch_rule_assignment_token_loss_weights(
                input_ids=input_ids,
                labels=labels,
                tokenizer=tokenizer,
                default_weight=d0_branch_default_weight,
                branch_weight=d0_branch_weight,
            )

    return compute_linear_causal_lm_loss_from_hidden_states(
        hidden_states,
        labels,
        lm_head=causal_lm.lm_head,
        chunk_size=chunk_size,
        checkpoint_chunks=checkpoint_chunks,
        token_weighting=mode,
        infosft_p_bar=infosft_p_bar,
        infosft_eps=infosft_eps,
        token_loss_weights=token_loss_weights,
    )


def build_sft_compute_loss_func(trainer_config: SftTrainerConfig) -> Callable[[Any, Any, Any], Any] | None:
    """SFTTrainer に渡す optional compute_loss_func を構築する。"""

    loss_mode = str(trainer_config.loss_mode).strip().lower()
    token_weighting = _normalize_token_weighting(trainer_config.token_weighting)
    if loss_mode == "linear_ce":
        return None
    if token_weighting in SFT_EXPLICIT_SPAN_TOKEN_WEIGHTING_MODES:
        raise ValueError(f"trainer.token_weighting={token_weighting} は trainer.loss_mode=linear_ce でのみ対応しています。")
    if loss_mode in {"", "model", "default"} and token_weighting == "none":
        return None
    if loss_mode not in {"", "model", "default", "chunked_external"}:
        raise ValueError(f"未対応の trainer.loss_mode です: {trainer_config.loss_mode!r}")

    chunk_size = int(trainer_config.loss_chunk_size)

    def compute_loss_func(outputs: Any, labels: Any, num_items_in_batch: Any = None) -> Any:
        _ = num_items_in_batch
        if token_weighting == "none":
            return compute_chunked_causal_lm_loss(outputs, labels, chunk_size=chunk_size)
        return compute_token_weighted_causal_lm_loss(
            outputs,
            labels,
            chunk_size=chunk_size,
            token_weighting=token_weighting,
            infosft_p_bar=trainer_config.infosft_p_bar,
            infosft_eps=trainer_config.infosft_eps,
        )

    return compute_loss_func


def build_quantization_config(model_config: SftModelConfig):
    """bitsandbytes の量子化設定を必要な場合だけ返す。"""

    if model_config.load_in_4bit and model_config.load_in_8bit:
        raise ValueError("load_in_4bit と load_in_8bit は同時に有効化できません。")
    if not model_config.load_in_4bit and not model_config.load_in_8bit:
        return None

    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=model_config.load_in_4bit,
        load_in_8bit=model_config.load_in_8bit,
        bnb_4bit_quant_type=model_config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=model_config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=resolve_torch_dtype(model_config.bnb_4bit_compute_dtype),
    )


def build_peft_config(lora_config: SftLoraConfig):
    """PEFT の LoRA 設定を構築する。"""

    from peft import LoraConfig, TaskType

    target_modules = _normalize_optional_string_list(
        lora_config.target_modules,
        field_name="lora.target_modules",
    )
    if not target_modules:
        raise ValueError("lora.target_modules は 1 つ以上必要です。")
    modules_to_save = _normalize_optional_string_list(
        lora_config.modules_to_save,
        field_name="lora.modules_to_save",
    )
    target_parameters = _normalize_optional_string_list(
        lora_config.target_parameters,
        field_name="lora.target_parameters",
    )

    peft_config = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        lora_dropout=lora_config.lora_dropout,
        bias=lora_config.bias,
        task_type=getattr(TaskType, lora_config.task_type),
        target_modules=target_modules,
        target_parameters=target_parameters,
        modules_to_save=modules_to_save,
        use_rslora=lora_config.use_rslora,
    )
    peft_config.target_modules = list(target_modules)
    return peft_config


def _is_local_peft_adapter_path(model_name_or_path: str) -> bool:
    """local の PEFT adapter directory かどうかを判定する。"""

    candidate_dir = Path(model_name_or_path).expanduser()
    if not candidate_dir.is_dir():
        return False
    return (candidate_dir / DEFAULT_PEFT_ADAPTER_CONFIG_FILENAME).is_file()


def _preinitialize_cuda_for_unsloth(dtype: Any) -> None:
    """Unsloth import 前に CUDA を初期化する。"""

    import torch

    if not torch.cuda.is_available():
        return
    probe_dtype = dtype if dtype is not None else torch.bfloat16
    probe = torch.empty(1, dtype=probe_dtype, device="cuda:0")
    torch.cuda.synchronize()
    del probe


def _patch_native_nemotron_h_gradient_checkpointing_support(
    *,
    model_config: SftModelConfig,
    gradient_checkpointing: bool,
) -> None:
    """Transformers native Nemotron-H の gradient checkpointing フラグを補う。"""

    if not gradient_checkpointing:
        return
    if model_config.backend != "unsloth":
        return
    if model_config.trust_remote_code:
        return

    model_name = model_config.model_name_or_path.lower()
    if "nemotron" not in model_name:
        return

    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHPreTrainedModel

    NemotronHPreTrainedModel.supports_gradient_checkpointing = True


def _patch_remote_flash_attention_2_support(model_config: SftModelConfig) -> None:
    """remote Nemotron-H の FA2 support flag をローカルプロセス内で補う。"""

    if not model_config.trust_remote_code:
        return
    if str(model_config.attn_implementation).strip().lower() != "flash_attention_2":
        return

    try:
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
    except Exception:
        return

    config_name_or_path = _resolve_model_config_name_or_path(model_config.model_name_or_path)
    config = AutoConfig.from_pretrained(
        config_name_or_path,
        trust_remote_code=True,
    )
    auto_map = getattr(config, "auto_map", None) or {}
    class_reference = auto_map.get("AutoModelForCausalLM") or auto_map.get("AutoModel")
    if not class_reference:
        return

    model_class = get_class_from_dynamic_module(
        class_reference,
        config_name_or_path,
        trust_remote_code=True,
    )
    if model_class.__name__ != "NemotronHForCausalLM":
        return

    module = sys.modules.get(model_class.__module__)
    patch_targets = [model_class]
    if module is not None:
        for class_name in ("NemotronHPreTrainedModel", "NemotronHModel", "NemotronHForCausalLM"):
            target_class = getattr(module, class_name, None)
            if target_class is not None:
                patch_targets.append(target_class)

    for target_class in patch_targets:
        setattr(target_class, "_supports_flash_attn", True)
        setattr(target_class, "_supports_flash_attn_2", True)


def _resolve_dt_bias_checkpoint_root(model_name_or_path: str) -> Path | None:
    """Nemotron-H の dt_bias 復元元 checkpoint ディレクトリを解決する。"""

    model_path = Path(model_name_or_path).expanduser()
    if model_path.is_dir():
        adapter_config_path = model_path / DEFAULT_PEFT_ADAPTER_CONFIG_FILENAME
        if adapter_config_path.is_file():
            try:
                adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                adapter_config = {}
            base_model_name = adapter_config.get("base_model_name_or_path")
            if isinstance(base_model_name, str) and base_model_name.strip():
                return _resolve_dt_bias_checkpoint_root(base_model_name.strip())
        return model_path

    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_name_or_path, local_files_only=True))
    except Exception:
        return None


def _iter_dt_bias_safetensor_files(checkpoint_root: Path) -> list[Path]:
    index_path = checkpoint_root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            index = {}
        weight_map = index.get("weight_map")
        if isinstance(weight_map, dict):
            filenames = {
                str(filename)
                for key, filename in weight_map.items()
                if isinstance(key, str) and key.endswith(".dt_bias") and isinstance(filename, str)
            }
            return [checkpoint_root / filename for filename in sorted(filenames) if (checkpoint_root / filename).is_file()]

    single_file = checkpoint_root / "model.safetensors"
    if single_file.is_file():
        return [single_file]
    return sorted(checkpoint_root.glob("*.safetensors"))


def restore_nemotron_h_dt_bias_from_checkpoint(model: Any, model_name_or_path: str) -> dict[str, object]:
    """Nemotron-H remote code で load 後にずれる dt_bias を checkpoint 値へ戻す。"""

    checkpoint_root = _resolve_dt_bias_checkpoint_root(model_name_or_path)
    if checkpoint_root is None:
        return {"restored": 0, "checkpoint_root": None, "max_abs_diff_before": None}

    safetensor_files = _iter_dt_bias_safetensor_files(checkpoint_root)
    if not safetensor_files:
        return {"restored": 0, "checkpoint_root": str(checkpoint_root), "max_abs_diff_before": None}
    if not hasattr(model, "named_parameters"):
        return {
            "restored": 0,
            "checkpoint_root": str(checkpoint_root),
            "max_abs_diff_before": None,
            "skipped_reason": "model_has_no_named_parameters",
        }

    from safetensors import safe_open
    import torch

    named_parameters = dict(model.named_parameters())
    restored = 0
    max_abs_diff_before = 0.0
    with torch.no_grad():
        for safetensor_file in safetensor_files:
            with safe_open(safetensor_file, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if not key.endswith(".dt_bias"):
                        continue
                    parameter = named_parameters.get(key)
                    if parameter is None:
                        continue
                    source = handle.get_tensor(key)
                    before = parameter.detach().to(device="cpu", dtype=source.dtype)
                    max_abs_diff_before = max(
                        max_abs_diff_before,
                        float((before.float() - source.float()).abs().max().item()),
                    )
                    parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype))
                    restored += 1

    return {
        "restored": restored,
        "checkpoint_root": str(checkpoint_root),
        "max_abs_diff_before": max_abs_diff_before if restored else None,
    }


def merge_peft_adapter_for_vllm_eval(
    *,
    base_model_name_or_path: str,
    adapter_dir: Path,
    output_dir: Path,
    tokenizer_name_or_path: str | None = None,
    attn_implementation: str = "eager",
    max_shard_size: str = "5GB",
    force: bool = True,
) -> dict[str, object]:
    """PEFT adapter を base に merge し、vLLM 評価用 full model として保存する。"""

    import shutil

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = adapter_dir.resolve()
    output_dir = output_dir.resolve()
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter_model.safetensors がありません: {adapter_dir}")
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"出力先が既に存在します: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    tokenizer_name = tokenizer_name_or_path or str(adapter_dir)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=True,
    )
    dt_bias_restore_result = restore_nemotron_h_dt_bias_from_checkpoint(
        base_model,
        base_model_name_or_path,
    )
    if int(dt_bias_restore_result["restored"]) > 0:
        print(
            "NEMOTRON_H_DT_BIAS_RESTORED",
            json.dumps(dt_bias_restore_result, ensure_ascii=False, sort_keys=True),
        )

    peft_model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=False)
    load_result = load_resume_adapter_checkpoint(peft_model, checkpoint_dir=adapter_dir)
    verify_resume_adapter_checkpoint(peft_model, checkpoint_dir=adapter_dir)
    merged_model = peft_model.merge_and_unload(safe_merge=True)
    merged_model.eval()

    generation_config = getattr(merged_model, "generation_config", None)
    if generation_config is not None and not bool(getattr(generation_config, "do_sample", False)):
        generation_config.top_p = None
        generation_config.temperature = None
    normalize_tied_weight_metadata(merged_model)
    merged_model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )
    key_rename_count = normalize_vllm_checkpoint_key_names(output_dir)
    tokenizer.save_pretrained(output_dir)

    metadata = {
        "model": base_model_name_or_path,
        "adapter": str(adapter_dir),
        "output_dir": str(output_dir),
        "tokenizer": tokenizer_name,
        "attn_implementation": attn_implementation,
        "max_shard_size": max_shard_size,
        "load_result": load_result,
        "dt_bias_restore_result": dt_bias_restore_result,
        "vllm_key_renames": key_rename_count,
    }
    (output_dir / "merge_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[post_eval_merged_model] " + json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    return metadata


def normalize_tied_weight_metadata(model: Any) -> None:
    """remote-code model の古い tied weight metadata を Transformers 5 形式へ寄せる。"""

    for module in model.modules():
        tied = getattr(module, "_tied_weights_keys", None)
        if isinstance(tied, list):
            module._tied_weights_keys = {str(key): [] for key in tied}


def normalize_vllm_checkpoint_key_names(output_dir: Path) -> int:
    """Nemotron-H の remote-code 保存名を vLLM loader が読む保存名へ寄せる。"""

    index_path = output_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map", {})
        renamed_count = 0
        changed_shards: set[str] = set()
        new_weight_map = {}
        for key, shard_name in weight_map.items():
            new_key = normalize_vllm_weight_key(str(key))
            if new_key != key:
                renamed_count += 1
                changed_shards.add(str(shard_name))
            new_weight_map[new_key] = shard_name
        if renamed_count == 0:
            return 0
        index["weight_map"] = new_weight_map
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for shard_name in sorted(changed_shards):
            rewrite_safetensors_keys(output_dir / shard_name)
        return renamed_count

    model_path = output_dir / "model.safetensors"
    if model_path.is_file():
        return rewrite_safetensors_keys(model_path)
    raise FileNotFoundError(f"safetensors checkpoint が見つかりません: {output_dir}")


def normalize_vllm_weight_key(key: str) -> str:
    """vLLM の Nemotron-H mapper が期待する base checkpoint 互換名に戻す。"""

    return key.replace("backbone.embedding.", "backbone.embeddings.")


def rewrite_safetensors_keys(path: Path) -> int:
    """1 shard 内の tensor key を必要なものだけ置換する。"""

    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as reader:
        metadata = reader.metadata()
        renamed_count = 0
        for key in reader.keys():
            new_key = normalize_vllm_weight_key(key)
            if new_key != key:
                renamed_count += 1
            tensors[new_key] = reader.get_tensor(key)
    if renamed_count == 0:
        return 0
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, tmp_path, metadata=metadata)
    tmp_path.replace(path)
    return renamed_count


def load_model_and_tokenizer(
    *,
    model_config: SftModelConfig,
    lora_config: SftLoraConfig,
    max_length: int,
    seed: int,
    gradient_checkpointing: bool = True,
    gradient_checkpointing_mode: str = "unsloth",
):
    """backend に応じて model / tokenizer / peft_config を構築する。"""

    if model_config.backend == "unsloth":
        torch_dtype = resolve_torch_dtype(model_config.torch_dtype)
        _preinitialize_cuda_for_unsloth(torch_dtype)
        import unsloth  # noqa: F401

    model_type = resolve_model_type(model_config)
    ensure_backend_supported(backend=model_config.backend, model_type=model_type)

    if model_config.backend == "unsloth":
        from unsloth import FastLanguageModel

        normalized_gradient_checkpointing_mode = str(gradient_checkpointing_mode).strip().lower()
        if not gradient_checkpointing or normalized_gradient_checkpointing_mode == "none":
            unsloth_gradient_checkpointing = False
        elif normalized_gradient_checkpointing_mode == "unsloth":
            unsloth_gradient_checkpointing = "unsloth"
        elif normalized_gradient_checkpointing_mode == "torch":
            unsloth_gradient_checkpointing = True
        else:
            raise ValueError(
                "trainer.gradient_checkpointing_mode は 'unsloth', 'torch', 'none' のいずれかを指定してください: "
                f"{gradient_checkpointing_mode!r}"
            )
        is_local_peft_adapter = _is_local_peft_adapter_path(model_config.model_name_or_path)
        unsloth_model_name_or_path = (
            _resolve_model_config_name_or_path(model_config.model_name_or_path)
            if is_local_peft_adapter
            else model_config.model_name_or_path
        )
        _patch_native_nemotron_h_gradient_checkpointing_support(
            model_config=model_config,
            gradient_checkpointing=bool(unsloth_gradient_checkpointing),
        )
        _patch_remote_flash_attention_2_support(model_config)

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=unsloth_model_name_or_path,
            max_seq_length=max_length,
            dtype=torch_dtype,
            load_in_4bit=model_config.load_in_4bit,
            load_in_8bit=model_config.load_in_8bit,
            trust_remote_code=model_config.trust_remote_code,
            attn_implementation=model_config.attn_implementation,
            use_gradient_checkpointing=unsloth_gradient_checkpointing,
            random_state=seed,
            max_lora_rank=lora_config.r,
            unsloth_force_compile=model_config.unsloth_force_compile,
        )
        dt_bias_restore_result = restore_nemotron_h_dt_bias_from_checkpoint(model, unsloth_model_name_or_path)
        if int(dt_bias_restore_result["restored"]) > 0:
            print("NEMOTRON_H_DT_BIAS_RESTORED " + json.dumps(dt_bias_restore_result, ensure_ascii=False, sort_keys=True))
        target_modules = _normalize_optional_string_list(
            lora_config.target_modules,
            field_name="lora.target_modules",
        )
        if not target_modules:
            raise ValueError("lora.target_modules は 1 つ以上必要です。")
        modules_to_save = _normalize_optional_string_list(
            lora_config.modules_to_save,
            field_name="lora.modules_to_save",
        )
        target_parameters = _normalize_optional_string_list(
            lora_config.target_parameters,
            field_name="lora.target_parameters",
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_config.r,
            target_modules=target_modules,
            target_parameters=target_parameters,
            lora_alpha=lora_config.lora_alpha,
            lora_dropout=lora_config.lora_dropout,
            bias=lora_config.bias,
            random_state=seed,
            use_gradient_checkpointing=unsloth_gradient_checkpointing,
            max_seq_length=max_length,
            use_rslora=lora_config.use_rslora,
            modules_to_save=modules_to_save,
        )
        cast_trainable_parameters_dtype(
            model,
            resolve_torch_dtype(lora_config.trainable_dtype),
        )
        if is_local_peft_adapter:
            adapter_dir = Path(model_config.model_name_or_path).expanduser()
            load_result = load_resume_adapter_checkpoint(model, checkpoint_dir=adapter_dir)
            verify_resume_adapter_checkpoint(model, checkpoint_dir=adapter_dir)
            print(
                "LOCAL_PEFT_ADAPTER_FORCE_LOADED "
                + json.dumps(
                    {
                        "adapter_dir": str(adapter_dir),
                        "loaded_tensors": load_result["loaded_tensors"],
                        "missing_tensors": load_result["missing_tensors"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        if model_config.trust_remote_code and model_config.remote_moe_fastpath:
            from nvidia_nemotron_model_reasoning_challenge.remote_moe_fastpath import (
                install_remote_nemotron_moe_fastpath,
            )

            install_remote_nemotron_moe_fastpath(
                model,
                mode=model_config.remote_moe_fastpath,
                validate=model_config.remote_moe_fastpath_validate,
            )
        peft_config = None
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer_name_or_path = model_config.tokenizer_name_or_path or model_config.model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            trust_remote_code=model_config.trust_remote_code,
            use_fast=model_config.use_fast_tokenizer,
        )

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": model_config.trust_remote_code,
            "low_cpu_mem_usage": model_config.low_cpu_mem_usage,
        }
        quantization_config = build_quantization_config(model_config)
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
        torch_dtype = resolve_torch_dtype(model_config.torch_dtype)
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        if model_config.attn_implementation is not None:
            model_kwargs["attn_implementation"] = model_config.attn_implementation
        if model_config.device_map is not None:
            model_kwargs["device_map"] = model_config.device_map

        model = AutoModelForCausalLM.from_pretrained(
            model_config.model_name_or_path,
            **model_kwargs,
        )
        dt_bias_restore_result = restore_nemotron_h_dt_bias_from_checkpoint(model, model_config.model_name_or_path)
        if int(dt_bias_restore_result["restored"]) > 0:
            print("NEMOTRON_H_DT_BIAS_RESTORED " + json.dumps(dt_bias_restore_result, ensure_ascii=False, sort_keys=True))
        peft_config = build_peft_config(lora_config)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model.config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id

    return model, tokenizer, peft_config, model_type


def build_trainer_arguments(
    *,
    trainer_config: SftTrainerConfig,
    experiment_config: SftExperimentConfig,
    has_eval_dataset: bool,
):
    """TRL の SFTConfig を構築する。"""

    from trl import SFTConfig

    eval_strategy = trainer_config.eval_strategy if has_eval_dataset else "no"
    report_to: list[str] | str | None
    if not trainer_config.report_to:
        report_to = None
    elif len(trainer_config.report_to) == 1:
        report_to = trainer_config.report_to[0]
    else:
        report_to = trainer_config.report_to

    metric_for_best_model = (
        str(trainer_config.metric_for_best_model).strip() or None
        if trainer_config.metric_for_best_model is not None
        else None
    )
    if has_eval_dataset and trainer_config.load_best_model_at_end and metric_for_best_model is None:
        raise ValueError("load_best_model_at_end=true の場合は metric_for_best_model を指定してください。")

    experiment_output_dir = Path(experiment_config.output_dir)
    return SFTConfig(
        output_dir=str(resolve_sft_checkpoint_dir(experiment_output_dir)),
        run_name=experiment_config.run_name or experiment_config.name,
        logging_dir=str(experiment_output_dir / "logs"),
        per_device_train_batch_size=trainer_config.per_device_train_batch_size,
        per_device_eval_batch_size=trainer_config.per_device_eval_batch_size,
        gradient_accumulation_steps=trainer_config.gradient_accumulation_steps,
        num_train_epochs=trainer_config.num_train_epochs,
        max_steps=trainer_config.max_steps,
        learning_rate=trainer_config.learning_rate,
        lr_scheduler_type=trainer_config.lr_scheduler_type,
        lr_scheduler_kwargs=trainer_config.lr_scheduler_kwargs,
        warmup_ratio=trainer_config.warmup_ratio,
        weight_decay=trainer_config.weight_decay,
        max_grad_norm=trainer_config.max_grad_norm,
        logging_steps=trainer_config.logging_steps,
        logging_strategy=trainer_config.logging_strategy,
        save_steps=trainer_config.save_steps,
        save_strategy=trainer_config.save_strategy,
        save_only_model=trainer_config.save_only_model,
        save_total_limit=trainer_config.save_total_limit,
        eval_steps=trainer_config.eval_steps if has_eval_dataset else None,
        eval_strategy=eval_strategy,
        load_best_model_at_end=trainer_config.load_best_model_at_end if has_eval_dataset else False,
        metric_for_best_model=metric_for_best_model if has_eval_dataset else None,
        greater_is_better=trainer_config.greater_is_better if has_eval_dataset else None,
        prediction_loss_only=trainer_config.prediction_loss_only if has_eval_dataset else False,
        gradient_checkpointing=trainer_config.gradient_checkpointing
        and str(trainer_config.gradient_checkpointing_mode).strip().lower() != "none",
        gradient_checkpointing_kwargs=trainer_config.gradient_checkpointing_kwargs,
        bf16=trainer_config.bf16,
        fp16=trainer_config.fp16,
        torch_empty_cache_steps=trainer_config.torch_empty_cache_steps,
        torch_compile=trainer_config.torch_compile,
        torch_compile_backend=trainer_config.torch_compile_backend,
        torch_compile_mode=trainer_config.torch_compile_mode,
        max_length=trainer_config.max_length,
        packing=trainer_config.packing,
        dataset_num_proc=trainer_config.dataset_num_proc,
        dataloader_num_workers=trainer_config.dataloader_num_workers,
        dataloader_pin_memory=trainer_config.dataloader_pin_memory,
        seed=trainer_config.seed,
        optim=trainer_config.optim,
        report_to=report_to,
    )


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    match = re.search(r"checkpoint-(\d+)$", path.name)
    if match is not None:
        return (1, int(match.group(1)), path.name)
    return (0, 0, path.name)
