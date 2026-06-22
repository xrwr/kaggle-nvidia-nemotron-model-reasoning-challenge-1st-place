from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset

from nvidia_nemotron_model_reasoning_challenge.eval.metric import extract_final_answer, verify
from nvidia_nemotron_model_reasoning_challenge.sft import (
    SFT_ANSWER_COLUMN,
    SFT_COMPLETION_COLUMN,
    SFT_MESSAGES_COLUMN,
    SFT_PROMPT_COLUMN,
    SFT_QUESTION_COLUMN,
    SFT_REASONING_COLUMN,
    SftDataConfig,
    SftExperimentConfig,
    SftResolvedDataFiles,
    _is_empty_sft_value,
    _normalize_sft_frame_columns,
    _normalize_sft_messages_value,
    _normalize_sft_prompt_completion_value,
    _resolve_sft_record_id,
    read_sft_frame,
    resolve_sft_data_files,
    select_sft_source_records,
    shuffle_sft_records,
    split_sft_records,
)

DEFAULT_GRPO_OUTPUT_ROOT = Path("outputs/grpo")
DEFAULT_GRPO_RUN_NAME_PREFIX = "grpo"
DEFAULT_GRPO_CHECKPOINT_DIRNAME = "checkpoints"
DEFAULT_GRPO_ADAPTER_DIRNAME = "adapter"
GRPO_STEP_RULE_PATTERN = re.compile(r"^\s*Step(?P<step>\d+):\s+(?P<row_id>[A-Z])\s+(?P<rule>[a-zA-Z0-9_]+)\s*$")
GRPO_KEEP_MARKER_PATTERN = re.compile(r"^\s*(?P<marker>\S+)keep\s*$")


@dataclass(slots=True)
class GrpoDataConfig:
    """GRPO 用データ整形設定。"""

    train_file: str | None = None
    eval_file: str | None = None
    train_dir: str | None = "data/generated/064_equation_symbolic_exhaustive_u4_v2_30k_join10_train_symbols/train"
    eval_dir: str | None = "data/generated/064_equation_symbolic_exhaustive_u4_v2_30k_join10_train_symbols/val"
    source_dir: str | None = None
    subset_names: list[str] | None = None
    validation_size: float | int | None = None
    shuffle_seed: int = 3407
    require_train_oracle_step_rules: bool = False


@dataclass(slots=True)
class GrpoExperimentConfig(SftExperimentConfig):
    """GRPO run の出力設定。"""

    name: str = "001_boxed_match"
    output_dir: str | None = None
    run_name: str | None = None


@dataclass(slots=True)
class GrpoTrainerConfig:
    """TRL GRPOConfig に渡す学習設定。"""

    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_train_epochs: float = 1.0
    max_steps: int = 10
    learning_rate: float = 1.0e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    logging_steps: int | float = 1
    save_steps: int | float = 5
    eval_steps: int | float | None = None
    save_only_model: bool = False
    save_total_limit: int = 2
    logging_strategy: str = "steps"
    save_strategy: str = "steps"
    eval_strategy: str = "no"
    gradient_checkpointing: bool = True
    gradient_checkpointing_mode: str = "unsloth"
    gradient_checkpointing_kwargs: dict[str, Any] = field(default_factory=lambda: {"use_reentrant": False})
    bf16: bool | None = True
    fp16: bool = False
    torch_empty_cache_steps: int | None = None
    torch_compile: bool = False
    torch_compile_backend: str | None = None
    torch_compile_mode: str | None = None
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    seed: int = 3407
    optim: str = "adamw_bnb_8bit"
    report_to: list[str] = field(default_factory=lambda: ["wandb"])
    resume_from_checkpoint: str | None = None
    auto_resume_from_checkpoint: bool = True
    remove_unused_columns: bool = False
    max_prompt_length: int | None = 4096
    num_generations: int = 4
    max_completion_length: int | None = 512
    generation_batch_size: int | None = None
    steps_per_generation: int | None = None
    ds3_gather_for_generation: bool = True
    shuffle_dataset: bool = True
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None
    min_p: float | None = None
    generation_kwargs: dict[str, Any] | None = None
    repetition_penalty: float = 1.0
    use_transformers_paged: bool = False
    cache_implementation: str | None = None
    use_vllm: bool = False
    vllm_mode: str = "server"
    vllm_model_impl: str = "vllm"
    vllm_enable_sleep_mode: bool = False
    vllm_enforce_eager: bool = False
    vllm_guided_decoding_regex: str | None = None
    vllm_server_base_url: str | None = None
    vllm_server_host: str = "0.0.0.0"
    vllm_server_port: int = 8000
    vllm_server_timeout: float = 240.0
    vllm_gpu_memory_utilization: float = 0.3
    vllm_tensor_parallel_size: int = 1
    beta: float = 0.0
    num_iterations: int = 1
    epsilon: float = 0.2
    delta: float | None = None
    epsilon_high: float | None = None
    importance_sampling_level: str = "token"
    reward_weights: list[float] | None = None
    scale_rewards: str = "group"
    loss_type: str = "dapo"
    mask_truncated_completions: bool = False
    sync_ref_model: bool = False
    ref_model_mixup_alpha: float = 0.6
    ref_model_sync_steps: int = 512
    top_entropy_quantile: float = 1.0
    use_liger_loss: bool = False
    vllm_importance_sampling_correction: bool = False
    vllm_importance_sampling_cap: float = 2.0
    log_completions: bool = True
    num_completions_to_print: int | None = 4
    wandb_log_unique_prompts: bool | None = False


@dataclass(slots=True)
class GrpoRewardConfig:
    """GRPO reward の選択とスケール設定。"""

    name: str = "boxed_answer_match"
    correct_reward: float = 1.0
    incorrect_reward: float = 0.0
    step_rule_weight: float = 0.6
    keep_marker_weight: float = 0.4


def resolve_grpo_output_dir(*, experiment_name: str, output_dir: str | None) -> str:
    """experiment 名から既定の出力先を解決する。"""

    stripped_output_dir = (output_dir or "").strip()
    if stripped_output_dir:
        return stripped_output_dir
    return str(DEFAULT_GRPO_OUTPUT_ROOT / experiment_name)


def resolve_grpo_run_name(*, experiment_name: str, run_name: str | None) -> str:
    """experiment 名から既定の run 名を解決する。"""

    stripped_run_name = (run_name or "").strip()
    if stripped_run_name:
        return stripped_run_name
    return f"{DEFAULT_GRPO_RUN_NAME_PREFIX}_{experiment_name}"


def resolve_grpo_checkpoint_dir(output_dir: Path) -> Path:
    """実験 root 配下の checkpoint 保存先を返す。"""

    return output_dir / DEFAULT_GRPO_CHECKPOINT_DIRNAME


def resolve_grpo_adapter_dir(output_dir: Path) -> Path:
    """最終 LoRA adapter と tokenizer の保存先を返す。"""

    return output_dir / DEFAULT_GRPO_ADAPTER_DIRNAME


def normalize_grpo_experiment_config(config: GrpoExperimentConfig) -> GrpoExperimentConfig:
    """省略可能な experiment 設定を実行時の具体値へ正規化する。"""

    experiment_name = config.name.strip()
    if not experiment_name:
        raise ValueError("experiment.name は空にできません。")

    config.name = experiment_name
    config.output_dir = resolve_grpo_output_dir(
        experiment_name=experiment_name,
        output_dir=config.output_dir,
    )
    config.run_name = resolve_grpo_run_name(
        experiment_name=experiment_name,
        run_name=config.run_name,
    )
    return config


def build_grpo_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """学習用 DataFrame を TRL GRPO 用の prompt / answer 形式へ変換する。"""

    normalized = _normalize_sft_frame_columns(frame)

    records: list[dict[str, Any]] = []
    for row in normalized.itertuples(index=False):
        row_dict = row._asdict()
        record_id = _resolve_sft_record_id(row_dict)
        if not record_id:
            raise ValueError("空の id は許可されません。")

        if SFT_MESSAGES_COLUMN in normalized.columns:
            records.append(_build_grpo_record_from_messages(row_dict, record_id=record_id))
            continue

        if SFT_PROMPT_COLUMN in normalized.columns and SFT_COMPLETION_COLUMN in normalized.columns:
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
            records.append(
                {
                    "id": record_id,
                    "prompt": prompt,
                    "answer": _extract_grpo_reference_answer(
                        completion,
                        record_id=record_id,
                        field_name=SFT_COMPLETION_COLUMN,
                        allow_unboxed=False,
                    ),
                    "oracle_step_rules": extract_grpo_step_rules(completion),
                    "oracle_step_keep_markers": extract_grpo_step_keep_markers(completion),
                }
            )
            continue

        if SFT_PROMPT_COLUMN in normalized.columns and SFT_ANSWER_COLUMN in normalized.columns:
            prompt = _normalize_sft_prompt_completion_value(
                row_dict[SFT_PROMPT_COLUMN],
                field_name=SFT_PROMPT_COLUMN,
                record_id=record_id,
            )
            records.append(
                {
                    "id": record_id,
                    "prompt": prompt,
                    "answer": _extract_grpo_reference_answer(
                        row_dict[SFT_ANSWER_COLUMN],
                        record_id=record_id,
                        field_name=SFT_ANSWER_COLUMN,
                        allow_unboxed=True,
                    ),
                    "oracle_step_rules": [],
                    "oracle_step_keep_markers": [],
                }
            )
            continue

        legacy_columns = {SFT_QUESTION_COLUMN, SFT_REASONING_COLUMN, SFT_ANSWER_COLUMN}
        if legacy_columns.issubset(normalized.columns):
            prompt = str(row_dict[SFT_QUESTION_COLUMN]).strip()
            if _is_empty_sft_value(prompt):
                raise ValueError(f"id={record_id} の prompt が空です。")
            records.append(
                {
                    "id": record_id,
                    "prompt": prompt,
                    "answer": _extract_grpo_reference_answer(
                        row_dict[SFT_ANSWER_COLUMN],
                        record_id=record_id,
                        field_name=SFT_ANSWER_COLUMN,
                        allow_unboxed=True,
                    ),
                    "oracle_step_rules": [],
                    "oracle_step_keep_markers": [],
                }
            )
            continue

        raise ValueError(
            "GRPO 用データに必要な列が不足しています。"
            " messages、prompt/completion、prompt/answer、互換用 question/reasoning/answer のいずれかが必要です。"
            f" columns={sorted(normalized.columns)}"
        )
    return records


def load_grpo_datasets(
    data_config: GrpoDataConfig,
    *,
    resolved_data_files: SftResolvedDataFiles | None = None,
    to_absolute_path_fn: Any | None = None,
) -> tuple[Dataset, Dataset | dict[str, Dataset] | None]:
    """設定に基づき train/eval Dataset を構築する。"""

    sft_data_config = _to_sft_data_config(data_config)
    data_files = resolved_data_files or resolve_sft_data_files(
        sft_data_config,
        to_absolute_path_fn=to_absolute_path_fn,
    )

    source_file_map = {
        dataset_name: data_path
        for dataset_name, data_path in zip(data_files.source_dataset_names, data_files.source_files, strict=True)
    }

    if source_file_map:
        train_frame = _concatenate_grpo_frames(
            [
                select_sft_source_records(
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
        train_frame = _concatenate_grpo_frames([read_sft_frame(data_path) for data_path in data_files.train_files])
    train_records = build_grpo_records(train_frame)
    train_records = filter_grpo_train_records(train_records, data_config)

    if data_files.eval_source_kind == "file":
        if source_file_map:
            eval_frame = select_sft_source_records(
                selection_frame=read_sft_frame(data_files.eval_files[0]),
                source_frame=read_sft_frame(source_file_map[data_files.eval_dataset_names[0]]),
            )
        else:
            eval_frame = read_sft_frame(data_files.eval_files[0])
        eval_records = build_grpo_records(eval_frame)
        train_records = shuffle_sft_records(train_records, seed=data_config.shuffle_seed)
        eval_dataset: Dataset | dict[str, Dataset] | None = Dataset.from_list(eval_records)
    elif data_files.eval_source_kind == "directory":
        train_records = shuffle_sft_records(train_records, seed=data_config.shuffle_seed)
        if source_file_map:
            eval_dataset = {
                dataset_name: Dataset.from_list(
                    build_grpo_records(
                        select_sft_source_records(
                            selection_frame=read_sft_frame(selection_path),
                            source_frame=read_sft_frame(source_file_map[dataset_name]),
                        )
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
                dataset_name: Dataset.from_list(build_grpo_records(read_sft_frame(data_path)))
                for dataset_name, data_path in zip(
                    data_files.eval_dataset_names,
                    data_files.eval_files,
                    strict=True,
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

    return Dataset.from_list(train_records), eval_dataset


def filter_grpo_train_records(
    records: Sequence[dict[str, Any]],
    data_config: GrpoDataConfig,
) -> list[dict[str, Any]]:
    """train 用 GRPO record を data config に従って絞り込む。"""

    if not data_config.require_train_oracle_step_rules:
        return [dict(record) for record in records]

    filtered_records = [
        dict(record)
        for record in records
        if _has_oracle_step_rules(record)
    ]
    if not filtered_records:
        raise ValueError("require_train_oracle_step_rules=true ですが、対象 train record が 0 件です。")
    return filtered_records


def _has_oracle_step_rules(record: Mapping[str, Any]) -> bool:
    """GRPO record が Step rule oracle を持つかを判定する。"""

    oracle_step_rules = record.get("oracle_step_rules")
    return isinstance(oracle_step_rules, Sequence) and not isinstance(oracle_step_rules, str) and len(oracle_step_rules) > 0


def resolve_grpo_data_files(
    data_config: GrpoDataConfig,
    *,
    to_absolute_path_fn: Any | None = None,
) -> SftResolvedDataFiles:
    """GRPO data config から実際に使う source files を解決する。"""

    return resolve_sft_data_files(
        _to_sft_data_config(data_config),
        to_absolute_path_fn=to_absolute_path_fn,
    )


def build_grpo_trainer_arguments_kwargs(
    *,
    trainer_config: GrpoTrainerConfig,
    experiment_config: GrpoExperimentConfig,
    has_eval_dataset: bool,
) -> dict[str, Any]:
    """GRPOConfig に渡す kwargs を、TRL import なしで組み立てる。"""

    eval_strategy = trainer_config.eval_strategy if has_eval_dataset else "no"
    report_to: list[str] | str | None
    if not trainer_config.report_to:
        report_to = None
    elif len(trainer_config.report_to) == 1:
        report_to = trainer_config.report_to[0]
    else:
        report_to = trainer_config.report_to

    experiment_output_dir = Path(str(experiment_config.output_dir))
    kwargs: dict[str, Any] = {
        "output_dir": str(resolve_grpo_checkpoint_dir(experiment_output_dir)),
        "run_name": experiment_config.run_name or experiment_config.name,
        "logging_dir": str(experiment_output_dir / "logs"),
        "per_device_train_batch_size": trainer_config.per_device_train_batch_size,
        "per_device_eval_batch_size": trainer_config.per_device_eval_batch_size,
        "gradient_accumulation_steps": trainer_config.gradient_accumulation_steps,
        "num_train_epochs": trainer_config.num_train_epochs,
        "max_steps": trainer_config.max_steps,
        "learning_rate": trainer_config.learning_rate,
        "lr_scheduler_type": trainer_config.lr_scheduler_type,
        "warmup_ratio": trainer_config.warmup_ratio,
        "weight_decay": trainer_config.weight_decay,
        "max_grad_norm": trainer_config.max_grad_norm,
        "logging_steps": trainer_config.logging_steps,
        "logging_strategy": trainer_config.logging_strategy,
        "save_steps": trainer_config.save_steps,
        "save_strategy": trainer_config.save_strategy,
        "save_only_model": trainer_config.save_only_model,
        "save_total_limit": trainer_config.save_total_limit,
        "eval_steps": trainer_config.eval_steps if has_eval_dataset else None,
        "eval_strategy": eval_strategy,
        "gradient_checkpointing": trainer_config.gradient_checkpointing
        and str(trainer_config.gradient_checkpointing_mode).strip().lower() != "none",
        "gradient_checkpointing_kwargs": trainer_config.gradient_checkpointing_kwargs,
        "bf16": trainer_config.bf16,
        "fp16": trainer_config.fp16,
        "torch_empty_cache_steps": trainer_config.torch_empty_cache_steps,
        "torch_compile": trainer_config.torch_compile,
        "torch_compile_backend": trainer_config.torch_compile_backend,
        "torch_compile_mode": trainer_config.torch_compile_mode,
        "dataloader_num_workers": trainer_config.dataloader_num_workers,
        "dataloader_pin_memory": trainer_config.dataloader_pin_memory,
        "seed": trainer_config.seed,
        "optim": trainer_config.optim,
        "report_to": report_to,
        "remove_unused_columns": trainer_config.remove_unused_columns,
        "max_prompt_length": trainer_config.max_prompt_length,
        "num_generations": trainer_config.num_generations,
        "max_completion_length": trainer_config.max_completion_length,
        "generation_batch_size": trainer_config.generation_batch_size,
        "steps_per_generation": trainer_config.steps_per_generation,
        "ds3_gather_for_generation": trainer_config.ds3_gather_for_generation,
        "shuffle_dataset": trainer_config.shuffle_dataset,
        "temperature": trainer_config.temperature,
        "top_p": trainer_config.top_p,
        "top_k": trainer_config.top_k,
        "min_p": trainer_config.min_p,
        "generation_kwargs": trainer_config.generation_kwargs,
        "repetition_penalty": trainer_config.repetition_penalty,
        "use_transformers_paged": trainer_config.use_transformers_paged,
        "cache_implementation": trainer_config.cache_implementation,
        "use_vllm": trainer_config.use_vllm,
        "vllm_mode": trainer_config.vllm_mode,
        "vllm_model_impl": trainer_config.vllm_model_impl,
        "vllm_enable_sleep_mode": trainer_config.vllm_enable_sleep_mode,
        "vllm_guided_decoding_regex": trainer_config.vllm_guided_decoding_regex,
        "vllm_server_base_url": trainer_config.vllm_server_base_url,
        "vllm_server_host": trainer_config.vllm_server_host,
        "vllm_server_port": trainer_config.vllm_server_port,
        "vllm_server_timeout": trainer_config.vllm_server_timeout,
        "vllm_gpu_memory_utilization": trainer_config.vllm_gpu_memory_utilization,
        "vllm_tensor_parallel_size": trainer_config.vllm_tensor_parallel_size,
        "beta": trainer_config.beta,
        "num_iterations": trainer_config.num_iterations,
        "epsilon": trainer_config.epsilon,
        "delta": trainer_config.delta,
        "epsilon_high": trainer_config.epsilon_high,
        "importance_sampling_level": trainer_config.importance_sampling_level,
        "reward_weights": trainer_config.reward_weights,
        "scale_rewards": trainer_config.scale_rewards,
        "loss_type": trainer_config.loss_type,
        "mask_truncated_completions": trainer_config.mask_truncated_completions,
        "sync_ref_model": trainer_config.sync_ref_model,
        "ref_model_mixup_alpha": trainer_config.ref_model_mixup_alpha,
        "ref_model_sync_steps": trainer_config.ref_model_sync_steps,
        "top_entropy_quantile": trainer_config.top_entropy_quantile,
        "use_liger_loss": trainer_config.use_liger_loss,
        "vllm_importance_sampling_correction": trainer_config.vllm_importance_sampling_correction,
        "vllm_importance_sampling_cap": trainer_config.vllm_importance_sampling_cap,
        "log_completions": trainer_config.log_completions,
        "num_completions_to_print": trainer_config.num_completions_to_print,
        "wandb_log_unique_prompts": trainer_config.wandb_log_unique_prompts,
    }
    return {key: value for key, value in kwargs.items() if value is not None}


def build_grpo_trainer_arguments(
    *,
    trainer_config: GrpoTrainerConfig,
    experiment_config: GrpoExperimentConfig,
    has_eval_dataset: bool,
):
    """TRL の GRPOConfig を構築する。"""

    try:
        from trl import GRPOConfig
    except Exception as exc:  # pragma: no cover - 環境依存の import error を明示する
        raise RuntimeError(
            "TRL GRPOConfig の import に失敗しました。GRPO 実学習には TRL の GRPO 依存関係が必要です。"
        ) from exc

    return GRPOConfig(
        **build_grpo_trainer_arguments_kwargs(
            trainer_config=trainer_config,
            experiment_config=experiment_config,
            has_eval_dataset=has_eval_dataset,
        )
    )


def build_grpo_reward_function(config: GrpoRewardConfig):
    """reward config から TRL に渡す callable を構築する。"""

    if config.name not in {"boxed_answer_match", "step_rule_prefix_match", "step_rule_prefix_with_keep_match"}:
        raise ValueError(f"未対応の GRPO reward です: {config.name}")
    correct_reward = config.correct_reward
    incorrect_reward = config.incorrect_reward
    if config.name == "step_rule_prefix_with_keep_match":

        def step_rule_prefix_with_keep_match(*args: Any, **kwargs: Any) -> list[float]:
            return step_rule_prefix_with_keep_match_reward(
                *args,
                **kwargs,
                correct_reward=correct_reward,
                incorrect_reward=incorrect_reward,
                step_rule_weight=config.step_rule_weight,
                keep_marker_weight=config.keep_marker_weight,
            )

        return step_rule_prefix_with_keep_match

    if config.name == "step_rule_prefix_match":

        def step_rule_prefix_match(*args: Any, **kwargs: Any) -> list[float]:
            return step_rule_prefix_match_reward(
                *args,
                **kwargs,
                correct_reward=correct_reward,
                incorrect_reward=incorrect_reward,
            )

        return step_rule_prefix_match

    def boxed_answer_match(*args: Any, **kwargs: Any) -> list[float]:
        return boxed_answer_match_reward(
            *args,
            **kwargs,
            correct_reward=correct_reward,
            incorrect_reward=incorrect_reward,
        )

    return boxed_answer_match


def _build_grpo_record_from_messages(row_dict: dict[str, Any], *, record_id: str) -> dict[str, Any]:
    """messages 形式の SFT record から GRPO record を作る。"""

    messages = _normalize_sft_messages_value(
        row_dict[SFT_MESSAGES_COLUMN],
        field_name=SFT_MESSAGES_COLUMN,
        record_id=record_id,
    )
    assistant_indices = [index for index, message in enumerate(messages) if message.get("role") == "assistant"]
    if not assistant_indices:
        raise ValueError(f"id={record_id} の messages に assistant 応答がありません。")
    assistant_index = assistant_indices[-1]
    prompt_messages = messages[:assistant_index]
    if not prompt_messages:
        raise ValueError(f"id={record_id} の prompt messages が空です。")

    assistant_message = messages[assistant_index]
    answer_source = str(assistant_message.get("content") or assistant_message.get("reasoning_content") or "")
    reasoning_source = str(assistant_message.get("reasoning_content") or "")
    return {
        "id": record_id,
        "prompt": prompt_messages,
        "answer": _extract_grpo_reference_answer(
            answer_source,
            record_id=record_id,
            field_name=f"{SFT_MESSAGES_COLUMN}[{assistant_index}].content",
            allow_unboxed=False,
        ),
        "oracle_step_rules": extract_grpo_step_rules(reasoning_source),
        "oracle_step_keep_markers": extract_grpo_step_keep_markers(reasoning_source),
    }


def _extract_grpo_reference_answer(
    raw_value: Any,
    *,
    record_id: str,
    field_name: str,
    allow_unboxed: bool,
) -> str:
    """completion / answer 欄から boxed answer を取り出す。"""

    if isinstance(raw_value, list):
        if not raw_value:
            raise ValueError(f"id={record_id} の {field_name} が空 list です。")
        raw_text = str(raw_value[-1].get("content", "")) if isinstance(raw_value[-1], Mapping) else str(raw_value[-1])
    else:
        raw_text = str(raw_value)
    raw_text = raw_text.strip()
    if not raw_text:
        raise ValueError(f"id={record_id} の {field_name} が空です。")

    if r"\boxed" in raw_text:
        answer = extract_final_answer(raw_text)
    elif allow_unboxed:
        answer = raw_text
    else:
        answer = ""

    if not answer:
        raise ValueError(f"id={record_id} の {field_name} から boxed answer を抽出できません。")
    return answer


def _concatenate_grpo_frames(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """複数の DataFrame を 1 つにまとめる。"""

    if not frames:
        raise ValueError("train 用データが 1 件もありません。")
    if len(frames) == 1:
        return frames[0].copy()
    return pd.concat(frames, ignore_index=True)


def _to_sft_data_config(config: GrpoDataConfig) -> SftDataConfig:
    """GRPO data config を既存 SFT resolver で扱える形に変換する。"""

    return SftDataConfig(
        train_file=config.train_file,
        eval_file=config.eval_file,
        train_dir=config.train_dir,
        eval_dir=config.eval_dir,
        source_dir=config.source_dir,
        subset_names=config.subset_names,
        validation_size=config.validation_size,
        shuffle_seed=config.shuffle_seed,
    )


def boxed_answer_match_reward(
    completions: Sequence[Any],
    answer: str | Sequence[str] | None = None,
    *,
    answers: str | Sequence[str] | None = None,
    correct_reward: float = 1.0,
    incorrect_reward: float = 0.0,
    **_: Any,
) -> list[float]:
    r"""GRPO 用に、抽出した ``\boxed{}`` 回答が正解と一致するかだけを報酬にする。

    TRL の reward function から渡される completion は、文字列の場合と chat message
    の list の場合があるため、最後の assistant content を同じ評価器へ通す。
    """

    reference_answers = _normalize_reference_answers(
        completion_count=len(completions),
        answer=answer if answer is not None else answers,
    )
    rewards: list[float] = []
    for completion, reference_answer in zip(completions, reference_answers, strict=True):
        completion_text = _completion_to_text(completion)
        prediction = extract_final_answer(completion_text)
        rewards.append(correct_reward if verify(reference_answer, prediction) else incorrect_reward)
    return rewards


def step_rule_prefix_match_reward(
    completions: Sequence[Any],
    oracle_step_rules: Sequence[str] | Sequence[Sequence[str]] | None = None,
    *,
    correct_reward: float = 1.0,
    incorrect_reward: float = 0.0,
    **_: Any,
) -> list[float]:
    """Search の ``StepN: row rule`` 列が teacher prefix と一致する割合を報酬にする。"""

    oracle_step_rules_by_completion = _normalize_oracle_step_rules(
        completion_count=len(completions),
        oracle_step_rules=oracle_step_rules,
    )
    rewards: list[float] = []
    for completion, reference_steps in zip(completions, oracle_step_rules_by_completion, strict=True):
        completion_steps = extract_grpo_step_rules(_completion_to_text(completion))
        prefix_fraction = _compute_step_rule_prefix_fraction(
            completion_steps=completion_steps,
            reference_steps=reference_steps,
        )
        rewards.append(incorrect_reward + (correct_reward - incorrect_reward) * prefix_fraction)
    return rewards


def step_rule_prefix_with_keep_match_reward(
    completions: Sequence[Any],
    oracle_step_rules: Sequence[str] | Sequence[Sequence[str]] | None = None,
    oracle_step_keep_markers: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]] | None = None,
    *,
    correct_reward: float = 1.0,
    incorrect_reward: float = 0.0,
    step_rule_weight: float = 0.6,
    keep_marker_weight: float = 0.4,
    **_: Any,
) -> list[float]:
    """Step prefix に一致した範囲内の ``keep`` marker 一致も少しだけ報酬に足す。"""

    oracle_step_rules_by_completion = _normalize_oracle_step_rules(
        completion_count=len(completions),
        oracle_step_rules=oracle_step_rules,
    )
    oracle_keep_markers_by_completion = _normalize_oracle_step_keep_markers(
        completion_count=len(completions),
        oracle_step_keep_markers=oracle_step_keep_markers,
    )
    rewards: list[float] = []
    for completion, reference_steps, reference_keep_markers in zip(
        completions,
        oracle_step_rules_by_completion,
        oracle_keep_markers_by_completion,
        strict=True,
    ):
        completion_text = _completion_to_text(completion)
        completion_steps = extract_grpo_step_rules(completion_text)
        matched_prefix_steps = _count_step_rule_prefix_matches(
            completion_steps=completion_steps,
            reference_steps=reference_steps,
        )
        step_fraction = _step_rule_fraction_from_match_count(
            matched_steps=matched_prefix_steps,
            reference_steps=reference_steps,
        )
        keep_fraction = _compute_keep_marker_prefix_fraction(
            completion_keep_markers=extract_grpo_step_keep_markers(completion_text),
            reference_keep_markers=reference_keep_markers,
            matched_prefix_steps=matched_prefix_steps,
        )
        reward_fraction = _weighted_reward_fraction(
            step_fraction=step_fraction,
            keep_fraction=keep_fraction,
            step_rule_weight=step_rule_weight,
            keep_marker_weight=keep_marker_weight,
        )
        rewards.append(incorrect_reward + (correct_reward - incorrect_reward) * reward_fraction)
    return rewards


def extract_grpo_step_rules(text: str | None) -> list[str]:
    """trace から ``StepN: <row_id> <rule>`` の row/rule 列だけを抽出する。"""

    if not text:
        return []
    step_rules: list[str] = []
    for line in str(text).splitlines():
        match = GRPO_STEP_RULE_PATTERN.match(line)
        if match is None:
            continue
        step_rules.append(f"{match.group('row_id')} {match.group('rule')}")
    return step_rules


def extract_grpo_step_keep_markers(text: str | None) -> list[list[str]]:
    """trace から各 Step 内の ``<marker>keep`` 行を抽出する。"""

    if not text:
        return []
    step_keep_markers: list[list[str]] = []
    current_step_markers: list[str] | None = None
    for line in str(text).splitlines():
        if GRPO_STEP_RULE_PATTERN.match(line) is not None:
            current_step_markers = []
            step_keep_markers.append(current_step_markers)
            continue
        if current_step_markers is None:
            continue
        match = GRPO_KEEP_MARKER_PATTERN.match(line)
        if match is None:
            continue
        current_step_markers.append(match.group("marker"))
    return step_keep_markers


def _compute_step_rule_prefix_fraction(
    *,
    completion_steps: Sequence[str],
    reference_steps: Sequence[str],
) -> float:
    """先頭から連続一致した step 数を teacher step 数で割る。"""

    if not reference_steps:
        return 0.0
    matched_steps = _count_step_rule_prefix_matches(completion_steps=completion_steps, reference_steps=reference_steps)
    return _step_rule_fraction_from_match_count(matched_steps=matched_steps, reference_steps=reference_steps)


def _count_step_rule_prefix_matches(
    *,
    completion_steps: Sequence[str],
    reference_steps: Sequence[str],
) -> int:
    """先頭から連続一致した step 数を数える。"""

    matched_steps = 0
    for completion_step, reference_step in zip(completion_steps, reference_steps, strict=False):
        if completion_step != reference_step:
            break
        matched_steps += 1
    return matched_steps


def _step_rule_fraction_from_match_count(*, matched_steps: int, reference_steps: Sequence[str]) -> float:
    """一致 step 数を teacher step 数で割る。"""

    if not reference_steps:
        return 0.0
    return matched_steps / len(reference_steps)


def _compute_keep_marker_prefix_fraction(
    *,
    completion_keep_markers: Sequence[Sequence[str]],
    reference_keep_markers: Sequence[Sequence[str]],
    matched_prefix_steps: int,
) -> float:
    """一致済み step prefix の範囲だけで teacher keep marker の再現率を測る。"""

    total_reference_markers = sum(len(step_markers) for step_markers in reference_keep_markers)
    if total_reference_markers == 0:
        return 0.0
    matched_keep_markers = 0
    for step_index, reference_step_markers in enumerate(reference_keep_markers[:matched_prefix_steps]):
        completion_step_markers = (
            set(completion_keep_markers[step_index]) if step_index < len(completion_keep_markers) else set()
        )
        matched_keep_markers += sum(1 for marker in reference_step_markers if marker in completion_step_markers)
    return matched_keep_markers / total_reference_markers


def _weighted_reward_fraction(
    *,
    step_fraction: float,
    keep_fraction: float,
    step_rule_weight: float,
    keep_marker_weight: float,
) -> float:
    """step/keep の重み付き平均を返す。"""

    if step_rule_weight < 0.0 or keep_marker_weight < 0.0:
        raise ValueError("step_rule_weight と keep_marker_weight は 0 以上にしてください。")
    total_weight = step_rule_weight + keep_marker_weight
    if total_weight <= 0.0:
        raise ValueError("step_rule_weight と keep_marker_weight の合計は 0 より大きくしてください。")
    return (step_rule_weight * step_fraction + keep_marker_weight * keep_fraction) / total_weight


def _normalize_oracle_step_rules(
    *,
    completion_count: int,
    oracle_step_rules: Sequence[str] | Sequence[Sequence[str]] | None,
) -> list[list[str]]:
    """単一 oracle step 列は broadcast し、completion ごとの列は件数を検証する。"""

    if oracle_step_rules is None:
        raise ValueError("oracle_step_rules を指定してください。")
    if _is_step_rule_sequence(oracle_step_rules):
        return [[str(item) for item in oracle_step_rules]] * completion_count

    reference_step_rules = [[str(step) for step in steps] for steps in oracle_step_rules]
    if len(reference_step_rules) != completion_count:
        raise ValueError(
            f"oracle_step_rules の件数が completion の件数と一致しません: "
            f"oracle_step_rules={len(reference_step_rules)}, completions={completion_count}"
        )
    return reference_step_rules


def _normalize_oracle_step_keep_markers(
    *,
    completion_count: int,
    oracle_step_keep_markers: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]] | None,
) -> list[list[list[str]]]:
    """単一 oracle keep marker 列は broadcast し、completion ごとの列は件数を検証する。"""

    if oracle_step_keep_markers is None:
        raise ValueError("oracle_step_keep_markers を指定してください。")
    if _is_step_keep_marker_sequence(oracle_step_keep_markers):
        return [[[str(marker) for marker in step_markers] for step_markers in oracle_step_keep_markers]] * completion_count

    reference_keep_markers = [
        [[str(marker) for marker in step_markers] for step_markers in completion_markers]
        for completion_markers in oracle_step_keep_markers
    ]
    if len(reference_keep_markers) != completion_count:
        raise ValueError(
            f"oracle_step_keep_markers の件数が completion の件数と一致しません: "
            f"oracle_step_keep_markers={len(reference_keep_markers)}, completions={completion_count}"
        )
    return reference_keep_markers


def _is_step_rule_sequence(value: Sequence[str] | Sequence[Sequence[str]]) -> bool:
    """値が completion 単位ではなく 1 本の step 列か判定する。"""

    return all(isinstance(item, str) for item in value)


def _is_step_keep_marker_sequence(
    value: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]],
) -> bool:
    """値が completion 単位ではなく 1 本の step ごとの keep marker 列か判定する。"""

    return all(
        isinstance(step_markers, Sequence)
        and not isinstance(step_markers, (str, bytes))
        and all(isinstance(marker, str) for marker in step_markers)
        for step_markers in value
    )


def _normalize_reference_answers(
    *,
    completion_count: int,
    answer: str | Sequence[str] | None,
) -> list[str]:
    """単一 answer は全 completion へ broadcast し、list は件数を検証する。"""

    if answer is None:
        raise ValueError("answer または answers を指定してください。")
    if isinstance(answer, str):
        return [answer] * completion_count
    reference_answers = [str(item) for item in answer]
    if len(reference_answers) != completion_count:
        raise ValueError(
            f"answer の件数が completion の件数と一致しません: "
            f"answer={len(reference_answers)}, completions={completion_count}"
        )
    return reference_answers


def _completion_to_text(completion: Any) -> str:
    """TRL の completion 表現を評価対象の文字列へ正規化する。"""

    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        return str(completion.get("content", ""))
    if isinstance(completion, Sequence) and not isinstance(completion, bytes):
        if not completion:
            return ""
        last_item = completion[-1]
        if isinstance(last_item, Mapping):
            return str(last_item.get("content", ""))
        return str(last_item)
    return str(completion)
