from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, StrictUndefined
from joblib import Parallel, delayed
from omegaconf import DictConfig, ListConfig
from tqdm.auto import tqdm

from nvidia_nemotron_model_reasoning_challenge.solver import classify_puzzle
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    _iter_nonconst_candidate_nodes as _iter_bit_nonconst_candidate_nodes,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    N_BITS as BIT_MANIPULATION_N_BITS,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    NemotronBitRuleCandidate,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    _compact_rule as _compact_bit_rule,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    _evaluate_rule as _evaluate_bit_rule,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    _find_all_left_runs as _find_all_bit_left_runs,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    _find_all_right_runs as _find_all_bit_right_runs,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    _ternary_index_triples as _bit_ternary_index_triples,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_thk import (
    solve_bit_manipulation_thk_compact_stage1_details,
    solve_bit_manipulation_thk_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    solve_equation_transformation_pure_join_only_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    build_numeric24_prior_mode_reasoning_payload,
    build_numeric24_reasoning_payload,
    configure_numeric24_priority_profile,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_pure_symbol_small_row_residual import (
    PureSymbolSmallRowResidualConfig,
    build_pure_symbol_small_row_residual_template_variables,
    solve_equation_transformation_pure_symbol_small_row_residual_result,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer import (
    solve_equation_transformation_symbolic_reducer_exhaustive_upto4_result,
    solve_equation_transformation_symbolic_reducer_result,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer_trace import (
    build_symbolic_reducer_forced_rule_once_template_variables,
    build_symbolic_reducer_forced_rule_tuple_state_once_template_variables,
    build_symbolic_reducer_forced_rule_tuple_state_step2_status_template_variables,
    build_symbolic_reducer_prefix_template_variables,
    build_symbolic_reducer_template_variables,
    solve_equation_transformation_symbolic_reducer_forced_rule_once_result,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_tuple_state_search import (
    build_tuple_state_search_template_variables,
    solve_equation_transformation_tuple_state_search_result,
)
from nvidia_nemotron_model_reasoning_challenge.solver.nemotron_numeric_reasoning import (
    build_nemotron_gravity_reasoning_details,
    build_nemotron_numeral_reasoning_details,
    build_nemotron_unit_conversion_reasoning_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import (
    TEXT_CIPHER_QUERY_PATTERN,
    _build_partial_substitution_maps,
    _extend_substitution_maps,
    _extract_prompt_example_words,
    _select_next_cipher_word,
    build_text_cipher_confirmed_map_branching_explicit_vocabulary_reasoning_attempts_from_answer,
    build_text_cipher_confirmed_map_branching_fixed_vocabulary_reasoning_attempts_from_answer,
    build_text_cipher_confirmed_map_branching_hybrid_reasoning_attempts_from_answer,
    build_text_cipher_confirmed_map_branching_reasoning_attempts_from_answer,
    build_text_cipher_confirmed_map_compact_reasoning_attempts_from_answer,
    build_text_cipher_confirmed_map_reasoning_attempts_from_answer,
    build_text_cipher_mapping_step_by_step_reasoning_attempts_from_answer,
    build_text_cipher_reasoning_attempts_from_answer,
    build_text_cipher_word_by_word_reasoning_attempts_from_answer,
)
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher_thk import (
    solve_text_cipher_thk_details,
)
from nvidia_nemotron_model_reasoning_challenge.tokenizer_count import count_text_tokens

DEFAULT_GENERATE_PROMPT_TEMPLATE = """{{ prompt }}
Please put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"""
DEFAULT_GENERATE_ANSWER_TEMPLATE = """{{ '\\\\boxed{' ~ answer ~ '}' }}"""
BOXED_USER_INSTRUCTION = "Please put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
BOXED_ANSWER_PATTERN = re.compile(r"^\\boxed\{(?P<answer>.*)\}$", re.DOTALL)
TOKEN_OVERFLOW_CHAR_GUARD_FACTOR = 16
REPO_ROOT = Path(__file__).resolve().parents[3]
BIT_EXACT_OPS_VECTOR_PATH = REPO_ROOT / "outputs/analysis/bit_manipulation_49_family_ops_vectors/ops_vector_set.csv"
BIT_CATALOG_TRUTH_TABLE_MASK = (1 << 256) - 1
FORCED_FLIP_SUB_PREFIX_TUPLE_STATE_KEYS = frozenset(
    {
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_step2_status",
    }
)
FORCED_FLIP_SUB_PREFIX_TUPLE_STATE_STEP2_STATUS_KEY = (
    "symbolic_reducer_forced_flip_sub_prefix_tuple_state_step2_status"
)
TextCipherReasoningBuilder = Callable[[str, str], tuple[dict[str, object], ...]]
TEXT_CIPHER_REASONING_BUILDERS: dict[str, TextCipherReasoningBuilder] = {
    "trace": build_text_cipher_reasoning_attempts_from_answer,
    "constraints": build_text_cipher_reasoning_attempts_from_answer,
    "word_by_word": build_text_cipher_word_by_word_reasoning_attempts_from_answer,
    "char_by_char": build_text_cipher_word_by_word_reasoning_attempts_from_answer,
    "mapping_step_by_step": build_text_cipher_mapping_step_by_step_reasoning_attempts_from_answer,
    "confirmed_map": build_text_cipher_confirmed_map_reasoning_attempts_from_answer,
    "confirmed_map_compact": build_text_cipher_confirmed_map_compact_reasoning_attempts_from_answer,
    "confirmed_map_branching": build_text_cipher_confirmed_map_branching_reasoning_attempts_from_answer,
    "confirmed_map_branching_fixed_vocabulary": (
        build_text_cipher_confirmed_map_branching_fixed_vocabulary_reasoning_attempts_from_answer
    ),
    "confirmed_map_branching_explicit_vocabulary": (
        build_text_cipher_confirmed_map_branching_explicit_vocabulary_reasoning_attempts_from_answer
    ),
    "confirmed_map_branching_hybrid": (
        build_text_cipher_confirmed_map_branching_hybrid_reasoning_attempts_from_answer
    ),
}
TEXT_CIPHER_REASONING_BUILDER_KEYS_BY_TEMPLATE_NAME = {
    "trace_reasoning_en_v1.j2": "trace",
    "trace_reasoning_constraints_en_v1.j2": "constraints",
    "trace_reasoning_word_by_word_en_v1.j2": "word_by_word",
    "trace_reasoning_char_by_char_en_v1.j2": "char_by_char",
    "trace_reasoning_mapping_step_by_step_en_v1.j2": "mapping_step_by_step",
    "trace_reasoning_confirmed_map_en_v1.j2": "confirmed_map",
    "trace_reasoning_confirmed_map_compact_en_v1.j2": "confirmed_map_compact",
    "trace_reasoning_confirmed_map_branching_en_v1.j2": "confirmed_map_branching",
    "trace_reasoning_confirmed_map_branching_fixed_vocabulary_en_v1.j2": (
        "confirmed_map_branching_fixed_vocabulary"
    ),
    "trace_reasoning_confirmed_map_branching_explicit_vocabulary_full_branching_en_v1.j2": (
        "confirmed_map_branching_explicit_vocabulary"
    ),
    "trace_reasoning_confirmed_map_branching_hybrid_en_v1.j2": "confirmed_map_branching_hybrid",
    "trace_reasoning_thk_en_v1.j2": "thk_text_cipher",
}
BIT_MANIPULATION_REASONING_BUILDERS = {
    "thk_bit": solve_bit_manipulation_thk_details,
    "thk_bit_compact_stage1": solve_bit_manipulation_thk_compact_stage1_details,
    "thk_bit_compact_stage1_catalog_repair": solve_bit_manipulation_thk_compact_stage1_details,
}
BIT_CATALOG_REPAIR_BUILDER_KEYS = frozenset({"thk_bit_compact_stage1_catalog_repair"})
BIT_CATALOG_REPAIR_VECTOR_COUNT = 32


@dataclass(frozen=True, slots=True)
class BitCatalogRepairCheck:
    """catalog repair の 1 vector 分の確認結果。"""

    vector_index: int
    is_selected: bool
    in_catalog: bool | None
    rows: tuple[tuple[int, bool], ...]
    accepted: bool


@dataclass(frozen=True, slots=True)
class BitCatalogRepairResult:
    """catalog repair section の描画と answer 更新に使う中間結果。"""

    selected_vector: tuple[str, ...]
    catalog_vectors: tuple[tuple[str, ...], ...]
    checks: tuple[BitCatalogRepairCheck, ...]
    accepted_vector: tuple[str, ...] | None
    accepted_answer: str | None


@dataclass(slots=True)
class ProblemTypeConfig:
    """problem type ごとの template 設定。"""

    problem_type: str
    template_path: str | None = None
    reasoning_mode: str | None = None
    reasoning_builder_key: str | None = None
    numeric24_priority_profile: str | None = None
    structured_failure_mode_train: str | None = None
    structured_failure_mode_val: str | None = None
    subtype_template_paths: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を plain python へ正規化する。"""

        self.template_path = _normalize_optional_string(self.template_path)
        self.reasoning_mode = _normalize_optional_string(self.reasoning_mode)
        self.reasoning_builder_key = _normalize_optional_string(self.reasoning_builder_key)
        self.numeric24_priority_profile = _normalize_optional_string(self.numeric24_priority_profile)
        self.structured_failure_mode_train = _normalize_optional_string(self.structured_failure_mode_train)
        self.structured_failure_mode_val = _normalize_optional_string(self.structured_failure_mode_val)
        self.subtype_template_paths = dict(_to_plain_python(self.subtype_template_paths))


@dataclass(slots=True)
class GenerateExperimentConfig:
    """easy reasoning 生成用の実験設定。"""

    name: str
    dataset_output_dir: str
    runtime_output_dir: str
    schema_version: str
    template_name: str
    problem_file: str | None = None
    source_split_dir: str | None = "data/splits/001_stratified"
    source_split_names: list[str] | None = None
    extra_train_problem_files: list[str] = field(default_factory=list)
    problem_file_limit: int | None = None
    extra_train_problem_limit: int | None = None
    reasoning_mode: str = "structured"
    simple_template_path: str | None = None
    n_jobs: int = 1
    max_completion_tokens: int | None = None
    min_completion_tokens_train: int | None = None
    min_completion_tokens_val: int | None = None
    max_written_records_train: int | None = None
    max_written_records_val: int | None = None
    token_overflow_mode_train: str | None = None
    token_overflow_mode_val: str | None = None
    metadata_quota_slot_train: str | None = None
    metadata_quota_slot_val: str | None = None
    metadata_quota_train: dict[str, int] = field(default_factory=dict)
    metadata_quota_val: dict[str, int] = field(default_factory=dict)
    incremental_record_write: bool = False
    progress_interval_records: int = 100
    prompt_template: str = DEFAULT_GENERATE_PROMPT_TEMPLATE
    answer_template: str = DEFAULT_GENERATE_ANSWER_TEMPLATE
    problem_type_order: list[str] = field(default_factory=list)
    problem_types: dict[str, ProblemTypeConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を plain python へ正規化する。"""

        self.problem_file = _normalize_optional_string(self.problem_file)
        self.source_split_dir = _normalize_optional_string(self.source_split_dir)
        self.source_split_names = _normalize_source_split_names(self.source_split_names)
        self.extra_train_problem_files = [str(path) for path in _to_plain_python(self.extra_train_problem_files)]
        self.problem_file_limit = _normalize_optional_positive_int(
            self.problem_file_limit,
            name="problem_file_limit",
        )
        self.extra_train_problem_limit = _normalize_optional_positive_int(
            self.extra_train_problem_limit,
            name="extra_train_problem_limit",
        )
        self.problem_type_order = list(_to_plain_python(self.problem_type_order))
        self.simple_template_path = None if self.simple_template_path is None else str(self.simple_template_path)
        self.n_jobs = int(self.n_jobs)
        if self.n_jobs == 0:
            raise ValueError("n_jobs=0 は指定できません。")
        if self.max_completion_tokens is not None:
            self.max_completion_tokens = int(self.max_completion_tokens)
        if self.min_completion_tokens_train is not None:
            self.min_completion_tokens_train = int(self.min_completion_tokens_train)
        if self.min_completion_tokens_val is not None:
            self.min_completion_tokens_val = int(self.min_completion_tokens_val)
        self.max_written_records_train = _normalize_optional_positive_int(
            self.max_written_records_train,
            name="max_written_records_train",
        )
        self.max_written_records_val = _normalize_optional_positive_int(
            self.max_written_records_val,
            name="max_written_records_val",
        )
        self.token_overflow_mode_train = _normalize_optional_string(self.token_overflow_mode_train)
        self.token_overflow_mode_val = _normalize_optional_string(self.token_overflow_mode_val)
        self.metadata_quota_slot_train = _normalize_optional_string(self.metadata_quota_slot_train)
        self.metadata_quota_slot_val = _normalize_optional_string(self.metadata_quota_slot_val)
        self.metadata_quota_train = _normalize_metadata_quota(self.metadata_quota_train, name="metadata_quota_train")
        self.metadata_quota_val = _normalize_metadata_quota(self.metadata_quota_val, name="metadata_quota_val")
        self.incremental_record_write = _normalize_bool(self.incremental_record_write)
        self.progress_interval_records = int(self.progress_interval_records)
        if self.progress_interval_records < 1:
            raise ValueError("progress_interval_records は 1 以上である必要があります。")
        raw_problem_types = _to_plain_python(self.problem_types)
        self.problem_types = {
            key: value if isinstance(value, ProblemTypeConfig) else ProblemTypeConfig(**value)
            for key, value in raw_problem_types.items()
        }


def build_easy_reasoning_record(
    *,
    problem_type: str,
    question: str,
    raw_answer: str,
    source_id: str,
    schema_version: str,
    template_name: str,
    template_path: Path | None = None,
    subtype_template_paths: dict[str, Path] | None = None,
    reasoning_mode: str = "structured",
    reasoning_builder_key: str | None = None,
    numeric24_priority_profile: str | None = None,
    structured_failure_mode: str | None = None,
    simple_template_path: Path | None = None,
    split: str = "train",
    prompt_template: str = DEFAULT_GENERATE_PROMPT_TEMPLATE,
    answer_template: str = DEFAULT_GENERATE_ANSWER_TEMPLATE,
) -> dict[str, Any] | None:
    """easy 群の 1 問ぶんの reasoning record を返す。除外時は None を返す。"""

    record, _generation_kind = _build_easy_reasoning_record_with_status(
        problem_type=problem_type,
        question=question,
        raw_answer=raw_answer,
        source_id=source_id,
        schema_version=schema_version,
        template_name=template_name,
        template_path=template_path,
        subtype_template_paths=subtype_template_paths,
        reasoning_mode=reasoning_mode,
        reasoning_builder_key=reasoning_builder_key,
        numeric24_priority_profile=numeric24_priority_profile,
        structured_failure_mode=structured_failure_mode,
        simple_template_path=simple_template_path,
        split=split,
        prompt_template=prompt_template,
        answer_template=answer_template,
    )
    return record


def _build_easy_reasoning_record_with_status(
    *,
    problem_type: str,
    question: str,
    raw_answer: str,
    source_id: str,
    schema_version: str,
    template_name: str,
    template_path: Path | None = None,
    subtype_template_paths: dict[str, Path] | None = None,
    reasoning_mode: str = "structured",
    reasoning_builder_key: str | None = None,
    numeric24_priority_profile: str | None = None,
    structured_failure_mode: str | None = None,
    simple_template_path: Path | None = None,
    split: str = "train",
    prompt_template: str = DEFAULT_GENERATE_PROMPT_TEMPLATE,
    answer_template: str = DEFAULT_GENERATE_ANSWER_TEMPLATE,
) -> tuple[dict[str, Any] | None, str]:
    """easy reasoning record と生成ステータスを返す。"""

    normalized_split = _normalize_generate_split(split)
    normalized_question = str(question).rstrip()
    normalized_answer = _strip_boxed_answer(raw_answer)
    payload = _build_reasoning_payload(
        problem_type=problem_type,
        question=normalized_question,
        raw_answer=normalized_answer,
        reasoning_mode=reasoning_mode,
        reasoning_builder_key=reasoning_builder_key,
        numeric24_priority_profile=numeric24_priority_profile,
        structured_failure_mode=structured_failure_mode,
        simple_template_path=simple_template_path,
        template_path=template_path,
        subtype_template_paths=subtype_template_paths,
    )
    if payload.get("skip_record"):
        return None, str(payload.get("generation_kind", "skipped"))
    payload_answer = payload.get("answer")
    if payload_answer is None and structured_failure_mode == "trace_anyway":
        slots = payload.get("slots", {})
        solver_prediction = slots.get("solver_prediction")
        if slots.get("answer_matches_solver_prediction") is False and solver_prediction is not None:
            payload_answer = solver_prediction
    effective_answer = str(payload_answer if payload_answer is not None else normalized_answer)
    effective_reasoning_mode = payload.get("reasoning_mode", reasoning_mode)
    template_variables = {
        "problem_type": problem_type,
        **payload["template_variables"],
        "raw_answer": effective_answer,
    }
    reasoning = _render_reasoning(
        reasoning_mode=effective_reasoning_mode,
        template_variables=template_variables,
        template_path=template_path,
        subtype_template_paths=subtype_template_paths,
        subtype=payload.get("subtype"),
        simple_template_path=simple_template_path,
    )
    rendered_question = _render_generate_prompt(
        prompt=normalized_question,
        prompt_template=prompt_template,
        source_id=source_id,
        answer=effective_answer,
    )
    rendered_answer = _render_generate_answer(
        answer=effective_answer,
        answer_template=answer_template,
        prompt=normalized_question,
        source_id=source_id,
    )
    messages = _build_sft_messages(
        question=rendered_question,
        reasoning=reasoning,
        answer=rendered_answer,
    )
    return {
        "schema_version": schema_version,
        "sample_id": f"{normalized_split}_{source_id}",
        "problem_type": problem_type,
        "messages": messages,
        "metadata": {
            "source_id": source_id,
            "template": template_name,
            "slots": payload["slots"],
        },
    }, str(payload.get("generation_kind", "direct"))


def _empty_generation_stats() -> dict[str, int]:
    """生成ステータス集計の初期値を返す。"""

    return {
        "written": 0,
        "trace": 0,
        "fallback_simple": 0,
        "skipped": 0,
        "trace_error_skipped": 0,
        "trace_error_fallback_simple": 0,
        "token_underflow_skipped": 0,
        "token_overflow_skipped": 0,
        "token_overflow_fallback_simple": 0,
        "metadata_quota_skipped": 0,
        "capped_after_write": 0,
    }


def write_easy_reasoning_dataset(
    frame: pd.DataFrame,
    experiment: GenerateExperimentConfig,
) -> dict[str, Path | dict[str, Path]]:
    """split / family 別 JSONL を dataset 側へ、summary.json を runtime 側へ出力する。"""

    dataset_output_dir = Path(experiment.dataset_output_dir)
    runtime_output_dir = Path(experiment.runtime_output_dir)
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    runtime_output_dir.mkdir(parents=True, exist_ok=True)
    _clear_existing_generate_outputs(dataset_output_dir)
    prepared = _prepare_generate_frame(frame)

    artifact_paths: dict[str, Path | dict[str, Path]] = {}
    counts: dict[str, dict[str, int]] = {}
    generation_stats: dict[str, dict[str, dict[str, int]]] = {}
    for split_name in _resolve_present_splits(prepared):
        split_paths, split_counts, split_generation_stats = _process_generate_split(
            prepared=prepared,
            split_name=split_name,
            dataset_output_dir=dataset_output_dir,
            experiment=experiment,
        )
        if split_paths:
            artifact_paths[split_name] = split_paths
        if split_counts:
            counts[split_name] = split_counts
        if split_generation_stats:
            generation_stats[split_name] = split_generation_stats

    summary_path = _write_generate_summary(
        runtime_output_dir=runtime_output_dir,
        experiment=experiment,
        counts=counts,
        generation_stats=generation_stats,
    )
    artifact_paths["summary"] = summary_path
    return artifact_paths


def _clear_existing_generate_outputs(dataset_output_dir: Path) -> None:
    """前回の generate 出力を掃除する。"""

    stale_summary_path = dataset_output_dir / "summary.json"
    if stale_summary_path.exists():
        stale_summary_path.unlink()
    for stale_pattern in ("*.jsonl", "*.jsonl.partial", "*.jsonl.progress.json"):
        for stale_path in dataset_output_dir.glob(stale_pattern):
            stale_path.unlink()
    for split_name in ("train", "val"):
        split_output_dir = dataset_output_dir / split_name
        if not split_output_dir.exists():
            continue
        for stale_pattern in ("*.jsonl", "*.jsonl.partial", "*.jsonl.progress.json"):
            for stale_path in split_output_dir.glob(stale_pattern):
                stale_path.unlink()


def _prepare_generate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """generate 用の入力 DataFrame を正規化する。"""

    prepared = frame.copy()
    if "puzzle_type" not in prepared.columns:
        prepared["puzzle_type"] = prepared["prompt"].map(classify_puzzle)
    if "split" not in prepared.columns:
        prepared["split"] = "train"
    prepared["split"] = prepared["split"].map(_normalize_generate_split)
    return prepared


def _process_generate_split(
    *,
    prepared: pd.DataFrame,
    split_name: str,
    dataset_output_dir: Path,
    experiment: GenerateExperimentConfig,
) -> tuple[dict[str, Path], dict[str, int], dict[str, dict[str, int]]]:
    """split 1 個分の JSONL と集計を作る。"""

    split_subset = prepared[prepared["split"] == split_name]
    split_output_dir = dataset_output_dir / split_name
    split_output_dir.mkdir(parents=True, exist_ok=True)
    split_paths: dict[str, Path] = {}
    split_counts: dict[str, int] = {}
    split_generation_stats: dict[str, dict[str, int]] = {}
    for problem_type in experiment.problem_type_order:
        problem_type_config = experiment.problem_types[problem_type]
        subset = split_subset[split_subset["puzzle_type"] == problem_type]
        if subset.empty:
            continue
        if experiment.incremental_record_write:
            output_path, written_count, problem_generation_stats = _build_and_write_records_for_problem_type_incremental(
                subset=subset,
                problem_type=problem_type,
                problem_type_config=problem_type_config,
                experiment=experiment,
                split_name=split_name,
                split_output_dir=split_output_dir,
            )
            if any(value > 0 for value in problem_generation_stats.values()):
                split_generation_stats[problem_type] = problem_generation_stats
            if output_path is None:
                continue
            split_paths[problem_type] = output_path
            split_counts[problem_type] = written_count
            continue
        records, problem_generation_stats = _build_records_for_problem_type(
            subset=subset,
            problem_type=problem_type,
            problem_type_config=problem_type_config,
            experiment=experiment,
            split_name=split_name,
        )
        if any(value > 0 for value in problem_generation_stats.values()):
            split_generation_stats[problem_type] = problem_generation_stats
        if not records:
            continue
        output_path = _write_jsonl_records(
            split_output_dir=split_output_dir,
            problem_type=problem_type,
            records=records,
        )
        split_paths[problem_type] = output_path
        split_counts[problem_type] = len(records)
    return split_paths, split_counts, split_generation_stats


def _write_generate_summary(
    *,
    runtime_output_dir: Path,
    experiment: GenerateExperimentConfig,
    counts: dict[str, dict[str, int]],
    generation_stats: dict[str, dict[str, dict[str, int]]],
) -> Path:
    """generate summary.json を書く。"""

    summary_path = runtime_output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "name": experiment.name,
                "schema_version": experiment.schema_version,
                "template": experiment.template_name,
                "reasoning_mode": experiment.reasoning_mode,
                "counts": counts,
                "generation_stats": generation_stats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_path


def _build_records_for_problem_type(
    *,
    subset: pd.DataFrame,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """problem type 1 個分の record と生成ステータスを返す。"""

    problem_generation_stats = _empty_generation_stats()
    build_kwargs_list = [
        _build_record_kwargs_for_row(
            row=row,
            problem_type=problem_type,
            problem_type_config=problem_type_config,
            experiment=experiment,
            split_name=split_name,
        )
        for row in subset.itertuples(index=False)
    ]
    if experiment.n_jobs == 1 or len(build_kwargs_list) <= 1:
        build_results = [
            _build_single_record_for_problem_type(
                build_kwargs=build_kwargs,
                split_name=split_name,
                experiment=experiment,
            )
            for build_kwargs in build_kwargs_list
        ]
    else:
        build_results = Parallel(n_jobs=experiment.n_jobs, prefer="processes", batch_size="auto")(
            delayed(_build_single_record_for_problem_type)(
                build_kwargs=build_kwargs,
                split_name=split_name,
                experiment=experiment,
            )
            for build_kwargs in build_kwargs_list
        )

    records: list[dict[str, Any]] = []
    for record, row_stats in build_results:
        _merge_generation_stats(problem_generation_stats, row_stats)
        if record is not None:
            records.append(record)
    records, metadata_quota_skipped = _apply_metadata_slot_quota(
        records,
        experiment=experiment,
        split_name=split_name,
    )
    if metadata_quota_skipped:
        problem_generation_stats["metadata_quota_skipped"] += metadata_quota_skipped
        problem_generation_stats["written"] = len(records)
    max_written_records = _resolve_max_written_records_for_split(experiment, split=split_name)
    if max_written_records is not None and len(records) > max_written_records:
        capped_count = len(records) - max_written_records
        records = records[:max_written_records]
        problem_generation_stats["written"] = len(records)
        problem_generation_stats["capped_after_write"] += capped_count
    return records, problem_generation_stats


def _build_and_write_records_for_problem_type_incremental(
    *,
    subset: pd.DataFrame,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
    split_output_dir: Path,
) -> tuple[Path | None, int, dict[str, int]]:
    """record を全件メモリに保持せず、partial JSONL へ逐次書き出す。"""

    problem_generation_stats = _empty_generation_stats()
    final_path = split_output_dir / f"{problem_type}.jsonl"
    partial_path = final_path.with_suffix(final_path.suffix + ".partial")
    progress_path = final_path.with_suffix(final_path.suffix + ".progress.json")
    partial_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)

    quota_slot = _resolve_metadata_quota_slot_for_split(experiment, split=split_name)
    quota = _resolve_metadata_quota_for_split(experiment, split=split_name)
    quota_counts = {key: 0 for key in quota}
    max_written_records = _resolve_max_written_records_for_split(experiment, split=split_name)
    total_count = len(subset)
    processed_count = 0
    written_count = 0

    _write_incremental_progress(
        progress_path=progress_path,
        status="running",
        split_name=split_name,
        problem_type=problem_type,
        processed_count=processed_count,
        total_count=total_count,
        written_count=written_count,
        target_written_count=max_written_records,
        problem_generation_stats=problem_generation_stats,
        quota_counts=quota_counts,
        partial_path=partial_path,
        final_path=final_path,
    )
    try:
        with partial_path.open("w", encoding="utf-8", buffering=1) as partial_file:
            build_results = _iter_build_results_for_problem_type(
                subset=subset,
                problem_type=problem_type,
                problem_type_config=problem_type_config,
                experiment=experiment,
                split_name=split_name,
            )
            with tqdm(
                build_results,
                total=total_count,
                desc=f"{split_name}/{problem_type}",
                unit="row",
                dynamic_ncols=True,
            ) as progress:
                _set_incremental_tqdm_postfix(
                    progress=progress,
                    written_count=written_count,
                    problem_generation_stats=problem_generation_stats,
                )
                for record, row_stats in progress:
                    processed_count += 1
                    _merge_generation_stats(problem_generation_stats, row_stats)
                    if record is not None:
                        quota_value = _record_metadata_slot(record, quota_slot) if quota_slot is not None else None
                        if quota and (quota_value not in quota or quota_counts[quota_value] >= quota[quota_value]):
                            problem_generation_stats["metadata_quota_skipped"] += 1
                            problem_generation_stats["written"] -= 1
                        elif max_written_records is not None and written_count >= max_written_records:
                            problem_generation_stats["capped_after_write"] += 1
                            problem_generation_stats["written"] -= 1
                        else:
                            if quota and quota_value is not None:
                                quota_counts[quota_value] += 1
                            partial_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                            written_count += 1
                            if max_written_records is not None and written_count >= max_written_records:
                                break

                    if processed_count % experiment.progress_interval_records == 0:
                        _flush_incremental_file(partial_file)
                        _write_incremental_progress(
                            progress_path=progress_path,
                            status="running",
                            split_name=split_name,
                            problem_type=problem_type,
                            processed_count=processed_count,
                            total_count=total_count,
                            written_count=written_count,
                            target_written_count=max_written_records,
                            problem_generation_stats=problem_generation_stats,
                            quota_counts=quota_counts,
                            partial_path=partial_path,
                            final_path=final_path,
                        )
                        _set_incremental_tqdm_postfix(
                            progress=progress,
                            written_count=written_count,
                            problem_generation_stats=problem_generation_stats,
                        )
                _set_incremental_tqdm_postfix(
                    progress=progress,
                    written_count=written_count,
                    problem_generation_stats=problem_generation_stats,
                )

            _flush_incremental_file(partial_file)
    except Exception:
        _write_incremental_progress(
            progress_path=progress_path,
            status="failed",
            split_name=split_name,
            problem_type=problem_type,
            processed_count=processed_count,
            total_count=total_count,
            written_count=written_count,
            target_written_count=max_written_records,
            problem_generation_stats=problem_generation_stats,
            quota_counts=quota_counts,
            partial_path=partial_path,
            final_path=final_path,
        )
        raise

    if written_count:
        partial_path.replace(final_path)
    else:
        partial_path.unlink(missing_ok=True)
    _write_incremental_progress(
        progress_path=progress_path,
        status="complete",
        split_name=split_name,
        problem_type=problem_type,
        processed_count=processed_count,
        total_count=total_count,
        written_count=written_count,
        target_written_count=max_written_records,
        problem_generation_stats=problem_generation_stats,
        quota_counts=quota_counts,
        partial_path=partial_path,
        final_path=final_path,
    )
    return (final_path if written_count else None), written_count, problem_generation_stats


def _iter_build_results_for_problem_type(
    *,
    subset: pd.DataFrame,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> Any:
    """record build 結果を入力順に逐次返す。"""

    build_kwargs_iter = (
        _build_record_kwargs_for_row(
            row=row,
            problem_type=problem_type,
            problem_type_config=problem_type_config,
            experiment=experiment,
            split_name=split_name,
        )
        for row in subset.itertuples(index=False)
    )
    if experiment.n_jobs == 1 or len(subset) <= 1:
        for build_kwargs in build_kwargs_iter:
            yield _build_single_record_for_problem_type(
                build_kwargs=build_kwargs,
                split_name=split_name,
                experiment=experiment,
            )
        return

    build_results = Parallel(
        n_jobs=experiment.n_jobs,
        prefer="processes",
        batch_size="auto",
        return_as="generator",
    )(
        delayed(_build_single_record_for_problem_type)(
            build_kwargs=build_kwargs,
            split_name=split_name,
            experiment=experiment,
        )
        for build_kwargs in build_kwargs_iter
    )
    yield from build_results


def _flush_incremental_file(partial_file: Any) -> None:
    """partial JSONL を OS へ flush する。"""

    partial_file.flush()
    os.fsync(partial_file.fileno())


def _set_incremental_tqdm_postfix(
    *,
    progress: Any,
    written_count: int,
    problem_generation_stats: dict[str, int],
) -> None:
    """逐次生成の `tqdm` 表示に主要な集計値を添える。"""

    progress.set_postfix(
        written=written_count,
        trace=problem_generation_stats["trace"],
        skipped=problem_generation_stats["skipped"],
    )


def _write_incremental_progress(
    *,
    progress_path: Path,
    status: str,
    split_name: str,
    problem_type: str,
    processed_count: int,
    total_count: int,
    written_count: int,
    target_written_count: int | None,
    problem_generation_stats: dict[str, int],
    quota_counts: dict[str, int],
    partial_path: Path,
    final_path: Path,
) -> None:
    """逐次生成の進捗を sidecar JSON として保存する。"""

    payload = {
        "status": status,
        "split": split_name,
        "problem_type": problem_type,
        "processed": processed_count,
        "total": total_count,
        "written": written_count,
        "target_written": target_written_count,
        "generation_stats": problem_generation_stats,
        "quota_counts": quota_counts,
        "partial_path": str(partial_path),
        "final_path": str(final_path),
    }
    tmp_path = progress_path.with_suffix(progress_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(progress_path)


def _apply_metadata_slot_quota(
    records: list[dict[str, Any]],
    *,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> tuple[list[dict[str, Any]], int]:
    """metadata slot の値ごとの quota に従って record を先頭から残す。"""

    quota_slot = _resolve_metadata_quota_slot_for_split(experiment, split=split_name)
    quota = _resolve_metadata_quota_for_split(experiment, split=split_name)
    if quota_slot is None or not quota:
        return records, 0

    kept_counts = {key: 0 for key in quota}
    selected: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        slot_value = _record_metadata_slot(record, quota_slot)
        if slot_value not in quota:
            skipped += 1
            continue
        if kept_counts[slot_value] >= quota[slot_value]:
            skipped += 1
            continue
        selected.append(record)
        kept_counts[slot_value] += 1
    return selected, skipped


def _record_metadata_slot(record: dict[str, Any], slot_name: str) -> str | None:
    """record metadata slots から quota 判定用の値を取り出す。"""

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        return None
    slots = metadata.get("slots")
    if not isinstance(slots, dict):
        return None
    value = slots.get(slot_name)
    return None if value is None else str(value)


def _build_single_record_for_problem_type(
    *,
    build_kwargs: dict[str, Any],
    split_name: str,
    experiment: GenerateExperimentConfig,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """1 row 分の trace record と局所 stats を作る。"""

    problem_generation_stats = _empty_generation_stats()
    record, generation_kind = _build_record_with_trace_error_policy(
        build_kwargs=build_kwargs,
        split_name=split_name,
        experiment=experiment,
        problem_generation_stats=problem_generation_stats,
    )
    record, generation_kind = _apply_completion_token_policy(
        record=record,
        generation_kind=generation_kind,
        build_kwargs=build_kwargs,
        split_name=split_name,
        experiment=experiment,
        problem_generation_stats=problem_generation_stats,
    )
    if generation_kind in problem_generation_stats:
        problem_generation_stats[generation_kind] += 1
    if record is not None:
        problem_generation_stats["written"] += 1
    return record, problem_generation_stats


def _merge_generation_stats(target: dict[str, int], source: dict[str, int]) -> None:
    """worker ごとの generation stats を加算する。"""

    for key, value in source.items():
        target[key] = target.get(key, 0) + value


def _build_record_kwargs_for_row(
    *,
    row: object,
    problem_type: str,
    problem_type_config: ProblemTypeConfig,
    experiment: GenerateExperimentConfig,
    split_name: str,
) -> dict[str, Any]:
    """1 row から reasoning record builder の引数を作る。"""

    return {
        "problem_type": problem_type,
        "question": str(getattr(row, "prompt")),
        "raw_answer": str(getattr(row, "answer")),
        "source_id": str(getattr(row, "id")),
        "schema_version": experiment.schema_version,
        "template_name": experiment.template_name,
        "template_path": (
            Path(problem_type_config.template_path)
            if problem_type_config.template_path is not None
            else None
        ),
        "subtype_template_paths": {
            key: Path(value) for key, value in problem_type_config.subtype_template_paths.items()
        },
        "reasoning_mode": problem_type_config.reasoning_mode or experiment.reasoning_mode,
        "reasoning_builder_key": problem_type_config.reasoning_builder_key,
        "numeric24_priority_profile": problem_type_config.numeric24_priority_profile,
        "structured_failure_mode": _resolve_structured_failure_mode_for_split(
            problem_type_config,
            split=split_name,
        ),
        "simple_template_path": (
            Path(experiment.simple_template_path) if experiment.simple_template_path is not None else None
        ),
        "split": split_name,
        "prompt_template": experiment.prompt_template,
        "answer_template": experiment.answer_template,
    }


def _build_record_with_trace_error_policy(
    *,
    build_kwargs: dict[str, Any],
    split_name: str,
    experiment: GenerateExperimentConfig,
    problem_generation_stats: dict[str, int],
) -> tuple[dict[str, Any] | None, str]:
    """trace builder 例外を split policy に従って skip / fallback に変換する。"""

    try:
        return _build_easy_reasoning_record_with_status(**build_kwargs)
    except Exception:
        overflow_mode = _resolve_token_overflow_mode_for_split(experiment, split=split_name)
        if overflow_mode == "simple":
            problem_generation_stats["trace_error_fallback_simple"] += 1
            return _build_simple_fallback_record(build_kwargs)
        if overflow_mode == "skip":
            problem_generation_stats["trace_error_skipped"] += 1
            return None, "skipped"
        raise


def _apply_completion_token_policy(
    *,
    record: dict[str, Any] | None,
    generation_kind: str,
    build_kwargs: dict[str, Any],
    split_name: str,
    experiment: GenerateExperimentConfig,
    problem_generation_stats: dict[str, int],
) -> tuple[dict[str, Any] | None, str]:
    """completion token 超過時の split policy を適用する。"""

    if record is None:
        return record, generation_kind
    assistant_output = _assistant_output_text(record)
    overflow_mode = _resolve_token_overflow_mode_for_split(experiment, split=split_name)
    if (
        experiment.max_completion_tokens is not None
        and overflow_mode is not None
        and _is_obviously_over_completion_token_limit(
            assistant_output,
            max_completion_tokens=experiment.max_completion_tokens,
        )
    ):
        return _apply_completion_token_overflow_mode(
            build_kwargs=build_kwargs,
            overflow_mode=overflow_mode,
            problem_generation_stats=problem_generation_stats,
        )

    completion_tokens = count_text_tokens(assistant_output)
    _annotate_completion_token_count(record, completion_tokens)
    min_completion_tokens = _resolve_min_completion_tokens_for_split(experiment, split=split_name)
    if min_completion_tokens is not None and completion_tokens < min_completion_tokens:
        problem_generation_stats["token_underflow_skipped"] += 1
        return None, "skipped"
    if experiment.max_completion_tokens is None:
        return record, generation_kind
    if completion_tokens <= experiment.max_completion_tokens:
        return record, generation_kind

    if overflow_mode is None:
        return record, generation_kind
    return _apply_completion_token_overflow_mode(
        build_kwargs=build_kwargs,
        overflow_mode=overflow_mode,
        problem_generation_stats=problem_generation_stats,
        completion_tokens=completion_tokens,
        max_completion_tokens=experiment.max_completion_tokens,
    )


def _is_obviously_over_completion_token_limit(text: str, *, max_completion_tokens: int) -> bool:
    """明らかな超長文だけ tokenizer 前に overflow 扱いできるかを返す。"""

    return len(text) > max_completion_tokens * TOKEN_OVERFLOW_CHAR_GUARD_FACTOR


def _apply_completion_token_overflow_mode(
    *,
    build_kwargs: dict[str, Any],
    overflow_mode: str,
    problem_generation_stats: dict[str, int],
    completion_tokens: int | None = None,
    max_completion_tokens: int | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """completion token overflow の split policy を適用する。"""

    if overflow_mode == "skip":
        problem_generation_stats["token_overflow_skipped"] += 1
        return None, "skipped"
    if overflow_mode == "simple":
        problem_generation_stats["token_overflow_fallback_simple"] += 1
        fallback_record, fallback_kind = _build_simple_fallback_record(build_kwargs)
        if fallback_record is not None:
            _annotate_completion_token_count(fallback_record, count_text_tokens(_assistant_output_text(fallback_record)))
            _annotate_fallback_reason(fallback_record, "token_overflow")
        return fallback_record, fallback_kind
    if overflow_mode == "error":
        if completion_tokens is None or max_completion_tokens is None:
            raise ValueError("completion token count exceeds limit")
        raise ValueError(
            f"completion token count exceeds limit: {completion_tokens} > {max_completion_tokens}"
        )
    raise ValueError(f"未対応の token_overflow_mode です: {overflow_mode}")


def _build_simple_fallback_record(build_kwargs: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """同じ row から simple fallback record を作る。"""

    fallback_kwargs = dict(build_kwargs)
    fallback_kwargs["reasoning_mode"] = "simple"
    fallback_kwargs["reasoning_builder_key"] = None
    fallback_kwargs["structured_failure_mode"] = None
    fallback_kwargs["template_path"] = None
    return _build_easy_reasoning_record_with_status(**fallback_kwargs)


def _assistant_output_text(record: dict[str, Any]) -> str:
    """assistant 側 completion を token 計測用に連結する。"""

    messages = record.get("messages", [])
    if not isinstance(messages, list) or len(messages) < 2:
        return ""
    assistant = messages[1]
    if not isinstance(assistant, dict):
        return ""
    return f"{assistant.get('reasoning_content', '')}\n{assistant.get('content', '')}".strip()


def _annotate_completion_token_count(record: dict[str, Any], completion_tokens: int) -> None:
    """metadata に completion token 数を残す。"""

    metadata = record.setdefault("metadata", {})
    if isinstance(metadata, dict):
        metadata["completion_token_count"] = completion_tokens


def _annotate_fallback_reason(record: dict[str, Any], reason: str) -> None:
    """metadata に fallback 理由を残す。"""

    metadata = record.setdefault("metadata", {})
    if isinstance(metadata, dict):
        metadata["fallback_reason"] = reason


def _write_jsonl_records(
    *,
    split_output_dir: Path,
    problem_type: str,
    records: list[dict[str, Any]],
) -> Path:
    """JSONL を problem type ごとに書き出す。"""

    output_path = split_output_dir / f"{problem_type}.jsonl"
    output_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return output_path


def render_reasoning_template(template_path: Path, variables: dict[str, Any]) -> str:
    """Jinja2 template と slot から reasoning 文面を描画する。"""

    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    environment.filters["bit_hex"] = _format_bit_string_as_hex
    environment.globals["bit_compact_stage1_dedupe_lines"] = _render_bit_compact_stage1_dedupe_lines
    environment.globals["bit_compact_stage1_dedupe_catalog_repair_lines"] = (
        _render_bit_compact_stage1_dedupe_catalog_repair_lines
    )
    template = environment.from_string(template_path.read_text(encoding="utf-8"))
    rendered = template.render(**variables).strip()
    if template_path.name in {
        "trace_reasoning_numeric24_prior_mode_en_v1.j2",
        "trace_reasoning_numeric24_prior_mode_refresh_en_v1.j2",
    }:
        rendered = re.sub(r"\n{3,}", "\n\n", rendered)
    return rendered


def _format_bit_string_as_hex(value: object) -> str:
    """4bit 以上の 0/1 羅列だけを固定幅 HEX 表記にする。"""

    text = str(value)
    if re.fullmatch(r"[01]{4,}", text) is None:
        return text
    width = (len(text) + 3) // 4
    return format(int(text, 2), f"0{width}X")


_BIT_DEDUPE_SECTION_ORDER = (
    "Identity",
    "C0",
    "AND",
    "OR",
    "XOR",
    "AND-NOT",
    "SEL-NAND-XNOR",
    "MAJ",
)
_BIT_DEDUPE_COMPLEMENT_SECTIONS = {"Identity", "C0", "AND", "OR", "XOR", "AND-NOT"}
_BIT_DEDUPE_TERNARY_SECTIONS = {"SEL-NAND-XNOR", "MAJ"}
_BIT_DEDUPE_DISPLAY_TO_SOURCE = {
    "Identity": "Identity",
    "C0": "Constant",
    "AND": "AND",
    "OR": "OR",
    "XOR": "XOR",
    "AND-NOT": "AND-NOT",
    "SEL-NAND-XNOR": "SEL-NAND-XNOR",
    "MAJ": "MAJ",
}
_BIT_DEDUPE_CATEGORY_NAME = {
    "Identity": "Identity",
    "NOT": "Identity",
    "Constant": "C0",
    "AND": "AND",
    "NAND": "AND",
    "OR": "OR",
    "NOR": "OR",
    "XOR": "XOR",
    "XNOR": "XOR",
    "XOR-NOT": "XOR",
    "AND-NOT": "AND-NOT",
    "OR-NOT": "AND-NOT",
    "SEL-NAND-XNOR": "SEL-NAND-XNOR",
    "MAJ": "MAJ",
}
_BIT_DEDUPE_EXPR_FAMILIES = (
    "SEL-NAND-XNOR",
    "AND-NOT",
    "XOR-NOT",
    "OR-NOT",
    "NAND",
    "XNOR",
    "NOR",
    "AND",
    "XOR",
    "OR",
    "MAJ",
    "NOT",
    "I",
    "C",
)


def _render_bit_compact_stage1_dedupe_lines(reasoning_blocks: object) -> list[str]:
    """Compact Stage 1 の候補表を補演算子 dedupe 表記へ描画する。"""

    return _render_bit_compact_stage1_dedupe_lines_impl(reasoning_blocks, catalog_repair=False)


def _render_bit_compact_stage1_dedupe_catalog_repair_lines(reasoning_blocks: object) -> list[str]:
    """Compact Stage 1 dedupe trace に catalog repair section を追加して描画する。"""

    return _render_bit_compact_stage1_dedupe_lines_impl(reasoning_blocks, catalog_repair=True)


def _render_bit_compact_stage1_dedupe_lines_impl(
    reasoning_blocks: object,
    *,
    catalog_repair: bool,
) -> list[str]:
    """Compact Stage 1 の候補表を補演算子 dedupe 表記へ描画する。"""

    blocks = [dict(block) for block in reasoning_blocks if isinstance(block, dict)]
    if any(block.get("kind") == "parse_failure" for block in blocks):
        return [
            "We need to deduce the transformation by matching the example outputs.",
            "Failed to read a valid 8-bit task.",
        ]

    output_columns = _extract_bit_output_columns(blocks)
    input_columns = _extract_bit_input_columns(blocks)
    family_blocks = {
        str(block["family_name"]): block
        for block in blocks
        if block.get("kind") == "family_section" and "family_name" in block
    }
    section_summaries: list[dict[str, object]] = []
    lines: list[str] = [
        "We need to deduce the transformation by matching the example outputs.",
        "I will put my final answer inside \\boxed{}.",
        "",
        "",
        "Output columns",
    ]

    for bit_index, column in enumerate(output_columns):
        lines.append(f"{bit_index} {column}->{_format_bit_string_as_hex(column)}")

    lines.extend(["", "~Output columns"])
    for bit_index, column in enumerate(output_columns):
        inverted = _invert_bit_column(column)
        lines.append(f"{bit_index}->{_format_bit_string_as_hex(inverted)}")

    lines.extend(["", "Input columns"])
    for bit_index, column in enumerate(input_columns):
        lines.append(f"{bit_index} {column}->{_format_bit_string_as_hex(column)}")

    lines.extend(
        [
            "",
            "Notation",
            "v=j: row equals output j",
            "v~j: row equals ~output j, so ~operator gives output j",
        ]
    )

    for display_name in _BIT_DEDUPE_SECTION_ORDER:
        source_name = _BIT_DEDUPE_DISPLAY_TO_SOURCE[display_name]
        block = family_blocks.get(source_name)
        if block is None:
            continue
        lines.append("")
        lines.append("")
        section_lines, summary = _render_bit_dedupe_family_section(
            display_name=display_name,
            block=block,
            output_columns=output_columns,
        )
        lines.extend(section_lines)
        section_summaries.append(summary)

    lines.append("")
    lines.append("")
    lines.extend(_render_bit_dedupe_selection_summary(section_summaries))

    _append_bit_dedupe_tail_blocks(lines, blocks, catalog_repair=catalog_repair)

    return lines


def _append_bit_dedupe_tail_blocks(
    lines: list[str],
    blocks: list[dict[str, object]],
    *,
    catalog_repair: bool,
) -> None:
    """候補表以降の block を lines に追記する。"""

    ignored_kinds = {
        "intro",
        "bit_examples",
        "output_columns",
        "matching_legend",
        "family_section",
        "selection_summary",
        "parse_failure",
    }
    for block in blocks:
        kind = block.get("kind")
        if kind in ignored_kinds:
            continue
        if catalog_repair and kind == "return_boxed":
            rendered_block = _render_bit_dedupe_catalog_repair_tail(blocks)
        else:
            rendered_block = _render_bit_dedupe_tail_block(block)
        if not rendered_block:
            continue
        lines.append("")
        lines.append("")
        lines.extend(rendered_block)


def _extract_bit_output_columns(blocks: list[dict[str, object]]) -> list[str]:
    """reasoning_blocks から output の縦読み bit 列を取り出す。"""

    for block in blocks:
        if block.get("kind") == "output_columns":
            return [str(row["col"]) for row in block.get("columns", []) if isinstance(row, dict)]
    return []


def _extract_bit_input_columns(blocks: list[dict[str, object]]) -> list[str]:
    """reasoning_blocks から input の縦読み bit 列を取り出す。"""

    for block in blocks:
        if block.get("kind") != "bit_examples" or block.get("label") != "Input":
            continue
        examples = [example for example in block.get("examples", []) if isinstance(example, dict)]
        return [
            "".join(str(example.get("bits", ""))[bit_index] for example in examples)
            for bit_index in range(BIT_MANIPULATION_N_BITS)
        ]
    return []


def _extract_bit_catalog_examples(blocks: list[dict[str, object]]) -> list[tuple[str, str]]:
    """reasoning_blocks から横向きの入出力 examples を取り出す。"""

    inputs: list[str] = []
    outputs: list[str] = []
    for block in blocks:
        if block.get("kind") != "bit_examples":
            continue
        examples = [example for example in block.get("examples", []) if isinstance(example, dict)]
        bits = [str(example.get("bits", "")) for example in examples]
        if block.get("label") == "Input":
            inputs = bits
        elif block.get("label") == "Output":
            outputs = bits
    if len(inputs) != len(outputs):
        return []
    return list(zip(inputs, outputs, strict=True))


def _invert_bit_column(column: str) -> str:
    """0/1 の縦列を反転する。"""

    return "".join("1" if bit == "0" else "0" for bit in column)


def _render_bit_dedupe_family_section(
    *,
    display_name: str,
    block: dict[str, object],
    output_columns: list[str],
) -> tuple[list[str], dict[str, object]]:
    """1 family section を dedupe 後の表記で描画する。"""

    record_groups = [
        [dict(row) for row in group if isinstance(row, dict)]
        for group in block.get("record_groups", [])
        if isinstance(group, list)
    ]
    if display_name == "C0":
        record_groups = [[row for group in record_groups for row in group if row.get("label") == "0"]]

    lines: list[str] = []
    if display_name != "C0":
        lines.append(f"{display_name}:")
    for group in record_groups:
        row_parts = [
            _format_bit_dedupe_record_row(display_name, row, output_columns)
            for row in group
        ]
        if row_parts:
            lines.append(" ".join(row_parts))

    per_output_tokens = _build_bit_dedupe_matching_output_tokens(display_name, record_groups, output_columns)
    per_bit_matches = _build_bit_dedupe_per_bit_matches(display_name, record_groups, output_columns)
    left_lines, left_best, right_lines, right_best = _bit_dedupe_lr_from_matches(per_bit_matches)

    lines.extend(["", "Matching output"])
    absent_indices = [str(index) for index, tokens in enumerate(per_output_tokens) if not tokens]
    if absent_indices:
        lines.append("Absent:" + "".join(absent_indices))
    for output_index, tokens in enumerate(per_output_tokens):
        if tokens:
            lines.append(f"{output_index} {' '.join(tokens)}")

    lines.extend(["", "Left"])
    lines.extend(left_lines)
    lines.append("Best: " + left_best)
    lines.extend(["", "Right"])
    lines.extend(right_lines)
    lines.append("Best: " + right_best)

    summary = {
        "name": display_name,
        "left_best": left_best,
        "right_best": right_best,
    }
    return lines, summary


def _format_bit_dedupe_record_row(
    display_name: str,
    row: dict[str, object],
    output_columns: list[str],
) -> str:
    """候補表の 1 entry を `01:HEX=3~7` 形式へ整える。"""

    label = str(row.get("label", ""))
    compact_label = "C0" if display_name == "C0" else _bit_dedupe_display_token(display_name, label, complement=False)
    column = str(row.get("col", ""))
    suffixes: list[str] = []
    for output_index, output_column in enumerate(output_columns):
        if column == output_column:
            suffixes.append(f"={output_index}")
        if display_name in _BIT_DEDUPE_COMPLEMENT_SECTIONS and column == _invert_bit_column(output_column):
            suffixes.append(f"~{output_index}")
    return f"{compact_label}:{_format_bit_string_as_hex(column)}{''.join(suffixes)}"


def _build_bit_dedupe_matching_output_tokens(
    display_name: str,
    record_groups: list[list[dict[str, object]]],
    output_columns: list[str],
) -> list[list[str]]:
    """Matching output section 用の候補 token を作る。"""

    rows = [row for group in record_groups for row in group]
    per_output: list[list[str]] = []
    for output_column in output_columns:
        tokens: list[str] = []
        seen: set[str] = set()
        inverted_output = _invert_bit_column(output_column)
        for row in rows:
            column = str(row.get("col", ""))
            label = str(row.get("label", ""))
            if column == output_column:
                token = _bit_dedupe_display_token(display_name, label, complement=False)
                if token not in seen:
                    tokens.append(token)
                    seen.add(token)
            if display_name in _BIT_DEDUPE_COMPLEMENT_SECTIONS and column == inverted_output:
                token = _bit_dedupe_display_token(display_name, label, complement=True)
                if token not in seen:
                    tokens.append(token)
                    seen.add(token)
        per_output.append(tokens)
    return per_output


def _build_bit_dedupe_per_bit_matches(
    display_name: str,
    record_groups: list[list[dict[str, object]]],
    output_columns: list[str],
) -> list[list[NemotronBitRuleCandidate]]:
    """dedupe 表記上の per-output-bit 候補を作る。"""

    rows = [row for group in record_groups for row in group]
    per_bit_matches: list[list[NemotronBitRuleCandidate]] = [[] for _ in output_columns]
    for row in rows:
        column = str(row.get("col", ""))
        label = str(row.get("label", ""))
        for output_index, output_column in enumerate(output_columns):
            if column == output_column:
                per_bit_matches[output_index].extend(
                    _build_bit_dedupe_candidates(display_name, label, complement=False)
                )
            if display_name in _BIT_DEDUPE_COMPLEMENT_SECTIONS and column == _invert_bit_column(output_column):
                per_bit_matches[output_index].extend(
                    _build_bit_dedupe_candidates(display_name, label, complement=True)
                )
    return per_bit_matches


def _build_bit_dedupe_candidates(
    display_name: str,
    label: str,
    *,
    complement: bool,
) -> list[NemotronBitRuleCandidate]:
    """表示上の token から run 探索用 candidate を作る。"""

    if display_name == "Identity":
        primary = int(label)
        family = "~I" if complement else "I"
        expr = f"{family}{primary}"
        return [NemotronBitRuleCandidate(family, primary, None, expr)]
    if display_name == "C0":
        family = "~C0" if complement else "C0"
        return [NemotronBitRuleCandidate(family, None, None, family)]

    raw_tokens = label.split()
    if not raw_tokens:
        return []
    tokens = raw_tokens if display_name in {"AND", "OR", "XOR"} and len(raw_tokens) > 1 else [raw_tokens[0]]
    family = f"~{display_name}" if complement else display_name
    candidates: list[NemotronBitRuleCandidate] = []
    for token in tokens:
        if not token.isdigit():
            continue
        digits = [int(character) for character in token]
        if len(digits) == 2:
            expr = f"{family}{digits[0]}{digits[1]}"
            candidates.append(NemotronBitRuleCandidate(family, digits[0], digits[1], expr))
        elif len(digits) == 3:
            expr = f"{family}{digits[0]}{digits[1]}{digits[2]}"
            candidates.append(NemotronBitRuleCandidate(family, digits[0], digits[1], expr, tertiary=digits[2]))
    return candidates


def _bit_dedupe_lr_from_matches(
    per_bit_matches: list[list[NemotronBitRuleCandidate]],
) -> tuple[list[str], str, list[str], str]:
    """補演算子 prefix を落とさずに left/right run を整形する。"""

    all_left_runs = _find_all_bit_left_runs(per_bit_matches)
    all_right_runs = _find_all_bit_right_runs(per_bit_matches)
    left_run = max(all_left_runs, key=lambda item: len(item[0])) if all_left_runs else ([], None)
    right_run = max(all_right_runs, key=lambda item: len(item[0])) if all_right_runs else ([], None)
    left_lines = (
        [_format_bit_dedupe_candidate_list(chain, failed=failed) for chain, failed in all_left_runs]
        if all_left_runs
        else ["none"]
    )
    right_lines = (
        [
            _format_bit_dedupe_candidate_list(list(reversed(chain)), failed=failed)
            for chain, failed in all_right_runs
        ]
        if all_right_runs
        else ["none"]
    )
    left_best = _format_bit_dedupe_candidate_list(left_run[0], with_count=True)
    right_best = _format_bit_dedupe_candidate_list(list(reversed(right_run[0])), with_count=True)
    return left_lines, left_best, right_lines, right_best


def _format_bit_dedupe_candidate_list(
    candidates: list[NemotronBitRuleCandidate],
    *,
    with_count: bool = False,
    failed: str | None = None,
) -> str:
    """candidate list を補演算子 prefix つきで表示する。"""

    if not candidates:
        return "none"
    compact_prefix = "~" if candidates[0].family.startswith("~") else ""
    parts: list[str] = []
    for index, candidate in enumerate(candidates):
        if with_count and index == 0:
            parts.append(candidate.expr)
            continue
        compact = _compact_bit_rule(candidate)
        parts.append(compact_prefix + compact if compact_prefix else compact)
    if failed is not None:
        parts.append(compact_prefix + failed if compact_prefix else failed)
    text = " ".join(parts)
    return text + f": {len(candidates)}" if with_count else text


def _bit_dedupe_display_token(display_name: str, label: str, *, complement: bool) -> str:
    """候補 label を Matching output 用の短い token にする。"""

    if display_name == "C0":
        token = "0"
    else:
        token = label.split()[0]
    return f"~{token}" if complement else token


def _render_bit_dedupe_selection_summary(section_summaries: list[dict[str, object]]) -> list[str]:
    """dedupe 後 section の tie-break summary を描画する。"""

    def parse_count(value: object) -> int:
        text = str(value)
        if text == "none":
            return 0
        try:
            return int(text.rsplit(": ", 1)[-1])
        except ValueError:
            return 0

    def pick_winner(side: str) -> tuple[str | None, str, int]:
        best_name: str | None = None
        best_text = "none"
        best_count = 0
        for summary in section_summaries:
            name = str(summary["name"])
            if name in _BIT_DEDUPE_TERNARY_SECTIONS:
                continue
            value = str(summary[f"{side}_best"])
            count = parse_count(value)
            if count > best_count:
                best_name = name
                best_text = value
                best_count = count
        return best_name, best_text, best_count

    left_name, left_text, left_count = pick_winner("left")
    right_name, right_text, right_count = pick_winner("right")
    winner_order = "right_first" if right_count > left_count else "left_first"
    left_parts = [
        f"{summary['name']} {'yes' if summary['name'] == left_name else 'no'}"
        for summary in section_summaries
    ]
    right_parts = [
        f"{summary['name']} {'yes' if summary['name'] == right_name else 'no'}"
        for summary in section_summaries
    ]

    lines = ["Selecting", "", "Lefts"]
    lines.extend(f"{summary['name']} {summary['left_best']}" for summary in section_summaries)
    lines.extend(["", "Rights"])
    lines.extend(f"{summary['name']} {summary['right_best']}" for summary in section_summaries)
    lines.extend(["", f"Left longest: {left_count}", f"Right longest: {right_count}", ""])
    if winner_order == "right_first":
        lines.append("Right winner: " + ", ".join(right_parts))
        lines.append("Left winner: " + ", ".join(left_parts))
        lines.extend(["", "Best right: " + right_text, "Best left: " + left_text])
    else:
        lines.append("Left winner: " + ", ".join(left_parts))
        lines.append("Right winner: " + ", ".join(right_parts))
        lines.extend(["", "Best left: " + left_text, "Best right: " + right_text])
    return lines


def _render_bit_dedupe_tail_block(block: dict[str, object]) -> list[str]:  # noqa: C901
    """候補表以降の既存 block を dedupe 表記で描画する。"""

    kind = block.get("kind")
    if kind == "truncation_summary":
        left_line = "Truncated left: " + _format_bit_dedupe_run_text(str(block["truncated_left"]))
        if block.get("left_was_truncated"):
            left_line += " truncated"
        right_line = "Truncated right: " + _format_bit_dedupe_run_text(str(block["truncated_right"]))
        if block.get("right_was_truncated"):
            right_line += " truncated"
        return [right_line, left_line] if block.get("winner_order") == "right_first" else [left_line, right_line]
    if kind == "assignment_rows":
        lines = [str(block["title"])]
        for row in block.get("rows", []):
            if not isinstance(row, dict):
                continue
            lines.append(f"{row['bit_index']} {_format_bit_dedupe_value(str(row['display_value']))}")
        return lines
    if kind == "matching_section":
        lines = ["Matching"]
        for row in block.get("rows", []):
            if not isinstance(row, dict):
                continue
            display_value = _format_bit_dedupe_value(str(row["display_value"]))
            if row.get("kind") == "resolved":
                lines.append(f"{row['bit_index']} {display_value}")
                continue
            checks = _dedupe_preserve_order(
                _format_bit_dedupe_check(str(check)) for check in row.get("checks", [])
            )
            lines.append(f"{row['bit_index']} {display_value} - {', '.join(checks)}")
        return lines
    if kind == "perfect_match":
        by_category: dict[str, bool] = {name: False for name in _BIT_DEDUPE_SECTION_ORDER}
        for row in block.get("rows", []):
            if not isinstance(row, dict):
                continue
            category_name = _BIT_DEDUPE_CATEGORY_NAME.get(str(row.get("category_name")), str(row.get("category_name")))
            if category_name in by_category:
                by_category[category_name] = by_category[category_name] or bool(row.get("is_perfect"))
        return ["Perfect match"] + [
            f"{name} {'yes' if by_category[name] else 'no'}" for name in _BIT_DEDUPE_SECTION_ORDER
        ]
    if kind == "apply":
        lines = [f"Applying to {_format_bit_string_as_hex(block['question_bits'])}", "Input"]
        for row in block.get("input_rows", []):
            if isinstance(row, dict):
                lines.append(f"{row['bit_index']} {row['bit_value']}")
        lines.append("Output")
        for row in block.get("output_rows", []):
            if isinstance(row, dict):
                lines.append(_format_bit_dedupe_apply_output_row(row))
        return lines
    if kind == "catalog_apply":
        lines = [f"Applying to {_format_bit_string_as_hex(block['question_bits'])}", "Input"]
        for row in block.get("input_rows", []):
            if isinstance(row, dict):
                lines.append(f"{row['bit_index']} {row['bit_value']}")
        lines.append("Output")
        for row in block.get("output_rows", []):
            if isinstance(row, dict):
                lines.append(f"{row['bit_index']} {row['expr']} = {row['result']}")
        return lines
    if kind == "return_boxed":
        return ["I will now return the answer in \\boxed{}"]
    return []


def _render_bit_dedupe_catalog_repair_tail(blocks: list[dict[str, object]]) -> list[str]:
    """selected apply 後に catalog vector repair section を描画する。"""

    selected_answer = _extract_bit_selected_apply_answer(blocks)
    result = _build_bit_catalog_repair_result(blocks)
    lines: list[str] = []
    if selected_answer is not None:
        lines.append(f"\\boxed{{{selected_answer}}}")
    if not result.selected_vector:
        return lines

    lines.extend(["", "Catalog vectors"])
    lines.append("v1 selected: " + _format_bit_catalog_vector(result.selected_vector) + " diff 0")
    for vector_offset, vector in enumerate(result.catalog_vectors, start=2):
        diff_count = _bit_catalog_vector_diff_count(result.selected_vector, vector)
        lines.append(f"v{vector_offset}: " + _format_bit_catalog_vector(vector) + f" diff {diff_count}")

    question_bits = _extract_bit_catalog_question_bits(blocks)
    for check in result.checks:
        lines.extend(["", f"Check v{check.vector_index}"])
        if check.is_selected:
            lines.append(f"catalog {'yes' if check.in_catalog else 'no'}")
            continue
        for bit_index, is_match in check.rows:
            lines.append(f"{bit_index} {'yes' if is_match else 'no'}")
        if check.accepted and result.accepted_vector is not None and question_bits is not None:
            apply_block = _build_bit_catalog_apply_block(question_bits, result.accepted_vector)
            lines.append("")
            lines.extend(_render_bit_dedupe_tail_block(apply_block))
            if result.accepted_answer is not None:
                lines.extend(["", f"\\boxed{{{result.accepted_answer}}}"])
            break
    return lines


def _build_bit_catalog_repair_result(blocks: list[dict[str, object]]) -> BitCatalogRepairResult:
    """selected vector に近い catalog vector を examples への適用で確認する。"""

    selected_vector = _extract_bit_catalog_selected_vector(blocks)
    if len(selected_vector) != BIT_MANIPULATION_N_BITS:
        return BitCatalogRepairResult((), (), (), None, None)

    catalog = _bit_catalog_repair_ops_vector_set()
    selected_catalog_vector = _canonical_bit_catalog_vector(selected_vector)
    selected_in_catalog = selected_catalog_vector is not None and selected_catalog_vector in catalog
    catalog_vectors = _select_bit_catalog_repair_vectors(selected_vector)
    question_bits = _extract_bit_catalog_question_bits(blocks)

    checks: list[BitCatalogRepairCheck] = [
        BitCatalogRepairCheck(
            vector_index=1,
            is_selected=True,
            in_catalog=selected_in_catalog,
            rows=(),
            accepted=selected_in_catalog,
        )
    ]
    if selected_in_catalog:
        return BitCatalogRepairResult(
            selected_vector,
            catalog_vectors,
            tuple(checks),
            selected_catalog_vector,
            _extract_bit_selected_apply_answer(blocks),
        )

    examples = _extract_bit_catalog_examples(blocks)
    accepted_vector: tuple[str, ...] | None = None
    accepted_answer: str | None = None
    for vector_index, vector in enumerate(catalog_vectors, start=2):
        rows: list[tuple[int, bool]] = []
        accepted = True
        for bit_index, op in enumerate(vector):
            is_match = _bit_catalog_op_matches_examples(op, bit_index, examples)
            rows.append((bit_index, is_match))
            if not is_match:
                accepted = False
                break
        checks.append(
            BitCatalogRepairCheck(
                vector_index=vector_index,
                is_selected=False,
                in_catalog=None,
                rows=tuple(rows),
                accepted=accepted,
            )
        )
        if accepted:
            accepted_vector = vector
            accepted_answer = _apply_bit_catalog_vector(question_bits, vector) if question_bits is not None else None
            break

    return BitCatalogRepairResult(
        selected_vector,
        catalog_vectors,
        tuple(checks),
        accepted_vector,
        accepted_answer,
    )


def _extract_bit_catalog_selected_vector(blocks: list[dict[str, object]]) -> tuple[str, ...]:
    """Selected section から raw rule vector を取り出す。"""

    selected: list[str | None] = [None] * BIT_MANIPULATION_N_BITS
    for block in blocks:
        if block.get("kind") != "assignment_rows" or block.get("title") != "Selected":
            continue
        for row in block.get("rows", []):
            if not isinstance(row, dict):
                continue
            bit_index = int(row["bit_index"])
            if 0 <= bit_index < BIT_MANIPULATION_N_BITS:
                selected[bit_index] = str(row["display_value"])
        break
    if any(value is None for value in selected):
        return ()
    return tuple(str(value) for value in selected)


def _extract_bit_catalog_question_bits(blocks: list[dict[str, object]]) -> str | None:
    """最初の apply block から query bits を取り出す。"""

    for block in blocks:
        if block.get("kind") == "apply" and "question_bits" in block:
            return str(block["question_bits"])
    return None


def _extract_bit_selected_apply_answer(blocks: list[dict[str, object]]) -> str | None:
    """最初の apply block の output rows から selected 出力を復元する。"""

    for block in blocks:
        if block.get("kind") != "apply":
            continue
        bits: list[str] = []
        for row in block.get("output_rows", []):
            if isinstance(row, dict):
                bit = _extract_bit_apply_output_value(row)
                if bit is not None:
                    bits.append(bit)
        return "".join(bits) if len(bits) == BIT_MANIPULATION_N_BITS else None
    return None


def _extract_bit_apply_output_value(row: dict[str, object]) -> str | None:
    """apply output row から 1 bit の結果値だけを取り出す。"""

    kind = row.get("kind")
    if kind == "default":
        return "1"
    if kind == "constant":
        return str(row.get("constant_value"))
    if kind == "identity":
        return str(row.get("value"))
    if kind == "not":
        return str(row.get("negated_value"))
    if "result" in row:
        return str(row["result"])
    return None


def _build_bit_catalog_apply_block(question_bits: str, vector: tuple[str, ...]) -> dict[str, object]:
    """exact catalog label を truth table で query に適用する block を作る。"""

    return {
        "kind": "catalog_apply",
        "question_bits": question_bits,
        "input_rows": [
            {"bit_index": bit_index, "bit_value": bit_value} for bit_index, bit_value in enumerate(question_bits)
        ],
        "output_rows": [
            {
                "bit_index": bit_index,
                "expr": _format_bit_catalog_vector_token(op),
                "result": _evaluate_bit_catalog_op(question_bits, op),
            }
            for bit_index, op in enumerate(vector)
        ],
    }


def _build_bit_dedupe_matching_lookup(
    blocks: list[dict[str, object]],
) -> list[set[tuple[str, str]]]:
    """Matching output に表示済みの token を output bit ごとに引ける形へ変換する。"""

    output_columns = _extract_bit_output_columns(blocks)
    family_blocks = {
        str(block["family_name"]): block
        for block in blocks
        if block.get("kind") == "family_section" and "family_name" in block
    }
    lookup: list[set[tuple[str, str]]] = [set() for _ in output_columns]
    for display_name in _BIT_DEDUPE_SECTION_ORDER:
        source_name = _BIT_DEDUPE_DISPLAY_TO_SOURCE[display_name]
        block = family_blocks.get(source_name)
        if block is None:
            continue
        record_groups = [
            [dict(row) for row in group if isinstance(row, dict)]
            for group in block.get("record_groups", [])
            if isinstance(group, list)
        ]
        if display_name == "C0":
            record_groups = [[row for group in record_groups for row in group if row.get("label") == "0"]]
        per_output_tokens = _build_bit_dedupe_matching_output_tokens(display_name, record_groups, output_columns)
        for output_index, tokens in enumerate(per_output_tokens):
            lookup[output_index].update(_canonical_bit_matching_lookup_key(display_name, token) for token in tokens)
    return lookup


def _canonical_bit_matching_lookup_key(display_name: str, token: str) -> tuple[str, str]:
    """Matching output token を catalog membership と同じ代表表記へ寄せる。"""

    complement = token.startswith("~")
    raw_token = token[1:] if complement else token
    if display_name in {"AND", "OR", "XOR"} and re.fullmatch(r"[0-7]{2}", raw_token):
        raw_token = "".join(sorted(raw_token))
    if display_name == "MAJ" and re.fullmatch(r"[0-7]{3}", raw_token):
        raw_token = "".join(sorted(raw_token))
    if display_name == "SEL-NAND-XNOR" and re.fullmatch(r"[0-7]{3}", raw_token):
        raw_token = raw_token[0] + "".join(sorted(raw_token[1:]))
    return display_name, f"~{raw_token}" if complement else raw_token


def _bit_catalog_membership_key(op: str) -> tuple[str, str] | None:
    """catalog op を Matching output の `(section, token)` に変換する。"""

    display_expr = _format_bit_dedupe_expr(op)
    family, digits, suffix, complement, _reverse = _parse_bit_dedupe_expr(display_expr)
    if family is None or suffix:
        return None
    token = f"~{digits}" if complement else digits
    if family == "I":
        return "Identity", token
    if family == "C":
        return "C0", token
    if family in {"AND", "OR", "XOR", "AND-NOT", "SEL-NAND-XNOR", "MAJ"}:
        return _canonical_bit_matching_lookup_key(family, token)
    return None


@cache
def _select_bit_catalog_repair_vectors(selected_vector: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """selected vector に近い catalog vector を固定個数だけ返す。"""

    selected_catalog_vector = _canonical_bit_catalog_vector(selected_vector)
    selected_display = tuple(_format_bit_catalog_selected_sort_token(value) for value in selected_vector)
    non_default_indices = [
        index for index, value in enumerate(selected_display)
        if value != "default1"
    ]

    def sort_key(vector: tuple[str, ...]) -> tuple[int, int, int, tuple[str, ...]]:
        display = tuple(_format_bit_catalog_vector_token(value) for value in vector)
        mismatches = sum(display[index] != selected_display[index] for index in non_default_indices)
        matches = len(non_default_indices) - mismatches
        complexity = sum(_bit_catalog_op_complexity(value) for value in vector)
        return mismatches, -matches, complexity, display

    candidates = [
        vector
        for vector in _bit_catalog_repair_ops_vectors()
        if selected_catalog_vector is None or vector != selected_catalog_vector
    ]
    return tuple(sorted(candidates, key=sort_key)[: BIT_CATALOG_REPAIR_VECTOR_COUNT - 1])


def _bit_catalog_vector_diff_count(selected_vector: tuple[str, ...], vector: tuple[str, ...]) -> int:
    """selected vector と candidate vector の entry 差分数を返す。"""

    selected_display = tuple(_format_bit_catalog_selected_sort_token(value) for value in selected_vector)
    vector_display = tuple(_format_bit_catalog_vector_token(value) for value in vector)
    return sum(
        selected_value != vector_value
        for selected_value, vector_value in zip(selected_display, vector_display, strict=True)
    )


def _format_bit_catalog_selected_sort_token(value: str) -> str:
    """selected 側の近傍比較 token を exact catalog convention へ寄せる。"""

    if value == "default 1":
        return "default1"
    canonical_value = _canonical_bit_selected_catalog_op(value)
    if canonical_value is not None:
        return _format_bit_catalog_vector_token(canonical_value)
    return _format_bit_catalog_vector_token(value)


@cache
def _bit_catalog_repair_ops_vector_set() -> frozenset[tuple[str, ...]]:
    """catalog membership 確認用の set を返す。"""

    return frozenset(_bit_catalog_repair_ops_vectors())


@cache
def _bit_catalog_repair_ops_vectors() -> tuple[tuple[str, ...], ...]:
    """49-family exact ops vector catalog を返す。"""

    exact_vectors = _load_bit_exact_ops_vectors()
    if exact_vectors:
        return exact_vectors
    return _bit_catalog_repair_solver_ops_vectors()


@cache
def _load_bit_exact_ops_vectors() -> tuple[tuple[str, ...], ...]:
    """生成済み 49-family exact catalog を読み込む。"""

    if not BIT_EXACT_OPS_VECTOR_PATH.exists():
        return ()
    vectors: list[tuple[str, ...]] = []
    with BIT_EXACT_OPS_VECTOR_PATH.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            vector = tuple(str(row.get("ops_vector", "")).split())
            if len(vector) == BIT_MANIPULATION_N_BITS:
                vectors.append(tuple(_canonical_bit_catalog_op(op) for op in vector))
    return tuple(sorted(set(vectors)))


@cache
def _bit_catalog_repair_solver_ops_vectors() -> tuple[tuple[str, ...], ...]:
    """fallback として現行 solver の探索空間から ops vector catalog を作る。"""

    truth_to_label = _bit_catalog_repair_truth_to_label()
    vectors: set[tuple[str, ...]] = set()
    for node in _iter_bit_nonconst_candidate_nodes():
        labels: list[str] = []
        for plane in node.bitplanes:
            label = truth_to_label.get(plane)
            if label is None:
                break
            labels.append(label)
        if len(labels) == BIT_MANIPULATION_N_BITS:
            vectors.add(tuple(labels))
    return tuple(sorted(vectors))


@cache
def _bit_catalog_repair_truth_to_label() -> dict[int, str]:
    """truth table から solver convention の表示可能 op label へ写像する。"""

    truth_to_label: dict[int, str] = {}
    for op in _iter_bit_catalog_displayable_ops():
        candidate = _parse_bit_catalog_rule_candidate(op)
        truth_to_label.setdefault(_bit_rule_truth(candidate), _canonical_bit_catalog_op(op))
    return truth_to_label


def _iter_bit_catalog_displayable_ops() -> tuple[str, ...]:
    """Matching output 表で確認できる op label だけを列挙する。"""

    return (
        "C0",
        "C1",
        *_iter_bit_catalog_literal_ops(),
        *_iter_bit_catalog_symmetric_binary_ops(),
        *_iter_bit_catalog_asymmetric_binary_ops(),
        *_iter_bit_catalog_ternary_ops(),
    )


def _iter_bit_catalog_literal_ops() -> tuple[str, ...]:
    """literal op label を列挙する。"""

    return tuple(
        op
        for bit_index in range(BIT_MANIPULATION_N_BITS)
        for op in (f"I{bit_index}", f"NOT{bit_index}")
    )


def _iter_bit_catalog_symmetric_binary_ops() -> tuple[str, ...]:
    """対称 binary op label を canonical な index 順で列挙する。"""

    return tuple(
        f"{family}{first_index}{second_index}"
        for family in ("AND", "OR", "XOR", "NAND", "NOR", "XNOR")
        for first_index in range(BIT_MANIPULATION_N_BITS)
        for second_index in range(first_index + 1, BIT_MANIPULATION_N_BITS)
    )


def _iter_bit_catalog_asymmetric_binary_ops() -> tuple[str, ...]:
    """非対称 binary op label を列挙する。"""

    return tuple(
        f"{family}{first_index}{second_index}"
        for family in ("AND-NOT", "OR-NOT")
        for first_index in range(BIT_MANIPULATION_N_BITS)
        for second_index in range(BIT_MANIPULATION_N_BITS)
        if first_index != second_index
    )


def _iter_bit_catalog_ternary_ops() -> tuple[str, ...]:
    """compact trace で Matching output を持つ ternary op label を列挙する。"""

    return tuple(
        f"{family}{first_index}{second_index}{third_index}"
        for family in ("SEL-NAND-XNOR", "MAJ")
        for first_index, second_index, third_index in _bit_ternary_index_triples(family)
    )


def _bit_rule_truth(candidate: NemotronBitRuleCandidate) -> int:
    """1 candidate の 256 入力 truth table を int bitset で返す。"""

    table = 0
    for input_value in range(256):
        bits = format(input_value, "08b")
        if _evaluate_bit_rule(bits, candidate) == "1":
            table |= 1 << input_value
    return table


def _bit_catalog_op_matches_examples(
    op: str,
    bit_index: int,
    examples: list[tuple[str, str]],
) -> bool:
    """exact catalog label が examples の対象 output bit に一致するか返す。"""

    if not examples:
        return False
    return all(_evaluate_bit_catalog_op(input_bits, op) == output_bits[bit_index] for input_bits, output_bits in examples)


def _evaluate_bit_catalog_op(input_bits: str, op: str) -> str:
    """exact catalog label を 1 入力に適用する。"""

    input_value = int(input_bits, 2)
    return "1" if (_bit_catalog_exact_op_truth(op) >> input_value) & 1 else "0"


@cache
def _bit_catalog_exact_op_truth(op: str) -> int:  # noqa: C901
    """49-family exact catalog label の truth table を返す。"""

    if op == "C0":
        return 0
    if op == "C1":
        return BIT_CATALOG_TRUTH_TABLE_MASK

    literal_match = re.fullmatch(r"(I|NOT)([0-7])", op)
    if literal_match is not None:
        table = _bit_catalog_literal_truth(int(literal_match.group(2)))
        return BIT_CATALOG_TRUTH_TABLE_MASK ^ table if literal_match.group(1) == "NOT" else table

    binary_match = re.fullmatch(r"(AND-NOT|OR-NOT|XOR-NOT|XNOR|NAND|NOR|AND|OR|XOR)([0-7])([0-7])", op)
    if binary_match is not None:
        family = binary_match.group(1)
        left = _bit_catalog_literal_truth(int(binary_match.group(2)))
        right = _bit_catalog_literal_truth(int(binary_match.group(3)))
        if family == "AND":
            return left & right
        if family == "OR":
            return left | right
        if family == "XOR":
            return left ^ right
        if family == "NAND":
            return BIT_CATALOG_TRUTH_TABLE_MASK ^ (left & right)
        if family == "NOR":
            return BIT_CATALOG_TRUTH_TABLE_MASK ^ (left | right)
        if family in {"XNOR", "XOR-NOT"}:
            return BIT_CATALOG_TRUTH_TABLE_MASK ^ (left ^ right)
        if family == "AND-NOT":
            return (BIT_CATALOG_TRUTH_TABLE_MASK ^ left) & right
        if family == "OR-NOT":
            return (BIT_CATALOG_TRUTH_TABLE_MASK ^ left) | right

    ternary_match = re.fullmatch(r"(SEL-NAND-XNOR|PAR3|MAJ|CH|AO|OA|AX|OX|XA|XO)([0-7])([0-7])([0-7])", op)
    if ternary_match is not None:
        family = ternary_match.group(1)
        first = _bit_catalog_literal_truth(int(ternary_match.group(2)))
        second = _bit_catalog_literal_truth(int(ternary_match.group(3)))
        third = _bit_catalog_literal_truth(int(ternary_match.group(4)))
        return _bit_catalog_ternary_truth(family, first, second, third)

    parenthesized_match = re.fullmatch(r"(SEL-NAND-XNOR|PAR3|MAJ|CH|AO|OA|AX|OX|XA|XO)\(([^()]*)\)", op)
    if parenthesized_match is not None:
        family = parenthesized_match.group(1)
        args = tuple(part.strip() for part in parenthesized_match.group(2).split(","))
        if len(args) == 3:
            first, second, third = (_bit_catalog_operand_truth(arg) for arg in args)
            return _bit_catalog_ternary_truth(family, first, second, third)

    raise ValueError(f"未知の exact bit catalog op です: {op}")


@cache
def _bit_catalog_literal_truth(bit_index: int) -> int:
    """入力 bit の 256 入力 truth table を返す。"""

    table = 0
    for input_value in range(256):
        if (input_value >> (BIT_MANIPULATION_N_BITS - 1 - bit_index)) & 1:
            table |= 1 << input_value
    return table


def _bit_catalog_operand_truth(label: str) -> int:
    """括弧つき ternary label の引数 truth table を返す。"""

    if label == "C0":
        return 0
    if label == "C1":
        return BIT_CATALOG_TRUTH_TABLE_MASK
    literal_match = re.fullmatch(r"(I|NOT)([0-7])", label)
    if literal_match is None:
        raise ValueError(f"未知の exact bit catalog operand です: {label}")
    table = _bit_catalog_literal_truth(int(literal_match.group(2)))
    return BIT_CATALOG_TRUTH_TABLE_MASK ^ table if literal_match.group(1) == "NOT" else table


def _bit_catalog_ternary_truth(family: str, first: int, second: int, third: int) -> int:
    """exact catalog の ternary family を truth table 上で適用する。"""

    if family == "MAJ":
        return (first & second) | (first & third) | (second & third)
    if family == "PAR3":
        return first ^ second ^ third
    if family == "CH":
        return (first & second) | ((BIT_CATALOG_TRUTH_TABLE_MASK ^ first) & third)
    if family == "SEL-NAND-XNOR":
        return (first & (BIT_CATALOG_TRUTH_TABLE_MASK ^ (second & third))) | (
            (BIT_CATALOG_TRUTH_TABLE_MASK ^ first) & (BIT_CATALOG_TRUTH_TABLE_MASK ^ (second ^ third))
        )
    if family == "AO":
        return (first & second) | third
    if family == "OA":
        return (first | second) & third
    if family == "AX":
        return (first & second) ^ third
    if family == "OX":
        return (first | second) ^ third
    if family == "XA":
        return (first ^ second) & third
    if family == "XO":
        return (first ^ second) | third
    raise ValueError(f"未知の exact bit catalog ternary family です: {family}")


@cache
def _bit_catalog_exact_truth_to_label() -> dict[int, str]:
    """exact catalog に出る truth table から代表 label への写像を返す。"""

    labels = {op for vector in _load_bit_exact_ops_vectors() for op in vector}
    truth_to_label: dict[int, str] = {}
    for label in sorted(labels):
        truth_to_label.setdefault(_bit_catalog_exact_op_truth(label), label)
    return truth_to_label


def _canonical_bit_catalog_vector(vector: tuple[str, ...]) -> tuple[str, ...] | None:
    """selected vector を catalog membership 用に正規化する。"""

    if len(vector) != BIT_MANIPULATION_N_BITS or any(value == "default 1" for value in vector):
        return None
    canonical: list[str] = []
    for value in vector:
        canonical_value = _canonical_bit_selected_catalog_op(value)
        if canonical_value is None:
            return None
        canonical.append(canonical_value)
    return tuple(canonical)


def _canonical_bit_selected_catalog_op(op: str) -> str | None:
    """THK selected label を exact catalog の label convention へ変換する。"""

    if not _load_bit_exact_ops_vectors():
        return _canonical_bit_catalog_op(op)
    if op == "default 1":
        return None
    try:
        truth = _bit_rule_truth(_parse_bit_catalog_rule_candidate(op))
    except ValueError:
        return None
    return _bit_catalog_exact_truth_to_label().get(truth)


def _canonical_bit_catalog_op(op: str) -> str:
    """同値な solver op label を catalog 内の代表表記へ寄せる。"""

    if op in {"C0", "C1"}:
        return op
    match = re.fullmatch(r"(I|NOT)([0-7])", op)
    if match is not None:
        return op
    binary_match = re.fullmatch(r"(AND-NOT|OR-NOT|XOR-NOT|XNOR|NAND|NOR|AND|OR|XOR)([0-7])([0-7])", op)
    if binary_match is not None:
        family = binary_match.group(1)
        left = binary_match.group(2)
        right = binary_match.group(3)
        if family == "XOR-NOT":
            family = "XNOR"
        if family in {"AND", "OR", "XOR", "XNOR", "NAND", "NOR"}:
            left, right = sorted((left, right))
        return f"{family}{left}{right}"
    ternary_match = re.fullmatch(r"(SEL-NAND-XNOR|PAR3|MAJ|CH|AO|OA|AX|OX|XA|XO)([0-7])([0-7])([0-7])", op)
    if ternary_match is not None:
        family = ternary_match.group(1)
        first = ternary_match.group(2)
        second = ternary_match.group(3)
        third = ternary_match.group(4)
        if family in {"MAJ", "PAR3"}:
            first, second, third = sorted((first, second, third))
        elif family == "SEL-NAND-XNOR" and second > third:
            second, third = third, second
        return f"{family}{first}{second}{third}"
    return op


def _parse_bit_catalog_rule_candidate(op: str) -> NemotronBitRuleCandidate:
    """catalog op label を apply 可能な rule candidate に変換する。"""

    if op in {"C0", "C1"}:
        family = "1" if op == "C1" else "0"
        return NemotronBitRuleCandidate(family, None, None, op)
    literal_match = re.fullmatch(r"(I|NOT)([0-7])", op)
    if literal_match is not None:
        return NemotronBitRuleCandidate(literal_match.group(1), int(literal_match.group(2)), None, op)
    binary_match = re.fullmatch(r"(AND-NOT|OR-NOT|XOR-NOT|XNOR|NAND|NOR|AND|OR|XOR)([0-7])([0-7])", op)
    if binary_match is not None:
        family = binary_match.group(1)
        return NemotronBitRuleCandidate(family, int(binary_match.group(2)), int(binary_match.group(3)), op)
    ternary_match = re.fullmatch(r"(SEL-NAND-XNOR|MAJ)([0-7])([0-7])([0-7])", op)
    if ternary_match is not None:
        family = ternary_match.group(1)
        return NemotronBitRuleCandidate(
            family,
            int(ternary_match.group(2)),
            int(ternary_match.group(3)),
            op,
            tertiary=int(ternary_match.group(4)),
        )
    raise ValueError(f"未知の bit catalog op です: {op}")


def _apply_bit_catalog_vector(question_bits: str, vector: tuple[str, ...]) -> str:
    """catalog vector を query bits に適用した 8-bit 出力を返す。"""

    return "".join(_evaluate_bit_catalog_op(question_bits, op) for op in vector)


def _format_bit_catalog_vector(vector: tuple[str, ...]) -> str:
    """catalog vector を 1 行表示用の compact token 列へ変換する。"""

    return " ".join(_format_bit_catalog_vector_token(value) for value in vector)


def _format_bit_catalog_vector_token(value: str) -> str:
    """vector 内 token を空白なしの dedupe 表記へ整える。"""

    if value == "default 1":
        return "default1"
    if value in _bit_exact_catalog_op_set():
        return value
    return _format_bit_dedupe_value(value)


@cache
def _bit_exact_catalog_op_set() -> frozenset[str]:
    """exact catalog に出る op label 集合を返す。"""

    return frozenset(op for vector in _load_bit_exact_ops_vectors() for op in vector)


def _bit_catalog_op_complexity(op: str) -> int:
    """近傍候補の tie-break 用に op の粗い複雑さを返す。"""

    if op in {"C0", "C1"} or re.fullmatch(r"(I|NOT)[0-7]", op):
        return 1
    if re.fullmatch(r"(AND-NOT|OR-NOT|XOR-NOT|XNOR|NAND|NOR|AND|OR|XOR)[0-7]{2}", op):
        return 2
    return 3


def _format_bit_dedupe_check(check: str) -> str:
    """Matching check の family 名と候補名を dedupe 後表記へ変換する。"""

    if check.endswith(" absent"):
        category_name = check.removesuffix(" absent")
        return f"{_BIT_DEDUPE_CATEGORY_NAME.get(category_name, category_name)} absent"
    parts = check.split()
    if not parts:
        return check
    category_name = _BIT_DEDUPE_CATEGORY_NAME.get(parts[0], parts[0])
    values = [_format_bit_dedupe_value(value) for value in parts[1:]]
    return " ".join([category_name, *values])


def _format_bit_dedupe_value(value: str) -> str:
    """candidate expr や run 文字列を dedupe 後の表記へ変換する。"""

    if value in {"none", "pending", "?", "default 1"}:
        return value
    if " " in value:
        return _format_bit_dedupe_run_text(value)
    return _format_bit_dedupe_expr(value)


def _format_bit_dedupe_run_text(text: str) -> str:
    """`XOR-NOT45 56: 2` のような run 表記を変換する。"""

    if text in {"none", "pending", "?", "default 1"}:
        return text
    main_text, suffix = (text.rsplit(": ", 1) + [""])[:2] if ": " in text else (text, "")
    tokens = main_text.split()
    if not tokens:
        return text
    first_expr = _format_bit_dedupe_expr(tokens[0])
    first_family, _, _, first_complement, first_reverse = _parse_bit_dedupe_expr(tokens[0])
    subsequent_complement = first_complement or first_family in {
        "NOT",
        "NAND",
        "NOR",
        "XNOR",
        "XOR-NOT",
        "OR-NOT",
    }
    subsequent_reverse = first_reverse or first_family == "OR-NOT"
    converted = [first_expr]
    for token in tokens[1:]:
        converted.append(_format_bit_dedupe_compact_token(token, first_family, subsequent_complement, subsequent_reverse))
    converted_text = " ".join(converted)
    return converted_text + (f": {suffix}" if suffix else "")


def _format_bit_dedupe_expr(expr: str) -> str:
    """1 個の候補 expr を dedupe 後の候補 expr にする。"""

    family, digits, suffix, complement, reverse = _parse_bit_dedupe_expr(expr)
    if family is None:
        return expr
    if family == "C" and digits == "1":
        return "~C0" + suffix
    if family == "NOT":
        return "~I" + digits + suffix
    if family in {"NAND", "NOR", "XNOR", "XOR-NOT"}:
        base_family = {"NAND": "AND", "NOR": "OR", "XNOR": "XOR", "XOR-NOT": "XOR"}[family]
        return "~" + base_family + digits + suffix
    if family == "OR-NOT":
        return "~AND-NOT" + digits[::-1] + suffix
    prefix = "~" if complement else ""
    converted_digits = digits[::-1] if reverse else digits
    return prefix + family + converted_digits + suffix


def _format_bit_dedupe_compact_token(
    token: str,
    family: str | None,
    complement: bool,
    reverse: bool,
) -> str:
    """run の 2 個目以降の compact token を変換する。"""

    match = re.fullmatch(r"(?P<digits>[0-7]{1,3})(?P<suffix>[xy]?)", token)
    if match is None or family is None:
        return _format_bit_dedupe_expr(token)
    digits = match.group("digits")
    if reverse:
        digits = digits[::-1]
    prefix = "~" if complement else ""
    return prefix + digits + match.group("suffix")


def _parse_bit_dedupe_expr(expr: str) -> tuple[str | None, str, str, bool, bool]:
    """候補 expr から family, digits, suffix, complement, reverse を読む。"""

    complement = expr.startswith("~")
    raw_expr = expr[1:] if complement else expr
    for family in _BIT_DEDUPE_EXPR_FAMILIES:
        if not raw_expr.startswith(family):
            continue
        rest = raw_expr.removeprefix(family)
        match = re.fullmatch(r"(?P<digits>[0-7]*)(?P<suffix>[xy]?)", rest)
        if match is None:
            continue
        if family == "C":
            return family, match.group("digits"), match.group("suffix"), complement, False
        return family, match.group("digits"), match.group("suffix"), complement, False
    return None, "", "", complement, False


def _format_bit_dedupe_apply_output_row(row: dict[str, object]) -> str:  # noqa: C901
    """Apply section の 1 行を dedupe 後表記にする。"""

    bit_index = row["bit_index"]
    kind = row.get("kind")
    if kind == "default":
        return f"{bit_index} default 1 = 1"
    if kind == "constant":
        expr = str(row["expr"])
        if expr == "C1":
            return f"{bit_index} ~C0 = NOT(0) = 1"
        return f"{bit_index} {expr} = {row['constant_value']}"
    if kind == "identity":
        return f"{bit_index} {row['expr']} = {row['value']}"
    if kind == "not":
        expr = _format_bit_dedupe_expr(str(row["expr"]))
        return f"{bit_index} {expr} = NOT({row['value']}) = {row['negated_value']}"
    if kind == "symmetric_binary":
        family = str(row["family"])
        expr = _format_bit_dedupe_expr(str(row["expr"]))
        if family in {"NAND", "NOR", "XNOR"}:
            base_family = {"NAND": "AND", "NOR": "OR", "XNOR": "XOR"}[family]
            return (
                f"{bit_index} {expr} = NOT({base_family}({row['left_value']},{row['right_value']}))"
                f" = {row['result']}"
            )
        return (
            f"{bit_index} {expr} = {family}({row['left_value']},{row['right_value']})"
            f" = {row['result']}"
        )
    if kind == "ternary":
        return (
            f"{bit_index} {row['expr']} = {row['family']}("
            f"{row['left_value']},{row['middle_value']},{row['right_value']}) = {row['result']}"
        )

    original_expr = str(row["expr"])
    family, _, _, _, _ = _parse_bit_dedupe_expr(original_expr)
    expr = _format_bit_dedupe_expr(original_expr)
    if family == "XOR-NOT":
        return (
            f"{bit_index} {expr} = NOT(XOR({row['left_value']},{row['right_value']}))"
            f" = {row['result']}"
        )
    if family == "OR-NOT":
        return (
            f"{bit_index} {expr} = NOT(AND({row['right_value']},NOT({row['left_value']})))"
            f" = {row['result']}"
        )
    return (
        f"{bit_index} {expr} = {row['base_family']}({row['left_value']},NOT({row['right_value']}))"
        f" = {row['result']}"
    )


def _dedupe_preserve_order(values: object) -> list[str]:
    """順序を保って重複を削る。"""

    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def render_inline_template(template_text: str, variables: dict[str, Any]) -> str:
    """文字列 template と変数から 1 本のテキストを描画する。"""

    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    return environment.from_string(template_text).render(**variables)


def _build_numeral_system_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    details = build_nemotron_numeral_reasoning_details(question)
    if details is None:
        raise ValueError("numeral_system の query number を抽出できません。")
    return {
        "generation_kind": "trace",
        "answer": details.prediction,
        "template_variables": asdict(details),
        "slots": {
            "query_number": details.query_number,
        },
    }


def _build_reasoning_payload(
    *,
    problem_type: str,
    question: str,
    raw_answer: str,
    reasoning_mode: str,
    reasoning_builder_key: str | None,
    numeric24_priority_profile: str | None,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
) -> dict[str, Any]:
    """reasoning mode と problem type に応じた payload を返す。"""

    if reasoning_mode in {"none", "simple"}:
        return {
            "generation_kind": "direct",
            "template_variables": {
                "raw_answer": raw_answer,
            },
            "slots": {},
        }

    builders = {
        "bit_manipulation": _build_bit_manipulation_payload,
        "numeral_system": _build_numeral_system_payload,
        "equation_transformation": _build_equation_transformation_payload,
        "text_cipher": _build_text_cipher_payload,
        "unit_conversion": _build_unit_conversion_payload,
        "physics_gravity": _build_physics_gravity_payload,
    }
    builder = builders.get(problem_type)
    if builder is None:
        if simple_template_path is not None:
            return {
                "generation_kind": "direct",
                "reasoning_mode": "simple",
                "template_variables": {
                    "raw_answer": raw_answer,
                },
                "slots": {},
            }
        raise ValueError(f"未対応の problem_type です: {problem_type}")
    if problem_type == "text_cipher":
        return builder(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=reasoning_builder_key,
            template_path=template_path,
            subtype_template_paths=subtype_template_paths,
        )
    if problem_type == "bit_manipulation":
        return builder(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=reasoning_builder_key,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if problem_type == "equation_transformation":
        return builder(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=reasoning_builder_key,
            numeric24_priority_profile=numeric24_priority_profile,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    return builder(question=question, raw_answer=raw_answer)


def _build_bit_manipulation_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str | None,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """bit manipulation の structured reasoning payload を返す。"""

    effective_builder_key = reasoning_builder_key or "thk_bit"
    builder = BIT_MANIPULATION_REASONING_BUILDERS.get(effective_builder_key)
    if builder is None:
        raise ValueError(f"未知の bit_manipulation reasoning_builder_key です: {effective_builder_key}")

    result = builder(question)
    catalog_repair_result = (
        _build_bit_catalog_repair_result([dict(block) for block in result.reasoning_blocks])
        if effective_builder_key in BIT_CATALOG_REPAIR_BUILDER_KEYS
        else None
    )
    catalog_repair_prediction = (
        catalog_repair_result.accepted_answer if catalog_repair_result is not None else None
    )
    effective_prediction = catalog_repair_prediction if catalog_repair_prediction is not None else result.prediction
    if effective_prediction is None or effective_prediction != raw_answer:
        if structured_failure_mode == "trace_anyway":
            return _build_bit_manipulation_trace_payload(
                result=result,
                effective_builder_key=effective_builder_key,
                raw_answer=raw_answer,
                answer_matches_solver_prediction=result.prediction == raw_answer,
                catalog_repair_result=catalog_repair_result,
            )
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("bit_manipulation の structured reasoning を正解 answer に整合させられません。")

    return _build_bit_manipulation_trace_payload(
        result=result,
        effective_builder_key=effective_builder_key,
        raw_answer=raw_answer,
        answer_matches_solver_prediction=result.prediction == raw_answer,
        catalog_repair_result=catalog_repair_result,
    )


def _build_bit_manipulation_trace_payload(
    *,
    result: Any,
    effective_builder_key: str,
    raw_answer: str,
    answer_matches_solver_prediction: bool,
    catalog_repair_result: BitCatalogRepairResult | None = None,
) -> dict[str, Any]:
    """bit manipulation solver trace を SFT record 用 payload に変換する。"""

    catalog_repair_prediction = (
        catalog_repair_result.accepted_answer if catalog_repair_result is not None else None
    )
    payload = {
        "generation_kind": "trace",
        "template_variables": {
            "reasoning_blocks": [dict(block) for block in result.reasoning_blocks],
            "selected_rule_exprs": list(result.selected_rule_exprs),
            "selected_rule_name": result.selected_rule_name,
        },
        "slots": {
            "reasoning_builder_key": effective_builder_key,
            "solver_key": "bit_manipulation_thk",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
            "selected_rule_name": result.selected_rule_name,
            "selected_rule_exprs": list(result.selected_rule_exprs),
        },
    }
    if catalog_repair_result is not None:
        payload["template_variables"]["catalog_repair_prediction"] = catalog_repair_prediction
        payload["slots"]["catalog_repair_prediction"] = catalog_repair_prediction
        payload["slots"]["answer_matches_catalog_repair"] = catalog_repair_prediction == raw_answer
        if catalog_repair_prediction is not None:
            payload["answer"] = catalog_repair_prediction
    return payload


def _build_structured_failure_payload(
    *,
    raw_answer: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any] | None:
    """structured reasoning 生成失敗時の fallback payload を返す。"""

    if structured_failure_mode is None:
        if simple_template_path is None:
            return None
        return {
            "generation_kind": "fallback_simple",
            "reasoning_mode": "simple",
            "template_variables": {
                "raw_answer": raw_answer,
            },
            "slots": {},
        }
    if structured_failure_mode in {"simple", "trace_anyway"}:
        if simple_template_path is None:
            raise ValueError("structured failure mode が simple の場合は simple_template_path が必要です。")
        return {
            "generation_kind": "fallback_simple",
            "reasoning_mode": "simple",
            "template_variables": {
                "raw_answer": raw_answer,
            },
            "slots": {},
        }
    if structured_failure_mode == "skip":
        return {
            "generation_kind": "skipped",
            "skip_record": True,
        }
    if structured_failure_mode == "error":
        return None
    raise ValueError(f"未対応の structured_failure_mode です: {structured_failure_mode}")


def _build_equation_transformation_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str | None,
    numeric24_priority_profile: str | None,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """equation_transformation の structured reasoning payload を返す。"""

    configure_numeric24_priority_profile(numeric24_priority_profile)

    effective_builder_key = reasoning_builder_key or "numeric24_trace"
    if effective_builder_key not in {
        "numeric24_trace",
        "numeric24_prior_mode",
        "pure_join_only",
        "symbolic_reducer",
        "symbolic_reducer_exhaustive_upto4",
        "symbolic_reducer_prefix",
        "symbolic_reducer_search_order_tuple_state",
        "pure_symbol_small_row_residual",
        "pure_symbol_small_row_residual_v4",
        "pure_symbol_small_row_residual_v5",
        "pure_symbol_small_row_residual_v6",
        "pure_symbol_small_row_residual_v7",
        "pure_symbol_small_row_residual_v8",
        "symbolic_reducer_forced_flip_sub_prefix_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_step2_status",
    }:
        raise ValueError(f"未知の equation_transformation reasoning_builder_key です: {effective_builder_key}")

    if effective_builder_key == "pure_join_only":
        return _build_equation_transformation_pure_join_only_payload(
            question=question,
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key in {
        "symbolic_reducer",
        "symbolic_reducer_prefix",
        "symbolic_reducer_exhaustive_upto4",
    }:
        return _build_equation_transformation_symbolic_reducer_payload(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=effective_builder_key,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key == "symbolic_reducer_search_order_tuple_state":
        return _build_equation_transformation_tuple_state_search_payload(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=effective_builder_key,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key in {
        "pure_symbol_small_row_residual",
        "pure_symbol_small_row_residual_v4",
        "pure_symbol_small_row_residual_v5",
        "pure_symbol_small_row_residual_v6",
        "pure_symbol_small_row_residual_v7",
        "pure_symbol_small_row_residual_v8",
    }:
        return _build_equation_transformation_pure_symbol_small_row_residual_payload(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=effective_builder_key,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key in {
        "symbolic_reducer_forced_flip_sub_prefix_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_once",
        "symbolic_reducer_forced_flip_sub_prefix_tuple_state_step2_status",
    }:
        return _build_equation_transformation_symbolic_reducer_forced_rule_once_payload(
            question=question,
            raw_answer=raw_answer,
            reasoning_builder_key=effective_builder_key,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
    if effective_builder_key == "numeric24_prior_mode":
        payload = build_numeric24_prior_mode_reasoning_payload(
            question,
            raw_answer,
            allow_answer_mismatch=structured_failure_mode == "trace_anyway",
        )
    else:
        payload = build_numeric24_reasoning_payload(question, raw_answer)
    if payload is None:
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation の structured reasoning を正解 answer に整合させられません。")

    return {
        "generation_kind": "trace",
        "template_variables": payload,
        "slots": {
            "reasoning_builder_key": effective_builder_key,
            "solver_key": "equation_transformation_numeric24",
            "selected_rule_name": payload["selected_rule_name"],
            "selected_mode_name": payload["selected_mode_name"],
            "solver_prediction": payload.get("solver_prediction"),
            "answer_matches_solver_prediction": payload.get("answer_matches_solver_prediction", True),
        },
    }


def _build_equation_transformation_symbolic_reducer_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """symbolic reducer trace を SFT record 用 payload に変換する。"""

    result = (
        solve_equation_transformation_symbolic_reducer_exhaustive_upto4_result(question)
        if reasoning_builder_key == "symbolic_reducer_exhaustive_upto4"
        else solve_equation_transformation_symbolic_reducer_result(question)
    )
    if reasoning_builder_key == "symbolic_reducer_exhaustive_upto4" and not _symbolic_reducer_result_uses_full_rows(
        result
    ):
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError(
            "equation_transformation exhaustive_u4 trace に full-row ではない reducer が含まれています。"
        )
    answer_matches_solver_prediction = result.prediction == raw_answer
    if not answer_matches_solver_prediction and structured_failure_mode != "trace_anyway":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation symbolic_reducer trace を正解 answer に整合させられません。")

    return {
        "generation_kind": "trace",
        "template_variables": (
            build_symbolic_reducer_prefix_template_variables(result)
            if reasoning_builder_key == "symbolic_reducer_prefix"
            else build_symbolic_reducer_template_variables(
                result,
                compact_digit_tables=reasoning_builder_key == "symbolic_reducer_exhaustive_upto4",
            )
        ),
        "slots": {
            "reasoning_builder_key": reasoning_builder_key,
            "solver_key": (
                "equation_transformation_symbolic_reducer_exhaustive_upto4"
                if reasoning_builder_key == "symbolic_reducer_exhaustive_upto4"
                else "equation_transformation_symbolic_reducer"
            ),
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
        },
    }


def _build_equation_transformation_tuple_state_search_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """tuple-state search trace を SFT record 用 payload に変換する。"""

    result = solve_equation_transformation_tuple_state_search_result(question)
    answer_matches_solver_prediction = result.prediction == raw_answer
    if not answer_matches_solver_prediction and structured_failure_mode != "trace_anyway":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation tuple-state search trace を正解 answer に整合させられません。")

    return {
        "generation_kind": "trace",
        "template_variables": build_tuple_state_search_template_variables(result),
        "slots": {
            "reasoning_builder_key": reasoning_builder_key,
            "solver_key": "equation_transformation_tuple_state_search",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
        },
    }


def _build_equation_transformation_pure_symbol_small_row_residual_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """small-row residual trace を SFT record 用 payload に変換する。"""

    solver_config = None
    if reasoning_builder_key == "pure_symbol_small_row_residual_v4":
        solver_config = PureSymbolSmallRowResidualConfig(branch_residual_valids=True)
    elif reasoning_builder_key == "pure_symbol_small_row_residual_v5":
        solver_config = PureSymbolSmallRowResidualConfig(branch_residual_valids=True, trace_variant="v5")
    elif reasoning_builder_key == "pure_symbol_small_row_residual_v6":
        solver_config = PureSymbolSmallRowResidualConfig(branch_residual_valids=True, trace_variant="v6")
    elif reasoning_builder_key == "pure_symbol_small_row_residual_v7":
        solver_config = PureSymbolSmallRowResidualConfig(branch_residual_valids=True, trace_variant="v7")
    elif reasoning_builder_key == "pure_symbol_small_row_residual_v8":
        solver_config = PureSymbolSmallRowResidualConfig(branch_residual_valids=True, trace_variant="v8")
    if solver_config is None:
        result = solve_equation_transformation_pure_symbol_small_row_residual_result(question)
    else:
        result = solve_equation_transformation_pure_symbol_small_row_residual_result(question, config=solver_config)
    answer_matches_solver_prediction = result.prediction == raw_answer
    if result.trace_kind == "message":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation pure_symbol_small_row_residual trace が message になりました。")
    if not answer_matches_solver_prediction and structured_failure_mode != "trace_anyway":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation pure_symbol_small_row_residual trace を正解 answer に整合させられません。")

    return {
        "generation_kind": "trace",
        "template_variables": build_pure_symbol_small_row_residual_template_variables(result),
        "slots": {
            "reasoning_builder_key": reasoning_builder_key,
            "solver_key": "equation_transformation_pure_symbol_small_row_residual",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
            "pure_symbol_small_row_residual_trace_kind": result.trace_kind,
            "pure_symbol_small_row_residual_answer_family": (
                "join_answer" if result.trace_kind == "direct_join" else "non_join_answer"
            ),
        },
    }


def _symbolic_reducer_result_uses_full_rows(result: Any) -> bool:
    """exhaustive_u4 trace として出せる full-row reducer だけか判定する。"""

    if getattr(result, "trace_kind", None) != "arithmetic":
        return True
    for step in getattr(result, "selected_steps", ()):
        step_result = getattr(step, "result", None)
        if step_result is not None and not getattr(step_result, "full_rows", False):
            return False
        for attempt in getattr(step, "rule_attempts", ()):
            attempt_result = getattr(attempt, "result", None)
            if attempt_result is not None and not getattr(attempt_result, "full_rows", False):
                return False
    return True


def _build_equation_transformation_symbolic_reducer_forced_rule_once_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """search 初手だけ forced rule に差し替えた診断用 symbolic reducer trace を返す。"""

    result = solve_equation_transformation_symbolic_reducer_forced_rule_once_result(
        question,
        allow_domain_override=reasoning_builder_key in FORCED_FLIP_SUB_PREFIX_TUPLE_STATE_KEYS,
    )
    if result is None or not result.selected_steps:
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation forced-rule trace を作れません。")
    attempt = result.selected_steps[0].rule_attempts[0]
    template_variables = _build_forced_rule_template_variables(result, reasoning_builder_key)
    validation_error = _forced_rule_template_validation_error(reasoning_builder_key, template_variables)
    if validation_error is not None:
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError(validation_error)
    return {
        "generation_kind": "trace",
        "template_variables": template_variables,
        "slots": {
            "reasoning_builder_key": reasoning_builder_key,
            "solver_key": "equation_transformation_symbolic_reducer_forced_rule_once",
            "solver_prediction": result.prediction,
            "forced_rule_name": attempt.rule_name,
            "forced_step_status": attempt.status,
            "forced_step2_status": _tuple_state_step2_status(template_variables),
            "tuple_state_rows0_category": _tuple_state_rows0_category(template_variables),
        },
    }


def _build_forced_rule_template_variables(
    result: Any,
    reasoning_builder_key: str,
) -> dict[str, Any]:
    """forced rule trace の builder key に対応する template 変数を作る。"""

    if reasoning_builder_key == FORCED_FLIP_SUB_PREFIX_TUPLE_STATE_STEP2_STATUS_KEY:
        return build_symbolic_reducer_forced_rule_tuple_state_step2_status_template_variables(result)
    if reasoning_builder_key == "symbolic_reducer_forced_flip_sub_prefix_tuple_state_once":
        return build_symbolic_reducer_forced_rule_tuple_state_once_template_variables(result)
    return build_symbolic_reducer_forced_rule_once_template_variables(result)


def _forced_rule_template_validation_error(
    reasoning_builder_key: str,
    template_variables: dict[str, Any],
) -> str | None:
    """forced rule trace の validation error 文言を返す。"""

    if (
        reasoning_builder_key in FORCED_FLIP_SUB_PREFIX_TUPLE_STATE_KEYS
        and not _tuple_state_template_variables_complete(template_variables)
    ):
        return "equation_transformation tuple-state trace に未確定 tuple が含まれています。"
    if (
        reasoning_builder_key == FORCED_FLIP_SUB_PREFIX_TUPLE_STATE_STEP2_STATUS_KEY
        and not _tuple_state_step2_template_variables_complete(template_variables)
    ):
        return "equation_transformation Step2 status trace に有効な tuple/state 行がありません。"
    return None


def _tuple_state_template_variables_complete(template_variables: dict[str, Any]) -> bool:
    """tuple/state trace の tuple 側が全行で確定しているか判定する。"""

    step = template_variables.get("tuple_state_step")
    return _tuple_state_step_rows_complete(step, require_status=False, require_nonempty=False)


def _tuple_state_step2_template_variables_complete(template_variables: dict[str, Any]) -> bool:
    """Step2 status trace に必要な Step1/Step2 行が揃っているか判定する。"""

    step1 = template_variables.get("tuple_state_step")
    step2 = template_variables.get("tuple_state_step2")
    if not _tuple_state_step_rows_complete(
        step1,
        require_status=False,
        require_nonempty=False,
    ):
        return False
    if not isinstance(step2, dict):
        return False
    if not step2.get("available", False):
        return True
    return _tuple_state_step_rows_complete(
        step2,
        require_status=True,
        require_nonempty=False,
    )


def _tuple_state_step_rows_complete(
    step: object,
    *,
    require_status: bool,
    require_nonempty: bool,
) -> bool:
    """tuple/state step の表示行が確定済みか判定する。"""

    if not isinstance(step, dict):
        return False
    rows = step.get("rows")
    if not isinstance(rows, list):
        return False
    if require_nonempty and not rows:
        return False
    for row in rows:
        if not isinstance(row, dict):
            return False
        tuple_text = row.get("tuple")
        if not isinstance(tuple_text, str) or "?" in tuple_text:
            return False
        state_text = row.get("state")
        if not isinstance(state_text, str) or "?" in state_text:
            return False
        if require_status and row.get("status") not in {"keep", "reject"}:
            return False
    return True


def _tuple_state_step2_status(template_variables: dict[str, Any]) -> str | None:
    """metadata 用に Step2 全体の status を返す。"""

    step2 = template_variables.get("tuple_state_step2")
    if not isinstance(step2, dict):
        return None
    status = step2.get("status")
    return status if isinstance(status, str) else None


def _tuple_state_rows0_category(template_variables: dict[str, Any]) -> str:
    """tuple/state trace の rows0 sampling 用 bucket 名を返す。"""

    step1 = template_variables.get("tuple_state_step")
    if isinstance(step1, dict) and step1.get("rows_listed") == 0:
        return "step1_rows0"
    step2 = template_variables.get("tuple_state_step2")
    if isinstance(step2, dict) and step2.get("available", False) and step2.get("rows_listed") == 0:
        return "step2_rows0"
    return "no_rows0"


def _build_equation_transformation_pure_join_only_payload(
    *,
    question: str,
    raw_answer: str,
    structured_failure_mode: str | None,
    simple_template_path: Path | None,
) -> dict[str, Any]:
    """pure symbol join-only solver trace を SFT record 用 payload に変換する。"""

    result = solve_equation_transformation_pure_join_only_details(question)
    answer_matches_solver_prediction = result.prediction == raw_answer
    if not answer_matches_solver_prediction and structured_failure_mode != "trace_anyway":
        failure_payload = _build_structured_failure_payload(
            raw_answer=raw_answer,
            structured_failure_mode=structured_failure_mode,
            simple_template_path=simple_template_path,
        )
        if failure_payload is not None:
            return failure_payload
        raise ValueError("equation_transformation pure_join_only trace を正解 answer に整合させられません。")

    return {
        "generation_kind": "trace",
        "template_variables": {
            "trace_lines": list(result.trace_lines),
        },
        "slots": {
            "reasoning_builder_key": "pure_join_only",
            "solver_key": "equation_transformation_pure_join_only",
            "solver_prediction": result.prediction,
            "answer_matches_solver_prediction": answer_matches_solver_prediction,
        },
    }


def _build_text_cipher_payload(
    *,
    question: str,
    raw_answer: str,
    reasoning_builder_key: str | None,
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
) -> dict[str, Any]:
    if TEXT_CIPHER_QUERY_PATTERN.search(question) is None:
        raise ValueError("text_cipher の query を抽出できません。")

    effective_builder_key = (
        _resolve_text_cipher_reasoning_builder_key(
            template_path=template_path,
            reasoning_builder_key=reasoning_builder_key,
        )
        if template_path is not None
        else reasoning_builder_key
    )
    if effective_builder_key == "thk_text_cipher":
        return _build_text_cipher_thk_payload(
            question=question,
            raw_answer=raw_answer,
        )

    if template_path is None:
        query_match = TEXT_CIPHER_QUERY_PATTERN.search(question)
        if query_match is None:
            raise ValueError("text_cipher の query を抽出できません。")
        query_words = query_match.group(1).strip().split()
        answer_words = raw_answer.split()
        if len(query_words) != len(answer_words):
            raise ValueError("text_cipher の query と answer の語数が一致しません。")

        direct_word_map = _build_text_cipher_direct_word_map(question)
        if all(
            direct_word_map.get(cipher_word) == plain_word
            for cipher_word, plain_word in zip(query_words, answer_words, strict=True)
        ):
            return _build_text_cipher_direct_payload(
                query_words=query_words,
                answer_words=answer_words,
                raw_answer=raw_answer,
            )

        return _build_text_cipher_candidate_payload(
            question=question,
            query_words=query_words,
            answer_words=answer_words,
            raw_answer=raw_answer,
        )

    return {
        "template_variables": {
            "reasoning_attempts": list(
                _build_text_cipher_template_reasoning_attempts(
                    question=question,
                    raw_answer=raw_answer,
                    template_path=template_path,
                    reasoning_builder_key=reasoning_builder_key,
                )
            ),
            "full_sentence": raw_answer,
        },
        "slots": {},
    }


def _build_text_cipher_thk_payload(
    *,
    question: str,
    raw_answer: str,
) -> dict[str, Any]:
    """THK 互換 text cipher structured reasoning payload を返す。"""

    details = solve_text_cipher_thk_details(question)
    if details.prediction is None or details.prediction != raw_answer:
        raise ValueError("text_cipher_thk の structured reasoning を正解 answer に整合させられません。")

    return {
        "generation_kind": "trace",
        "template_variables": {
            "trace_lines": list(details.trace_lines),
            "full_sentence": raw_answer,
        },
        "slots": {
            "reasoning_builder_key": "thk_text_cipher",
            "solver_key": "text_cipher_thk",
        },
    }


def _build_text_cipher_template_reasoning_attempts(
    *,
    question: str,
    raw_answer: str,
    template_path: Path,
    reasoning_builder_key: str | None,
) -> tuple[dict[str, object], ...]:
    """template ごとに text cipher reasoning event の組み立てを切り替える。"""

    effective_builder_key = _resolve_text_cipher_reasoning_builder_key(
        template_path=template_path,
        reasoning_builder_key=reasoning_builder_key,
    )
    builder = TEXT_CIPHER_REASONING_BUILDERS.get(effective_builder_key)
    if builder is None:
        raise ValueError(f"未知の text_cipher reasoning_builder_key です: {effective_builder_key}")
    return builder(question, raw_answer)


def _resolve_text_cipher_reasoning_builder_key(
    *,
    template_path: Path,
    reasoning_builder_key: str | None,
) -> str:
    """text cipher の reasoning builder key を解決する。"""

    if reasoning_builder_key is not None:
        return reasoning_builder_key
    return TEXT_CIPHER_REASONING_BUILDER_KEYS_BY_TEMPLATE_NAME.get(template_path.name, "trace")


def _build_text_cipher_direct_payload(
    *,
    query_words: list[str],
    answer_words: list[str],
    raw_answer: str,
) -> dict[str, Any]:
    """direct_word_lookup subtype の payload を返す。"""

    mapping_pairs: list[str] = []
    seen_cipher_words: set[str] = set()
    for cipher_word, plain_word in zip(query_words, answer_words, strict=True):
        if cipher_word in seen_cipher_words:
            continue
        seen_cipher_words.add(cipher_word)
        mapping_pairs.append(f"{cipher_word} -> {plain_word}")
    return {
        "subtype": "direct_word_lookup",
        "template_variables": {
            "mapping_text": _format_english_list(mapping_pairs),
            "full_sentence": raw_answer,
        },
        "slots": {
            "subtype": "direct_word_lookup",
        },
    }


def _build_text_cipher_candidate_payload(
    *,
    question: str,
    query_words: list[str],
    answer_words: list[str],
    raw_answer: str,
) -> dict[str, Any]:
    """candidate_completion subtype の payload を返す。"""

    cipher_to_plain, plain_to_cipher = _build_partial_substitution_maps(question)
    if cipher_to_plain is None or plain_to_cipher is None:
        raise ValueError("text_cipher の部分換字表を構築できません。")

    prompt_example_words = _extract_prompt_example_words(question)
    assignments: dict[str, str] = {}
    used_plain_words: set[str] = set()
    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)

    initial_partial_sentence = _render_partial_sentence(query_words, assignments, cipher_to_plain)
    forced_sentence = initial_partial_sentence
    candidate_steps: list[dict[str, str]] = []
    unique_cipher_words = list(dict.fromkeys(query_words))

    while True:
        selection = _select_next_cipher_word(
            unique_cipher_words=unique_cipher_words,
            assignments=assignments,
            used_plain_words=used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
        )
        if selection is None:
            break

        target_cipher_word, target_candidates = selection
        chosen_word = final_assignment[target_cipher_word]
        partial_word = _render_partial_word(target_cipher_word, cipher_to_plain)
        new_pairs: list[tuple[str, str]] = []
        if not _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=chosen_word,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
            new_pairs=new_pairs,
        ):
            raise ValueError(f"text_cipher の候補が換字表と矛盾しました: {target_cipher_word} -> {chosen_word}")

        assignments[target_cipher_word] = chosen_word
        used_plain_words.add(chosen_word)
        updated_sentence = _render_partial_sentence(query_words, assignments, cipher_to_plain)
        if len(target_candidates) == 1:
            forced_sentence = updated_sentence
            continue

        candidate_steps.append(
            {
                "partial_word": partial_word,
                "candidates_text": _format_english_list(
                    _select_candidate_preview(list(target_candidates), chosen_word, limit=3)
                ),
                "chosen_word": chosen_word,
                "updated_sentence": updated_sentence,
            }
        )

    return {
        "subtype": "candidate_completion",
        "template_variables": {
            "initial_partial_sentence": initial_partial_sentence,
            "forced_sentence": forced_sentence,
            "candidate_steps": candidate_steps,
            "full_sentence": raw_answer,
        },
        "slots": {
            "subtype": "candidate_completion",
        },
    }


def _build_unit_conversion_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    details = build_nemotron_unit_conversion_reasoning_details(question)
    if details is None:
        raise ValueError("unit_conversion の観測値または query を抽出できません。")
    return {
        "generation_kind": "trace",
        "answer": details.prediction,
        "template_variables": asdict(details),
        "slots": {
            "query_value": float(details.query_value_text),
            "factor": float(details.median_factor_text),
        },
    }


def _build_physics_gravity_payload(*, question: str, raw_answer: str) -> dict[str, Any]:
    details = build_nemotron_gravity_reasoning_details(question)
    if details is None:
        raise ValueError("physics_gravity の観測値または query を抽出できません。")
    return {
        "generation_kind": "trace",
        "answer": details.prediction,
        "template_variables": asdict(details),
        "slots": {
            "query_time_sec": float(details.query_time_text),
            "gravity": float(details.median_k_text),
            "k": float(details.median_k_text),
        },
    }


def _render_generate_prompt(
    *,
    prompt: str,
    prompt_template: str,
    source_id: str,
    answer: str,
) -> str:
    """generate record 用の question 文字列を描画する。"""

    stripped_prompt = str(prompt).rstrip()
    if BOXED_USER_INSTRUCTION in stripped_prompt:
        return stripped_prompt
    return render_inline_template(
        prompt_template,
        {
            "prompt": stripped_prompt,
            "answer": answer,
            "id": source_id,
        },
    ).rstrip()


def _render_generate_answer(
    *,
    answer: str,
    answer_template: str,
    prompt: str,
    source_id: str,
) -> str:
    """generate record 用の boxed answer を描画する。"""

    return render_inline_template(
        answer_template,
        {
            "answer": answer,
            "prompt": prompt,
            "id": source_id,
        },
    ).strip()


def _build_sft_messages(*, question: str, reasoning: str, answer: str) -> list[dict[str, str]]:
    """SFT 用の conversational messages を返す。"""

    return [
        {
            "role": "user",
            "content": str(question),
        },
        {
            "role": "assistant",
            "reasoning_content": str(reasoning),
            "content": str(answer),
        },
    ]


def _strip_boxed_answer(answer: str) -> str:
    """既に boxed 済みなら中身だけを取り出す。"""

    stripped_answer = str(answer).strip()
    match = BOXED_ANSWER_PATTERN.fullmatch(stripped_answer)
    if match is None:
        return stripped_answer
    return match.group("answer").strip()


def _render_reasoning(
    *,
    reasoning_mode: str,
    template_variables: dict[str, Any],
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
    subtype: str | None,
    simple_template_path: Path | None,
) -> str:
    """reasoning mode に応じた reasoning 文字列を返す。"""

    if reasoning_mode == "none":
        return ""
    if reasoning_mode == "simple":
        if simple_template_path is None:
            raise ValueError("simple reasoning mode には simple_template_path が必要です。")
        return render_reasoning_template(simple_template_path, template_variables)
    if reasoning_mode == "structured":
        effective_template_path = _resolve_template_path(
            template_path=template_path,
            subtype_template_paths=subtype_template_paths,
            subtype=subtype,
        )
        return render_reasoning_template(effective_template_path, template_variables)
    raise ValueError(f"未対応の reasoning_mode です: {reasoning_mode}")


def _resolve_template_path(
    *,
    template_path: Path | None,
    subtype_template_paths: dict[str, Path] | None,
    subtype: str | None,
) -> Path:
    """payload に応じて利用する template path を返す。"""

    if subtype is not None and subtype_template_paths:
        resolved = subtype_template_paths.get(subtype)
        if resolved is not None:
            return resolved
    if template_path is None:
        raise ValueError("template path を解決できません。")
    return template_path


def _build_text_cipher_direct_word_map(prompt: str) -> dict[str, str]:
    """例題から暗号語と平文語の直接対応表を作る。"""

    direct_word_map: dict[str, str] = {}
    for line in (line.strip() for line in prompt.split("\n") if "->" in line):
        cipher_text, plain_text = [part.strip() for part in line.split("->", maxsplit=1)]
        cipher_words = cipher_text.split()
        plain_words = plain_text.split()
        if len(cipher_words) != len(plain_words):
            continue
        for cipher_word, plain_word in zip(cipher_words, plain_words, strict=True):
            existing = direct_word_map.get(cipher_word)
            if existing is not None and existing != plain_word:
                raise ValueError(f"text_cipher の直接単語対応が衝突しました: {cipher_word}")
            direct_word_map[cipher_word] = plain_word
    return direct_word_map


def _build_final_text_cipher_assignment(
    query_words: list[str],
    answer_words: list[str],
) -> dict[str, str]:
    """query 語と answer 語の対応を一意な assignment へまとめる。"""

    assignment: dict[str, str] = {}
    for cipher_word, plain_word in zip(query_words, answer_words, strict=True):
        existing = assignment.get(cipher_word)
        if existing is not None and existing != plain_word:
            raise ValueError(f"text_cipher の最終 assignment が一意に定まりません: {cipher_word}")
        assignment[cipher_word] = plain_word
    return assignment


def _render_partial_sentence(
    query_words: list[str],
    assignments: dict[str, str],
    cipher_to_plain: dict[str, str],
) -> str:
    """現在の換字表と確定語で query 全体を部分復号する。"""

    return " ".join(
        assignments.get(cipher_word, _render_partial_word(cipher_word, cipher_to_plain)) for cipher_word in query_words
    )


def _render_partial_word(cipher_word: str, cipher_to_plain: dict[str, str]) -> str:
    """1 語を部分復号した表示へ変換する。"""
    return "".join(cipher_to_plain.get(character, "?") for character in cipher_word)


def _select_candidate_preview(candidates: list[str], chosen_word: str, *, limit: int) -> list[str]:
    """reasoning に表示する候補上位列を返す。"""

    if len(candidates) <= limit:
        return candidates
    if chosen_word in candidates[:limit]:
        return candidates[:limit]

    preview = candidates[: limit - 1] + [chosen_word]
    order = {candidate: index for index, candidate in enumerate(candidates)}
    return sorted(dict.fromkeys(preview), key=lambda candidate: order.get(candidate, len(candidates)))


def _format_english_list(items: list[str]) -> str:
    """英語の列挙表現へ整形する。"""

    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _normalize_generate_split(split: str | None) -> str:
    """旧 split 名を含めて train / val へ正規化する。"""

    normalized = str(split or "train").strip()
    if normalized == "fit":
        return "train"
    if normalized in {"train", "val"}:
        return normalized
    raise ValueError(f"generate 用 split が不正です: {split!r}")


def _normalize_source_split_names(value: list[str] | None) -> list[str] | None:
    """source_split_dir から読む split 名を正規化する。"""

    if value is None:
        return None
    normalized = [_normalize_generate_split(str(item)) for item in _to_plain_python(value)]
    if not normalized:
        raise ValueError("source_split_names は空にできません。")
    return list(dict.fromkeys(normalized))


def _resolve_present_splits(frame: pd.DataFrame) -> list[str]:
    """frame 内に存在する split を train, val 順で返す。"""

    present = set(frame["split"].tolist())
    return [split_name for split_name in ("train", "val") if split_name in present]


def _resolve_structured_failure_mode_for_split(
    problem_type_config: ProblemTypeConfig,
    *,
    split: str,
) -> str | None:
    """problem type config から split ごとの structured failure mode を返す。"""

    if split == "train":
        return problem_type_config.structured_failure_mode_train
    if split == "val":
        return problem_type_config.structured_failure_mode_val
    raise ValueError(f"未対応の split です: {split}")


def _resolve_token_overflow_mode_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> str | None:
    """split ごとの completion token overflow policy を返す。"""

    if split == "train":
        return experiment.token_overflow_mode_train
    if split == "val":
        return experiment.token_overflow_mode_val
    raise ValueError(f"未対応の split です: {split}")


def _resolve_min_completion_tokens_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> int | None:
    """split ごとの completion token 下限を返す。"""

    if split == "train":
        return experiment.min_completion_tokens_train
    if split == "val":
        return experiment.min_completion_tokens_val
    raise ValueError(f"未対応の split です: {split}")


def _resolve_max_written_records_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> int | None:
    """split ごとの書き出し record 上限を返す。"""

    if split == "train":
        return experiment.max_written_records_train
    if split == "val":
        return experiment.max_written_records_val
    raise ValueError(f"未対応の split です: {split}")


def _resolve_metadata_quota_slot_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> str | None:
    """split ごとの metadata quota slot 名を返す。"""

    if split == "train":
        return experiment.metadata_quota_slot_train
    if split == "val":
        return experiment.metadata_quota_slot_val
    raise ValueError(f"未対応の split です: {split}")


def _resolve_metadata_quota_for_split(
    experiment: GenerateExperimentConfig,
    *,
    split: str,
) -> dict[str, int]:
    """split ごとの metadata quota を返す。"""

    if split == "train":
        return experiment.metadata_quota_train
    if split == "val":
        return experiment.metadata_quota_val
    raise ValueError(f"未対応の split です: {split}")


def _normalize_optional_string(value: str | None) -> str | None:
    """空文字を `None` とみなして文字列を正規化する。"""

    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None


def _normalize_optional_positive_int(value: Any, *, name: str) -> int | None:
    """空値を `None` とみなし、正の整数へ正規化する。"""

    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    normalized = int(value)
    if normalized < 1:
        raise ValueError(f"{name} は 1 以上である必要があります。")
    return normalized


def _normalize_bool(value: Any) -> bool:
    """Hydra 由来の bool 値を正規化する。"""

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _normalize_metadata_quota(value: Any, *, name: str) -> dict[str, int]:
    """metadata quota 設定を `{bucket: positive_int}` へ正規化する。"""

    plain = _to_plain_python(value)
    if plain is None:
        return {}
    if not isinstance(plain, dict):
        raise TypeError(f"{name} は dict である必要があります。")
    normalized: dict[str, int] = {}
    for key, count in plain.items():
        normalized_key = str(key)
        normalized_count = int(count)
        if normalized_count < 1:
            raise ValueError(f"{name}.{normalized_key} は 1 以上である必要があります。")
        normalized[normalized_key] = normalized_count
    return normalized


def _to_plain_python(value: Any) -> Any:
    """DictConfig / ListConfig を plain python へ変換する。"""

    if isinstance(value, DictConfig):
        return {key: _to_plain_python(item) for key, item in value.items()}
    if isinstance(value, ListConfig):
        return [_to_plain_python(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_plain_python(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain_python(item) for item in value]
    return value
