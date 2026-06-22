from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import pandas as pd
from jinja2 import Environment, StrictUndefined
from joblib import Parallel, delayed

from nvidia_nemotron_model_reasoning_challenge.eval.metric import extract_final_answer, verify
from nvidia_nemotron_model_reasoning_challenge.eval.result_io import (
    append_results_jsonl,
    read_results_jsonl,
    write_results_jsonl,
)
from nvidia_nemotron_model_reasoning_challenge.eval.rule_match_analysis import (
    collect_exhaustive_rule_scan,
)
from nvidia_nemotron_model_reasoning_challenge.eval.solver_trace import build_solver_trace_payload
from nvidia_nemotron_model_reasoning_challenge.solver import (
    DISPATCH_SOLVER_KEYS,
    classify_puzzle,
    resolve_trace_solver_key_for_prompt,
    solve_prompt_with_solver_key,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    configure_numeric24_priority_profile,
)
from nvidia_nemotron_model_reasoning_challenge.viewer_data import build_solver_summary, load_problem_frame

RESULT_COLUMNS = [
    "id",
    "solver",
    "puzzle_type",
    "answer",
    "formatted_prompt",
    "selected_rule_name",
    "matching_rule_names",
    "correct_matching_rule_names",
    "raw_output",
    "raw_output_char_len",
    "raw_output_token_len",
    "completion_token_count",
    "completion_avg_logprob",
    "completion_min_logprob",
    "raw_trace_path",
    "prediction",
    "is_correct",
    "is_applicable",
    "error_message",
]
FIXED_EVAL_BATCH_SIZE = 64


@dataclass(slots=True)
class BackendResponse:
    """単一問題に対する backend 応答を表す。"""

    raw_output: str | None
    is_applicable: bool = True
    error_message: str | None = None
    selected_rule_name: str | None = None
    matching_rule_names: list[str] = field(default_factory=list)
    correct_matching_rule_names: list[str] = field(default_factory=list)
    prompt_token_ids: list[int] = field(default_factory=list)
    prompt_token_texts: list[str] = field(default_factory=list)
    completion_token_ids: list[int] = field(default_factory=list)
    completion_token_texts: list[str] = field(default_factory=list)
    completion_token_logprobs: list[float | None] = field(default_factory=list)


@dataclass(slots=True)
class PromptTemplateConfig:
    """Jinja2 ベースの prompt 描画設定。"""

    template: str = "{{ prompt }}"
    variables: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の DictConfig を plain dict へ正規化する。"""

        self.variables = _to_plain_python(self.variables)


@dataclass(slots=True)
class SolverLogTemplateConfig:
    """solver backend の raw_output 描画設定。"""

    template_path: str | None = None
    puzzle_type_template_paths: dict[str, str] = field(default_factory=dict)
    variables: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の DictConfig を plain Python へ正規化する。"""

        self.template_path = None if self.template_path is None else str(self.template_path)
        self.puzzle_type_template_paths = {
            str(key): str(value)
            for key, value in _to_plain_python(self.puzzle_type_template_paths).items()
        }
        self.variables = _to_plain_python(self.variables)


@dataclass(slots=True)
class SolverBackendConfig:
    """rule solver backend の設定。"""

    kind: str = "solver"
    solver_key: str = "rule_dispatch"
    n_jobs: int = 1
    exhaustive_rule_scan: bool = True
    numeric24_priority_profile: str = "default"
    dispatch_solver_keys: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hydra instantiate 後の設定を plain python へ正規化する。"""

        self.numeric24_priority_profile = str(self.numeric24_priority_profile)
        self.dispatch_solver_keys = {
            str(key): str(value)
            for key, value in _to_plain_python(self.dispatch_solver_keys).items()
        }


@dataclass(slots=True)
class VllmBackendConfig:
    """vLLM backend の設定。"""

    kind: str = "vllm"
    model_name_or_path: str = ""
    adapter_path: str | None = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    max_num_seqs: int = 64
    max_lora_rank: int = 32
    trust_remote_code: bool = True
    dtype: str = "bfloat16"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 7680
    disable_log_stats: bool = True
    enable_prefix_caching: bool = False
    enable_chunked_prefill: bool = False
    apply_chat_template: bool = False
    chat_template_add_generation_prompt: bool = True
    chat_template_enable_thinking: bool = True
    save_logprob_trace: bool = False
    lora_name: str = "submission_adapter"
    lora_int_id: int = 1


@dataclass(slots=True)
class GenericEvaluation:
    """汎用評価結果。"""

    results: pd.DataFrame
    summary: pd.DataFrame


@dataclass(slots=True)
class VllmTextGenerator:
    """vLLM の生成コンポーネントを再利用する薄いラッパー。"""

    llm: object
    sampling_params: object
    lora_request: object | None = None
    tokenizer: object | None = None
    save_logprob_trace: bool = False

    def generate(self, prompts: list[str]) -> list[str]:
        """与えられた prompt 群に対してテキスト生成を返す。"""

        return [response.raw_output or "" for response in self.generate_responses(prompts)]

    def generate_responses(self, prompts: list[str]) -> list[BackendResponse]:
        """与えられた prompt 群に対して trace 付き応答を返す。"""

        outputs = self.llm.generate(
            prompts,
            self.sampling_params,
            use_tqdm=False,
            lora_request=self.lora_request,
        )
        responses: list[BackendResponse] = []
        for output in outputs:
            prompt_token_ids = (
                [int(token_id) for token_id in list(output.prompt_token_ids or [])]
                if self.save_logprob_trace
                else []
            )
            if not output.outputs:
                responses.append(
                    BackendResponse(
                        raw_output="",
                        prompt_token_ids=prompt_token_ids,
                        prompt_token_texts=_decode_token_texts(
                            tokenizer=self.tokenizer,
                            token_ids=prompt_token_ids,
                        ),
                    )
                )
                continue
            completion = output.outputs[0]
            if not self.save_logprob_trace:
                responses.append(BackendResponse(raw_output=completion.text.strip()))
                continue

            completion_token_ids = [int(token_id) for token_id in list(completion.token_ids)]
            responses.append(
                BackendResponse(
                    raw_output=completion.text.strip(),
                    prompt_token_ids=prompt_token_ids,
                    prompt_token_texts=_decode_token_texts(
                        tokenizer=self.tokenizer,
                        token_ids=prompt_token_ids,
                    ),
                    completion_token_ids=completion_token_ids,
                    completion_token_texts=_extract_completion_token_texts(
                        tokenizer=self.tokenizer,
                        token_ids=completion_token_ids,
                        logprobs=completion.logprobs,
                    ),
                    completion_token_logprobs=_extract_completion_token_logprobs(
                        token_ids=completion_token_ids,
                        logprobs=completion.logprobs,
                    ),
                )
            )
        return responses


def render_prompt_template(prompt: str, config: PromptTemplateConfig) -> str:
    """Jinja2 テンプレートから評価用 prompt を描画する。"""

    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    template = environment.from_string(config.template)
    return template.render(prompt=prompt, **config.variables)


def render_solver_log_template(
    payload: dict[str, object] | None,
    config: SolverLogTemplateConfig | None,
) -> str | None:
    """solver trace payload を Jinja2 template から描画する。"""

    if payload is None:
        return None
    if config is None or config.template_path is None:
        if config is None or not config.puzzle_type_template_paths:
            return str(payload.get("default_output"))

    puzzle_type = str(payload.get("puzzle_type", "") or "").strip()
    effective_template_path = config.puzzle_type_template_paths.get(puzzle_type)
    if effective_template_path is None:
        effective_template_path = config.template_path
    if effective_template_path is None:
        return str(payload.get("default_output"))

    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    template = environment.from_string(Path(effective_template_path).read_text(encoding="utf-8"))
    variables = dict(config.variables)
    variables.update(payload)
    return template.render(**variables).strip()


def apply_vllm_chat_template(
    prompts: list[str],
    *,
    tokenizer: object,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> list[str]:
    """tokenizer の chat template を user prompt 群へ適用する。"""

    formatted_prompts: list[str] = []
    for prompt in prompts:
        try:
            formatted_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        except Exception:
            formatted_prompt = prompt
        formatted_prompts.append(str(formatted_prompt))
    return formatted_prompts


def _decode_single_token_text(tokenizer: object | None, token_id: int) -> str:
    """token id を 1 トークン分だけ文字列へ復元する。"""

    if tokenizer is None:
        return str(token_id)
    try:
        decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    except Exception:
        return str(token_id)
    return str(decoded)


def _decode_token_texts(*, tokenizer: object | None, token_ids: list[int]) -> list[str]:
    """token id 列を viewer 用の token text 列へ変換する。"""

    return [_decode_single_token_text(tokenizer, token_id) for token_id in token_ids]


def _extract_completion_token_texts(
    *,
    tokenizer: object | None,
    token_ids: list[int],
    logprobs: object | None,
) -> list[str]:
    """completion token text を logprob 情報か tokenizer から抽出する。"""

    token_texts: list[str] = []
    for index, token_id in enumerate(token_ids):
        decoded_token: str | None = None
        if logprobs is not None and index < len(logprobs):
            one_position = logprobs[index]
            if one_position:
                selected_logprob = one_position.get(token_id)
                if selected_logprob is None and len(one_position) == 1:
                    selected_logprob = next(iter(one_position.values()))
                if selected_logprob is not None and selected_logprob.decoded_token is not None:
                    decoded_token = str(selected_logprob.decoded_token)
        token_texts.append(decoded_token or _decode_single_token_text(tokenizer, token_id))
    return token_texts


def _extract_completion_token_logprobs(
    *,
    token_ids: list[int],
    logprobs: object | None,
) -> list[float | None]:
    """completion token ごとの採択 logprob を取り出す。"""

    if logprobs is None:
        return []

    token_logprobs: list[float | None] = []
    for index, token_id in enumerate(token_ids):
        if index >= len(logprobs):
            token_logprobs.append(None)
            continue
        one_position = logprobs[index]
        if not one_position:
            token_logprobs.append(None)
            continue
        selected_logprob = one_position.get(token_id)
        if selected_logprob is None and len(one_position) == 1:
            selected_logprob = next(iter(one_position.values()))
        token_logprobs.append(None if selected_logprob is None else float(selected_logprob.logprob))
    return token_logprobs


def _count_completion_tokens(response: BackendResponse) -> int:
    """completion trace に含まれる token 数を返す。"""

    return max(
        len(response.completion_token_ids),
        len(response.completion_token_texts),
        len(response.completion_token_logprobs),
    )


def _build_logprob_trace_records(response: BackendResponse) -> list[dict[str, object]]:
    """viewer 用 sidecar に書き出す token trace を組み立てる。"""

    trace_records: list[dict[str, object]] = []
    prompt_token_count = max(len(response.prompt_token_ids), len(response.prompt_token_texts))
    for token_index in range(prompt_token_count):
        token_id = response.prompt_token_ids[token_index] if token_index < len(response.prompt_token_ids) else None
        token_text = (
            response.prompt_token_texts[token_index]
            if token_index < len(response.prompt_token_texts)
            else (str(token_id) if token_id is not None else "")
        )
        trace_records.append(
            {
                "token_index": token_index,
                "segment": "prompt",
                "token_id": token_id,
                "text": token_text,
                "logprob": None,
            }
        )

    completion_token_count = _count_completion_tokens(response)
    for token_index in range(completion_token_count):
        token_id = (
            response.completion_token_ids[token_index]
            if token_index < len(response.completion_token_ids)
            else None
        )
        token_text = (
            response.completion_token_texts[token_index]
            if token_index < len(response.completion_token_texts)
            else (str(token_id) if token_id is not None else "")
        )
        token_logprob = (
            response.completion_token_logprobs[token_index]
            if token_index < len(response.completion_token_logprobs)
            else None
        )
        trace_records.append(
            {
                "token_index": token_index,
                "segment": "completion",
                "token_id": token_id,
                "text": token_text,
                "logprob": token_logprob,
            }
        )
    return trace_records


def evaluate_with_runner(
    problem_frame: pd.DataFrame,
    *,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    run_batch: Callable[[list[str]], list[BackendResponse]],
    prepare_prompts: Callable[[list[str]], list[str]] | None = None,
) -> GenericEvaluation:
    """共通 runner を使って問題 DataFrame を評価する。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    rendered_prompts = [
        render_prompt_template(prompt, prompt_template)
        for prompt in prepared_problems["prompt"].astype(str)
    ]
    formatted_prompts = prepare_prompts(rendered_prompts) if prepare_prompts is not None else rendered_prompts
    responses = run_batch(formatted_prompts)
    if len(responses) != len(prepared_problems):
        raise ValueError("backend の応答数が問題数と一致しません。")

    result_records: list[dict[str, object]] = []
    for problem, formatted_prompt, response in zip(
        prepared_problems.itertuples(index=False),
        formatted_prompts,
        responses,
        strict=True,
    ):
        answer = _normalize_answer(problem.answer)
        prediction = _extract_prediction(response.raw_output)
        completion_logprobs = [
            float(logprob)
            for logprob in response.completion_token_logprobs
            if logprob is not None
        ]
        is_correct = bool(
            answer is not None
            and prediction is not None
            and response.is_applicable
            and verify(answer, prediction)
        )
        result_records.append(
            {
                "id": str(problem.id),
                "solver": solver_name,
                "puzzle_type": str(problem.puzzle_type),
                "answer": answer,
                "formatted_prompt": formatted_prompt,
                "selected_rule_name": response.selected_rule_name,
                "matching_rule_names": list(response.matching_rule_names),
                "correct_matching_rule_names": list(response.correct_matching_rule_names),
                "raw_output": response.raw_output if response.raw_output is not None else response.error_message,
                "prediction": prediction,
                "completion_token_count": _count_completion_tokens(response),
                "completion_avg_logprob": (
                    sum(completion_logprobs) / len(completion_logprobs)
                    if completion_logprobs
                    else pd.NA
                ),
                "completion_min_logprob": min(completion_logprobs) if completion_logprobs else pd.NA,
                "raw_trace_path": pd.NA,
                "is_correct": is_correct,
                "is_applicable": bool(response.is_applicable),
                "error_message": response.error_message,
                "_logprob_trace_records": _build_logprob_trace_records(response),
            }
        )

    results = pd.DataFrame.from_records(result_records)
    summary = build_solver_summary(prepared_problems, results)
    return GenericEvaluation(results=results, summary=summary)


def evaluate_solver_backend(
    problem_frame: pd.DataFrame,
    *,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None = None,
) -> GenericEvaluation:
    """rule solver backend で評価する。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    responses = _run_solver_backend(
        prompts=prepared_problems["prompt"].astype(str).tolist(),
        answers=[_normalize_answer(answer) for answer in prepared_problems["answer"].tolist()],
        backend_config=backend_config,
        solver_log_template=solver_log_template,
    )
    return evaluate_with_runner(
        prepared_problems,
        solver_name=solver_name,
        prompt_template=prompt_template,
        run_batch=lambda _: responses,
    )


def evaluate_vllm_backend(
    problem_frame: pd.DataFrame,
    *,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: VllmBackendConfig,
    generate_responses: Callable[[list[str], VllmBackendConfig], list[BackendResponse]] | None = None,
    generate_texts: Callable[[list[str], VllmBackendConfig], list[str]] | None = None,
    prepare_prompts: Callable[[list[str]], list[str]] | None = None,
) -> GenericEvaluation:
    """vLLM backend で評価する。"""

    effective_generate_responses = generate_responses or _generate_responses_with_vllm
    return evaluate_with_runner(
        problem_frame,
        solver_name=solver_name,
        prompt_template=prompt_template,
        prepare_prompts=prepare_prompts,
        run_batch=(
            lambda prompts: effective_generate_responses(prompts, backend_config)
            if generate_responses is not None or generate_texts is None
            else [BackendResponse(raw_output=text) for text in generate_texts(prompts, backend_config)]
        ),
    )


def write_configured_evaluation(
    problem_path: Path,
    output_dir: Path,
    *,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None = None,
    generate_responses: Callable[[list[str], VllmBackendConfig], list[BackendResponse]] | None = None,
    generate_texts: Callable[[list[str], VllmBackendConfig], list[str]] | None = None,
    build_generate_responses: Callable[[VllmBackendConfig], Callable[[list[str]], list[BackendResponse]]] | None = None,
    build_generate_texts: Callable[[VllmBackendConfig], Callable[[list[str]], list[str]]] | None = None,
    count_text_tokens: Callable[[list[str], VllmBackendConfig], list[int | None]] | None = None,
    build_count_text_tokens: Callable[[VllmBackendConfig], Callable[[list[str]], list[int | None]]] | None = None,
    prepare_prompts: Callable[[list[str]], list[str]] | None = None,
    build_prepare_prompts: Callable[[VllmBackendConfig], Callable[[list[str]], list[str]]] | None = None,
    resume: bool = True,
) -> dict[str, Path]:
    """設定に基づいて評価を実行し、artifact を保存する。"""

    started_at = perf_counter()
    created_at = datetime.now(UTC).isoformat()
    prepared_problems = load_problem_frame(problem_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    legacy_results_csv_path = output_dir / "results.csv"
    summary_path = output_dir / "summary.csv"
    metadata_path = output_dir / "metadata.json"

    created_at, existing_results = _resolve_existing_results(
        problem_path=problem_path,
        output_dir=output_dir,
        results_path=results_path,
        legacy_results_csv_path=legacy_results_csv_path,
        summary_path=summary_path,
        metadata_path=metadata_path,
        solver_name=solver_name,
        prompt_template=prompt_template,
        backend_config=backend_config,
        solver_log_template=solver_log_template,
        resume=resume,
        created_at=created_at,
    )

    processed_ids = set(existing_results["id"].astype(str).tolist())
    current_ids = prepared_problems["id"].astype(str)
    unknown_ids = sorted(processed_ids - set(current_ids.tolist()))
    if unknown_ids:
        raise ValueError(f"resume 対象の results.jsonl に未知の id が含まれています: {unknown_ids[:5]}")

    pending_problems = prepared_problems.loc[~current_ids.isin(processed_ids)].copy()
    generate_batch_responses = _resolve_generate_batch_responses(
        backend_config=backend_config,
        generate_responses=generate_responses,
        build_generate_responses=build_generate_responses,
        generate_texts=generate_texts,
        build_generate_texts=build_generate_texts,
    )
    generate_batch_texts = None
    if generate_batch_responses is None:
        generate_batch_texts = _resolve_generate_batch_texts(
            backend_config=backend_config,
            generate_texts=generate_texts,
            build_generate_texts=build_generate_texts,
            generate_responses=generate_responses,
            build_generate_responses=build_generate_responses,
        )
    prepare_batch_prompts = _resolve_prepare_batch_prompts(
        backend_config=backend_config,
        prepare_prompts=prepare_prompts,
        build_prepare_prompts=build_prepare_prompts,
    )
    count_batch_text_tokens = _resolve_count_batch_text_tokens(
        backend_config=backend_config,
        count_text_tokens=count_text_tokens,
        build_count_text_tokens=build_count_text_tokens,
    )
    _write_metadata(
        metadata_path=metadata_path,
        created_at=created_at,
        problem_path=problem_path,
        prepared_problems=prepared_problems,
        solver_name=solver_name,
        prompt_template=prompt_template,
        backend_config=backend_config,
        solver_log_template=solver_log_template,
        status="running",
        elapsed_seconds=perf_counter() - started_at,
        num_result_rows=len(existing_results),
        resume=resume,
        error_message=None,
    )

    try:
        if isinstance(backend_config, SolverBackendConfig):
            existing_results = _append_solver_pending_results(
                pending_problems=pending_problems,
                existing_results=existing_results,
                results_path=results_path,
                summary_path=summary_path,
                metadata_path=metadata_path,
                started_at=started_at,
                created_at=created_at,
                problem_path=problem_path,
                prepared_problems=prepared_problems,
                solver_name=solver_name,
                prompt_template=prompt_template,
                backend_config=backend_config,
                solver_log_template=solver_log_template,
                count_batch_text_tokens=count_batch_text_tokens,
                resume=resume,
            )
        else:
            for problem_batch in _iter_problem_batches(pending_problems, FIXED_EVAL_BATCH_SIZE):
                batch_evaluation = _evaluate_problem_batch(
                    problem_batch=problem_batch,
                    solver_name=solver_name,
                    prompt_template=prompt_template,
                    backend_config=backend_config,
                    solver_log_template=solver_log_template,
                    generate_responses=generate_responses,
                    generate_texts=generate_texts,
                    generate_batch_responses=generate_batch_responses,
                    generate_batch_texts=generate_batch_texts,
                    prepare_prompts=prepare_batch_prompts,
                )
                batch_evaluation = GenericEvaluation(
                    results=_write_logprob_trace_artifacts(
                        _attach_output_lengths(
                            batch_evaluation.results,
                            count_batch_text_tokens=count_batch_text_tokens,
                        ),
                        output_dir=output_dir,
                    ),
                    summary=batch_evaluation.summary,
                )

                _append_results(batch_evaluation.results, results_path)
                existing_results = pd.concat([existing_results, batch_evaluation.results], ignore_index=True)
                _write_summary(summary_path, prepared_problems, existing_results)
                _write_metadata(
                    metadata_path=metadata_path,
                    created_at=created_at,
                    problem_path=problem_path,
                    prepared_problems=prepared_problems,
                    solver_name=solver_name,
                    prompt_template=prompt_template,
                    backend_config=backend_config,
                    solver_log_template=solver_log_template,
                    status="running",
                    elapsed_seconds=perf_counter() - started_at,
                    num_result_rows=len(existing_results),
                    resume=resume,
                    error_message=None,
                )
    except Exception as error:
        _write_metadata(
            metadata_path=metadata_path,
            created_at=created_at,
            problem_path=problem_path,
            prepared_problems=prepared_problems,
            solver_name=solver_name,
            prompt_template=prompt_template,
            backend_config=backend_config,
            solver_log_template=solver_log_template,
            status="failed",
            elapsed_seconds=perf_counter() - started_at,
            num_result_rows=len(existing_results),
            resume=resume,
            error_message=f"{type(error).__name__}: {error}",
        )
        raise

    final_results = _load_existing_results(results_path)
    _write_summary(summary_path, prepared_problems, final_results)
    _write_metadata(
        metadata_path=metadata_path,
        created_at=created_at,
        problem_path=problem_path,
        prepared_problems=prepared_problems,
        solver_name=solver_name,
        prompt_template=prompt_template,
        backend_config=backend_config,
        solver_log_template=solver_log_template,
        status="completed",
        elapsed_seconds=perf_counter() - started_at,
        num_result_rows=len(final_results),
        resume=resume,
        error_message=None,
    )
    return {
        "results": results_path,
        "summary": summary_path,
        "metadata": metadata_path,
    }


def _prepare_problem_frame(problem_frame: pd.DataFrame) -> pd.DataFrame:
    prepared = problem_frame.copy()
    required_columns = {"id", "prompt"}
    missing_columns = required_columns - set(prepared.columns)
    if missing_columns:
        raise ValueError(f"評価には {sorted(required_columns)} 列が必要です: missing={sorted(missing_columns)}")

    prepared["id"] = prepared["id"].astype("string").str.strip()
    prepared["prompt"] = prepared["prompt"].astype("string")
    if "answer" not in prepared.columns:
        prepared["answer"] = pd.Series(pd.NA, index=prepared.index, dtype="string")
    else:
        prepared["answer"] = prepared["answer"].astype("string").replace("", pd.NA)
    if "puzzle_type" not in prepared.columns:
        prepared["puzzle_type"] = prepared["prompt"].map(classify_puzzle)
    return prepared.loc[:, ["id", "prompt", "answer", "puzzle_type"]]


def _resolve_existing_results(
    *,
    problem_path: Path,
    output_dir: Path,
    results_path: Path,
    legacy_results_csv_path: Path,
    summary_path: Path,
    metadata_path: Path,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None,
    resume: bool,
    created_at: str,
) -> tuple[str, pd.DataFrame]:
    if not resume:
        _reset_evaluation_artifacts(results_path, legacy_results_csv_path, summary_path, metadata_path)
        _reset_logprob_trace_artifacts(output_dir / "raw")
        return created_at, _empty_results_frame()

    if not results_path.exists() and legacy_results_csv_path.exists():
        existing_results = _load_legacy_csv_results(legacy_results_csv_path)
        write_results_jsonl(existing_results.loc[:, RESULT_COLUMNS], results_path)
        legacy_results_csv_path.unlink(missing_ok=True)

    existing_metadata = _load_resume_metadata(metadata_path)
    if results_path.exists() and existing_metadata is None:
        raise ValueError(
            "resume 対象の metadata.json が存在しません。"
            "既存結果を引き継がずにやり直す場合は resume=false を指定してください。"
        )
    if existing_metadata is not None:
        _validate_resume_metadata(
            metadata=existing_metadata,
            problem_path=problem_path,
            solver_name=solver_name,
            prompt_template=prompt_template,
            backend_config=backend_config,
            solver_log_template=solver_log_template,
        )
        created_at = str(existing_metadata.get("created_at", created_at))
    existing_results = _load_existing_results(results_path)
    if existing_metadata is not None and not results_path.exists() and existing_metadata.get("num_result_rows", 0) != 0:
        raise ValueError("resume 対象の metadata.json と results.jsonl の内容が矛盾しています。")
    return created_at, existing_results


def _evaluate_problem_batch(
    *,
    problem_batch: pd.DataFrame,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None = None,
    generate_responses: Callable[[list[str], VllmBackendConfig], list[BackendResponse]] | None = None,
    generate_texts: Callable[[list[str], VllmBackendConfig], list[str]] | None = None,
    generate_batch_responses: Callable[[list[str]], list[BackendResponse]] | None = None,
    generate_batch_texts: Callable[[list[str]], list[str]] | None = None,
    prepare_prompts: Callable[[list[str]], list[str]] | None = None,
) -> GenericEvaluation:
    if isinstance(backend_config, SolverBackendConfig):
        return evaluate_solver_backend(
            problem_batch,
            solver_name=solver_name,
            prompt_template=prompt_template,
            backend_config=backend_config,
            solver_log_template=solver_log_template,
        )
    if isinstance(backend_config, VllmBackendConfig):
        if generate_batch_responses is not None:
            return evaluate_with_runner(
                problem_batch,
                solver_name=solver_name,
                prompt_template=prompt_template,
                prepare_prompts=prepare_prompts,
                run_batch=generate_batch_responses,
            )
        if generate_batch_texts is not None:
            return evaluate_with_runner(
                problem_batch,
                solver_name=solver_name,
                prompt_template=prompt_template,
                prepare_prompts=prepare_prompts,
                run_batch=lambda prompts: [
                    BackendResponse(raw_output=text)
                    for text in generate_batch_texts(prompts)
                ],
            )
        return evaluate_vllm_backend(
            problem_batch,
            solver_name=solver_name,
            prompt_template=prompt_template,
            backend_config=backend_config,
            generate_responses=generate_responses,
            generate_texts=generate_texts,
            prepare_prompts=prepare_prompts,
        )
    raise TypeError(f"未対応の backend_config 型です: {type(backend_config)!r}")


def _iter_problem_batches(problem_frame: pd.DataFrame, batch_size: int) -> Sequence[pd.DataFrame]:
    return [
        problem_frame.iloc[start_index : start_index + batch_size].copy()
        for start_index in range(0, len(problem_frame), batch_size)
    ]


def _iter_result_batches(result_frame: pd.DataFrame, batch_size: int) -> Sequence[pd.DataFrame]:
    """結果 DataFrame を保存用 chunk に分ける。"""

    return [
        result_frame.iloc[start_index : start_index + batch_size].copy()
        for start_index in range(0, len(result_frame), batch_size)
    ]


def _append_solver_pending_results(
    *,
    pending_problems: pd.DataFrame,
    existing_results: pd.DataFrame,
    results_path: Path,
    summary_path: Path,
    metadata_path: Path,
    started_at: float,
    created_at: str,
    problem_path: Path,
    prepared_problems: pd.DataFrame,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None,
    count_batch_text_tokens: Callable[[list[str]], list[int | None]] | None,
    resume: bool,
) -> pd.DataFrame:
    """solver backend の pending 全件を一度に処理してから chunk 保存する。"""

    if pending_problems.empty:
        return existing_results

    pending_evaluation = evaluate_solver_backend(
        pending_problems,
        solver_name=solver_name,
        prompt_template=prompt_template,
        backend_config=backend_config,
        solver_log_template=solver_log_template,
    )
    pending_results = _attach_output_lengths(
        pending_evaluation.results,
        count_batch_text_tokens=count_batch_text_tokens,
    )

    accumulated_results = existing_results
    for result_batch in _iter_result_batches(pending_results, FIXED_EVAL_BATCH_SIZE):
        _append_results(result_batch, results_path)
        accumulated_results = pd.concat([accumulated_results, result_batch], ignore_index=True)
        _write_summary(summary_path, prepared_problems, accumulated_results)
        _write_metadata(
            metadata_path=metadata_path,
            created_at=created_at,
            problem_path=problem_path,
            prepared_problems=prepared_problems,
            solver_name=solver_name,
            prompt_template=prompt_template,
            backend_config=backend_config,
            solver_log_template=solver_log_template,
            status="running",
            elapsed_seconds=perf_counter() - started_at,
            num_result_rows=len(accumulated_results),
            resume=resume,
            error_message=None,
        )
    return accumulated_results


def _resolve_generate_batch_texts(
    *,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    generate_texts: Callable[[list[str], VllmBackendConfig], list[str]] | None,
    build_generate_texts: Callable[[VllmBackendConfig], Callable[[list[str]], list[str]]] | None,
    generate_responses: Callable[[list[str], VllmBackendConfig], list[BackendResponse]] | None,
    build_generate_responses: Callable[[VllmBackendConfig], Callable[[list[str]], list[BackendResponse]]] | None,
) -> Callable[[list[str]], list[str]] | None:
    if not isinstance(backend_config, VllmBackendConfig):
        return None
    if build_generate_responses is not None or generate_responses is not None:
        return None
    if build_generate_texts is not None:
        return build_generate_texts(backend_config)
    if generate_texts is not None:
        return lambda prompts: generate_texts(prompts, backend_config)
    return build_vllm_text_generator(backend_config).generate


def _resolve_generate_batch_responses(
    *,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    generate_responses: Callable[[list[str], VllmBackendConfig], list[BackendResponse]] | None,
    build_generate_responses: Callable[[VllmBackendConfig], Callable[[list[str]], list[BackendResponse]]] | None,
    generate_texts: Callable[[list[str], VllmBackendConfig], list[str]] | None,
    build_generate_texts: Callable[[VllmBackendConfig], Callable[[list[str]], list[str]]] | None,
) -> Callable[[list[str]], list[BackendResponse]] | None:
    if not isinstance(backend_config, VllmBackendConfig):
        return None
    if build_generate_responses is not None:
        return build_generate_responses(backend_config)
    if generate_responses is not None:
        return lambda prompts: generate_responses(prompts, backend_config)
    if build_generate_texts is not None or generate_texts is not None:
        return None
    return build_vllm_text_generator(backend_config).generate_responses


def _resolve_prepare_batch_prompts(
    *,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    prepare_prompts: Callable[[list[str]], list[str]] | None,
    build_prepare_prompts: Callable[[VllmBackendConfig], Callable[[list[str]], list[str]]] | None,
) -> Callable[[list[str]], list[str]] | None:
    if not isinstance(backend_config, VllmBackendConfig):
        return None
    if build_prepare_prompts is not None:
        return build_prepare_prompts(backend_config)
    if prepare_prompts is not None:
        return prepare_prompts
    if not backend_config.apply_chat_template:
        return None
    return build_vllm_prompt_preprocessor(backend_config)


def _resolve_count_batch_text_tokens(
    *,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    count_text_tokens: Callable[[list[str], VllmBackendConfig], list[int | None]] | None,
    build_count_text_tokens: Callable[[VllmBackendConfig], Callable[[list[str]], list[int | None]]] | None,
) -> Callable[[list[str]], list[int | None]] | None:
    if not isinstance(backend_config, VllmBackendConfig):
        return None
    if build_count_text_tokens is not None:
        return build_count_text_tokens(backend_config)
    if count_text_tokens is not None:
        return lambda texts: count_text_tokens(texts, backend_config)
    try:
        return build_vllm_token_counter(backend_config)
    except Exception:
        return None


def _empty_results_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=RESULT_COLUMNS)


def _load_existing_results(results_path: Path) -> pd.DataFrame:
    if not results_path.exists():
        return _empty_results_frame()
    results = read_results_jsonl(results_path)
    if results.empty:
        return _empty_results_frame()
    _backfill_optional_result_columns(results)
    missing_columns = set(RESULT_COLUMNS) - set(results.columns)
    if missing_columns:
        raise ValueError(f"resume 対象の results.jsonl に必要列が不足しています: {sorted(missing_columns)}")
    if results["id"].duplicated().any():
        duplicated_ids = results.loc[results["id"].duplicated(), "id"].astype(str).tolist()
        raise ValueError(f"resume 対象の results.jsonl に重複 id があります: {duplicated_ids[:5]}")
    return results.loc[:, RESULT_COLUMNS].copy()


def _load_legacy_csv_results(results_path: Path) -> pd.DataFrame:
    results = pd.read_csv(results_path, dtype={"id": "string"})
    if results.empty:
        return _empty_results_frame()
    _backfill_optional_result_columns(results)
    missing_columns = set(RESULT_COLUMNS) - set(results.columns)
    if missing_columns:
        raise ValueError(f"legacy results.csv に必要列が不足しています: {sorted(missing_columns)}")
    return results.loc[:, RESULT_COLUMNS].copy()


def _backfill_optional_result_columns(results: pd.DataFrame) -> None:
    if "raw_output_char_len" not in results.columns:
        raw_output_series = results.get("raw_output", pd.Series(pd.NA, index=results.index))
        normalized_texts = [_normalize_output_text(value) for value in raw_output_series.tolist()]
        results["raw_output_char_len"] = pd.Series(
            [len(text) if text is not None else pd.NA for text in normalized_texts],
            index=results.index,
            dtype="Int64",
        )
    else:
        results["raw_output_char_len"] = pd.Series(results["raw_output_char_len"], dtype="Int64")

    if "raw_output_token_len" not in results.columns:
        results["raw_output_token_len"] = pd.Series(pd.NA, index=results.index, dtype="Int64")
    else:
        results["raw_output_token_len"] = pd.Series(results["raw_output_token_len"], dtype="Int64")

    if "completion_token_count" not in results.columns:
        results["completion_token_count"] = pd.Series(pd.NA, index=results.index, dtype="Int64")
    else:
        results["completion_token_count"] = pd.Series(results["completion_token_count"], dtype="Int64")

    if "completion_avg_logprob" not in results.columns:
        results["completion_avg_logprob"] = pd.Series(pd.NA, index=results.index, dtype="Float64")
    else:
        results["completion_avg_logprob"] = pd.Series(results["completion_avg_logprob"], dtype="Float64")

    if "completion_min_logprob" not in results.columns:
        results["completion_min_logprob"] = pd.Series(pd.NA, index=results.index, dtype="Float64")
    else:
        results["completion_min_logprob"] = pd.Series(results["completion_min_logprob"], dtype="Float64")

    if "raw_trace_path" not in results.columns:
        results["raw_trace_path"] = pd.Series(pd.NA, index=results.index, dtype="string")
    else:
        results["raw_trace_path"] = pd.Series(
            [_normalize_output_text(value) for value in results["raw_trace_path"].tolist()],
            index=results.index,
            dtype="string",
        )

    if "selected_rule_name" not in results.columns:
        results["selected_rule_name"] = pd.Series(pd.NA, index=results.index, dtype="string")
    else:
        results["selected_rule_name"] = pd.Series(
            [_normalize_output_text(value) for value in results["selected_rule_name"].tolist()],
            index=results.index,
            dtype="string",
        )

    if "matching_rule_names" not in results.columns:
        results["matching_rule_names"] = pd.Series(
            [[] for _ in range(len(results))],
            index=results.index,
            dtype="object",
        )
    else:
        results["matching_rule_names"] = pd.Series(
            [_normalize_rule_name_list(value) for value in results["matching_rule_names"].tolist()],
            index=results.index,
            dtype="object",
        )

    if "correct_matching_rule_names" not in results.columns:
        results["correct_matching_rule_names"] = pd.Series(
            [[] for _ in range(len(results))],
            index=results.index,
            dtype="object",
        )
    else:
        results["correct_matching_rule_names"] = pd.Series(
            [_normalize_rule_name_list(value) for value in results["correct_matching_rule_names"].tolist()],
            index=results.index,
            dtype="object",
        )


def _append_results(results: pd.DataFrame, results_path: Path) -> None:
    if results.empty:
        return
    append_results_jsonl(results.loc[:, RESULT_COLUMNS], results_path)


def _write_summary(summary_path: Path, problem_frame: pd.DataFrame, results: pd.DataFrame) -> None:
    summary = build_solver_summary(problem_frame, results)
    summary.to_csv(summary_path, index=False)


def _reset_evaluation_artifacts(*artifact_paths: Path) -> None:
    for path in artifact_paths:
        path.unlink(missing_ok=True)


def _reset_logprob_trace_artifacts(raw_trace_dir: Path) -> None:
    """sidecar trace ディレクトリを初期化する。"""

    if raw_trace_dir.exists():
        shutil.rmtree(raw_trace_dir)


def _load_resume_metadata(metadata_path: Path) -> dict[str, object] | None:
    if not metadata_path.exists():
        return None
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _validate_resume_metadata(
    *,
    metadata: dict[str, object],
    problem_path: Path,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None,
) -> None:
    expected_fields = {
        "problem_file": str(problem_path),
        "solver_name": solver_name,
        "prompt": asdict(prompt_template),
        "backend": asdict(backend_config),
        "log": None if solver_log_template is None else asdict(solver_log_template),
    }
    mismatched_keys = [
        field_name
        for field_name, expected_value in expected_fields.items()
        if metadata.get(field_name) != expected_value
    ]
    if mismatched_keys:
        raise ValueError(
            "resume 対象の metadata.json が現在の設定と一致しません: "
            f"{', '.join(mismatched_keys)}"
        )


def _write_metadata(
    *,
    metadata_path: Path,
    created_at: str,
    problem_path: Path,
    prepared_problems: pd.DataFrame,
    solver_name: str,
    prompt_template: PromptTemplateConfig,
    backend_config: SolverBackendConfig | VllmBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None,
    status: str,
    elapsed_seconds: float,
    num_result_rows: int,
    resume: bool,
    error_message: str | None,
) -> None:
    metadata = {
        "created_at": created_at,
        "updated_at": datetime.now(UTC).isoformat(),
        "status": status,
        "problem_file": str(problem_path),
        "num_problems": int(len(prepared_problems)),
        "num_result_rows": int(num_result_rows),
        "num_remaining_rows": int(len(prepared_problems) - num_result_rows),
        "solver_name": solver_name,
        "prompt": asdict(prompt_template),
        "backend": asdict(backend_config),
        "log": None if solver_log_template is None else asdict(solver_log_template),
        "resume": resume,
        "eval_batch_size": FIXED_EVAL_BATCH_SIZE,
        "elapsed_seconds": elapsed_seconds,
        "error_message": error_message,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_answer(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _extract_prediction(raw_output: str | None) -> str | None:
    if raw_output is None:
        return None
    if not raw_output.strip():
        return None
    prediction = extract_final_answer(raw_output)
    return prediction if prediction != "NOT_FOUND" else None


def _attach_output_lengths(
    results: pd.DataFrame,
    *,
    count_batch_text_tokens: Callable[[list[str]], list[int | None]] | None,
) -> pd.DataFrame:
    enriched = results.copy()
    normalized_texts = [_normalize_output_text(value) for value in enriched["raw_output"].tolist()]
    enriched["raw_output_char_len"] = pd.Series(
        [len(text) if text is not None else pd.NA for text in normalized_texts],
        index=enriched.index,
        dtype="Int64",
    )

    token_lengths: list[object] = [pd.NA] * len(enriched)
    if count_batch_text_tokens is not None:
        present_indices = [index for index, text in enumerate(normalized_texts) if text is not None]
        present_texts = [normalized_texts[index] for index in present_indices]
        if present_texts:
            counted_token_lengths = count_batch_text_tokens(present_texts)
            if len(counted_token_lengths) != len(present_texts):
                raise ValueError("token 数カウンタの応答数が raw_output 数と一致しません。")
            for index, token_length in zip(present_indices, counted_token_lengths, strict=True):
                token_lengths[index] = pd.NA if token_length is None else int(token_length)
    enriched["raw_output_token_len"] = pd.Series(token_lengths, index=enriched.index, dtype="Int64")
    _backfill_optional_result_columns(enriched)
    return enriched.copy()


def _write_logprob_trace_artifacts(
    results: pd.DataFrame,
    *,
    output_dir: Path,
) -> pd.DataFrame:
    """token 単位 trace を sidecar JSONL へ保存し、結果行へ相対パスを付与する。"""

    if results.empty or "_logprob_trace_records" not in results.columns:
        return results

    enriched = results.copy()
    raw_trace_dir = output_dir / "raw"
    for row_index, row in enriched.iterrows():
        raw_trace_records = row.get("_logprob_trace_records")
        if not isinstance(raw_trace_records, list) or not raw_trace_records:
            continue
        problem_id = str(row["id"])
        raw_trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = raw_trace_dir / f"{problem_id}.jsonl"
        trace_path.write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in raw_trace_records) + "\n",
            encoding="utf-8",
        )
        enriched.at[row_index, "raw_trace_path"] = str(Path("raw") / trace_path.name)
    return enriched


def _normalize_output_text(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _normalize_rule_name_list(value: object) -> list[str]:
    """JSONL の rule 名配列を文字列 list へ正規化する。"""

    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None and str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _run_solver_backend(
    *,
    prompts: list[str],
    answers: list[str | None],
    backend_config: SolverBackendConfig,
    solver_log_template: SolverLogTemplateConfig | None = None,
) -> list[BackendResponse]:
    if backend_config.n_jobs == 0:
        raise ValueError("n_jobs=0 は指定できません。")
    if len(prompts) != len(answers):
        raise ValueError("solver backend の prompt 数と answer 数が一致しません。")
    if backend_config.n_jobs == 1 or len(prompts) <= 1:
        return [
            _run_single_solver_prompt(
                prompt,
                answer,
                backend_config.solver_key,
                dispatch_solver_keys=backend_config.dispatch_solver_keys,
                exhaustive_rule_scan=backend_config.exhaustive_rule_scan,
                numeric24_priority_profile=backend_config.numeric24_priority_profile,
                solver_log_template=solver_log_template,
            )
            for prompt, answer in zip(prompts, answers, strict=True)
        ]
    return Parallel(n_jobs=backend_config.n_jobs, prefer="processes", batch_size="auto")(
        delayed(_run_single_solver_prompt)(
            prompt,
            answer,
            backend_config.solver_key,
            dispatch_solver_keys=backend_config.dispatch_solver_keys,
            exhaustive_rule_scan=backend_config.exhaustive_rule_scan,
            numeric24_priority_profile=backend_config.numeric24_priority_profile,
            solver_log_template=solver_log_template,
        )
        for prompt, answer in zip(prompts, answers, strict=True)
    )


def _run_single_solver_prompt(
    prompt: str,
    answer: str | None,
    solver_key: str,
    *,
    dispatch_solver_keys: dict[str, str],
    exhaustive_rule_scan: bool,
    numeric24_priority_profile: str,
    solver_log_template: SolverLogTemplateConfig | None = None,
) -> BackendResponse:
    configure_numeric24_priority_profile(numeric24_priority_profile)
    effective_trace_solver_key = resolve_trace_solver_key_for_prompt(
        prompt,
        solver_key=solver_key,
        dispatch_solver_keys=dispatch_solver_keys,
    )
    is_applicable = solver_key in DISPATCH_SOLVER_KEYS or effective_trace_solver_key is not None
    if not is_applicable:
        return BackendResponse(raw_output=None, is_applicable=False)

    try:
        selected_rule_name: str | None = None
        matching_rule_names: list[str] = []
        correct_matching_rule_names: list[str] = []
        if exhaustive_rule_scan:
            exhaustive_scan = collect_exhaustive_rule_scan(
                prompt,
                solver_key=solver_key,
                answer=answer,
                dispatch_solver_keys=dispatch_solver_keys,
            )
            prediction = exhaustive_scan.prediction
            selected_rule_name = exhaustive_scan.selected_rule_name
            matching_rule_names = list(exhaustive_scan.matching_rule_names)
            correct_matching_rule_names = list(exhaustive_scan.correct_matching_rule_names)
        else:
            prediction = solve_prompt_with_solver_key(
                prompt,
                solver_key=solver_key,
                dispatch_solver_keys=dispatch_solver_keys,
            )
        trace_payload = build_solver_trace_payload(
            prompt,
            solver_key=effective_trace_solver_key,
            prediction=prediction,
        )
        return BackendResponse(
            raw_output=render_solver_log_template(trace_payload, solver_log_template),
            is_applicable=True,
            selected_rule_name=selected_rule_name,
            matching_rule_names=matching_rule_names,
            correct_matching_rule_names=correct_matching_rule_names,
        )
    except Exception as error:
        return BackendResponse(
            raw_output=None,
            is_applicable=True,
            error_message=f"{type(error).__name__}: {error}",
        )


def _generate_with_vllm(
    prompts: list[str],
    backend_config: VllmBackendConfig,
) -> list[str]:
    return build_vllm_text_generator(backend_config).generate(prompts)


def _generate_responses_with_vllm(
    prompts: list[str],
    backend_config: VllmBackendConfig,
) -> list[BackendResponse]:
    return build_vllm_text_generator(backend_config).generate_responses(prompts)


def build_vllm_text_generator(backend_config: VllmBackendConfig) -> VllmTextGenerator:
    """vLLM engine を初期化し、複数 batch で再利用できる generator を返す。"""

    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError as error:
        raise ImportError(
            "vllm が見つかりません。`uv sync` で依存関係を更新してください。"
        ) from error

    llm_kwargs: dict[str, object] = {
        "model": backend_config.model_name_or_path,
        "tensor_parallel_size": backend_config.tensor_parallel_size,
        "gpu_memory_utilization": backend_config.gpu_memory_utilization,
        "max_model_len": backend_config.max_model_len,
        "max_num_seqs": backend_config.max_num_seqs,
        "trust_remote_code": backend_config.trust_remote_code,
        "dtype": backend_config.dtype,
        "disable_log_stats": backend_config.disable_log_stats,
        "enable_prefix_caching": backend_config.enable_prefix_caching,
        "enable_chunked_prefill": backend_config.enable_chunked_prefill,
    }
    if backend_config.adapter_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = backend_config.max_lora_rank

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        temperature=backend_config.temperature,
        top_p=backend_config.top_p,
        max_tokens=backend_config.max_tokens,
        logprobs=1 if backend_config.save_logprob_trace else None,
    )
    lora_request = None
    if backend_config.adapter_path:
        lora_request = LoRARequest(
            backend_config.lora_name,
            backend_config.lora_int_id,
            backend_config.adapter_path,
        )

    return VllmTextGenerator(
        llm=llm,
        sampling_params=sampling_params,
        lora_request=lora_request,
        tokenizer=llm.get_tokenizer(),
        save_logprob_trace=backend_config.save_logprob_trace,
    )


def build_vllm_prompt_preprocessor(
    backend_config: VllmBackendConfig,
) -> Callable[[list[str]], list[str]]:
    """公式 notebook に合わせて tokenizer chat template を適用する。"""

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "transformers が見つかりません。`uv sync` で依存関係を更新してください。"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        backend_config.model_name_or_path,
        trust_remote_code=backend_config.trust_remote_code,
    )

    def prepare_prompts(prompts: list[str]) -> list[str]:
        return apply_vllm_chat_template(
            prompts,
            tokenizer=tokenizer,
            add_generation_prompt=backend_config.chat_template_add_generation_prompt,
            enable_thinking=backend_config.chat_template_enable_thinking,
        )

    return prepare_prompts


def build_vllm_token_counter(
    backend_config: VllmBackendConfig,
) -> Callable[[list[str]], list[int]]:
    """vLLM と同じ tokenizer で出力文字列の token 数を数える。"""

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "transformers が見つかりません。`uv sync` で依存関係を更新してください。"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        backend_config.model_name_or_path,
        trust_remote_code=backend_config.trust_remote_code,
    )

    def count_tokens(texts: list[str]) -> list[int]:
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return [len(token_ids) for token_ids in encoded["input_ids"]]

    return count_tokens


def _to_plain_python(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _to_plain_python(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_to_plain_python(item) for item in value]
    return value
