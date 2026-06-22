from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import pandas as pd
from joblib import Parallel, delayed

from nvidia_nemotron_model_reasoning_challenge.eval.metric import extract_final_answer, verify
from nvidia_nemotron_model_reasoning_challenge.eval.result_io import write_results_jsonl
from nvidia_nemotron_model_reasoning_challenge.eval.rule_match_analysis import (
    collect_exhaustive_rule_scan,
)
from nvidia_nemotron_model_reasoning_challenge.eval.solver_trace import build_solver_trace_output
from nvidia_nemotron_model_reasoning_challenge.solver import (
    RULE_DISPATCH_SOLVER_KEY,
    classify_puzzle,
    solve_prompt_with_solver_key,
)
from nvidia_nemotron_model_reasoning_challenge.viewer_data import build_solver_summary, load_problem_frame

DISPATCH_SOLVER_NAME = RULE_DISPATCH_SOLVER_KEY


@dataclass(slots=True)
class RuleSolverEvaluation:
    """rule solver 評価の結果をまとめる。"""

    results: pd.DataFrame
    summary: pd.DataFrame


def evaluate_rule_solvers(
    problem_frame: pd.DataFrame,
    *,
    solver_key: str = DISPATCH_SOLVER_NAME,
    n_jobs: int = 1,
    exhaustive_rule_scan: bool = True,
) -> RuleSolverEvaluation:
    """問題 DataFrame に対して既存 rule solver を評価する。"""

    prepared_problems = _prepare_problem_frame(problem_frame)
    dispatch_results = _run_solvers(
        prepared_problems["prompt"].astype(str).tolist(),
        solver_key=solver_key,
        n_jobs=n_jobs,
    )
    result_records: list[dict[str, object]] = []

    for problem, (dispatch_prediction, dispatch_error) in zip(
        prepared_problems.itertuples(index=False),
        dispatch_results,
        strict=True,
    ):
        answer = _normalize_answer(problem.answer)
        puzzle_type = str(problem.puzzle_type)

        result_records.append(
            _build_result_record(
                problem_id=str(problem.id),
                prompt=str(problem.prompt),
                solver_name=solver_key,
                puzzle_type=puzzle_type,
                answer=answer,
                prediction=dispatch_prediction,
                is_applicable=True,
                error_message=dispatch_error,
                exhaustive_rule_scan=exhaustive_rule_scan,
            )
        )

    results = pd.DataFrame.from_records(result_records)
    summary = build_solver_summary(prepared_problems, results)
    return RuleSolverEvaluation(results=results, summary=summary)


def write_rule_solver_evaluation(
    problem_path: Path,
    output_dir: Path,
    *,
    solver_key: str = DISPATCH_SOLVER_NAME,
    n_jobs: int = 1,
    exhaustive_rule_scan: bool = True,
) -> dict[str, Path]:
    """問題ファイルを読み込み、viewer 互換の評価結果を保存する。"""

    started_at = perf_counter()
    prepared_problems = load_problem_frame(problem_path)
    evaluation = evaluate_rule_solvers(
        prepared_problems,
        solver_key=solver_key,
        n_jobs=n_jobs,
        exhaustive_rule_scan=exhaustive_rule_scan,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    legacy_results_csv_path = output_dir / "results.csv"
    summary_path = output_dir / "summary.csv"
    metadata_path = output_dir / "metadata.json"

    legacy_results_csv_path.unlink(missing_ok=True)
    write_results_jsonl(evaluation.results, results_path)
    evaluation.summary.to_csv(summary_path, index=False)
    metadata = {
        "created_at": datetime.now(UTC).isoformat(),
        "problem_file": str(problem_path),
        "num_problems": int(len(prepared_problems)),
        "num_result_rows": int(len(evaluation.results)),
        "solver_names": evaluation.summary["solver"].astype(str).tolist(),
        "n_jobs": n_jobs,
        "exhaustive_rule_scan": exhaustive_rule_scan,
        "elapsed_seconds": perf_counter() - started_at,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "results": results_path,
        "summary": summary_path,
        "metadata": metadata_path,
    }


def _prepare_problem_frame(problem_frame: pd.DataFrame) -> pd.DataFrame:
    prepared = problem_frame.copy()
    required_columns = {"id", "prompt", "answer"}
    missing_columns = required_columns - set(prepared.columns)
    if missing_columns:
        raise ValueError(f"評価には {sorted(required_columns)} 列が必要です: missing={sorted(missing_columns)}")

    prepared["id"] = prepared["id"].astype("string").str.strip()
    prepared["prompt"] = prepared["prompt"].astype("string")
    prepared["answer"] = prepared["answer"].astype("string").str.strip()
    if "puzzle_type" not in prepared.columns:
        prepared["puzzle_type"] = prepared["prompt"].map(classify_puzzle)
    return prepared.loc[:, ["id", "prompt", "answer", "puzzle_type"]]


def _run_solver(prompt: str, *, solver_key: str) -> tuple[str | None, str | None]:
    try:
        return solve_prompt_with_solver_key(prompt, solver_key=solver_key), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def _run_solvers(
    prompts: list[str],
    *,
    solver_key: str,
    n_jobs: int,
) -> list[tuple[str | None, str | None]]:
    """solver を prompt ごとに実行する。"""

    if n_jobs == 0:
        raise ValueError("n_jobs=0 は指定できません。")
    if n_jobs == 1 or len(prompts) <= 1:
        return [_run_solver(prompt, solver_key=solver_key) for prompt in prompts]
    return Parallel(n_jobs=n_jobs, prefer="processes", batch_size="auto")(
        delayed(_run_solver)(prompt, solver_key=solver_key)
        for prompt in prompts
    )


def _build_result_record(
    problem_id: str,
    prompt: str,
    solver_name: str,
    puzzle_type: str,
    answer: str | None,
    prediction: str | None,
    is_applicable: bool,
    error_message: str | None,
    exhaustive_rule_scan: bool,
) -> dict[str, object]:
    selected_rule_name: str | None = None
    matching_rule_names: list[str] = []
    correct_matching_rule_names: list[str] = []
    if exhaustive_rule_scan and error_message is None:
        exhaustive_scan = collect_exhaustive_rule_scan(
            prompt,
            solver_key=solver_name,
            answer=answer,
        )
        selected_rule_name = exhaustive_scan.selected_rule_name
        matching_rule_names = list(exhaustive_scan.matching_rule_names)
        correct_matching_rule_names = list(exhaustive_scan.correct_matching_rule_names)
    raw_output = (
        error_message
        if error_message is not None
        else build_solver_trace_output(
            prompt,
            solver_key=solver_name,
            prediction=prediction,
        )
    )
    extracted_prediction = _extract_prediction_from_raw_output(raw_output)
    is_correct = bool(answer is not None and extracted_prediction is not None and verify(answer, extracted_prediction))
    return {
        "id": problem_id,
        "solver": solver_name,
        "puzzle_type": puzzle_type,
        "answer": answer,
        "selected_rule_name": selected_rule_name,
        "matching_rule_names": matching_rule_names,
        "correct_matching_rule_names": correct_matching_rule_names,
        "prediction": extracted_prediction,
        "is_applicable": is_applicable,
        "raw_output": raw_output,
        "is_correct": is_correct,
    }


def _normalize_answer(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _extract_prediction_from_raw_output(raw_output: str | None) -> str | None:
    prediction = extract_final_answer(raw_output)
    return prediction if prediction != "NOT_FOUND" else None
