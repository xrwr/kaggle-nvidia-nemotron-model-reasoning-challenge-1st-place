from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import hydra
from hydra.utils import instantiate, to_absolute_path
from joblib import Parallel, delayed
from omegaconf import DictConfig

from nvidia_nemotron_model_reasoning_challenge.problem_generation.config import (
    ProblemGenerationExperimentConfig,
    ProblemGenerationProblemTypeConfig,
    resolve_problem_generation_path,
)
from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.bit_manipulation_generator import (
    generate_bit_manipulation_problem,
    load_bit_manipulation_generation_prior,
    load_train_bit_manipulation_problem_signatures,
    render_bit_manipulation_prompt,
    sample_bit_manipulation_difficulty,
)
from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.easy_rehearsal_generator import (
    generate_numeral_system_problem,
    generate_physics_gravity_problem,
    generate_unit_conversion_problem,
    load_easy_rehearsal_generation_prior,
)
from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.equation_transformation_generator import (
    generate_equation_transformation_numeric_problem,
    generate_equation_transformation_pure_symbol_problem,
    load_train_equation_transformation_problem_signatures,
    load_train_equation_transformation_pure_symbol_alphabet,
    load_train_equation_transformation_pure_symbol_problem_signatures,
    render_equation_transformation_numeric_prompt,
    render_equation_transformation_pure_symbol_prompt,
    sample_equation_transformation_numeric_difficulty,
)
from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.equation_transformation_prior import (
    load_equation_transformation_numeric_generation_prior,
)
from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.text_cipher_generator import (
    generate_text_cipher_problem,
    load_text_cipher_generation_prior,
    load_train_text_cipher_problem_signatures,
    render_text_cipher_prompt,
    sample_text_cipher_difficulty,
)


def _require_problem_generation_experiment_name(cfg: DictConfig) -> str:
    """problem_generation 実行に必須の experiment 名を返す。"""

    experiment_name = cfg.get("name")
    if experiment_name in {None, ""}:
        raise ValueError(
            "problem_generation では experiment=001_text_cipher_generator_baseline のような experiment override が必要です。"
        )
    return str(experiment_name)


@hydra.main(version_base=None, config_path="../configs/problem_generation", config_name="config")
def main(cfg: DictConfig) -> int:
    """Hydra config から problem_generation 用の synthetic problems を生成する。"""

    _require_problem_generation_experiment_name(cfg)
    experiment = instantiate(cfg)
    if not isinstance(experiment, ProblemGenerationExperimentConfig):
        raise TypeError(f"experiment config の型が不正です: {type(experiment)!r}")

    output_dir = Path(to_absolute_path(experiment.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(to_absolute_path(experiment.dataset_dir))
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for stale_jsonl in dataset_dir.glob("*.jsonl"):
        stale_jsonl.unlink()
    for problem_key in experiment.problem_type_order:
        stale_problem_dir = dataset_dir / problem_key
        if stale_problem_dir.is_dir():
            shutil.rmtree(stale_problem_dir)

    summary = {
        "experiment_name": experiment.name,
        "problem_counts": {},
    }
    metadata = {
        "experiment_name": experiment.name,
        "output_dir": str(output_dir),
        "dataset_dir": str(dataset_dir),
        "problem_types": {},
    }

    for problem_key in experiment.problem_type_order:
        problem_config = experiment.problem_types[problem_key]
        if not isinstance(problem_config, ProblemGenerationProblemTypeConfig):
            raise TypeError(f"problem_types[{problem_key}] の型が不正です: {type(problem_config)!r}")
        records = _generate_records_for_problem_config(problem_config)
        problems_path = dataset_dir / f"{problem_key}.jsonl"
        _write_jsonl(problems_path, records)

        summary["problem_counts"][problem_key] = len(records)
        problem_metadata = {
            "generator_key": problem_config.generator_key or "numeric",
            "prior_path": str(resolve_problem_generation_path(problem_config.prior_path or "")),
            "train_source_file": str(resolve_problem_generation_path(problem_config.train_source_file or "")),
            "generate_count": problem_config.generate_count,
            "problem_file": str(problems_path),
        }
        if problem_config.difficulty_prior is not None:
            problem_metadata["difficulty_prior"] = dict(problem_config.difficulty_prior)
        problem_metadata["require_solver_consistency"] = bool(problem_config.require_solver_consistency)
        metadata["problem_types"][problem_key] = problem_metadata

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0


def _generate_records_for_problem_config(
    problem_config: ProblemGenerationProblemTypeConfig,
) -> list[dict[str, object]]:
    """problem_type に応じた generator を呼び分ける。"""

    if problem_config.problem_type == "bit_manipulation":
        return _generate_bit_manipulation_records(problem_config)
    if problem_config.problem_type == "text_cipher":
        return _generate_text_cipher_records(problem_config)
    if problem_config.problem_type == "equation_transformation":
        return _generate_equation_transformation_records(problem_config)
    if problem_config.problem_type in {"unit_conversion", "physics_gravity", "numeral_system"}:
        return _generate_easy_rehearsal_records(problem_config)
    raise NotImplementedError(f"未対応の problem_type です: {problem_config.problem_type}")


def _generate_easy_rehearsal_records(
    problem_config: ProblemGenerationProblemTypeConfig,
) -> list[dict[str, object]]:
    """easy rehearsal family の問題群をまとめて生成する。"""

    if problem_config.prior_path is None:
        raise ValueError(f"{problem_config.problem_type} generator では prior_path が必要です。")
    if problem_config.generate_count is None:
        raise ValueError(f"{problem_config.problem_type} generator では generate_count が必要です。")

    prior_path = resolve_problem_generation_path(problem_config.prior_path)
    prior = load_easy_rehearsal_generation_prior(prior_path)
    records: list[dict[str, object]] = []
    for index in range(problem_config.generate_count):
        if problem_config.problem_type == "unit_conversion":
            problem = generate_unit_conversion_problem(
                prior=prior,
                random_seed=problem_config.random_seed,
                index=index,
            )
        elif problem_config.problem_type == "physics_gravity":
            problem = generate_physics_gravity_problem(
                prior=prior,
                random_seed=problem_config.random_seed,
                index=index,
            )
        elif problem_config.problem_type == "numeral_system":
            problem = generate_numeral_system_problem(
                prior=prior,
                random_seed=problem_config.random_seed,
                index=index,
            )
        else:
            raise ValueError(f"未対応の easy rehearsal problem_type です: {problem_config.problem_type}")

        records.append(
            {
                "id": f"{problem_config.problem_type}_{index:06d}",
                "problem_type": problem.problem_type,
                "prompt": problem.prompt,
                "answer": problem.answer,
                "signature": problem.signature,
                "example_count": problem.example_count,
                **problem.metadata,
            }
        )
    return records


def _generate_text_cipher_records(
    problem_config: ProblemGenerationProblemTypeConfig,
) -> list[dict[str, object]]:
    """text_cipher 問題群をまとめて生成する。"""

    if problem_config.prior_path is None:
        raise ValueError("text_cipher generator では prior_path が必要です。")
    if problem_config.train_source_file is None:
        raise ValueError("text_cipher generator では train_source_file が必要です。")
    if problem_config.generate_count is None:
        raise ValueError("text_cipher generator では generate_count が必要です。")

    prior_path = resolve_problem_generation_path(problem_config.prior_path)
    train_source_file = resolve_problem_generation_path(problem_config.train_source_file)
    prior = load_text_cipher_generation_prior(prior_path)
    train_signatures = load_train_text_cipher_problem_signatures(train_source_file)
    generated_problem_signatures: set[str] = set()
    generation_rng = random.Random(problem_config.random_seed)
    render_rng = random.Random(problem_config.random_seed + 1)

    records: list[dict[str, object]] = []
    for index in range(problem_config.generate_count):
        target_difficulty = sample_text_cipher_difficulty(prior, generation_rng)
        problem = generate_text_cipher_problem(
            prior=prior,
            rng=generation_rng,
            target_difficulty=target_difficulty,
            generated_problem_signatures=generated_problem_signatures,
            train_problem_signatures=train_signatures,
            max_attempts=problem_config.max_attempts,
            example_candidate_pool_size=problem_config.example_candidate_pool_size,
        )
        rendered = render_text_cipher_prompt(problem=problem, rng=render_rng)
        records.append(
            {
                "id": f"text_cipher_{index:06d}",
                "problem_type": "text_cipher",
                "prompt": rendered.prompt,
                "answer": rendered.answer,
                "signature": problem.signature,
                "example_count": problem.difficulty.example_count,
                "direct_lookup_word_count": problem.difficulty.direct_lookup_word_count,
                "unresolved_query_char_count": problem.difficulty.unresolved_query_char_count,
            }
        )
    return records


def _generate_bit_manipulation_records(
    problem_config: ProblemGenerationProblemTypeConfig,
) -> list[dict[str, object]]:
    """bit_manipulation 問題群をまとめて生成する。"""

    if problem_config.prior_path is None:
        raise ValueError("bit_manipulation generator では prior_path が必要です。")
    if problem_config.train_source_file is None:
        raise ValueError("bit_manipulation generator では train_source_file が必要です。")
    if problem_config.generate_count is None:
        raise ValueError("bit_manipulation generator では generate_count が必要です。")

    prior_path = resolve_problem_generation_path(problem_config.prior_path)
    train_source_file = resolve_problem_generation_path(problem_config.train_source_file)
    prior = load_bit_manipulation_generation_prior(prior_path)
    train_signatures = load_train_bit_manipulation_problem_signatures(train_source_file)
    generated_problem_signatures: set[str] = set()
    generation_rng = random.Random(problem_config.random_seed)

    records: list[dict[str, object]] = []
    for index in range(problem_config.generate_count):
        target_difficulty = sample_bit_manipulation_difficulty(
            prior,
            rng=generation_rng,
            difficulty_prior=problem_config.difficulty_prior,
        )
        problem = generate_bit_manipulation_problem(
            prior=prior,
            rng=generation_rng,
            target_difficulty=target_difficulty,
            generated_problem_signatures=generated_problem_signatures,
            train_problem_signatures=train_signatures,
            require_solver_consistency=problem_config.require_solver_consistency,
            max_attempts=problem_config.max_attempts,
        )
        prompt = render_bit_manipulation_prompt(problem)
        records.append(
            {
                "id": f"bit_manipulation_{index:06d}",
                "problem_type": "bit_manipulation",
                "prompt": prompt,
                "answer": problem.answer,
                "signature": problem.signature,
                "difficulty_bucket": problem.difficulty_bucket,
                "search_depth_used": problem.search_depth_used,
                "example_count": problem.example_count,
                "parametric_family": problem.parametric_family,
                "sampled_source_transform_family": problem.sampled_source_transform_family,
                "sampled_expr_repr": problem.sampled_expr_repr,
                "recovered_source_transform_family": problem.recovered_source_transform_family,
                "recovered_expr_repr": problem.recovered_expr_repr,
            }
        )
    return records


def _generate_equation_transformation_records(
    problem_config: ProblemGenerationProblemTypeConfig,
) -> list[dict[str, object]]:
    """equation_transformation 問題群をまとめて生成する。"""

    if problem_config.prior_path is None:
        raise ValueError("equation_transformation generator では prior_path が必要です。")
    if problem_config.train_source_file is None:
        raise ValueError("equation_transformation generator では train_source_file が必要です。")
    if problem_config.generate_count is None:
        raise ValueError("equation_transformation generator では generate_count が必要です。")

    prior_path = resolve_problem_generation_path(problem_config.prior_path)
    train_source_file = resolve_problem_generation_path(problem_config.train_source_file)
    prior = load_equation_transformation_numeric_generation_prior(prior_path)
    generator_key = problem_config.generator_key or "numeric"
    symbol_pool: tuple[str, ...] | None = None
    if generator_key == "numeric":
        train_signatures = load_train_equation_transformation_problem_signatures(train_source_file)
    elif generator_key in {"pure_symbol", "pure_symbol_join", "pure_symbol_seen"}:
        train_signatures = load_train_equation_transformation_pure_symbol_problem_signatures(train_source_file)
        symbol_pool = load_train_equation_transformation_pure_symbol_alphabet(train_source_file)
    else:
        raise ValueError(f"未知の equation_transformation generator_key です: {generator_key}")
    generated_problem_signatures: set[str] = set()
    generation_rng = random.Random(problem_config.random_seed)

    if problem_config.n_jobs != 1 and problem_config.generate_count > 1:
        return _generate_equation_transformation_records_parallel(
            problem_config=problem_config,
            prior=prior,
            generator_key=generator_key,
            train_signatures=train_signatures,
            symbol_pool=symbol_pool,
        )

    records: list[dict[str, object]] = []
    for index in range(problem_config.generate_count):
        records.append(
            _generate_single_equation_transformation_record(
                output_index=index,
                problem_config=problem_config,
                prior=prior,
                generator_key=generator_key,
                train_signatures=train_signatures,
                symbol_pool=symbol_pool,
                generated_problem_signatures=generated_problem_signatures,
                rng=generation_rng,
            )
        )
    return records


def _generate_equation_transformation_records_parallel(
    *,
    problem_config: ProblemGenerationProblemTypeConfig,
    prior: object,
    generator_key: str,
    train_signatures: set[str],
    symbol_pool: tuple[str, ...] | None,
) -> list[dict[str, object]]:
    """equation_transformation 問題を chunk 単位で並列生成する。"""

    target_count = int(problem_config.generate_count or 0)
    worker_count = min(_resolve_parallel_worker_count(problem_config.n_jobs), target_count)
    records: list[dict[str, object]] = []
    seen_signatures: set[str] = set()
    next_candidate_index = 0
    max_candidate_count = max(
        target_count + worker_count,
        target_count * max(2, min(problem_config.max_attempts, 16)),
    )

    while len(records) < target_count and next_candidate_index < max_candidate_count:
        missing_count = target_count - len(records)
        batch_count = min(
            max(worker_count, missing_count * (2 if records else 1)),
            max_candidate_count - next_candidate_index,
        )
        chunks = _build_candidate_chunks(
            start_index=next_candidate_index,
            count=batch_count,
            worker_count=worker_count,
        )
        chunk_records = Parallel(n_jobs=problem_config.n_jobs, prefer="processes", batch_size="auto")(
            delayed(_generate_equation_transformation_candidate_chunk)(
                start_index=chunk_start,
                count=chunk_count,
                problem_config=problem_config,
                prior=prior,
                generator_key=generator_key,
                train_signatures=train_signatures,
                symbol_pool=symbol_pool,
            )
            for chunk_start, chunk_count in chunks
        )
        next_candidate_index += batch_count
        for candidate_record in (record for chunk in chunk_records for record in chunk):
            signature = str(candidate_record["signature"])
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            candidate_record["id"] = f"equation_transformation_{len(records):06d}"
            records.append(candidate_record)
            if len(records) >= target_count:
                break

    if len(records) < target_count:
        raise RuntimeError(
            f"dedup 後の equation_transformation 生成数が不足しました: {len(records)} < {target_count}"
        )
    return records


def _generate_equation_transformation_candidate_chunk(
    *,
    start_index: int,
    count: int,
    problem_config: ProblemGenerationProblemTypeConfig,
    prior: object,
    generator_key: str,
    train_signatures: set[str],
    symbol_pool: tuple[str, ...] | None,
) -> list[dict[str, object]]:
    """並列 worker 1 個分の candidate chunk を生成する。"""

    rng = random.Random(problem_config.random_seed + start_index * 1009)
    generated_problem_signatures: set[str] = set()
    return [
        _generate_single_equation_transformation_record(
            output_index=start_index + offset,
            problem_config=problem_config,
            prior=prior,
            generator_key=generator_key,
            train_signatures=train_signatures,
            symbol_pool=symbol_pool,
            generated_problem_signatures=generated_problem_signatures,
            rng=rng,
        )
        for offset in range(count)
    ]


def _generate_single_equation_transformation_record(
    *,
    output_index: int,
    problem_config: ProblemGenerationProblemTypeConfig,
    prior: object,
    generator_key: str,
    train_signatures: set[str],
    symbol_pool: tuple[str, ...] | None,
    generated_problem_signatures: set[str],
    rng: random.Random,
) -> dict[str, object]:
    """equation_transformation 1 件分の record を生成する。"""

    target_difficulty = sample_equation_transformation_numeric_difficulty(
        prior,
        rng=rng,
        difficulty_prior=problem_config.difficulty_prior,
    )
    if generator_key in {"pure_symbol", "pure_symbol_join", "pure_symbol_seen"}:
        required_query_group = "join_like" if generator_key == "pure_symbol_join" else None
        required_query_operator_in_examples = True if generator_key == "pure_symbol_seen" else None
        pure_problem = generate_equation_transformation_pure_symbol_problem(
            prior=prior,
            rng=rng,
            target_difficulty=target_difficulty,
            generated_problem_signatures=generated_problem_signatures,
            train_problem_signatures=train_signatures,
            max_attempts=problem_config.max_attempts,
            required_query_group=required_query_group,
            required_query_operator_in_examples=required_query_operator_in_examples,
            symbol_pool=symbol_pool,
        )
        hidden_problem = pure_problem.hidden_problem
        prompt = render_equation_transformation_pure_symbol_prompt(pure_problem)
        return {
            "id": f"equation_transformation_{output_index:06d}",
            "problem_type": "equation_transformation",
            "subtype": pure_problem.subtype,
            "prompt": prompt,
            "answer": pure_problem.answer,
            "signature": pure_problem.signature,
            "difficulty_bucket": hidden_problem.difficulty_bucket,
            "mode_name": hidden_problem.mode_name,
            "query_operator": pure_problem.query_operator,
            "hidden_query_operator": hidden_problem.query_operator,
            "hidden_query_rule_name": hidden_problem.query_rule_name,
            "query_rule_name": hidden_problem.query_rule_name,
            "query_group": hidden_problem.query_group,
            "example_count": hidden_problem.skeleton.example_count,
            "distinct_operator_count": hidden_problem.skeleton.distinct_operator_count,
            "query_operator_in_examples": hidden_problem.skeleton.query_operator_in_examples,
            "same_operator_example_count": hidden_problem.skeleton.same_operator_example_count,
            "prompt_order_json": json.dumps(list(hidden_problem.prompt_order), ensure_ascii=False),
            "assignments_json": hidden_problem.assignments_json,
            "hidden_query_expression": hidden_problem.query_expression,
            "hidden_answer": hidden_problem.answer,
            "digit_symbol_map_json": pure_problem.digit_symbol_map_json,
            "operator_symbol_map_json": pure_problem.operator_symbol_map_json,
        }

    problem = generate_equation_transformation_numeric_problem(
        prior=prior,
        rng=rng,
        target_difficulty=target_difficulty,
        generated_problem_signatures=generated_problem_signatures,
        train_problem_signatures=train_signatures,
        max_attempts=problem_config.max_attempts,
    )
    prompt = render_equation_transformation_numeric_prompt(problem)
    return {
        "id": f"equation_transformation_{output_index:06d}",
        "problem_type": "equation_transformation",
        "subtype": "numeric",
        "prompt": prompt,
        "answer": problem.answer,
        "signature": problem.signature,
        "difficulty_bucket": problem.difficulty_bucket,
        "mode_name": problem.mode_name,
        "query_operator": problem.query_operator,
        "query_rule_name": problem.query_rule_name,
        "query_group": problem.query_group,
        "example_count": problem.skeleton.example_count,
        "distinct_operator_count": problem.skeleton.distinct_operator_count,
        "query_operator_in_examples": problem.skeleton.query_operator_in_examples,
        "same_operator_example_count": problem.skeleton.same_operator_example_count,
        "prompt_order_json": json.dumps(list(problem.prompt_order), ensure_ascii=False),
        "assignments_json": problem.assignments_json,
    }


def _resolve_parallel_worker_count(n_jobs: int) -> int:
    """joblib の n_jobs 指定から chunk 数用の worker 数を概算する。"""

    if n_jobs < 0:
        return max(1, os.cpu_count() or 1)
    return max(1, n_jobs)


def _build_candidate_chunks(
    *,
    start_index: int,
    count: int,
    worker_count: int,
) -> list[tuple[int, int]]:
    """candidate index range を worker 数に合わせて chunk 化する。"""

    chunk_count = min(max(1, worker_count), count)
    base_size, remainder = divmod(count, chunk_count)
    chunks: list[tuple[int, int]] = []
    cursor = start_index
    for chunk_index in range(chunk_count):
        chunk_size = base_size + (1 if chunk_index < remainder else 0)
        chunks.append((cursor, chunk_size))
        cursor += chunk_size
    return chunks


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """records を JSONL として保存する。"""

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False))
            file.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
