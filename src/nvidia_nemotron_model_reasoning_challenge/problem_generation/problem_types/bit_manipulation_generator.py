from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd
import yaml

from nvidia_nemotron_model_reasoning_challenge.problem_analysis.problem_types.bit_manipulation import (
    _build_parametric_family,
    _build_source_transform_family,
    analyze_bit_manipulation_problem,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    _iter_nonconst_candidate_nodes,
    parse_bit_manipulation_prompt,
)

PROMPT_HEADER = (
    "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. "
    "The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and "
    "possibly majority or choice functions."
)
PROMPT_EXAMPLE_HEADER = "Here are some examples of input -> output:"


@dataclass(frozen=True, slots=True)
class BitManipulationGenerationPrior:
    """bit_manipulation generator が使う固定 prior。"""

    version: str
    source_record_file: str | None
    difficulty_weights: dict[str, int]
    example_count_weights_by_depth: dict[str, dict[int, int]]
    parametric_family_weights_by_depth: dict[str, dict[str, int]]


@dataclass(frozen=True, slots=True)
class BitManipulationExactSpec:
    """理論探索空間から得た 1 つの exact expression 候補。"""

    expr_repr: str
    source_transform_family: str
    parametric_family: str
    search_depth_used: int
    bitplanes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BitManipulationProblem:
    """render 前の bit_manipulation 問題を表す。"""

    difficulty_bucket: str
    search_depth_used: int
    example_count: int
    parametric_family: str
    sampled_source_transform_family: str
    sampled_expr_repr: str
    examples: tuple[tuple[int, int], ...]
    query_input: int
    answer: str
    signature: str
    recovered_source_transform_family: str
    recovered_expr_repr: str


def load_bit_manipulation_generation_prior(path: str | Path) -> BitManipulationGenerationPrior:
    """YAML から bit_manipulation generator prior を読み込む。"""

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("bit_manipulation prior YAML の root は mapping である必要があります。")
    return BitManipulationGenerationPrior(
        version=str(raw["version"]),
        source_record_file=_normalize_optional_string(raw.get("source_record_file")),
        difficulty_weights=_normalize_str_int_dict(raw["difficulty_weights"]),
        example_count_weights_by_depth={
            str(depth): _normalize_int_int_dict(weights)
            for depth, weights in raw["example_count_weights_by_depth"].items()
        },
        parametric_family_weights_by_depth={
            str(depth): _normalize_str_int_dict(weights)
            for depth, weights in raw["parametric_family_weights_by_depth"].items()
        },
    )


def sample_bit_manipulation_difficulty(
    prior: BitManipulationGenerationPrior,
    *,
    rng: random.Random,
    difficulty_prior: dict[str, int] | None = None,
) -> str:
    """depth difficulty を 1 つ引く。"""

    weights = prior.difficulty_weights
    if difficulty_prior is not None:
        filtered_override = {
            str(key): int(value)
            for key, value in difficulty_prior.items()
            if int(value) > 0 and str(key) in prior.example_count_weights_by_depth
        }
        if filtered_override:
            weights = filtered_override
    return _sample_weighted_key(weights, rng)


@cache
def get_bit_manipulation_theoretical_exact_catalog() -> dict[str, tuple[BitManipulationExactSpec, ...]]:
    """current solver の non-const 探索空間から理論 exact catalog を構築する。"""

    grouped: dict[str, dict[str, BitManipulationExactSpec]] = defaultdict(dict)
    for node in _iter_nonconst_candidate_nodes():
        source_transform_family = _build_source_transform_family(node.expr)
        parametric_family = _build_parametric_family(source_transform_family)
        spec = BitManipulationExactSpec(
            expr_repr=node.expr,
            source_transform_family=source_transform_family,
            parametric_family=parametric_family,
            search_depth_used=int(node.layer_rank),
            bitplanes=node.bitplanes,
        )
        grouped[parametric_family][source_transform_family] = spec
    return {
        parametric_family: tuple(
            spec
            for _source_transform_family, spec in sorted(
                exact_specs.items(),
                key=lambda item: item[0],
            )
        )
        for parametric_family, exact_specs in sorted(grouped.items())
    }


def generate_bit_manipulation_problem(
    *,
    prior: BitManipulationGenerationPrior,
    rng: random.Random,
    target_difficulty: str,
    generated_problem_signatures: set[str],
    train_problem_signatures: set[str],
    require_solver_consistency: bool = False,
    max_attempts: int = 64,
) -> BitManipulationProblem:
    """depth / family prior と dedup 制約を満たす bit_manipulation 問題を生成する。"""

    catalog = get_bit_manipulation_theoretical_exact_catalog()
    example_count_weights = prior.example_count_weights_by_depth.get(target_difficulty)
    family_weights = prior.parametric_family_weights_by_depth.get(target_difficulty)
    if example_count_weights is None or family_weights is None:
        raise ValueError(f"未対応の difficulty bucket です: {target_difficulty}")

    for _ in range(max_attempts):
        example_count = _sample_weighted_key(example_count_weights, rng)
        parametric_family = _sample_weighted_key(family_weights, rng)
        candidate_specs = [
            spec
            for spec in catalog.get(parametric_family, ())
            if str(spec.search_depth_used) == target_difficulty
        ]
        if not candidate_specs:
            continue

        exact_spec = rng.choice(candidate_specs)
        sampled_inputs = rng.sample(range(256), int(example_count) + 1)
        example_inputs = tuple(sampled_inputs[: int(example_count)])
        query_input = int(sampled_inputs[-1])
        examples = tuple(
            (input_value, _evaluate_exact_spec(exact_spec, input_value))
            for input_value in example_inputs
        )
        answer = format(_evaluate_exact_spec(exact_spec, query_input), "08b")
        signature = problem_signature(query_input=query_input, examples=examples)
        if signature in generated_problem_signatures or signature in train_problem_signatures:
            continue

        provisional_problem = BitManipulationProblem(
            difficulty_bucket=str(target_difficulty),
            search_depth_used=exact_spec.search_depth_used,
            example_count=int(example_count),
            parametric_family=parametric_family,
            sampled_source_transform_family=exact_spec.source_transform_family,
            sampled_expr_repr=exact_spec.expr_repr,
            examples=examples,
            query_input=query_input,
            answer=answer,
            signature=signature,
            recovered_source_transform_family="",
            recovered_expr_repr="",
        )
        if not require_solver_consistency:
            generated_problem_signatures.add(signature)
            return provisional_problem

        prompt = render_bit_manipulation_prompt(provisional_problem)
        analyzed = analyze_bit_manipulation_problem(prompt=prompt, answer=answer)
        if analyzed["solver_status"] != "solved_unique":
            continue
        if not analyzed["is_correct"]:
            continue
        if str(analyzed["parametric_family"]) != parametric_family:
            continue
        if int(analyzed["search_depth_used"]) != int(target_difficulty):
            continue

        generated_problem_signatures.add(signature)
        return BitManipulationProblem(
            difficulty_bucket=str(target_difficulty),
            search_depth_used=exact_spec.search_depth_used,
            example_count=int(example_count),
            parametric_family=parametric_family,
            sampled_source_transform_family=exact_spec.source_transform_family,
            sampled_expr_repr=exact_spec.expr_repr,
            examples=examples,
            query_input=query_input,
            answer=answer,
            signature=signature,
            recovered_source_transform_family=str(analyzed["source_transform_family"]),
            recovered_expr_repr=str(analyzed["expr_repr"]),
        )

    raise RuntimeError("dedup 制約と solver consistency を満たす bit_manipulation 問題を生成できませんでした。")


def render_bit_manipulation_prompt(problem: BitManipulationProblem) -> str:
    """problem を train 互換 prompt へ変換する。"""

    example_lines = [
        f"{format(input_value, '08b')} -> {format(output_value, '08b')}"
        for input_value, output_value in problem.examples
    ]
    return "\n".join(
        [
            PROMPT_HEADER,
            "",
            PROMPT_EXAMPLE_HEADER,
            *example_lines,
            "",
            f"Now, determine the output for: {format(problem.query_input, '08b')}",
        ]
    )


def load_train_bit_manipulation_problem_signatures(path: str | Path) -> set[str]:
    """train corpus から bit_manipulation の exact signature 集合を作る。"""

    source_path = Path(path)
    frame = pd.read_csv(source_path, dtype="string").fillna("")
    signatures: set[str] = set()
    for row in frame.itertuples(index=False):
        parsed = parse_bit_manipulation_prompt(str(row.prompt))
        if parsed is None:
            continue
        examples, query_input = parsed
        signatures.add(problem_signature(query_input=query_input, examples=tuple(examples)))
    return signatures


def problem_signature(
    *,
    query_input: int,
    examples: tuple[tuple[int, int], ...],
) -> str:
    """query と ordered examples から exact dedup 用 signature を作る。"""

    example_parts = [
        f"{format(input_value, '08b')}->{format(output_value, '08b')}"
        for input_value, output_value in examples
    ]
    return "||".join([format(query_input, "08b"), *example_parts])


def _evaluate_exact_spec(spec: BitManipulationExactSpec, input_value: int) -> int:
    """理論 exact spec を 1 つの 8-bit 入力に適用する。"""

    input_mask = 1 << input_value
    output_value = 0
    for plane in spec.bitplanes:
        output_value = (output_value << 1) | int((plane & input_mask) > 0)
    return output_value


def _normalize_optional_string(value: object) -> str | None:
    """空文字を `None` へ正規化する。"""

    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_str_int_dict(raw_mapping: dict[object, object]) -> dict[str, int]:
    """str key / int value mapping を正規化する。"""

    return {
        str(key): int(value)
        for key, value in raw_mapping.items()
        if int(value) > 0
    }


def _normalize_int_int_dict(raw_mapping: dict[object, object]) -> dict[int, int]:
    """int key / int value mapping を正規化する。"""

    return {
        int(key): int(value)
        for key, value in raw_mapping.items()
        if int(value) > 0
    }


def _sample_weighted_key(weights: dict[object, int], rng: random.Random) -> object:
    """weighted dict から key を 1 つ引く。"""

    keys = tuple(weights)
    return rng.choices(keys, weights=[weights[key] for key in keys], k=1)[0]


__all__ = [
    "BitManipulationExactSpec",
    "BitManipulationGenerationPrior",
    "BitManipulationProblem",
    "generate_bit_manipulation_problem",
    "get_bit_manipulation_theoretical_exact_catalog",
    "load_bit_manipulation_generation_prior",
    "load_train_bit_manipulation_problem_signatures",
    "problem_signature",
    "render_bit_manipulation_prompt",
    "sample_bit_manipulation_difficulty",
]
