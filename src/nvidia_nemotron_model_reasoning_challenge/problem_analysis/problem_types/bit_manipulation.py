from __future__ import annotations

from collections import defaultdict
from functools import cache
import re
from typing import Any

from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    _iter_nonconst_candidate_nodes,
    parse_bit_manipulation_prompt,
    solve_bit_manipulation_details,
)

SOURCE_ARGUMENT_PATTERN = re.compile(r"\(x\)")
SHIFT_ARGUMENT_PATTERN = re.compile(r"\b(rol|shl|shr)[1-7]\b")


def analyze_bit_manipulation_problem(*, prompt: str, answer: str = "") -> dict[str, Any]:
    """bit manipulation 1 問から generator 設計用の統計量を抽出する。"""

    parsed = parse_bit_manipulation_prompt(prompt)
    if parsed is None:
        return {
            "parse_status": "prompt_parse_failed",
            "solver_status": "not_run",
            "search_depth_used": 0,
            "depth_bucket": "unparsed",
            "example_count": 0,
            "num_candidate_programs": 0,
            "prediction": "",
            "is_correct": False,
            "expr_repr": "",
            "source_transform_family": "",
            "parametric_family": "",
            "structural_family": "",
        }

    examples, _query_input = parsed
    solve_result = solve_bit_manipulation_details(prompt)
    prediction = str(solve_result.prediction or "")
    normalized_answer = str(answer).strip()
    source_transform_family = _build_source_transform_family(solve_result.expr_repr)
    parametric_family = _build_parametric_family(source_transform_family)
    structural_family = _build_structural_family(source_transform_family)
    return {
        "parse_status": "ok",
        "solver_status": solve_result.status,
        "search_depth_used": solve_result.search_depth_used,
        "depth_bucket": str(solve_result.search_depth_used),
        "example_count": len(examples),
        "num_candidate_programs": solve_result.num_candidate_programs,
        "prediction": prediction,
        "is_correct": bool(normalized_answer) and prediction == normalized_answer,
        "expr_repr": str(solve_result.expr_repr or ""),
        "source_transform_family": source_transform_family,
        "parametric_family": parametric_family,
        "structural_family": structural_family,
    }


def _build_source_transform_family(expr_repr: str | None) -> str:
    """式表示から shift/rotate 量つき family 名を作る。"""

    if not expr_repr:
        return ""
    return SOURCE_ARGUMENT_PATTERN.sub("", expr_repr)


def _build_parametric_family(source_transform_family: str) -> str:
    """shift/rotate 量を落とした coarse family 名を作る。"""

    if not source_transform_family:
        return ""
    return SHIFT_ARGUMENT_PATTERN.sub(lambda match: match.group(1), source_transform_family)


def _build_structural_family(source_transform_family: str) -> str:
    """source_transform family を root skeleton へ潰した structural family を作る。"""

    if not source_transform_family:
        return ""
    if "(" not in source_transform_family:
        return "A"

    root_name, argument_text = source_transform_family.split("(", maxsplit=1)
    argument_text = argument_text[:-1]
    arguments = _split_top_level_arguments(argument_text)
    if len(arguments) <= 1:
        return "A"

    placeholders = ", ".join(
        chr(ord("A") + index)
        for index in range(len(arguments))
    )
    return f"{root_name}({placeholders})"


def _split_top_level_arguments(argument_text: str) -> list[str]:
    """関数呼び出し引数文字列を top-level comma で分割する。"""

    if not argument_text:
        return []

    arguments: list[str] = []
    start = 0
    depth = 0
    for index, character in enumerate(argument_text):
        if character == "(":
            depth += 1
            continue
        if character == ")":
            depth -= 1
            continue
        if character == "," and depth == 0:
            arguments.append(argument_text[start:index].strip())
            start = index + 1
    arguments.append(argument_text[start:].strip())
    return [argument for argument in arguments if argument]


@cache
def get_bit_manipulation_theoretical_exact_families() -> dict[str, tuple[str, ...]]:
    """current solver の探索空間で到達可能な exact family を parametric ごとに返す。"""

    parametric_to_exact: dict[str, set[str]] = defaultdict(set)
    for node in _iter_nonconst_candidate_nodes():
        source_transform_family = _build_source_transform_family(node.expr)
        parametric_family = _build_parametric_family(source_transform_family)
        parametric_to_exact[parametric_family].add(source_transform_family)
    return {
        parametric_family: tuple(sorted(exact_families))
        for parametric_family, exact_families in parametric_to_exact.items()
    }


__all__ = [
    "analyze_bit_manipulation_problem",
    "get_bit_manipulation_theoretical_exact_families",
]
