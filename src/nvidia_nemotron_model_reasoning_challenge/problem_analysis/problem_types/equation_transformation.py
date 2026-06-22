from __future__ import annotations

import json
from typing import Any

from nvidia_nemotron_model_reasoning_challenge.dataset_split import (
    _describe_numeric_equation_transformation,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    _is_numeric_problem,
    _parse_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    analyze_pure_symbol_rule_problem_frame as _analyze_pure_symbol_rule_problem_frame,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    resolve_numeric_24_prompt,
)


def analyze_equation_transformation_problem(*, prompt: str, answer: str = "") -> dict[str, Any]:
    """equation_transformation 1 問から numeric assignment record を抽出する。"""

    base_record: dict[str, Any] = {
        "parse_status": "prompt_parse_failed",
        "subtype": "unknown",
        "difficulty_bucket": "unknown",
        "mode_name": "",
        "example_count": 0,
        "distinct_operator_count": 0,
        "query_operator": "",
        "query_operator_in_examples": False,
        "same_operator_example_count": 0,
        "prompt_order_json": "[]",
        "assignments_json": "[]",
    }
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return base_record

    examples, query = parsed
    base_record["example_count"] = len(examples)
    if not _is_numeric_problem(examples, query):
        base_record["parse_status"] = "unsupported_subtype"
        base_record["subtype"] = "pure_symbol"
        return base_record

    base_record["subtype"] = "numeric"
    base_record["difficulty_bucket"] = _describe_numeric_equation_transformation(examples, query)
    resolution = resolve_numeric_24_prompt(prompt=prompt, answer=answer or None)
    if resolution is None or resolution.selected_assignment is None:
        base_record["parse_status"] = "numeric24_unresolved"
        return base_record

    assignments = [
        {
            "operator": candidate.target_operator,
            "is_query_operator": candidate.target_operator == resolution.query_operator,
            "semantic_group": candidate.semantic_group,
            "rule_name": candidate.rule_name,
        }
        for candidate in resolution.selected_assignment.selected_candidates
    ]
    return {
        "parse_status": "ok",
        "subtype": "numeric",
        "difficulty_bucket": base_record["difficulty_bucket"],
        "mode_name": str(resolution.mode_name or ""),
        "example_count": len(examples),
        "distinct_operator_count": len(resolution.prompt_order),
        "query_operator": resolution.query_operator,
        "query_operator_in_examples": resolution.query_operator_in_examples,
        "same_operator_example_count": sum(
            1
            for expression, _output in examples
            if len(expression) == 5 and expression[2] == resolution.query_operator
        ),
        "prompt_order_json": json.dumps(list(resolution.prompt_order), ensure_ascii=False),
        "assignments_json": json.dumps(assignments, ensure_ascii=False),
    }


def analyze_pure_symbol_rule_problem_frame(problem_frame) -> dict[str, int]:
    """pure symbol rule inference の dataset summary を返す。"""

    analysis = _analyze_pure_symbol_rule_problem_frame(problem_frame)
    return analysis.summary


__all__ = [
    "analyze_equation_transformation_problem",
    "analyze_pure_symbol_rule_problem_frame",
]
