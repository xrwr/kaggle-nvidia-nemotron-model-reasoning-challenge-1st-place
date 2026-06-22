from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

from jinja2 import Environment, StrictUndefined

from nvidia_nemotron_model_reasoning_challenge.solver import (
    BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY,
    BIT_MANIPULATION_THK_SOLVER_KEY,
    EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY,
    EQUATION_TRANSFORMATION_PURE_SYMBOL_SMALL_ROW_RESIDUAL_SOLVER_KEY,
    EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_CATALOG_PIVOT_SOLVER_KEY,
    EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_EXHAUSTIVE_U4_SOLVER_KEY,
    EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_SOLVER_KEY,
    EQUATION_TRANSFORMATION_TUPLE_STATE_SEARCH_SOLVER_KEY,
    RULE_DISPATCH_NUMERIC24_SOLVER_KEY,
    TEXT_CIPHER_THK_SOLVER_KEY,
    classify_puzzle,
    resolve_trace_solver_key_for_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    _BitExpression,
    _build_binary_pool,
    _build_primitive_pool,
    _build_public_depth1_pool,
    _build_public_depth2_pool,
    _build_ternary_pool,
    _build_unary_pool_from_primitive,
    _solve_per_bit_gate_fallback,
    format_bit_expression_repr,
    parse_bit_manipulation_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_thk import (
    solve_bit_manipulation_thk_details,
    solve_bit_manipulation_thk_extended_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    solve_equation_transformation_details,
    solve_equation_transformation_pure_join_only_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    build_numeric_24_trace_lines,
    is_equation_transformation_numeric_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_pure_symbol_small_row_residual import (
    solve_equation_transformation_pure_symbol_small_row_residual_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer_trace import (
    solve_equation_transformation_symbolic_reducer_catalog_pivot_details,
    solve_equation_transformation_symbolic_reducer_details,
    solve_equation_transformation_symbolic_reducer_exhaustive_upto4_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_tuple_state_search import (
    solve_equation_transformation_tuple_state_search_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.nemotron_numeric_reasoning import (
    build_nemotron_gravity_reasoning_details,
    build_nemotron_numeral_reasoning_details,
    build_nemotron_unit_conversion_reasoning_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import solve_text_cipher_details
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher_thk import (
    solve_text_cipher_thk_details,
)

UNRESOLVED_PREDICTION = "UNRESOLVED"
BIT_TRACE_EXPLICIT_FAILURE_LIMIT = 6
BIT_TRACE_SUMMARY_SAMPLE_LIMIT = 3
ATTEMPT_LINE_PATTERN = re.compile(r"^Attempt (\d+): (.+)$")
REPO_ROOT = Path(__file__).resolve().parents[3]
TRACE_TEMPLATE_PATHS = {
    "bit_manipulation": REPO_ROOT / "configs/eval/log_templates/solver_trace/bit_manipulation.j2",
    "numeral_system": REPO_ROOT / "configs/eval/log_templates/solver_trace/numeral_system.j2",
    "physics_gravity": REPO_ROOT / "configs/eval/log_templates/solver_trace/physics_gravity.j2",
    "equation_transformation": REPO_ROOT / "configs/eval/log_templates/solver_trace/equation_transformation.j2",
    "text_cipher": REPO_ROOT / "configs/eval/log_templates/solver_trace/text_cipher.j2",
    "unit_conversion": REPO_ROOT / "configs/eval/log_templates/solver_trace/unit_conversion.j2",
}


def build_solver_trace_output(
    prompt: str,
    *,
    solver_key: str,
    prediction: str | None,
) -> str | None:
    """solver backend 用の短い英語 trace を返す。"""

    payload = build_solver_trace_payload(
        prompt,
        solver_key=solver_key,
        prediction=prediction,
    )
    if payload is None:
        return None
    if payload.get("solver_key") == TEXT_CIPHER_THK_SOLVER_KEY:
        return str(payload["default_output"])
    template_path = TRACE_TEMPLATE_PATHS.get(str(payload.get("puzzle_type", "")))
    if template_path is None:
        return str(payload["default_output"])
    return _render_trace_template(template_path, payload)


def build_solver_trace_payload(
    prompt: str,
    *,
    solver_key: str,
    prediction: str | None,
) -> dict[str, object] | None:
    """solver trace の Jinja2 描画用 payload を返す。"""

    puzzle_type = classify_puzzle(prompt)
    trace_solver_key = resolve_trace_solver_key_for_prompt(prompt, solver_key=solver_key)
    if trace_solver_key is None:
        return None

    final_answer = _normalize_prediction(prediction)
    lines = _build_trace_lines(
        prompt,
        puzzle_type=puzzle_type,
        solver_key=trace_solver_key,
        prediction=prediction,
    )
    template_payload = (
        {}
        if trace_solver_key == TEXT_CIPHER_THK_SOLVER_KEY
        else _build_template_payload(lines, puzzle_type=puzzle_type, prompt=prompt)
    )
    if _lines_include_final_boxed_answer(lines):
        default_output = "\n".join(lines)
    elif trace_solver_key == EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY:
        default_output = "\n".join(
            [
                *lines,
                "",
                "I will now return the answer in \\boxed{}",
                f"The answer in \\boxed{{–}} is \\boxed{{{final_answer}}}",
            ]
        )
    else:
        default_output = "\n".join([*lines, f"Final answer: \\boxed{{{final_answer}}}"])
    payload: dict[str, object] = {
        "solver_key": trace_solver_key,
        "puzzle_type": puzzle_type,
        "prediction": prediction,
        "final_answer": final_answer,
        "lines": lines,
        "default_output": default_output,
    }
    payload.update(template_payload)
    if puzzle_type == "text_cipher" and trace_solver_key != TEXT_CIPHER_THK_SOLVER_KEY:
        payload.update(_build_text_cipher_reasoning_payload(prompt))
    return payload


def _build_trace_lines(
    prompt: str,
    *,
    puzzle_type: str,
    solver_key: str,
    prediction: str | None,
) -> list[str]:
    if puzzle_type == "bit_manipulation":
        if solver_key == BIT_MANIPULATION_THK_SOLVER_KEY:
            return _build_bit_manipulation_thk_trace_lines(prompt, extended=False)
        if solver_key == BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY:
            return _build_bit_manipulation_thk_trace_lines(prompt, extended=True)
        return _build_bit_manipulation_trace_lines(prompt, prediction)
    if puzzle_type == "numeral_system":
        return _build_numeral_system_trace_lines(prompt, prediction)
    if puzzle_type == "physics_gravity":
        return _build_physics_gravity_trace_lines(prompt, prediction)
    if puzzle_type == "equation_transformation":
        return _build_equation_transformation_trace_lines(prompt, solver_key=solver_key, prediction=prediction)
    if puzzle_type == "text_cipher":
        if solver_key == TEXT_CIPHER_THK_SOLVER_KEY:
            return _build_text_cipher_thk_trace_lines(prompt)
        return _build_text_cipher_trace_lines(prompt, prediction)
    if puzzle_type == "unit_conversion":
        return _build_unit_conversion_trace_lines(prompt, prediction)
    return [
        "Attempt 1: Classify the puzzle and look for a matching rule-based solver. No matching solver was available.",
    ]


def _build_template_payload(lines: list[str], *, puzzle_type: str, prompt: str) -> dict[str, object]:
    """puzzle type ごとの Jinja2 用 structured payload を返す。"""

    if puzzle_type == "bit_manipulation":
        return _parse_bit_manipulation_template_payload(lines)
    if puzzle_type == "numeral_system":
        detail_payload = _build_nemotron_numeric_template_payload(prompt, puzzle_type=puzzle_type)
        if detail_payload is not None:
            return detail_payload
        return _parse_numeral_system_template_payload(lines)
    if puzzle_type == "physics_gravity":
        detail_payload = _build_nemotron_numeric_template_payload(prompt, puzzle_type=puzzle_type)
        if detail_payload is not None:
            return detail_payload
        return _parse_physics_gravity_template_payload(lines)
    if puzzle_type == "equation_transformation":
        return _parse_equation_transformation_template_payload(lines)
    if puzzle_type == "text_cipher":
        return _parse_text_cipher_template_payload(lines)
    if puzzle_type == "unit_conversion":
        detail_payload = _build_nemotron_numeric_template_payload(prompt, puzzle_type=puzzle_type)
        if detail_payload is not None:
            return detail_payload
        return _parse_unit_conversion_template_payload(lines)
    return {
        "attempts": [
            {
                "kind": "verbatim_line",
                "text": line,
            }
            for line in lines
        ],
    }


def _build_text_cipher_reasoning_payload(prompt: str) -> dict[str, object]:
    """text cipher 用の追加 narrative event を返す。"""

    details = solve_text_cipher_details(prompt)
    return {
        "reasoning_attempts": list(details.reasoning_attempts),
    }


def _render_trace_template(template_path: Path, variables: dict[str, object]) -> str:
    """solver trace template を描画する。"""

    environment = Environment(
        autoescape=False,
        extensions=["jinja2.ext.do"],
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    template = environment.from_string(template_path.read_text(encoding="utf-8"))
    return template.render(**variables).strip()


def _build_nemotron_numeric_template_payload(prompt: str, *, puzzle_type: str) -> dict[str, object] | None:
    """numeric trace 用の structured payload を返す。"""

    if puzzle_type == "numeral_system":
        details = build_nemotron_numeral_reasoning_details(prompt)
    elif puzzle_type == "physics_gravity":
        details = build_nemotron_gravity_reasoning_details(prompt)
    elif puzzle_type == "unit_conversion":
        details = build_nemotron_unit_conversion_reasoning_details(prompt)
    else:
        return None
    if details is None:
        return None
    return asdict(details)


def _render_nemotron_numeric_trace(prompt: str, *, puzzle_type: str) -> str | None:
    """numeric trace を Jinja template から描画する。"""

    payload = _build_nemotron_numeric_template_payload(prompt, puzzle_type=puzzle_type)
    template_path = TRACE_TEMPLATE_PATHS.get(puzzle_type)
    if payload is None or template_path is None:
        return None
    return _render_trace_template(template_path, payload)


def _parse_attempt_line(line: str) -> tuple[int | None, str]:
    """`Attempt N:` 形式の先頭を分解する。"""

    match = ATTEMPT_LINE_PATTERN.match(line)
    if match is None:
        return None, line
    return int(match.group(1)), match.group(2)


def _parse_character_mapping_entries(mapping_text: str) -> list[dict[str, str]]:
    """`a->b, c->d` 形式の換字列を構造化する。"""

    entries: list[dict[str, str]] = []
    for item in mapping_text.split(", "):
        if "->" not in item:
            continue
        cipher_character, plain_character = item.split("->", maxsplit=1)
        entries.append(
            {
                "cipher_character": cipher_character.strip(),
                "plain_character": plain_character.strip(),
            }
        )
    return entries


def _parse_word_match_entries(mapping_text: str) -> list[dict[str, str]]:
    """`abcd->word` 形式の単語対応列を構造化する。"""

    entries: list[dict[str, str]] = []
    for item in mapping_text.split(", "):
        if "->" not in item:
            continue
        cipher_word, plain_word = item.split("->", maxsplit=1)
        entries.append(
            {
                "cipher_word": cipher_word.strip(),
                "plain_word": plain_word.strip(),
            }
        )
    return entries


def _parse_bit_manipulation_template_payload(lines: list[str]) -> dict[str, object]:
    """bit manipulation trace line を template 用 payload へ変換する。"""

    attempts: list[dict[str, object]] = []
    for line in lines:
        attempt_number, body = _parse_attempt_line(line)
        if attempt_number is None:
            attempts.append({"kind": "verbatim_line", "text": line})
            continue

        parse_failure = "Parse the bit examples and query input. Failed to read a valid 8-bit task."
        if body == parse_failure:
            attempts.append({"kind": "parse_failure", "attempt_number": attempt_number})
            continue

        failure_match = re.match(
            r"^Test (.+)\. Failed on example (\d+): ([01]{8}) -> ([01]{8}), expected ([01]{8})\.$",
            body,
        )
        if failure_match is not None:
            test_target_text, example_index, input_value, actual_output, expected_output = failure_match.groups()
            attempts.append(
                {
                    "kind": "test_failure",
                    "attempt_number": attempt_number,
                    "test_target_text": test_target_text,
                    "example_index": int(example_index),
                    "input_value": input_value,
                    "actual_output": actual_output,
                    "expected_output": expected_output,
                }
            )
            continue

        success_match = re.match(r"^Test (.+)\. This matches all (\d+) examples\.$", body)
        if success_match is not None:
            test_target_text, example_count = success_match.groups()
            attempts.append(
                {
                    "kind": "test_success",
                    "attempt_number": attempt_number,
                    "test_target_text": test_target_text,
                    "example_count": int(example_count),
                }
            )
            continue

        if body == "Reuse the solver-selected expression. This produced the final answer.":
            attempts.append({"kind": "reuse_selected_expression", "attempt_number": attempt_number})
            continue

        attempts.append({"kind": "verbatim_attempt", "attempt_number": attempt_number, "text": body})

    return {"attempts": attempts}


def _parse_numeral_system_template_payload(lines: list[str]) -> dict[str, object]:
    """numeral system trace line を template 用 payload へ変換する。"""

    attempts: list[dict[str, object]] = []
    query_number: int | None = None
    value_pieces: list[str] = []
    roman_numeral: str | None = None

    for line in lines:
        attempt_number, body = _parse_attempt_line(line)
        if attempt_number is None:
            attempts.append({"kind": "verbatim_line", "text": line})
            continue

        failure_body = (
            "Parse the query number and decompose it into Roman numeral pieces. "
            "Failed to read a valid numeral task."
        )
        if body == failure_body:
            attempts.append({"kind": "parse_failure", "attempt_number": attempt_number})
            continue

        success_match = re.match(
            r"^Parse (\d+) and decompose it as (.+) -> ([A-Z]+)\. This matches the query\.$",
            body,
        )
        if success_match is not None:
            number_text, decomposition_text, numeral_text = success_match.groups()
            query_number = int(number_text)
            value_pieces = decomposition_text.split(" + ")
            roman_numeral = numeral_text
            attempts.append(
                {
                    "kind": "decomposition",
                    "attempt_number": attempt_number,
                    "query_number": query_number,
                    "value_pieces": value_pieces,
                    "roman_numeral": roman_numeral,
                    "result": "success",
                }
            )
            continue

        failure_match = re.match(
            r"^Parse (\d+) and decompose it as (.+) -> ([A-Z]+)\. Failed to produce a consistent answer\.$",
            body,
        )
        if failure_match is not None:
            number_text, decomposition_text, numeral_text = failure_match.groups()
            query_number = int(number_text)
            value_pieces = decomposition_text.split(" + ")
            roman_numeral = numeral_text
            attempts.append(
                {
                    "kind": "decomposition",
                    "attempt_number": attempt_number,
                    "query_number": query_number,
                    "value_pieces": value_pieces,
                    "roman_numeral": roman_numeral,
                    "result": "failure",
                }
            )
            continue

        attempts.append({"kind": "verbatim_attempt", "attempt_number": attempt_number, "text": body})

    return {
        "attempts": attempts,
        "query_number": query_number,
        "value_pieces": value_pieces,
        "roman_numeral": roman_numeral,
    }


def _parse_physics_gravity_template_payload(lines: list[str]) -> dict[str, object]:
    """physics gravity trace line を template 用 payload へ変換する。"""

    attempts: list[dict[str, object]] = []
    example_estimates: list[dict[str, object]] = []
    fit_summary: dict[str, object] | None = None
    query_application: dict[str, object] | None = None

    for line in lines:
        attempt_number, body = _parse_attempt_line(line)
        if attempt_number is None:
            attempts.append({"kind": "verbatim_line", "text": line})
            continue

        parse_failure = "Parse the gravity examples and fit d = g * (0.5 * t^2). Failed to read a valid task."
        if body == parse_failure:
            attempts.append({"kind": "parse_failure", "attempt_number": attempt_number})
            continue

        example_match = re.match(
            r"^Infer g from example (\d+): ([0-9.]+) / \(0\.5 \* ([0-9.]+)\^2\) = ([0-9.]+)\.$",
            body,
        )
        if example_match is not None:
            example_index, distance_text, time_text, estimate_text = example_match.groups()
            entry = {
                "kind": "example_estimate",
                "attempt_number": attempt_number,
                "example_index": int(example_index),
                "distance_text": distance_text,
                "time_text": time_text,
                "estimate_text": estimate_text,
            }
            example_estimates.append(entry)
            attempts.append(entry)
            continue

        summary_match = re.match(
            r"^Average the example-wise estimates to ([0-9.]+) and combine this with the least-squares fit ([0-9.]+), giving g = ([0-9.]+)\.$",
            body,
        )
        if summary_match is not None:
            mean_text, least_squares_text, fitted_text = summary_match.groups()
            fit_summary = {
                "kind": "fit_summary",
                "attempt_number": attempt_number,
                "mean_parameter_text": mean_text,
                "least_squares_parameter_text": least_squares_text,
                "fitted_parameter_text": fitted_text,
            }
            attempts.append(fit_summary)
            continue

        success_match = re.match(
            r"^Apply d = ([0-9.]+) \* \(0\.5 \* ([0-9.]+)\^2\) = ([0-9.]+)\. This produced a consistent answer\.$",
            body,
        )
        if success_match is not None:
            fitted_text, query_time_text, prediction_text = success_match.groups()
            query_application = {
                "kind": "query_application",
                "attempt_number": attempt_number,
                "fitted_parameter_text": fitted_text,
                "query_time_text": query_time_text,
                "prediction_text": prediction_text,
                "result": "success",
            }
            attempts.append(query_application)
            continue

        failure_match = re.match(
            r"^Apply d = ([0-9.]+) \* \(0\.5 \* ([0-9.]+)\^2\)\. Failed to produce a consistent answer\.$",
            body,
        )
        if failure_match is not None:
            fitted_text, query_time_text = failure_match.groups()
            query_application = {
                "kind": "query_application",
                "attempt_number": attempt_number,
                "fitted_parameter_text": fitted_text,
                "query_time_text": query_time_text,
                "prediction_text": None,
                "result": "failure",
            }
            attempts.append(query_application)
            continue

        attempts.append({"kind": "verbatim_attempt", "attempt_number": attempt_number, "text": body})

    return {
        "attempts": attempts,
        "example_estimates": example_estimates,
        "fit_summary": fit_summary,
        "query_application": query_application,
    }


def _build_bit_manipulation_thk_trace_lines(prompt: str, *, extended: bool = False) -> list[str]:
    """THK 由来 bit solver の生 trace 行を返す。"""

    result = (
        solve_bit_manipulation_thk_extended_details(prompt)
        if extended
        else solve_bit_manipulation_thk_details(prompt)
    )
    return list(result.reasoning_lines)


def _parse_equation_transformation_template_payload(lines: list[str]) -> dict[str, object]:
    """equation transformation trace line を template 用 payload へ変換する。"""

    attempts: list[dict[str, object]] = []
    branch_kind: str | None = None

    for line in lines:
        attempt_number, body = _parse_attempt_line(line)
        if attempt_number is None:
            if line in {
                "No tested retrieval or template rule produced an answer.",
                "No tested retrieval rule or rewrite rule produced an answer.",
            }:
                attempts.append({"kind": "terminal_failure"})
            else:
                attempts.append({"kind": "verbatim_line", "text": line})
            continue

        if body == "Parse the equation-transformation prompt. Failed to read valid examples and a query.":
            attempts.append({"kind": "parse_failure", "attempt_number": attempt_number})
            continue

        if body == "Parse the equation-transformation prompt. Failed because this prompt does not match a supported branch.":
            attempts.append({"kind": "unsupported_branch", "attempt_number": attempt_number})
            continue

        numeric_branch_match = re.match(r"^Select the numeric branch for operator (.)\.$", body)
        if numeric_branch_match is not None:
            branch_kind = "numeric"
            attempts.append(
                {
                    "kind": "select_numeric_branch",
                    "attempt_number": attempt_number,
                    "operator": numeric_branch_match.group(1),
                }
            )
            continue

        numeric_no_example_match = re.match(
            r"^Select the numeric branch for operator (.)\. Failed because no examples use this operator\.$",
            body,
        )
        if numeric_no_example_match is not None:
            branch_kind = "numeric"
            attempts.append(
                {
                    "kind": "numeric_branch_failure",
                    "attempt_number": attempt_number,
                    "operator": numeric_no_example_match.group(1),
                }
            )
            continue

        numeric_failure_match = re.match(
            r"^Test (.+)\. Failed on example (\d+): (.+) -> (.+), expected (.+)\.$",
            body,
        )
        if numeric_failure_match is not None and branch_kind == "numeric":
            rule_name, example_index, expression, actual_output, expected_output = numeric_failure_match.groups()
            attempts.append(
                {
                    "kind": "numeric_rule_failure",
                    "attempt_number": attempt_number,
                    "rule_name": rule_name,
                    "example_index": int(example_index),
                    "expression": expression,
                    "actual_output": actual_output,
                    "expected_output": expected_output,
                }
            )
            continue

        numeric_summary_match = re.match(
            r"^Test (\d+) more numeric rules, starting with (.+)\. First failure was (.+) on example (\d+): (.+) -> (.+), expected (.+)\.$",
            body,
        )
        if numeric_summary_match is not None:
            count_text, sample_text, first_rule_name, example_index, expression, actual_output, expected_output = (
                numeric_summary_match.groups()
            )
            attempts.append(
                {
                    "kind": "numeric_rule_summary_failure",
                    "attempt_number": attempt_number,
                    "count": int(count_text),
                    "sample_text": sample_text,
                    "first_rule_name": first_rule_name,
                    "example_index": int(example_index),
                    "expression": expression,
                    "actual_output": actual_output,
                    "expected_output": expected_output,
                }
            )
            continue

        numeric_success_match = re.match(r"^Test (.+)\. This matches all (\d+) examples\.$", body)
        if numeric_success_match is not None and branch_kind == "numeric":
            rule_name, example_count = numeric_success_match.groups()
            attempts.append(
                {
                    "kind": "numeric_rule_success",
                    "attempt_number": attempt_number,
                    "rule_name": rule_name,
                    "example_count": int(example_count),
                }
            )
            continue

        disagreement_match = re.match(
            r"^Highest-priority numeric rules disagreed on the query output: (.+)\.$",
            body,
        )
        if disagreement_match is not None:
            attempts.append(
                {
                    "kind": "numeric_disagreement",
                    "attempt_number": attempt_number,
                    "outputs": disagreement_match.group(1).split(", "),
                }
            )
            continue

        numeric_apply_match = re.match(r"^Apply (.+) to (.+) -> (.+)\.$", body)
        if numeric_apply_match is not None and branch_kind == "numeric":
            rule_name, query_text, prediction_text = numeric_apply_match.groups()
            attempts.append(
                {
                    "kind": "numeric_apply_rule",
                    "attempt_number": attempt_number,
                    "rule_name": rule_name,
                    "query_text": query_text,
                    "prediction_text": prediction_text,
                }
            )
            continue

        numeric24_query_presence_match = re.match(
            r"^The question operator is (found|not found) in the examples\. Operator '(.)'\.$",
            body,
        )
        if numeric24_query_presence_match is not None:
            branch_kind = "numeric24"
            found_text, operator = numeric24_query_presence_match.groups()
            attempts.append(
                {
                    "kind": "numeric24_query_presence",
                    "attempt_number": attempt_number,
                    "operator": operator,
                    "found_in_examples": found_text == "found",
                }
            )
            continue

        numeric24_operator_candidates_match = re.match(
            r"^Enumerate 24-rule candidates for operator '(.)'\. Compatible rules: (.+)\.$",
            body,
        )
        if numeric24_operator_candidates_match is not None:
            branch_kind = "numeric24"
            operator, rules_text = numeric24_operator_candidates_match.groups()
            rule_names: list[str] = []
            priority_ranks: list[int] = []
            for item in rules_text.split(", "):
                item_match = re.match(r"^(.+) \[(\d+)\]$", item)
                if item_match is None:
                    continue
                rule_name, priority_rank = item_match.groups()
                rule_names.append(rule_name)
                priority_ranks.append(int(priority_rank))
            attempts.append(
                {
                    "kind": "numeric24_operator_candidates",
                    "attempt_number": attempt_number,
                    "operator": operator,
                    "rule_names": rule_names,
                    "priority_ranks": priority_ranks,
                }
            )
            continue

        if body == "Resolve the prompt globally under mode/group constraints.":
            branch_kind = "numeric24"
            attempts.append(
                {
                    "kind": "numeric24_global_resolution",
                    "attempt_number": attempt_number,
                }
            )
            continue

        numeric24_assignment_option_match = re.match(
            r"^Valid assignment (.+)\. total priority rank = (\d+)\.$",
            body,
        )
        if numeric24_assignment_option_match is not None:
            branch_kind = "numeric24"
            assignment_text, total_priority_rank = numeric24_assignment_option_match.groups()
            attempts.append(
                {
                    "kind": "numeric24_assignment_option",
                    "attempt_number": attempt_number,
                    "assignment_text": assignment_text,
                    "total_priority_rank": int(total_priority_rank),
                }
            )
            continue

        numeric24_assignment_choice_match = re.match(
            r"^Select the minimum total priority rank assignment\. mode = (join-only|normal\+join|flip\+join)\. query rule = (.+)\.$",
            body,
        )
        if numeric24_assignment_choice_match is not None:
            branch_kind = "numeric24"
            mode_text, query_rule_name = numeric24_assignment_choice_match.groups()
            mode_name = None
            if mode_text == "normal+join":
                mode_name = "normal"
            if mode_text == "flip+join":
                mode_name = "flip"
            minimum_total_priority_rank = None
            for attempt in reversed(attempts):
                if attempt.get("kind") == "numeric24_assignment_option":
                    minimum_total_priority_rank = attempt.get("total_priority_rank")
                    continue
                if minimum_total_priority_rank is not None:
                    break
            attempts.append(
                {
                    "kind": "numeric24_assignment_choice",
                    "attempt_number": attempt_number,
                    "mode_name": mode_name,
                    "query_rule_name": query_rule_name,
                    "minimum_total_priority_rank": minimum_total_priority_rank,
                }
            )
            continue

        numeric24_apply_match = re.match(r"^Apply (.+) to (.+) -> (.+)\.$", body)
        if numeric24_apply_match is not None and branch_kind == "numeric24":
            rule_name, query_text, prediction_text = numeric24_apply_match.groups()
            attempts.append(
                {
                    "kind": "numeric24_apply_rule",
                    "attempt_number": attempt_number,
                    "rule_name": rule_name,
                    "query_text": query_text,
                    "prediction_text": prediction_text,
                }
            )
            continue

        same_center_match = re.match(
            r"^Restrict to (\d+) examples with the same center symbol '(.)'\.$",
            body,
        )
        if same_center_match is None:
            same_center_match = re.match(
                r"^Focus on the (\d+) examples that use the same center symbol '(.)'\.$",
                body,
            )
        if same_center_match is not None:
            branch_kind = "pure_symbol"
            example_count, center_symbol = same_center_match.groups()
            attempts.append(
                {
                    "kind": "restrict_same_center",
                    "attempt_number": attempt_number,
                    "example_count": int(example_count),
                    "center_symbol": center_symbol,
                }
            )
            continue

        if body in {
            "No same-center examples were available.",
            "No example uses the same center symbol as the query, so local rewrite inference is unavailable.",
        }:
            branch_kind = "pure_symbol"
            attempts.append({"kind": "no_same_center_examples", "attempt_number": attempt_number})
            continue

        exact_retrieval_success = "Test exact canonical-family retrieval. This matched a local train family majority answer."
        if body == exact_retrieval_success:
            attempts.append(
                {
                    "kind": "retrieval_test",
                    "attempt_number": attempt_number,
                    "retrieval_label": "exact canonical-family",
                    "result": "success",
                    "reason": "This matched a local train family majority answer.",
                }
            )
            continue

        exact_retrieval_failure = "Test exact canonical-family retrieval. Failed because no exact family hit was found."
        if body == exact_retrieval_failure:
            attempts.append(
                {
                    "kind": "retrieval_test",
                    "attempt_number": attempt_number,
                    "retrieval_label": "exact canonical-family",
                    "result": "failure",
                    "reason": "Failed because no exact family hit was found.",
                }
            )
            continue

        similar_retrieval_match = re.match(r"^Test similar-family retrieval\. (.+)$", body)
        if similar_retrieval_match is not None:
            reason_text = similar_retrieval_match.group(1)
            attempts.append(
                {
                    "kind": "retrieval_test",
                    "attempt_number": attempt_number,
                    "retrieval_label": "similar-family",
                    "result": "success" if "matched" in reason_text.lower() else "failure",
                    "reason": reason_text,
                }
            )
            continue

        apply_retrieval_match = re.match(r"^Apply the retrieved answer to (.+) -> (.+)\.$", body)
        if apply_retrieval_match is not None:
            query_text, prediction_text = apply_retrieval_match.groups()
            attempts.append(
                {
                    "kind": "apply_retrieved_answer",
                    "attempt_number": attempt_number,
                    "query_text": query_text,
                    "prediction_text": prediction_text,
                }
            )
            continue

        template_failure_match = re.match(
            r"^Try a simple rewrite rule: (.+)\. Failed on example (\d+) at output position (\d+) because "
            r"(that would copy|the learned mapping would produce|this rule would insert) (.+), "
            r"but the example output has (.+)\.$",
            body,
        )
        if template_failure_match is not None:
            (
                template_text,
                example_index,
                output_position,
                failure_reason_prefix,
                produced_text,
                expected_text,
            ) = template_failure_match.groups()
            attempts.append(
                {
                    "kind": "template_failure",
                    "attempt_number": attempt_number,
                    "template_text": template_text,
                    "example_index": int(example_index),
                    "output_position": int(output_position),
                    "failure_reason_prefix": failure_reason_prefix,
                    "produced_text": produced_text,
                    "expected_text": expected_text,
                }
            )
            continue

        legacy_template_failure_match = re.match(
            r"^Test template (.+)\. Failed on example (\d+) at output position (\d+): produced (.+), expected (.+)\.$",
            body,
        )
        if legacy_template_failure_match is not None:
            template_text, example_index, output_position, produced_text, expected_text = legacy_template_failure_match.groups()
            attempts.append(
                {
                    "kind": "template_failure",
                    "attempt_number": attempt_number,
                    "template_text": template_text,
                    "example_index": int(example_index),
                    "output_position": int(output_position),
                    "failure_reason_prefix": "this rule would produce",
                    "produced_text": produced_text,
                    "expected_text": expected_text,
                }
            )
            continue

        template_length_failure_match = re.match(
            r"^(?:Test template|Try a simple rewrite rule:) (.+)\. Failed on example (\d+) because this rule (?:would produce|emits) (\d+) characters?, but the example output has (\d+) characters\.$",
            body,
        )
        if template_length_failure_match is not None:
            template_text, example_index, produced_length, expected_length = template_length_failure_match.groups()
            produced_count = int(produced_length)
            expected_count = int(expected_length)
            attempts.append(
                {
                    "kind": "template_failure",
                    "attempt_number": attempt_number,
                    "template_text": template_text,
                    "example_index": int(example_index),
                    "output_position": None,
                    "produced_text": (
                        f"{produced_count} character" if produced_count == 1 else f"{produced_count} characters"
                    ),
                    "expected_text": (
                        f"{expected_count} character" if expected_count == 1 else f"{expected_count} characters"
                    ),
                }
            )
            continue

        template_success_match = re.match(
            r"^(?:Test template|Try a simple rewrite rule:) (.+)\. This matches all (\d+) examples\.$",
            body,
        )
        if template_success_match is not None:
            template_text, example_count = template_success_match.groups()
            attempts.append(
                {
                    "kind": "template_success",
                    "attempt_number": attempt_number,
                    "template_text": template_text,
                    "example_count": int(example_count),
                }
            )
            continue

        apply_template_match = re.match(r"^Apply (?:the template|that rewrite rule) to (.+) -> (.+)\.$", body)
        if apply_template_match is not None:
            query_text, prediction_text = apply_template_match.groups()
            attempts.append(
                {
                    "kind": "apply_template",
                    "attempt_number": attempt_number,
                    "query_text": query_text,
                    "prediction_text": prediction_text,
                }
            )
            continue

        attempts.append({"kind": "verbatim_attempt", "attempt_number": attempt_number, "text": body})

    return {
        "attempts": attempts,
        "equation_transformation_branch_kind": branch_kind,
    }


def _parse_text_cipher_template_payload(lines: list[str]) -> dict[str, object]:
    """text cipher trace line を template 用 payload へ変換する。"""

    attempts: list[dict[str, object]] = []
    substitution_map_entries: list[dict[str, str]] = []
    whole_word_matches: list[dict[str, str]] = []
    whole_word_match_scope: str | None = None
    whole_word_match_count_text: str | None = None
    candidate_search: dict[str, object] | None = None
    branch_tests: list[dict[str, object]] = []
    completed_assignment_count = 0
    rerank_reason: str | None = None

    for line in lines:
        attempt_number, body = _parse_attempt_line(line)
        if attempt_number is None:
            if line == "No tested candidate assignment produced a full sentence.":
                attempts.append({"kind": "no_full_assignment"})
            else:
                attempts.append({"kind": "verbatim_line", "text": line})
            continue

        if body == "Parse the query text. Failed to read a valid cipher task.":
            attempts.append({"kind": "parse_failure", "attempt_number": attempt_number})
            continue

        contradiction = (
            "Build a partial substitution map from the examples. Failed because the fixed mappings contradict each other."
        )
        if body == contradiction:
            attempts.append({"kind": "mapping_contradiction", "attempt_number": attempt_number})
            continue

        substitution_match = re.match(
            r"^Build a partial substitution map from the examples: (.+)\.$",
            body,
        )
        if substitution_match is not None:
            substitution_map_entries = _parse_character_mapping_entries(substitution_match.group(1))
            attempts.append(
                {
                    "kind": "partial_substitution_map",
                    "attempt_number": attempt_number,
                    "entries": substitution_map_entries,
                }
            )
            continue

        all_match = re.match(
            r"^In the current candidate vocabulary, each query word has exactly one whole-word match: (.+)\.$",
            body,
        )
        if all_match is not None:
            whole_word_matches = _parse_word_match_entries(all_match.group(1))
            whole_word_match_scope = "all"
            whole_word_match_count_text = "each"
            attempts.append(
                {
                    "kind": "whole_word_matches",
                    "attempt_number": attempt_number,
                    "scope": whole_word_match_scope,
                    "count_text": whole_word_match_count_text,
                    "matches": whole_word_matches,
                }
            )
            continue

        partial_match = re.match(
            r"^In the current candidate vocabulary, ([a-z0-9-]+) query words already have exactly one whole-word match: (.+)\.$",
            body,
        )
        if partial_match is not None:
            count_text, mapping_text = partial_match.groups()
            whole_word_matches = _parse_word_match_entries(mapping_text)
            whole_word_match_scope = "partial"
            whole_word_match_count_text = count_text
            attempts.append(
                {
                    "kind": "whole_word_matches",
                    "attempt_number": attempt_number,
                    "scope": whole_word_match_scope,
                    "count_text": whole_word_match_count_text,
                    "matches": whole_word_matches,
                }
            )
            continue

        candidate_search_match = re.match(
            r"^Select (\S+) by MRV\. Found (\d+) candidates: (.+)\.$",
            body,
        )
        if candidate_search_match is not None:
            cipher_word, _, candidates_text = candidate_search_match.groups()
            candidate_search = {
                "cipher_word": cipher_word,
                "candidates": candidates_text.split(", "),
            }
            attempts.append(
                {
                    "kind": "candidate_search",
                    "attempt_number": attempt_number,
                    **candidate_search,
                }
            )
            continue

        full_assignment_match = re.match(
            r"^Test (\S+) -> (\S+)\. This produces a full assignment: (.+)\.$",
            body,
        )
        if full_assignment_match is not None:
            cipher_word, plain_word, sentence = full_assignment_match.groups()
            branch_entry = {
                "cipher_word": cipher_word,
                "plain_word": plain_word,
                "result": "full_assignment",
                "sentence": sentence,
            }
            branch_tests.append(branch_entry)
            attempts.append(
                {
                    "kind": "branch_test",
                    "attempt_number": attempt_number,
                    **branch_entry,
                }
            )
            continue

        branch_failure_match = re.match(
            r"^Test (\S+) -> (\S+)\. Failed because (.+)\.$",
            body,
        )
        if branch_failure_match is not None:
            cipher_word, plain_word, reason = branch_failure_match.groups()
            branch_entry = {
                "cipher_word": cipher_word,
                "plain_word": plain_word,
                "result": "failure",
                "reason": reason,
            }
            branch_tests.append(branch_entry)
            attempts.append(
                {
                    "kind": "branch_test",
                    "attempt_number": attempt_number,
                    **branch_entry,
                }
            )
            continue

        completed_match = re.match(r"^Completed (\d+) full sentence assignments\.$", body)
        if completed_match is not None:
            completed_assignment_count = int(completed_match.group(1))
            attempts.append(
                {
                    "kind": "completed_assignments",
                    "attempt_number": attempt_number,
                    "count": completed_assignment_count,
                }
            )
            continue

        if body.startswith("Rerank "):
            rerank_reason = body
            attempts.append(
                {
                    "kind": "rerank",
                    "attempt_number": attempt_number,
                    "reason": rerank_reason,
                }
            )
            continue

        attempts.append({"kind": "verbatim_attempt", "attempt_number": attempt_number, "text": body})

    return {
        "attempts": attempts,
        "substitution_map_entries": substitution_map_entries,
        "whole_word_matches": whole_word_matches,
        "whole_word_match_scope": whole_word_match_scope,
        "whole_word_match_count_text": whole_word_match_count_text,
        "candidate_search": candidate_search,
        "branch_tests": branch_tests,
        "completed_assignment_count": completed_assignment_count,
        "rerank_reason": rerank_reason,
    }


def _parse_unit_conversion_template_payload(lines: list[str]) -> dict[str, object]:
    """unit conversion trace line を template 用 payload へ変換する。"""

    attempts: list[dict[str, object]] = []
    example_estimates: list[dict[str, object]] = []
    fit_summary: dict[str, object] | None = None
    query_application: dict[str, object] | None = None

    for line in lines:
        attempt_number, body = _parse_attempt_line(line)
        if attempt_number is None:
            attempts.append({"kind": "verbatim_line", "text": line})
            continue

        parse_failure = "Parse the conversion examples and fit output = k * input. Failed to read a valid task."
        if body == parse_failure:
            attempts.append({"kind": "parse_failure", "attempt_number": attempt_number})
            continue

        example_match = re.match(
            r"^Infer k from example (\d+): ([0-9.]+) / ([0-9.]+) = ([0-9.]+)\.$",
            body,
        )
        if example_match is not None:
            example_index, output_text, input_text, estimate_text = example_match.groups()
            entry = {
                "kind": "example_estimate",
                "attempt_number": attempt_number,
                "example_index": int(example_index),
                "output_text": output_text,
                "input_text": input_text,
                "estimate_text": estimate_text,
            }
            example_estimates.append(entry)
            attempts.append(entry)
            continue

        summary_match = re.match(
            r"^Fit a least-squares line through the origin across all examples, giving k = ([0-9.]+)\.$",
            body,
        )
        if summary_match is not None:
            fit_summary = {
                "kind": "fit_summary",
                "attempt_number": attempt_number,
                "fitted_parameter_text": summary_match.group(1),
            }
            attempts.append(fit_summary)
            continue

        success_match = re.match(
            r"^Apply output = ([0-9.]+) \* ([0-9.]+) = ([0-9.]+)\. This produced a consistent answer\.$",
            body,
        )
        if success_match is not None:
            fitted_text, query_input_text, prediction_text = success_match.groups()
            query_application = {
                "kind": "query_application",
                "attempt_number": attempt_number,
                "fitted_parameter_text": fitted_text,
                "query_input_text": query_input_text,
                "prediction_text": prediction_text,
                "result": "success",
            }
            attempts.append(query_application)
            continue

        failure_match = re.match(
            r"^Apply output = ([0-9.]+) \* ([0-9.]+)\. Failed to produce a consistent answer\.$",
            body,
        )
        if failure_match is not None:
            fitted_text, query_input_text = failure_match.groups()
            query_application = {
                "kind": "query_application",
                "attempt_number": attempt_number,
                "fitted_parameter_text": fitted_text,
                "query_input_text": query_input_text,
                "prediction_text": None,
                "result": "failure",
            }
            attempts.append(query_application)
            continue

        attempts.append({"kind": "verbatim_attempt", "attempt_number": attempt_number, "text": body})

    return {
        "attempts": attempts,
        "example_estimates": example_estimates,
        "fit_summary": fit_summary,
        "query_application": query_application,
    }


def _build_bit_manipulation_trace_lines(prompt: str, prediction: str | None) -> list[str]:
    parsed = parse_bit_manipulation_prompt(prompt)
    if parsed is None:
        return [
            "Attempt 1: Parse the bit examples and query input. Failed to read a valid 8-bit task.",
            "No tested rule matched all examples.",
        ]

    examples, query_input = parsed
    target_values = tuple(output_value for _, output_value in examples)
    primitive_pool = _build_primitive_pool(examples, query_input)
    unary_pool = _build_unary_pool_from_primitive(primitive_pool)

    attempt_number = 1
    lines: list[str] = []

    attempt_number, solved = _append_bit_stage_trace_lines(
        lines,
        attempt_number=attempt_number,
        candidate_label_singular="primitive candidate",
        candidate_label_plural="primitive candidates",
        expressions=list(primitive_pool.values()),
        examples=examples,
        target_values=target_values,
    )
    if solved:
        return lines

    attempt_number, solved = _append_bit_stage_trace_lines(
        lines,
        attempt_number=attempt_number,
        candidate_label_singular="unary NOT candidate",
        candidate_label_plural="unary NOT candidates",
        expressions=_collect_new_bit_stage_expressions(unary_pool, primitive_pool),
        examples=examples,
        target_values=target_values,
    )
    if solved:
        return lines

    binary_pool = _build_binary_pool(list(unary_pool.values()))
    attempt_number, solved = _append_bit_stage_trace_lines(
        lines,
        attempt_number=attempt_number,
        candidate_label_singular="binary candidate",
        candidate_label_plural="binary candidates",
        expressions=list(binary_pool.values()),
        examples=examples,
        target_values=target_values,
    )
    if solved:
        return lines

    ternary_pool = _build_ternary_pool(list(unary_pool.values()))
    attempt_number, solved = _append_bit_stage_trace_lines(
        lines,
        attempt_number=attempt_number,
        candidate_label_singular="ternary candidate",
        candidate_label_plural="ternary candidates",
        expressions=list(ternary_pool.values()),
        examples=examples,
        target_values=target_values,
    )
    if solved:
        return lines

    public_depth1_pool = _build_public_depth1_pool(examples, query_input, target_values)
    attempt_number, solved = _append_bit_stage_trace_lines(
        lines,
        attempt_number=attempt_number,
        candidate_label_singular="public constant-family candidate",
        candidate_label_plural="public constant-family candidates",
        expressions=_collect_new_bit_stage_expressions(public_depth1_pool, primitive_pool),
        examples=examples,
        target_values=target_values,
    )
    if solved:
        return lines

    public_depth2_pool = _build_public_depth2_pool(list(public_depth1_pool.values()))
    attempt_number, solved = _append_bit_stage_trace_lines(
        lines,
        attempt_number=attempt_number,
        candidate_label_singular="public depth-2 fallback candidate",
        candidate_label_plural="public depth-2 fallback candidates",
        expressions=list(public_depth2_pool.values()),
        examples=examples,
        target_values=target_values,
    )
    if solved:
        return lines

    per_bit_result = _solve_per_bit_gate_fallback(examples, query_input)
    if per_bit_result is not None:
        lines.append(
            f"Attempt {attempt_number}: Run per-bit boolean gate fallback. Selected {per_bit_result.expr_repr}. This matches all {len(examples)} examples bit-wise."
        )
        return lines

    if prediction is None:
        lines.append("No tested rule matched all examples.")
        return lines

    lines.append(f"Attempt {attempt_number}: Reuse the solver-selected expression. This produced the final answer.")
    return lines


def _append_bit_stage_trace_lines(
    lines: list[str],
    *,
    attempt_number: int,
    candidate_label_singular: str,
    candidate_label_plural: str,
    expressions: list[_BitExpression],
    examples: list[tuple[int, int]],
    target_values: tuple[int, ...],
) -> tuple[int, bool]:
    """bit manipulation の 1 stage を具体的な候補名つきで trace へ追加する。"""

    if not expressions:
        return attempt_number, False

    matched_index: int | None = None
    for index, expression in enumerate(expressions):
        if expression.values == target_values:
            matched_index = index
            break

    failed_expressions = expressions if matched_index is None else expressions[:matched_index]
    explicit_failures = failed_expressions[:BIT_TRACE_EXPLICIT_FAILURE_LIMIT]
    omitted_failures = failed_expressions[BIT_TRACE_EXPLICIT_FAILURE_LIMIT:]

    for expression in explicit_failures:
        lines.append(
            f"Attempt {attempt_number}: Test {format_bit_expression_repr(expression.repr)}. {_format_bit_counterexample(expression, examples)}"
        )
        attempt_number += 1

    if omitted_failures:
        sample_text = _format_bit_expression_sample(omitted_failures)
        failure_text = _format_bit_counterexample(omitted_failures[0], examples)
        if len(omitted_failures) == 1:
            lines.append(
                f"Attempt {attempt_number}: Test 1 more {candidate_label_singular}: {sample_text}. {failure_text}"
            )
        else:
            lines.append(
                f"Attempt {attempt_number}: Test {len(omitted_failures)} more {candidate_label_plural}, starting with {sample_text}. {failure_text}"
            )
        attempt_number += 1

    if matched_index is None:
        return attempt_number, False

    lines.append(
        f"Attempt {attempt_number}: Test {format_bit_expression_repr(expressions[matched_index].repr)}. This matches all {len(examples)} examples."
    )
    attempt_number += 1
    return attempt_number, True


def _collect_new_bit_stage_expressions(
    current_pool: dict[tuple[tuple[int, ...], int], _BitExpression],
    previous_pool: dict[tuple[tuple[int, ...], int], _BitExpression],
) -> list[_BitExpression]:
    """前 stage に存在しなかった候補だけを現在の挿入順で返す。"""

    previous_keys = set(previous_pool)
    return [expression for key, expression in current_pool.items() if key not in previous_keys]


def _format_bit_expression_sample(expressions: list[_BitExpression]) -> str:
    """要約行に載せる候補名の短い列を組み立てる。"""

    sample_names = [
        format_bit_expression_repr(expression.repr)
        for expression in expressions[:BIT_TRACE_SUMMARY_SAMPLE_LIMIT]
    ]
    if len(sample_names) == 1:
        return sample_names[0]
    if len(sample_names) == 2:
        return f"{sample_names[0]} and {sample_names[1]}"
    return f"{sample_names[0]}, {sample_names[1]}, and {sample_names[2]}"


def _format_bit_counterexample(expression: _BitExpression, examples: list[tuple[int, int]]) -> str:
    """bit 候補の最初の反例を英語文へ整形する。"""

    for example_index, ((input_value, expected_output), actual_output) in enumerate(
        zip(examples, expression.values, strict=True),
        start=1,
    ):
        if actual_output == expected_output:
            continue
        return (
            f"Failed on example {example_index}: {format(input_value, '08b')} -> {format(actual_output, '08b')}, "
            f"expected {format(expected_output, '08b')}."
        )
    return "Failed to match the examples."


def _build_numeral_system_trace_lines(prompt: str, prediction: str | None) -> list[str]:
    del prediction
    rendered = _render_nemotron_numeric_trace(prompt, puzzle_type="numeral_system")
    if rendered is None:
        return [
            "Attempt 1: Parse the query number and decompose it into Roman numeral pieces. Failed to read a valid numeral task.",
        ]
    return rendered.splitlines()


def _build_physics_gravity_trace_lines(prompt: str, prediction: str | None) -> list[str]:
    del prediction
    rendered = _render_nemotron_numeric_trace(prompt, puzzle_type="physics_gravity")
    if rendered is None:
        return [
            "Attempt 1: Parse the gravity examples and fit d = k * t^2. Failed to read a valid task.",
        ]
    return rendered.splitlines()


def _build_equation_transformation_trace_lines(
    prompt: str,
    *,
    solver_key: str,
    prediction: str | None,
) -> list[str]:
    del prediction
    if solver_key == EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY:
        return list(solve_equation_transformation_pure_join_only_details(prompt).trace_lines)
    if solver_key == EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_SOLVER_KEY:
        return list(solve_equation_transformation_symbolic_reducer_details(prompt).trace_lines)
    if solver_key == EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_CATALOG_PIVOT_SOLVER_KEY:
        return list(solve_equation_transformation_symbolic_reducer_catalog_pivot_details(prompt).trace_lines)
    if solver_key == EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_EXHAUSTIVE_U4_SOLVER_KEY:
        return list(solve_equation_transformation_symbolic_reducer_exhaustive_upto4_details(prompt).trace_lines)
    if solver_key == EQUATION_TRANSFORMATION_TUPLE_STATE_SEARCH_SOLVER_KEY:
        return list(solve_equation_transformation_tuple_state_search_details(prompt).trace_lines)
    if solver_key == EQUATION_TRANSFORMATION_PURE_SYMBOL_SMALL_ROW_RESIDUAL_SOLVER_KEY:
        return list(solve_equation_transformation_pure_symbol_small_row_residual_details(prompt).trace_lines)
    if (
        solver_key == RULE_DISPATCH_NUMERIC24_SOLVER_KEY
        and is_equation_transformation_numeric_prompt(prompt)
    ):
        return list(build_numeric_24_trace_lines(prompt))
    return list(solve_equation_transformation_details(prompt).trace_lines)


def _build_text_cipher_trace_lines(prompt: str, prediction: str | None) -> list[str]:
    del prediction
    return list(solve_text_cipher_details(prompt).trace_lines)


def _build_text_cipher_thk_trace_lines(prompt: str) -> list[str]:
    """THK text cipher solver の trace 行を返す。"""

    return list(solve_text_cipher_thk_details(prompt).trace_lines)


def _build_unit_conversion_trace_lines(prompt: str, prediction: str | None) -> list[str]:
    del prediction
    rendered = _render_nemotron_numeric_trace(prompt, puzzle_type="unit_conversion")
    if rendered is None:
        return [
            "Attempt 1: Parse the conversion examples and fit output = k * input. Failed to read a valid task.",
        ]
    return rendered.splitlines()


def _normalize_prediction(prediction: str | None) -> str:
    if prediction is None:
        return UNRESOLVED_PREDICTION
    stripped = str(prediction).strip()
    return stripped if stripped else UNRESOLVED_PREDICTION


def _lines_include_final_boxed_answer(lines: list[str]) -> bool:
    """lines が既に最終 boxed answer を含むか判定する。"""

    return any(line.startswith("The answer in \\boxed") for line in lines)
