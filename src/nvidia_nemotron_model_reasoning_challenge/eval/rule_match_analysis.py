from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from nvidia_nemotron_model_reasoning_challenge.eval.metric import verify
from nvidia_nemotron_model_reasoning_challenge.solver import (
    BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY,
    BIT_MANIPULATION_THK_SOLVER_KEY,
    DISPATCH_SOLVER_KEYS,
    EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY,
    RULE_DISPATCH_NUMERIC24_SOLVER_KEY,
    resolve_solver_key_for_prompt,
    resolve_trace_solver_key_for_prompt,
    solve_prompt_with_solver_key,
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
    NUMERIC_EXPRESSION_PATTERN,
    _apply_template,
    _build_numeric_examples,
    _collect_pure_symbol_join_only_rule_candidates,
    _find_matching_numeric_operations,
    _fit_template,
    _format_template,
    _get_same_center_examples,
    _is_numeric_problem,
    _is_pure_symbol_problem,
    _iter_templates,
    _lookup_retrieval_fallback,
    _lookup_similar_retrieval_fallback,
    _numeric_operation_sort_key,
    _parse_numeric_expression,
    _parse_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    resolve_numeric_24_prompt,
)


@dataclass(frozen=True)
class RuleCandidate:
    """query に対して出力を返せる一致規則を表す。"""

    rule_name: str
    prediction: str


@dataclass(frozen=True)
class ExhaustiveRuleScanResult:
    """全一致規則探索の結果を表す。"""

    prediction: str | None
    selected_rule_name: str | None
    matching_rule_names: tuple[str, ...]
    correct_matching_rule_names: tuple[str, ...]


def collect_exhaustive_rule_scan(
    prompt: str,
    *,
    solver_key: str,
    answer: str | None,
    dispatch_solver_keys: Mapping[str, str] | None = None,
) -> ExhaustiveRuleScanResult:
    """指定 solver で全一致規則を集め、正解一致規則も返す。"""

    effective_solver_key = resolve_solver_key_for_prompt(
        prompt,
        solver_key=solver_key,
        dispatch_solver_keys=None if dispatch_solver_keys is None else dict(dispatch_solver_keys),
    )
    if effective_solver_key is None and solver_key not in DISPATCH_SOLVER_KEYS:
        return ExhaustiveRuleScanResult(
            prediction=None,
            selected_rule_name=None,
            matching_rule_names=(),
            correct_matching_rule_names=(),
        )

    effective_trace_solver_key = resolve_trace_solver_key_for_prompt(
        prompt,
        solver_key=solver_key,
        dispatch_solver_keys=None if dispatch_solver_keys is None else dict(dispatch_solver_keys),
    )
    if effective_trace_solver_key is None:
        return ExhaustiveRuleScanResult(
            prediction=None,
            selected_rule_name=None,
            matching_rule_names=(),
            correct_matching_rule_names=(),
        )

    if effective_trace_solver_key == "bit_manipulation":
        candidates = _collect_bit_manipulation_candidates(prompt)
    elif effective_trace_solver_key == BIT_MANIPULATION_THK_SOLVER_KEY:
        candidates = _collect_bit_manipulation_thk_candidates(prompt, extended=False)
    elif effective_trace_solver_key == BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY:
        candidates = _collect_bit_manipulation_thk_candidates(prompt, extended=True)
    elif effective_trace_solver_key in {
        "equation_transformation",
        RULE_DISPATCH_NUMERIC24_SOLVER_KEY,
        EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY,
    }:
        candidates = _collect_equation_transformation_candidates_for_solver_key(
            prompt,
            solver_key=effective_trace_solver_key,
        )
    else:
        prediction = _solve_with_key(
            prompt,
            solver_key,
            dispatch_solver_keys=dispatch_solver_keys,
        )
        return ExhaustiveRuleScanResult(
            prediction=prediction,
            selected_rule_name=None,
            matching_rule_names=(),
            correct_matching_rule_names=(),
        )

    selected_rule_name = candidates[0].rule_name if candidates else None
    prediction = candidates[0].prediction if candidates else None
    matching_rule_names = tuple(candidate.rule_name for candidate in candidates)
    correct_matching_rule_names = tuple(
        candidate.rule_name
        for candidate in candidates
        if answer is not None and verify(answer, candidate.prediction)
    )
    return ExhaustiveRuleScanResult(
        prediction=prediction,
        selected_rule_name=selected_rule_name,
        matching_rule_names=matching_rule_names,
        correct_matching_rule_names=correct_matching_rule_names,
    )


def _solve_with_key(
    prompt: str,
    solver_key: str,
    *,
    dispatch_solver_keys: Mapping[str, str] | None = None,
) -> str | None:
    """solver_key に応じて通常予測だけを実行する。"""

    return solve_prompt_with_solver_key(
        prompt,
        solver_key=solver_key,
        dispatch_solver_keys=None if dispatch_solver_keys is None else dict(dispatch_solver_keys),
    )


def _collect_bit_manipulation_candidates(prompt: str) -> list[RuleCandidate]:
    """bit manipulation の全一致規則を現在の探索順で列挙する。"""

    parsed = parse_bit_manipulation_prompt(prompt)
    if parsed is None:
        return []

    examples, query_input = parsed
    target_values = tuple(output_value for _, output_value in examples)

    primitive_pool = _build_primitive_pool(examples, query_input)
    unary_pool = _build_unary_pool_from_primitive(primitive_pool)
    binary_pool = _build_binary_pool(list(unary_pool.values()))
    ternary_pool = _build_ternary_pool(list(unary_pool.values()))
    public_depth1_pool = _build_public_depth1_pool(examples, query_input, target_values)
    public_depth2_pool = _build_public_depth2_pool(list(public_depth1_pool.values()))

    candidates: list[RuleCandidate] = []
    candidates.extend(_bit_candidates_from_expressions(primitive_pool.values(), target_values=target_values))
    candidates.extend(
        _bit_candidates_from_expressions(
            _collect_new_bit_stage_expressions(unary_pool, primitive_pool),
            target_values=target_values,
        )
    )
    candidates.extend(_bit_candidates_from_expressions(binary_pool.values(), target_values=target_values))
    candidates.extend(_bit_candidates_from_expressions(ternary_pool.values(), target_values=target_values))
    candidates.extend(
        _bit_candidates_from_expressions(
            _collect_new_bit_stage_expressions(public_depth1_pool, primitive_pool),
            target_values=target_values,
        )
    )
    candidates.extend(_bit_candidates_from_expressions(public_depth2_pool.values(), target_values=target_values))
    candidates = _deduplicate_candidates(candidates)
    if candidates:
        return candidates

    per_bit_result = _solve_per_bit_gate_fallback(examples, query_input)
    if per_bit_result is None:
        return []

    return [
        RuleCandidate(
            rule_name=per_bit_result.expr_repr,
            prediction=per_bit_result.prediction,
        )
    ]


def _collect_bit_manipulation_thk_candidates(prompt: str, *, extended: bool = False) -> list[RuleCandidate]:
    """THK 由来 bit solver の採用 rule vector を返す。"""

    result = (
        solve_bit_manipulation_thk_extended_details(prompt)
        if extended
        else solve_bit_manipulation_thk_details(prompt)
    )
    if result.prediction is None or result.selected_rule_name is None:
        return []
    return [
        RuleCandidate(
            rule_name=result.selected_rule_name,
            prediction=result.prediction,
        )
    ]


def _bit_candidates_from_expressions(
    expressions: Iterable[_BitExpression],
    *,
    target_values: tuple[int, ...],
) -> list[RuleCandidate]:
    """一致する bit expression を query 出力つきで返す。"""

    candidates: list[RuleCandidate] = []
    for expression in expressions:
        if expression.values != target_values:
            continue
        candidates.append(
            RuleCandidate(
                rule_name=format_bit_expression_repr(expression.repr),
                prediction=format(expression.query_value, "08b"),
            )
        )
    return candidates


def _collect_new_bit_stage_expressions(
    current_pool: dict[tuple[tuple[int, ...], int], _BitExpression],
    previous_pool: dict[tuple[tuple[int, ...], int], _BitExpression],
) -> list[_BitExpression]:
    """前 stage から持ち越した候補を除いた新規候補だけを返す。"""

    previous_keys = set(previous_pool)
    return [expression for key, expression in current_pool.items() if key not in previous_keys]


def _collect_equation_transformation_candidates(prompt: str) -> list[RuleCandidate]:
    """equation transformation の全一致規則を現在の優先順で列挙する。"""

    parsed = _parse_prompt(prompt)
    if parsed is None:
        return []

    examples, query = parsed
    if _is_numeric_problem(examples, query):
        return _collect_equation_transformation_numeric_candidates(examples, query)
    if _is_pure_symbol_problem(examples, query):
        return _collect_equation_transformation_pure_candidates(examples, query)
    return []


def _collect_equation_transformation_candidates_for_solver_key(
    prompt: str,
    *,
    solver_key: str,
) -> list[RuleCandidate]:
    """solver_key に応じて equation transformation 候補列挙を切り替える。"""

    if solver_key == RULE_DISPATCH_NUMERIC24_SOLVER_KEY:
        resolution = resolve_numeric_24_prompt(prompt)
        if resolution is None:
            return _collect_equation_transformation_candidates(prompt)
        final_candidates = resolution.final_query_candidates or (
            resolution.selected_query_candidate,
        )
        return [
            RuleCandidate(
                rule_name=candidate.rule_name,
                prediction=candidate.query_output,
            )
            for candidate in final_candidates
        ]
    if solver_key == EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY:
        parsed = _parse_prompt(prompt)
        if parsed is None:
            return []
        examples, query = parsed
        if not _is_pure_symbol_problem(examples, query):
            return []
        return [
            RuleCandidate(rule_name=rule_name, prediction=prediction)
            for rule_name, prediction in _collect_pure_symbol_join_only_rule_candidates(examples, query)
        ]
    return _collect_equation_transformation_candidates(prompt)


def _collect_equation_transformation_numeric_candidates(
    examples: list[tuple[str, str]],
    query: str,
) -> list[RuleCandidate]:
    """numeric branch の一致規則を優先順で返す。"""

    if NUMERIC_EXPRESSION_PATTERN.fullmatch(query) is None:
        return []
    query_operator, query_operands = _parse_numeric_expression(query)
    query_examples = [
        example
        for example in _build_numeric_examples(examples, allow_non_integer_output=True)
        if example.operator == query_operator
    ]
    if not query_examples:
        return []

    matches = sorted(
        _find_matching_numeric_operations(query_examples, query_operator=query_operator),
        key=_numeric_operation_sort_key,
    )
    candidates = [
        RuleCandidate(rule_name=operation.name, prediction=prediction)
        for operation in matches
        if (prediction := operation.apply(query_operands)) is not None
    ]
    return _deduplicate_candidates(candidates)


def _collect_equation_transformation_pure_candidates(
    examples: list[tuple[str, str]],
    query: str,
) -> list[RuleCandidate]:
    """pure symbol branch の retrieval / template 一致規則を返す。"""

    candidates: list[RuleCandidate] = []
    same_center_examples = _get_same_center_examples(examples, query)
    if not same_center_examples:
        retrieval_fallback = _lookup_retrieval_fallback(examples, query)
        if retrieval_fallback is not None:
            candidates.append(
                RuleCandidate(
                    rule_name="exact_canonical_family_retrieval",
                    prediction=retrieval_fallback,
                )
            )

        similar_retrieval_fallback = _lookup_similar_retrieval_fallback(examples, query)
        if similar_retrieval_fallback is not None:
            candidates.append(
                RuleCandidate(
                    rule_name="similar_family_retrieval",
                    prediction=similar_retrieval_fallback,
                )
            )

    relevant_examples = same_center_examples or examples
    output_lengths = sorted({len(rhs) for _, rhs in relevant_examples})
    constant_chars = sorted({char for _, rhs in relevant_examples for char in rhs})
    for output_length in output_lengths:
        for template in _iter_templates(output_length=output_length, constant_chars=constant_chars):
            mappings = _fit_template(template, relevant_examples)
            if mappings is None:
                continue
            output = _apply_template(template, mappings, query)
            if output is None:
                continue
            candidates.append(
                RuleCandidate(
                    rule_name=_format_template(template),
                    prediction=output,
                )
            )
    return _deduplicate_candidates(candidates)


def _deduplicate_candidates(candidates: list[RuleCandidate]) -> list[RuleCandidate]:
    """同名規則は最初の 1 件だけ残す。"""

    deduplicated: list[RuleCandidate] = []
    seen_rule_names: set[str] = set()
    for candidate in candidates:
        if candidate.rule_name in seen_rule_names:
            continue
        deduplicated.append(candidate)
        seen_rule_names.add(candidate.rule_name)
    return deduplicated
