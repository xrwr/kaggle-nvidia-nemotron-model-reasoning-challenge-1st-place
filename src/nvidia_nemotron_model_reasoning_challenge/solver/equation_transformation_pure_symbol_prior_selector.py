from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import permutations

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    _is_pure_symbol_problem,
    _parse_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    RULE_PRIORITY_BY_NAME,
    _rule_family,
    _semantic_group,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_dsl import (
    evaluate_numeric_dsl_combo,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_pure_symbol_inference import (
    PURE_SYMBOL_RULE_SPECS,
    PURE_SYMBOL_RULE_SPECS_BY_NAME,
    EncodedObservationRow,
    EncodedPureSymbolProblem,
    OperatorRuleEmissionResult,
    _assignment_to_mapping,
    _count_completed_assignments,
    _join_assignment_sets,
    _split_observation_lhs,
    _to_symbol_ids,
    emit_operator_rule_constraints,
)

JOIN_RULE_NAMES = frozenset({"join", "join_swap"})
DEFAULT_OPERATOR_PRIOR_TARGETS = frozenset({"+", "-", "*"})


@dataclass(frozen=True)
class PureSymbolPriorSelectorConfig:
    """pure-symbol prior selector の調整値を保持する。"""

    operator_mode_rule_prior: dict[tuple[str, str], str] = field(default_factory=dict)
    fallback_join_rule: str = "join"
    max_completed_assignments_per_partial: int = 2048


@dataclass(frozen=True)
class PureSymbolPriorSelectorResult:
    """prior selector の top-1 予測と診断情報を表す。"""

    prediction: str | None
    status: str
    selected_rule_by_operator: dict[str, str]
    selected_assignment: dict[str, int]
    selected_mode: str | None
    raw_global_candidate_count: int
    valid_global_candidate_count: int
    decodable_candidate_count: int


def build_operator_mode_rule_prior_from_records(
    records: list[dict[str, object]],
    *,
    target_operators: frozenset[str] = DEFAULT_OPERATOR_PRIOR_TARGETS,
) -> dict[tuple[str, str], str]:
    """解析 record 群から operator/mode ごとの最頻 rule prior を作る。"""

    counters: dict[tuple[str, str], Counter[str]] = {}
    for record in records:
        raw_mapping = record.get("chosen_rule_by_operator")
        if not isinstance(raw_mapping, dict):
            continue
        for operator, rule_name in raw_mapping.items():
            if not isinstance(operator, str) or not isinstance(rule_name, str):
                continue
            if operator not in target_operators:
                continue
            family = _rule_family(rule_name)
            if family == "join":
                continue
            counters.setdefault((operator, family), Counter())[rule_name] += 1
    prior: dict[tuple[str, str], str] = {}
    for key, counter in counters.items():
        max_count = max(counter.values())
        tied_rule_names = sorted(rule_name for rule_name, count in counter.items() if count == max_count)
        prior[key] = tied_rule_names[0]
    return prior


@dataclass(frozen=True)
class _RuleCandidate:
    """operator 1 個に対する rule 候補を表す。"""

    operator_id: str
    rule_name: str
    family: str
    semantic_group: str
    priority_rank: int
    local_assignments: tuple[tuple[tuple[str, int], ...], ...]


@dataclass(frozen=True)
class _GlobalCandidate:
    """prompt 全体の rule assignment 候補を表す。"""

    rule_by_operator: dict[str, str]
    candidate_by_operator: dict[str, _RuleCandidate]
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...]
    mode_name: str | None
    assignment_count: int


def select_pure_symbol_prior_prediction(
    prompt: str,
    *,
    config: PureSymbolPriorSelectorConfig | None = None,
) -> PureSymbolPriorSelectorResult:
    """prompt-only の prior selector で pure-symbol query の答えを 1 つ選ぶ。"""

    effective_config = config or PureSymbolPriorSelectorConfig()
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return _empty_result(status="parse_failed")
    examples, query = parsed
    if not _is_pure_symbol_problem(examples, query):
        return _empty_result(status="not_pure_symbol")

    problem = _build_example_only_problem(examples=examples, query=query)
    prompt_order = _prompt_operator_order(examples=examples, query=query)
    candidates_by_operator = _build_candidates_by_operator(
        problem=problem,
        prompt_order=prompt_order,
        query_operator=query[2],
    )
    raw_global_candidate_count = _raw_global_candidate_count(candidates_by_operator)
    global_candidates = _enumerate_valid_global_candidates(
        problem=problem,
        prompt_order=prompt_order,
        candidates_by_operator=candidates_by_operator,
        config=effective_config,
    )
    sorted_candidates = sorted(
        global_candidates,
        key=lambda candidate: _global_candidate_sort_key(
            candidate,
            prompt_order=prompt_order,
            config=effective_config,
        ),
    )
    query_operator = query[2]
    output_digit_missing_seen = False
    decodable_candidate_count = 0
    fallback_candidate: _GlobalCandidate | None = None
    first_non_join_candidate: _GlobalCandidate | None = None
    fallback_assignment: dict[str, int] = {}
    for candidate in sorted_candidates:
        query_rule_name = candidate.rule_by_operator.get(query_operator)
        if query_rule_name in JOIN_RULE_NAMES:
            fallback_candidate = fallback_candidate or candidate
            continue
        first_non_join_candidate = first_non_join_candidate or candidate
        decoded = _first_decodable_prediction(
            query=query,
            rule_name=query_rule_name,
            problem=problem,
            possible_assignments=candidate.possible_assignments,
            config=effective_config,
        )
        if decoded.status == "decoded":
            decodable_candidate_count += 1
            return PureSymbolPriorSelectorResult(
                prediction=decoded.prediction,
                status="predicted_decodable",
                selected_rule_by_operator=dict(candidate.rule_by_operator),
                selected_assignment=decoded.assignment,
                selected_mode=candidate.mode_name,
                raw_global_candidate_count=raw_global_candidate_count,
                valid_global_candidate_count=len(global_candidates),
                decodable_candidate_count=decodable_candidate_count,
            )
        if decoded.status == "output_digit_missing":
            output_digit_missing_seen = True

    fallback_prediction = _apply_join_fallback(query, effective_config.fallback_join_rule)
    selected_candidate = first_non_join_candidate or fallback_candidate or (sorted_candidates[0] if sorted_candidates else None)
    if selected_candidate is None:
        return _empty_result(
            status="no_candidate_after_obs12",
            raw_global_candidate_count=raw_global_candidate_count,
        )
    if selected_candidate.possible_assignments:
        fallback_assignment = dict(selected_candidate.possible_assignments[0])
    return PureSymbolPriorSelectorResult(
        prediction=fallback_prediction,
        status=(
            "fallback_join_after_output_digit_missing"
            if output_digit_missing_seen
            else "fallback_join_after_no_decodable_candidate"
        ),
        selected_rule_by_operator=dict(selected_candidate.rule_by_operator),
        selected_assignment=fallback_assignment,
        selected_mode=selected_candidate.mode_name,
        raw_global_candidate_count=raw_global_candidate_count,
        valid_global_candidate_count=len(global_candidates),
        decodable_candidate_count=decodable_candidate_count,
    )


@dataclass(frozen=True)
class _DecodeResult:
    """query decode の結果を表す。"""

    status: str
    prediction: str | None = None
    assignment: dict[str, int] = field(default_factory=dict)


def _empty_result(
    *,
    status: str,
    raw_global_candidate_count: int = 0,
) -> PureSymbolPriorSelectorResult:
    """予測なし result を作る。"""

    return PureSymbolPriorSelectorResult(
        prediction=None,
        status=status,
        selected_rule_by_operator={},
        selected_assignment={},
        selected_mode=None,
        raw_global_candidate_count=raw_global_candidate_count,
        valid_global_candidate_count=0,
        decodable_candidate_count=0,
    )


def _build_example_only_problem(
    *,
    examples: list[tuple[str, str]],
    query: str,
) -> EncodedPureSymbolProblem:
    """answer を使わず、例題だけを制約 row として符号化する。"""

    operator_symbols = {lhs[2] for lhs, _rhs in examples}
    operator_symbols.add(query[2])
    rows: list[EncodedObservationRow] = []
    for lhs, rhs in examples:
        lhs_symbol_ids, operator_id, rhs_symbol_ids = _split_observation_lhs(lhs)
        rows.append(
            EncodedObservationRow(
                operator_id=operator_id,
                lhs_symbol_ids=lhs_symbol_ids,
                rhs_symbol_ids=rhs_symbol_ids,
                output_symbol_ids=_to_symbol_ids(rhs),
                is_query=False,
                is_answer_observed=True,
            )
        )
    return EncodedPureSymbolProblem(
        rows=tuple(rows),
        answer_symbol_ids=(),
        symbol_role_flags={"query": tuple(dict.fromkeys(query)), "answer_only": ()},
        operator_symbols=tuple(sorted(operator_symbols)),
        digit_symbol_ids=_collect_digit_symbols(examples=examples, query=query, operator_symbols=operator_symbols),
    )


def _collect_digit_symbols(
    *,
    examples: list[tuple[str, str]],
    query: str,
    operator_symbols: set[str],
) -> tuple[str, ...]:
    """prompt 内の digit symbol 候補を順序つきで集める。"""

    ordered: list[str] = []
    seen: set[str] = set()
    for text in [query, *(lhs for lhs, _rhs in examples), *(rhs for _lhs, rhs in examples)]:
        for symbol in text:
            if symbol in operator_symbols or symbol in seen:
                continue
            seen.add(symbol)
            ordered.append(symbol)
    return tuple(ordered)


def _prompt_operator_order(
    *,
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[str, ...]:
    """prompt に現れる operator の順序を返す。"""

    operators: list[str] = []
    for lhs, _rhs in examples:
        operator = lhs[2]
        if operator not in operators:
            operators.append(operator)
    if query[2] not in operators:
        operators.append(query[2])
    return tuple(operators)


def _build_candidates_by_operator(
    *,
    problem: EncodedPureSymbolProblem,
    prompt_order: tuple[str, ...],
    query_operator: str,
) -> dict[str, tuple[_RuleCandidate, ...]]:
    """operator ごとの feasible rule 候補を作る。"""

    candidates_by_operator: dict[str, tuple[_RuleCandidate, ...]] = {}
    observed_operator_ids = {row.operator_id for row in problem.rows}
    for operator_id in prompt_order:
        candidates: list[_RuleCandidate] = []
        for rule_spec in PURE_SYMBOL_RULE_SPECS:
            if operator_id not in observed_operator_ids and operator_id == query_operator:
                emission = OperatorRuleEmissionResult(
                    rule_name=rule_spec.name,
                    is_feasible=True,
                    rejection_reason=None,
                    constraint_primitives=((),),
                    local_assignments=((),),
                    matched_row_indices=(),
                )
            else:
                emission = emit_operator_rule_constraints(
                    problem=problem,
                    operator_id=operator_id,
                    rule_spec=rule_spec,
                )
            if not emission.is_feasible:
                continue
            candidates.append(
                _RuleCandidate(
                    operator_id=operator_id,
                    rule_name=rule_spec.name,
                    family=_rule_family(rule_spec.name),
                    semantic_group=_semantic_group(rule_spec.name),
                    priority_rank=RULE_PRIORITY_BY_NAME[rule_spec.name],
                    local_assignments=emission.local_assignments,
                )
            )
        candidates_by_operator[operator_id] = tuple(
            sorted(candidates, key=lambda candidate: (candidate.priority_rank, candidate.rule_name))
        )
    return candidates_by_operator


def _raw_global_candidate_count(candidates_by_operator: dict[str, tuple[_RuleCandidate, ...]]) -> int:
    """観測1/2を入れる前の rule 組合せ数を返す。"""

    count = 1
    for candidates in candidates_by_operator.values():
        count *= len(candidates)
    return count


def _enumerate_valid_global_candidates(
    *,
    problem: EncodedPureSymbolProblem,
    prompt_order: tuple[str, ...],
    candidates_by_operator: dict[str, tuple[_RuleCandidate, ...]],
    config: PureSymbolPriorSelectorConfig,
) -> tuple[_GlobalCandidate, ...]:
    """観測1/2を満たす global candidate を列挙する。"""

    search_order = tuple(
        sorted(
            prompt_order,
            key=lambda operator_id: (
                len(candidates_by_operator[operator_id]),
                operator_id,
            ),
        )
    )
    results: list[_GlobalCandidate] = []
    _search_valid_global_candidates(
        problem=problem,
        prompt_order=prompt_order,
        search_order=search_order,
        candidates_by_operator=candidates_by_operator,
        selected_candidates={},
        possible_assignments=((),),
        mode_name=None,
        used_non_join_groups=frozenset(),
        results=results,
        config=config,
    )
    return tuple(results)


def _search_valid_global_candidates(
    *,
    problem: EncodedPureSymbolProblem,
    prompt_order: tuple[str, ...],
    search_order: tuple[str, ...],
    candidates_by_operator: dict[str, tuple[_RuleCandidate, ...]],
    selected_candidates: dict[str, _RuleCandidate],
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...],
    mode_name: str | None,
    used_non_join_groups: frozenset[str],
    results: list[_GlobalCandidate],
    config: PureSymbolPriorSelectorConfig,
) -> None:
    """DFS で global candidate を列挙する。"""

    if len(selected_candidates) == len(search_order):
        ordered_candidates = {
            operator_id: selected_candidates[operator_id]
            for operator_id in prompt_order
        }
        results.append(
            _GlobalCandidate(
                rule_by_operator={
                    operator_id: candidate.rule_name
                    for operator_id, candidate in ordered_candidates.items()
                },
                candidate_by_operator=ordered_candidates,
                possible_assignments=possible_assignments,
                mode_name=mode_name,
                assignment_count=_count_completed_assignments(
                    problem=problem,
                    possible_assignments=possible_assignments,
                ),
            )
        )
        return

    operator_id = search_order[len(selected_candidates)]
    for candidate in _sorted_operator_candidates(candidates_by_operator[operator_id], config=config):
        next_mode = _next_mode(mode_name, candidate)
        if next_mode == "__conflict__":
            continue
        next_groups = _next_used_non_join_groups(used_non_join_groups, candidate)
        if next_groups is None:
            continue
        next_assignments = _join_assignment_sets(possible_assignments, candidate.local_assignments)
        if not next_assignments:
            continue
        next_selected = dict(selected_candidates)
        next_selected[operator_id] = candidate
        _search_valid_global_candidates(
            problem=problem,
            prompt_order=prompt_order,
            search_order=search_order,
            candidates_by_operator=candidates_by_operator,
            selected_candidates=next_selected,
            possible_assignments=next_assignments,
            mode_name=next_mode,
            used_non_join_groups=next_groups,
            results=results,
            config=config,
        )


def _sorted_operator_candidates(
    candidates: tuple[_RuleCandidate, ...],
    *,
    config: PureSymbolPriorSelectorConfig,
) -> tuple[_RuleCandidate, ...]:
    """operator 内候補を prior 順に並べる。"""

    return tuple(sorted(candidates, key=lambda candidate: _rule_candidate_sort_key(candidate, config=config)))


def _rule_candidate_sort_key(
    candidate: _RuleCandidate,
    *,
    config: PureSymbolPriorSelectorConfig,
) -> tuple[int, int, str]:
    """rule candidate の局所 sort key を返す。"""

    return (
        _operator_mode_prior_penalty(candidate, config),
        candidate.priority_rank,
        candidate.rule_name,
    )


def _operator_mode_prior_penalty(
    candidate: _RuleCandidate,
    config: PureSymbolPriorSelectorConfig,
) -> int:
    """+-* の operator/mode prior に対する penalty を返す。"""

    if candidate.operator_id not in {"+", "-", "*"}:
        return 0
    if candidate.family == "join":
        return 2
    prior_rule = config.operator_mode_rule_prior.get((candidate.operator_id, candidate.family))
    if prior_rule is None:
        return 1
    return 0 if candidate.rule_name == prior_rule else 1


def _next_mode(mode_name: str | None, candidate: _RuleCandidate) -> str | None:
    """観測1に従って mode を更新する。"""

    if candidate.family == "join":
        return mode_name
    if mode_name is None:
        return candidate.family
    if mode_name == candidate.family:
        return mode_name
    return "__conflict__"


def _next_used_non_join_groups(
    used_groups: frozenset[str],
    candidate: _RuleCandidate,
) -> frozenset[str] | None:
    """観測2に従って non-join semantic group 使用集合を更新する。"""

    if candidate.semantic_group == "join_like":
        return used_groups
    if candidate.semantic_group in used_groups:
        return None
    return frozenset((*used_groups, candidate.semantic_group))


def _global_candidate_sort_key(
    candidate: _GlobalCandidate,
    *,
    prompt_order: tuple[str, ...],
    config: PureSymbolPriorSelectorConfig,
) -> tuple[object, ...]:
    """global candidate の top-1 選択用 key を返す。"""

    ordered_candidates = tuple(candidate.candidate_by_operator[operator_id] for operator_id in prompt_order)
    prior_penalties = tuple(_operator_mode_prior_penalty(candidate, config) for candidate in ordered_candidates)
    rank_vector = tuple(candidate.priority_rank for candidate in ordered_candidates)
    rule_vector = tuple(candidate.rule_name for candidate in ordered_candidates)
    return (
        sum(prior_penalties),
        sum(rank_vector),
        candidate.assignment_count,
        prior_penalties,
        rank_vector,
        rule_vector,
    )


def _first_decodable_prediction(
    *,
    query: str,
    rule_name: str | None,
    problem: EncodedPureSymbolProblem,
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...],
    config: PureSymbolPriorSelectorConfig,
) -> _DecodeResult:
    """候補 assignment 群から最初に decode できる query prediction を返す。"""

    if rule_name is None:
        return _DecodeResult(status="missing_query_rule")
    output_digit_missing_seen = False
    for partial_assignment in possible_assignments:
        for completed_assignment in _iter_completed_assignments(
            problem=problem,
            partial_assignment=partial_assignment,
            limit=config.max_completed_assignments_per_partial,
        ):
            assignment = _assignment_to_mapping(completed_assignment)
            prediction = _apply_rule_to_query(query=query, rule_name=rule_name, assignment=assignment)
            if prediction is not None:
                return _DecodeResult(status="decoded", prediction=prediction, assignment=assignment)
            output_digit_missing_seen = True
    if output_digit_missing_seen:
        return _DecodeResult(status="output_digit_missing")
    return _DecodeResult(status="decode_failed")


def _iter_completed_assignments(
    *,
    problem: EncodedPureSymbolProblem,
    partial_assignment: tuple[tuple[str, int], ...],
    limit: int,
) -> tuple[tuple[tuple[str, int], ...], ...]:
    """partial assignment を prompt 内 symbol 全体へ補完する。"""

    if limit <= 0:
        return ()
    assigned_digit_by_symbol = dict(partial_assignment)
    unbound_symbols = tuple(
        symbol for symbol in problem.digit_symbol_ids
        if symbol not in assigned_digit_by_symbol
    )
    if not unbound_symbols:
        return (partial_assignment,)
    used_digits = set(assigned_digit_by_symbol.values())
    available_digits = tuple(digit for digit in range(10) if digit not in used_digits)
    completed: list[tuple[tuple[str, int], ...]] = []
    for assigned_digits in permutations(available_digits, len(unbound_symbols)):
        pairs = list(partial_assignment)
        pairs.extend(zip(unbound_symbols, assigned_digits, strict=True))
        completed.append(tuple(sorted(pairs)))
        if len(completed) >= limit:
            break
    return tuple(completed)


def _apply_rule_to_query(
    *,
    query: str,
    rule_name: str,
    assignment: dict[str, int],
) -> str | None:
    """rule と assignment を query に適用して pure-symbol 出力へ戻す。"""

    if rule_name == "join":
        return query[:2] + query[3:]
    if rule_name == "join_swap":
        return query[3:] + query[:2]
    rule_spec = PURE_SYMBOL_RULE_SPECS_BY_NAME[rule_name]
    try:
        numeric_expression = (
            f"{assignment[query[0]]}"
            f"{assignment[query[1]]}"
            f"{query[2]}"
            f"{assignment[query[3]]}"
            f"{assignment[query[4]]}"
        )
    except KeyError:
        return None
    predicted_output = evaluate_numeric_dsl_combo(
        numeric_expression,
        parse_name=rule_spec.parse_name,
        operation_name=rule_spec.operation_name,
        format_name=rule_spec.format_name,
    )
    if predicted_output is None:
        return None
    digit_to_symbol = {str(digit): symbol for symbol, digit in assignment.items()}
    decoded_chars: list[str] = []
    for char in predicted_output:
        if not char.isdigit():
            decoded_chars.append(char)
            continue
        symbol = digit_to_symbol.get(char)
        if symbol is None:
            return None
        decoded_chars.append(symbol)
    return "".join(decoded_chars)


def _apply_join_fallback(query: str, rule_name: str) -> str:
    """decode 不能時の join fallback を返す。"""

    if rule_name == "join_swap":
        return query[3:] + query[:2]
    return query[:2] + query[3:]
