from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, StrictUndefined

import nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer as reducer
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    EquationTransformationSolveDetails,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer import (
    SymbolicReducerSolveResult,
)

for _name in dir(reducer):
    if _name.startswith("_") or _name[:1].isupper() or _name.startswith(("MODE_", "RULE_", "SUB_RULE_")):
        globals().setdefault(_name, getattr(reducer, _name))

REPO_ROOT = Path(__file__).resolve().parents[3]
SYMBOLIC_REDUCER_TRACE_TEMPLATE_PATH = (
    REPO_ROOT / "configs/generate/templates/equation_transformation/trace_reasoning_symbolic_reducer_current_en_v1.j2"
)
SYMBOLIC_REDUCER_EXHAUSTIVE_U4_TRACE_TEMPLATE_PATH = (
    REPO_ROOT
    / "configs/generate/templates/equation_transformation/"
    "trace_reasoning_symbolic_reducer_search_state_exhaustive_upto4_en_v1.j2"
)
SYMBOLIC_REDUCER_EXHAUSTIVE_U4_PRECHECK_TRACE_TEMPLATE_PATH = (
    REPO_ROOT
    / "configs/generate/templates/equation_transformation/"
    "trace_reasoning_symbolic_reducer_search_state_exhaustive_upto4_en_v2.j2"
)
OFFSET_DISPLAY_NAMES = ("u", "v")


def build_symbolic_reducer_solve_details(
    result: SymbolicReducerSolveResult,
    *,
    template_path: Path = SYMBOLIC_REDUCER_TRACE_TEMPLATE_PATH,
) -> EquationTransformationSolveDetails:
    """solver core の結果から Jinja2 trace を組み立てる。"""

    return EquationTransformationSolveDetails(
        prediction=result.prediction,
        trace_lines=render_symbolic_reducer_trace_lines(result, template_path=template_path),
    )


def render_symbolic_reducer_trace_lines(
    result: SymbolicReducerSolveResult,
    *,
    template_path: Path = SYMBOLIC_REDUCER_TRACE_TEMPLATE_PATH,
) -> tuple[str, ...]:
    """symbolic reducer の構造化結果を trace 行に変換する。"""

    resolved_template_path = template_path.resolve()
    template_variables = build_symbolic_reducer_template_variables(
        result,
        compact_digit_tables=resolved_template_path
        in {
            SYMBOLIC_REDUCER_EXHAUSTIVE_U4_TRACE_TEMPLATE_PATH,
            SYMBOLIC_REDUCER_EXHAUSTIVE_U4_PRECHECK_TRACE_TEMPLATE_PATH,
        },
        visible_precheck_tables=resolved_template_path == SYMBOLIC_REDUCER_EXHAUSTIVE_U4_PRECHECK_TRACE_TEMPLATE_PATH,
    )
    template_text = template_path.read_text(encoding="utf-8")
    environment = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
    template = environment.from_string(template_text)
    rendered = template.render(**template_variables)
    return tuple(rendered.rstrip("\n").splitlines())


def build_symbolic_reducer_template_variables(
    result: SymbolicReducerSolveResult,
    *,
    compact_digit_tables: bool = False,
    visible_precheck_tables: bool = False,
) -> dict[str, object]:
    """Jinja2 template に渡す構造化変数を作る。"""

    if result.trace_kind == "message":
        return {"trace_kind": "message", "message": result.message or "No trace"}
    if result.trace_kind == "unseen_default_join":
        return _build_unseen_default_join_template_variables(result)
    if result.trace_kind == "direct_join":
        return _build_direct_join_template_variables(result)
    if result.trace_kind == "arithmetic":
        return _build_arithmetic_template_variables(
            result,
            compact_digit_tables=compact_digit_tables,
            visible_precheck_tables=visible_precheck_tables,
        )
    raise ValueError(f"未知の symbolic reducer trace_kind です: {result.trace_kind}")


def build_symbolic_reducer_prefix_template_variables(result: SymbolicReducerSolveResult) -> dict[str, object]:
    """探索前 prefix template に渡す構造化変数を作る。"""

    if result.trace_kind == "message":
        return {"trace_kind": "message", "message": result.message or "No trace"}
    if result.trace_kind == "unseen_default_join":
        return _build_unseen_default_join_template_variables(result)
    if result.trace_kind == "direct_join":
        return _build_direct_join_template_variables(result)
    if result.trace_kind == "arithmetic":
        return _build_arithmetic_prefix_template_variables(result)
    raise ValueError(f"未知の symbolic reducer trace_kind です: {result.trace_kind}")


def solve_equation_transformation_symbolic_reducer_forced_rule_once_result(
    prompt: str,
    *,
    forced_rule_name: str = SUB_RULE_PREFIX,
    allow_domain_override: bool = False,
) -> SymbolicReducerSolveResult | None:
    """通常の search 前 state から、指定 rule だけを 1 回試す診断用 result を返す。"""

    if forced_rule_name not in SUPPORTED_ARITHMETIC_RULES:
        raise ValueError(f"未対応の forced rule です: {forced_rule_name}")
    parsed = reducer._parse_prompt(prompt)
    if parsed is None:
        return None
    examples, query = parsed
    if _is_literal_numeric(examples, query):
        return None
    if not allow_domain_override and _solve_unseen_query_operator_fast_path(examples, query) is not None:
        return None
    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    if (
        not allow_domain_override
        and reducer._solve_direct_join_if_available(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
        )
        is not None
    ):
        return None

    rule_domain_by_operator = _build_rule_domain_by_operator(
        examples=examples,
        query=query,
        join_candidates_by_operator=join_candidates_by_operator,
    )
    if allow_domain_override:
        rule_domain_by_operator = _with_forced_rule_domain_override(examples, rule_domain_by_operator, forced_rule_name)
    rule_costs_by_operator = _build_rule_costs_by_operator(examples, rule_domain_by_operator)
    initial_rule_by_operator = _build_arithmetic_rule_by_operator(
        examples=examples,
        query=query,
        join_candidates_by_operator=join_candidates_by_operator,
    )
    initial_mode = None
    arithmetic_examples = [
        example
        for example in examples
        if example.op in rule_domain_by_operator
        and (allow_domain_override or not join_candidates_by_operator.get(example.op, frozenset()))
    ]
    if not arithmetic_examples:
        return None
    mapping, scan_rows = _run_deterministic_scan(arithmetic_examples, initial_rule_by_operator)
    selected = _select_next_equation(
        arithmetic_examples,
        query,
        (mapping,),
        set(),
        initial_rule_by_operator,
        rule_domain_by_operator,
        initial_mode,
        {},
    )
    if selected is None and allow_domain_override:
        selected = ("forced_first_equation", arithmetic_examples[0])
    if selected is None:
        return None
    reason, equation = selected
    if not allow_domain_override and forced_rule_name not in rule_domain_by_operator.get(equation.op, ()):
        return None
    rejection_reason = _rule_rejection_reason(
        operator=equation.op,
        rule_name=forced_rule_name,
        selected_mode=initial_mode,
        rule_by_operator=initial_rule_by_operator,
        rejected_rules_by_operator={},
        rule_domain_by_operator=rule_domain_by_operator,
    )
    if rejection_reason is not None and not allow_domain_override:
        return None

    selected_rule_by_operator = {equation.op: forced_rule_name}
    trial_rules = _merge_rule_maps(initial_rule_by_operator, selected_rule_by_operator)
    trial_mode = _merge_mode(initial_mode, forced_rule_name)
    precheck = _run_rule_level_precheck(
        equations=[candidate for candidate in arithmetic_examples if candidate.op == equation.op],
        rule_name=forced_rule_name,
        trial_rules=trial_rules,
        candidate_mappings=(mapping,),
    )
    if precheck.contradiction or not precheck.candidates:
        normalized = _normalize_arithmetic_equation(equation, trial_rules)
        if normalized is None:
            return None
        reduce_result = reducer.ReduceResult(mapping=None, trials=0, header=(), rows=())
        status = "contradiction"
    else:
        trial_mode, normalized, reduce_result, has_candidates = _try_reduce_rule_attempt(
            equation=equation,
            rule_name=forced_rule_name,
            trial_rules=trial_rules,
            selected_mode=initial_mode,
            candidate_mappings=precheck.candidates,
        )
        if normalized is None or reduce_result is None:
            return None
        status = "keep" if has_candidates else "contradiction"

    attempt = reducer.RuleAttempt(
        equation.op,
        equation.lhs,
        forced_rule_name,
        status,
        normalized=normalized,
        result=reduce_result,
        mode_after=trial_mode,
        precheck=precheck,
    )
    step = reducer.SelectedStep(
        normalized=normalized,
        reason=reason,
        result=reduce_result,
        rule_attempts=(attempt,),
        mode_after=trial_mode,
    )
    final_mapping = reduce_result.mapping or mapping
    rule_by_operator = trial_rules if status == "keep" else initial_rule_by_operator
    return SymbolicReducerSolveResult(
        prediction=None,
        trace_kind="arithmetic",
        examples=tuple(examples),
        query=query,
        scan_mapping=dict(mapping),
        final_mapping=dict(final_mapping),
        scan_rows=tuple(scan_rows),
        selected_steps=(step,),
        rule_by_operator=rule_by_operator,
        initial_rule_by_operator=initial_rule_by_operator,
        initial_mode=initial_mode,
        rule_domain_by_operator=rule_domain_by_operator,
        rule_costs_by_operator=rule_costs_by_operator,
    )


def _with_forced_rule_domain_override(
    examples: list[Eq],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    forced_rule_name: str,
) -> dict[str, tuple[str, ...]]:
    """tuple-state 診断用に全 example operator へ forced rule を追加する。"""

    updated = {operator: tuple(rules) for operator, rules in rule_domain_by_operator.items()}
    for equation in examples:
        rules = updated.get(equation.op, ())
        if forced_rule_name not in rules:
            updated[equation.op] = (forced_rule_name, *rules)
    return updated


def build_symbolic_reducer_forced_rule_once_template_variables(
    result: SymbolicReducerSolveResult,
) -> dict[str, object]:
    """forced one-step search template に渡す変数を作る。"""

    variables = build_symbolic_reducer_template_variables(result)
    if result.selected_steps:
        attempt = result.selected_steps[0].rule_attempts[0]
        variables["forced_rule_name"] = attempt.rule_name
        variables["forced_step_status"] = attempt.status
    return variables


def build_symbolic_reducer_forced_rule_tuple_state_once_template_variables(
    result: SymbolicReducerSolveResult,
) -> dict[str, object]:
    """forced one-step tuple/state template に渡す変数を作る。"""

    variables = build_symbolic_reducer_template_variables(result)
    if result.trace_kind != "arithmetic" or not result.selected_steps:
        return variables
    examples = list(result.examples)
    query = _require_query(result)
    selected_steps = list(result.selected_steps)
    symbol_names = _build_symbol_names(examples, query, selected_steps, set(OFFSET_DISPLAY_NAMES))
    variables["initial_pivot_score_eq_lines"] = _eq_label_score_lines(
        variables.get("initial_pivot_score_lines", [])
    )
    variables["tuple_state_step"] = _forced_tuple_state_context(result, symbol_names)
    variables["normalization_signature_blocks"] = _normalization_signature_blocks(
        examples,
        query,
        symbol_names,
    )
    return variables


def build_symbolic_reducer_forced_rule_tuple_state_step2_status_template_variables(
    result: SymbolicReducerSolveResult,
) -> dict[str, object]:
    """forced Step2 の status 付き tuple/state template に渡す変数を作る。"""

    variables = build_symbolic_reducer_forced_rule_tuple_state_once_template_variables(result)
    if result.trace_kind != "arithmetic" or not result.selected_steps:
        return variables
    examples = list(result.examples)
    query = _require_query(result)
    selected_steps = list(result.selected_steps)
    symbol_names = _build_symbol_names(examples, query, selected_steps, set(OFFSET_DISPLAY_NAMES))
    variables["tuple_state_step2"] = _forced_tuple_state_step2_status_context(result, symbol_names)
    return variables


def _forced_tuple_state_context(
    result: SymbolicReducerSolveResult,
    symbol_names: dict[str, str],
) -> dict[str, object]:
    """forced Step1 の式から signature 別の tuple/state 表を作る。"""

    if not result.selected_steps:
        return _empty_tuple_state_context()
    step = result.selected_steps[0]
    if not step.rule_attempts:
        return _empty_tuple_state_context()
    attempt = step.rule_attempts[0]
    normalized = attempt.normalized or step.normalized
    offset_name_by_key = _offset_name_by_key_for_rules({normalized.eq.op: attempt.rule_name})
    tuple_symbols = tuple(f"{normalized.left}{normalized.right}{normalized.target}")
    tuple_slots = "".join(_rename_symbol(symbol, symbol_names, offset_name_by_key) for symbol in tuple_symbols)
    signature, _state_symbols, state_labels = _tuple_state_signature_for_normalized(
        normalized,
        tuple_symbols,
        offset_name_by_key,
    )
    rows = _enumerated_tuple_state_rows(
        normalized=normalized,
        tuple_symbols=tuple_symbols,
    )
    return {
        "index": 1,
        "available": True,
        "equation_id": _eq_display_label(normalized.eq),
        "rule_name": attempt.rule_name,
        "status": attempt.status,
        "normalized": _rename_expression_text(normalized.text, symbol_names),
        "signature": signature,
        "slots": tuple_slots,
        "state_slots": _compact_state_cells([label.lower() for label in state_labels]),
        "rows": rows,
        "rows_listed": len(rows),
    }


def _forced_tuple_state_step2_status_context(
    result: SymbolicReducerSolveResult,
    symbol_names: dict[str, str],
) -> dict[str, object]:
    """Step1 後の pivot 式について、前 step 候補との整合 status を付ける。"""

    if not result.selected_steps:
        return _empty_tuple_state_context(index=2)
    step1 = result.selected_steps[0]
    if not step1.rule_attempts:
        return _empty_tuple_state_context(index=2)
    attempt1 = step1.rule_attempts[0]
    if attempt1.status != "keep" or attempt1.result is None or not attempt1.result.candidates:
        return _empty_tuple_state_context(index=2)

    normalized1 = attempt1.normalized or step1.normalized
    step1_tuple_symbols = tuple(f"{normalized1.left}{normalized1.right}{normalized1.target}")
    step1_rows = _enumerated_tuple_state_candidate_rows(
        normalized=normalized1,
        tuple_symbols=step1_tuple_symbols,
    )
    previous_mappings = tuple(mapping for row in step1_rows for mapping in row["mappings"])
    if not previous_mappings:
        return _empty_tuple_state_context(index=2)

    examples = list(result.examples)
    query = _require_query(result)
    rule_domain_by_operator = result.rule_domain_by_operator or {}
    arithmetic_examples = [example for example in examples if example.op in rule_domain_by_operator]
    rule_by_operator = dict(result.rule_by_operator or {})
    selected = _select_next_equation(
        arithmetic_examples,
        query,
        attempt1.result.candidates,
        {normalized1.eq.index},
        rule_by_operator,
        rule_domain_by_operator,
        attempt1.mode_after,
        {},
        continuation_operator=normalized1.eq.op,
    )
    if selected is None:
        return _empty_tuple_state_context(index=2)

    _reason, equation = selected
    forced_rule_name = attempt1.rule_name
    selected_rule_by_operator = {normalized1.eq.op: forced_rule_name, equation.op: forced_rule_name}
    trial_rules = _merge_rule_maps(result.initial_rule_by_operator or {}, selected_rule_by_operator)
    normalized2 = _normalize_arithmetic_equation(equation, trial_rules)
    if normalized2 is None:
        return _empty_tuple_state_context(index=2)

    offset_name_by_key = _offset_name_by_key_for_rules({normalized2.eq.op: forced_rule_name})
    tuple_symbols = tuple(f"{normalized2.left}{normalized2.right}{normalized2.target}")
    tuple_slots = "".join(_rename_symbol(symbol, symbol_names, offset_name_by_key) for symbol in tuple_symbols)
    signature, _state_symbols, state_labels = _tuple_state_signature_for_normalized(
        normalized2,
        tuple_symbols,
        offset_name_by_key,
    )
    candidate_rows = _enumerated_tuple_state_candidate_rows(
        normalized=normalized2,
        tuple_symbols=tuple_symbols,
    )
    rows: list[dict[str, str]] = []
    keep_count = 0
    reject_count = 0
    for row in candidate_rows:
        status = "keep" if _row_can_merge_with_any_previous(row["mappings"], previous_mappings) else "reject"
        keep_count += status == "keep"
        reject_count += status == "reject"
        rows.append({"tuple": row["tuple"], "state": row["state"], "status": status})
    return {
        "index": 2,
        "available": True,
        "equation_id": _eq_display_label(normalized2.eq),
        "rule_name": forced_rule_name,
        "normalized": _rename_expression_text(normalized2.text, symbol_names),
        "signature": signature,
        "slots": tuple_slots,
        "state_slots": _compact_state_cells([label.lower() for label in state_labels]),
        "rows": rows,
        "rows_listed": len(rows),
        "rows_keep": keep_count,
        "rows_reject": reject_count,
        "status": "keep" if keep_count else "contradiction",
    }


def _search_order_keep_row_lines(keep_row_ids: list[str], *, chunk_size: int = 32) -> list[str]:
    """keep row id を短い行に分割する。"""

    if not keep_row_ids:
        return ["none"]
    return [" ".join(keep_row_ids[index : index + chunk_size]) for index in range(0, len(keep_row_ids), chunk_size)]


def _merge_with_previous_candidates(
    current_mappings: tuple[dict[str, int], ...],
    previous_mappings: tuple[dict[str, int], ...],
) -> tuple[dict[str, int], ...]:
    """現在行と前 step state の直積から両立する merged mapping を返す。"""

    merged: list[dict[str, int]] = []
    for previous_mapping in previous_mappings:
        for current_mapping in current_mappings:
            candidate = _merge_candidate_mapping(previous_mapping, current_mapping)
            if candidate is not None:
                merged.append(candidate)
    return _deduplicate_candidate_mappings(merged)


def _deduplicate_candidate_mappings(mappings: list[dict[str, int]]) -> tuple[dict[str, int], ...]:
    """同じ mapping を順序を保って 1 回だけ残す。"""

    deduplicated: list[dict[str, int]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    for mapping in mappings:
        key = tuple(sorted(mapping.items()))
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(dict(mapping))
    return tuple(deduplicated)


def _row_can_merge_with_any_previous(
    current_mappings: tuple[dict[str, int], ...],
    previous_mappings: tuple[dict[str, int], ...],
) -> bool:
    """現在 step の 1 行が前 step の候補いずれかと両立するか返す。"""

    return bool(_merge_with_previous_candidates(current_mappings, previous_mappings))


def _candidate_mappings_can_merge(base_mapping: dict[str, int], update_mapping: dict[str, int]) -> bool:
    """既存 mapping に update を足したとき同一 digit 再利用や不一致がないか判定する。"""

    return _merge_candidate_mapping(base_mapping, update_mapping) is not None


def _merge_candidate_mapping(
    base_mapping: dict[str, int],
    update_mapping: dict[str, int],
) -> dict[str, int] | None:
    """既存 mapping と update を両立すれば merged mapping を返す。"""

    merged = dict(base_mapping)
    for symbol, digit in update_mapping.items():
        if _is_offset_key(symbol):
            if symbol in merged and merged[symbol] != digit:
                return None
            merged[symbol] = digit
            continue
        if symbol.isdigit():
            if int(symbol) != digit:
                return None
            continue
        if symbol in merged:
            if merged[symbol] != digit:
                return None
            continue
        if digit in _used_digit_values(merged):
            return None
        merged[symbol] = digit
    return merged


def _empty_tuple_state_context_with_index(index: int) -> dict[str, object]:
    """指定 index の空 tuple/state context を返す。"""

    return {
        "index": index,
        "available": False,
        "equation_id": "eq?",
        "rule_name": "none",
        "normalized": "none",
        "signature": "none",
        "slots": "none",
        "state_slots": "none",
        "rows": [],
        "rows_listed": 0,
        "rows_keep": 0,
        "rows_reject": 0,
        "status": "none",
    }


def _empty_tuple_state_context(*, index: int = 1) -> dict[str, object]:
    """tuple/state step がない場合の空 context を返す。"""

    return _empty_tuple_state_context_with_index(index)


def _tuple_state_signature_for_normalized(
    normalized: NormalizedEq,
    tuple_symbols: tuple[str, ...],
    offset_name_by_key: dict[str, str] | None,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """normalized rule に応じて offset を state slot に含めた signature 情報を返す。"""

    offset_key = _offset_key(normalized.eq.op) if _rule_supports_offset(normalized.rule_name) else None
    offset_label = _offset_display_name_for_normalized(normalized, offset_name_by_key)
    return _tuple_state_signature(tuple_symbols, offset_key=offset_key, offset_label=offset_label)


def _tuple_state_signature(
    tuple_symbols: tuple[str, ...],
    *,
    offset_key: str | None = None,
    offset_label: str | None = None,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """tuple 内の初出順だけで signature と state 列順を作る。"""

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    label_by_symbol: dict[str, str] = {}
    signature_parts: list[str] = []
    for symbol in tuple_symbols:
        if symbol.isdigit():
            signature_parts.append(symbol)
            continue
        if symbol not in label_by_symbol:
            index = len(label_by_symbol)
            label_by_symbol[symbol] = labels[index] if index < len(labels) else f"N{index}"
        signature_parts.append(label_by_symbol[symbol])
    state_symbols = tuple(label_by_symbol)
    state_labels = tuple(label_by_symbol.values())
    if offset_key is not None and offset_label is not None:
        state_symbols = (offset_key, *state_symbols)
        state_labels = (offset_label, *state_labels)
    return "".join(signature_parts), state_symbols, state_labels


def _enumerated_tuple_state_rows(
    *,
    normalized: NormalizedEq,
    tuple_symbols: tuple[str, ...],
) -> list[dict[str, str]]:
    """注目式の signature と rule だけから tuple/state 行を全列挙する。"""

    rows = _enumerated_tuple_state_candidate_rows(
        normalized=normalized,
        tuple_symbols=tuple_symbols,
    )
    return [{"tuple": row["tuple"], "state": row["state"]} for row in rows]


def _enumerated_tuple_state_candidate_rows(
    *,
    normalized: NormalizedEq,
    tuple_symbols: tuple[str, ...],
) -> list[dict[str, object]]:
    """tuple/state 表示行と、その行に対応する候補 mapping を列挙する。"""

    _signature, state_symbols, _state_labels = _tuple_state_signature_for_normalized(
        normalized,
        tuple_symbols,
        None,
    )
    rows: dict[tuple[str, str], dict[str, object]] = {}
    for mapping in _expand_offset_candidates(normalized, ({},)):
        for _left_value, left_mapping in _iter_operand_value_mappings(normalized.left, mapping):
            for _right_value, right_mapping in _iter_operand_value_mappings(normalized.right, left_mapping):
                value_text = _render_arithmetic_value(normalized, right_mapping)
                candidate, _reason = _match_digits_with_reason(normalized.target, value_text, right_mapping)
                if candidate is None:
                    continue
                if not _tuple_state_candidate_complete(candidate, tuple_symbols, state_symbols):
                    continue
                tuple_text = _compact_tuple_state_values(tuple_symbols, candidate)
                state_text = _compact_tuple_state_values(state_symbols, candidate)
                row = rows.setdefault(
                    (tuple_text, state_text),
                    {"tuple": tuple_text, "state": state_text, "mappings": []},
                )
                row["mappings"].append(dict(candidate))
    return [rows[key] for key in sorted(rows)]


def _tuple_state_candidate_complete(
    mapping: dict[str, int],
    tuple_symbols: tuple[str, ...],
    state_symbols: tuple[str, ...],
) -> bool:
    """tuple/state に必要な symbol がすべて割り当て済みか返す。"""

    return all(symbol.isdigit() or symbol in mapping for symbol in itertools.chain(tuple_symbols, state_symbols))


def _compact_tuple_state_values(symbols: tuple[str, ...], mapping: dict[str, int]) -> str:
    """symbol 列を mapping の digit 列に変換して詰めて表示する。"""

    values = [
        symbol
        if symbol.isdigit()
        else _format_mapping_value(symbol, mapping[symbol])
        if symbol in mapping
        else "?"
        for symbol in symbols
    ]
    return _compact_state_cells(values)


def _eq_display_label(eq: Eq) -> str:
    """式参照用の eq1, eq2, ... ラベルを返す。"""

    return f"eq{eq.index + 1}"


def _eq_label_score_lines(lines: object) -> list[str]:
    """pivot score 行の A/B/C ラベルを eq1/eq2/eq3 に置換する。"""

    if not isinstance(lines, list):
        return []
    converted: list[str] = []
    for line in lines:
        if not isinstance(line, str):
            continue
        parts = line.split()
        if len(parts) == 4 and parts[0] != "id":
            parts[0] = _eq_label_to_display(parts[0])
            converted.append(" ".join(parts))
        else:
            converted.append(line)
    return converted


def _eq_label_to_display(label: str) -> str:
    """A, B, ..., AA 形式の equation label を eqN に変換する。"""

    if not label.isalpha() or not label.isupper():
        return label
    index = 0
    for char in label:
        index = index * 26 + (ord(char) - ord("A") + 1)
    return f"eq{index}"


def _build_direct_join_template_variables(result: SymbolicReducerSolveResult) -> dict[str, object]:
    """direct join trace 用の template 変数を作る。"""

    examples = list(result.examples)
    query = _require_query(result)
    join_candidates_by_operator = result.join_candidates_by_operator or {}
    symbol_names = _build_symbol_names(examples, query, [], set(OFFSET_DISPLAY_NAMES))
    reserved_operators = _ordered_operators(examples, query)
    seen_ops = reducer._ordered_example_operators(examples)
    direct_join_rule = _select_direct_join_trace_rule(join_candidates_by_operator.get(query.op, frozenset()))
    return {
        "trace_kind": "direct_join",
        "split_rows": _split_rows(examples, query),
        "reserved_operators": " ".join(reserved_operators),
        "normalization_blocks": _normalization_blocks(
            examples,
            query,
            symbol_names,
            set(reserved_operators),
        ),
        "symbol_rows": [{"raw": symbol, "name": name} for symbol, name in symbol_names.items()],
        "query_op": query.op,
        "seen_ops": " ".join(seen_ops) if seen_ops else "none",
        "direct_join_rule": direct_join_rule,
        "direct_join_rule_text": _direct_join_rule_text(direct_join_rule),
        "operator_scan_rows": _operator_scan_rows_for_join(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            include_decision=True,
        ),
        "query_lhs": query.lhs,
        "prediction": result.prediction or "",
    }


def _build_unseen_default_join_template_variables(result: SymbolicReducerSolveResult) -> dict[str, object]:
    """unseen default join trace 用の template 変数を作る。"""

    examples = list(result.examples)
    query = _require_query(result)
    symbol_names = _build_symbol_names(examples, query, [], set(OFFSET_DISPLAY_NAMES))
    reserved_operators = _ordered_operators(examples, query)
    seen_ops = reducer._ordered_example_operators(examples)
    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    return {
        "trace_kind": "unseen_default_join",
        "split_rows": _split_rows(examples, query),
        "reserved_operators": " ".join(reserved_operators),
        "normalization_blocks": _normalization_blocks(
            examples,
            query,
            symbol_names,
            set(reserved_operators),
        ),
        "symbol_rows": [{"raw": symbol, "name": name} for symbol, name in symbol_names.items()],
        "query_op": query.op,
        "seen_ops": " ".join(seen_ops) if seen_ops else "none",
        "operator_scan_rows": _operator_scan_rows_for_join(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            include_decision=True,
        ),
        "query_lhs": query.lhs,
        "prediction": result.prediction or "",
    }


def _select_direct_join_trace_rule(join_candidates: frozenset[str]) -> str:
    """direct join の trace に出す rule 名を選ぶ。"""

    if "join" in join_candidates:
        return "join"
    if "join_swap" in join_candidates:
        return "join_swap"
    raise ValueError("direct_join trace に必要な join 候補がありません")


def _direct_join_rule_text(direct_join_rule: str) -> str:
    """direct join の rule 説明行を返す。"""

    if direct_join_rule == "join":
        return "join: AB op CD -> ABCD"
    if direct_join_rule == "join_swap":
        return "join_swap: AB op CD -> CDAB"
    raise ValueError(f"未知の direct join rule です: {direct_join_rule}")


def _build_arithmetic_prefix_template_variables(result: SymbolicReducerSolveResult) -> dict[str, object]:
    """探索前 prefix trace 用の arithmetic 変数だけを作る。"""

    examples = list(result.examples)
    query = _require_query(result)
    scan_mapping = result.scan_mapping or {}
    selected_steps = list(result.selected_steps)
    initial_rule_by_operator = result.initial_rule_by_operator or {}
    rule_domain_by_operator = result.rule_domain_by_operator or {}
    rule_costs_by_operator = result.rule_costs_by_operator or {}
    symbol_names = _build_symbol_names(examples, query, selected_steps, set(OFFSET_DISPLAY_NAMES))
    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    reserved_operators = _ordered_operators(examples, query)
    initial_pivot_lines = _pivot_table_trace_lines(
        examples=examples,
        mapping_candidates=(scan_mapping,),
        symbol_names=symbol_names,
        rule_by_operator=initial_rule_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=result.initial_mode,
        rejected_rules_by_operator={},
        used_indices=set(),
    )
    initial_pivot_score_lines = _pivot_score_table_trace_lines(
        examples=examples,
        query=query,
        mapping_candidates=(scan_mapping,),
        symbol_names=symbol_names,
        rule_by_operator=initial_rule_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=result.initial_mode,
        rejected_rules_by_operator={},
        used_indices=set(),
    )
    query_fast_path = _query_fast_path_context(examples, query)
    query_fast_path_decision = _query_fast_path_decision(examples, query)
    query_fast_path_lines = _query_fast_path_lines_from_context(query_fast_path)
    return {
        "trace_kind": "arithmetic",
        "source_rows": _source_copy_rows(examples, query),
        "split_rows": _split_rows(examples, query),
        "operator_slot_rows": [{"id": _equation_label(eq), "op": eq.op} for eq in examples],
        "reserved_operators": " ".join(reserved_operators),
        "normalization_blocks": _normalization_blocks(
            examples,
            query,
            symbol_names,
            set(reserved_operators),
        ),
        "query_op": query.op,
        "seen_ops": " ".join(_ordered_example_operators(examples)),
        "query_fast_path_decision": query_fast_path_decision,
        "query_fast_path_lines": query_fast_path_lines,
        "query_fast_path": query_fast_path,
        "symbol_rows": [{"raw": symbol, "name": name} for symbol, name in symbol_names.items()],
        "normalized_rows": _normalized_equation_rows(examples, symbol_names),
        "query_row": {
            "id": _equation_label(query),
            "raw": query.lhs,
            "normalized": _rename_text(query.lhs, symbol_names),
        },
        "operator_scan_rows": _operator_scan_rows_for_join(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            include_decision=True,
        ),
        "rule_candidate_lines": _trim_section_lines(
            _rule_domain_trace_lines(
                examples=examples,
                query=query,
                join_candidates_by_operator=join_candidates_by_operator,
                initial_rule_by_operator=initial_rule_by_operator,
                initial_mode=result.initial_mode,
                rule_domain_by_operator=rule_domain_by_operator,
                rule_costs_by_operator=rule_costs_by_operator,
            )
        ),
        "search_state_rule_lines": _search_state_rule_trace_lines(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            initial_rule_by_operator=initial_rule_by_operator,
            initial_mode=result.initial_mode,
            rule_domain_by_operator=rule_domain_by_operator,
        ),
        "scan_rows": [
            {
                "check": check_name,
                "equation": _rename_expression_text(eq_text, symbol_names),
                "assignment": _rename_assignment(assignment, symbol_names),
            }
            for check_name, eq_text, assignment in result.scan_rows
        ],
        "deterministic_state": _format_single_state(scan_mapping, symbol_names),
        "initial_pivot_lines": initial_pivot_lines,
        "initial_pivot_score_lines": initial_pivot_score_lines,
        "pivot_rows": _pivot_rows_from_lines(initial_pivot_lines),
        "prediction": result.prediction or "",
    }


def _build_arithmetic_template_variables(
    result: SymbolicReducerSolveResult,
    *,
    compact_digit_tables: bool = False,
    visible_precheck_tables: bool = False,
) -> dict[str, object]:
    """arithmetic reducer trace 用の template 変数を作る。"""

    examples = list(result.examples)
    query = _require_query(result)
    scan_mapping = result.scan_mapping or {}
    final_mapping = result.final_mapping or {}
    selected_steps = list(result.selected_steps)
    initial_rule_by_operator = result.initial_rule_by_operator or {}
    rule_by_operator = result.rule_by_operator or {}
    rule_domain_by_operator = result.rule_domain_by_operator or {}
    rule_costs_by_operator = result.rule_costs_by_operator or {}
    symbol_names = _build_symbol_names(examples, query, selected_steps, set(OFFSET_DISPLAY_NAMES))
    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    reserved_operators = _ordered_operators(examples, query)
    normalization_blocks = _normalization_blocks(examples, query, symbol_names, set(reserved_operators))
    initial_pivot_lines = _pivot_table_trace_lines(
        examples=examples,
        mapping_candidates=(scan_mapping,),
        symbol_names=symbol_names,
        rule_by_operator=initial_rule_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=result.initial_mode,
        rejected_rules_by_operator={},
        used_indices=set(),
    )
    initial_pivot_score_lines = _pivot_score_table_trace_lines(
        examples=examples,
        query=query,
        mapping_candidates=(scan_mapping,),
        symbol_names=symbol_names,
        rule_by_operator=initial_rule_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=result.initial_mode,
        rejected_rules_by_operator={},
        used_indices=set(),
    )
    search_steps = _build_search_step_template_rows(
        examples=examples,
        query=query,
        scan_mapping=scan_mapping,
        selected_steps=selected_steps,
        symbol_names=symbol_names,
        initial_rule_by_operator=initial_rule_by_operator,
        initial_mode=result.initial_mode,
        rule_domain_by_operator=rule_domain_by_operator,
        rule_costs_by_operator=rule_costs_by_operator,
        compact_digit_tables=compact_digit_tables,
        visible_precheck_tables=visible_precheck_tables,
    )
    query_eval = _eval_arithmetic_query(query, final_mapping, rule_by_operator)
    query_decode_lines = list(_query_decode_intro_lines(query, symbol_names, rule_by_operator))
    completion_lines = _query_completion_trace_lines(
        result.search_log,
        final_mapping,
        symbol_names,
        query,
        rule_by_operator,
    )
    normalized_query = _normalize_arithmetic_equation(query, rule_by_operator)
    query_fast_path = _query_fast_path_context(examples, query)
    query_fast_path_decision = _query_fast_path_decision(examples, query)
    query_fast_path_lines = _query_fast_path_lines_from_context(query_fast_path)
    query_value_lines: list[str] = []
    query_answer_lines: list[str] = []
    if normalized_query is not None and query_eval.value_text is not None and query_eval.answer_digits is not None:
        left = _rename_text(normalized_query.left, symbol_names)
        right = _rename_text(normalized_query.right, symbol_names)
        query_value_lines = [
            f"{left}={_number_value(normalized_query.left, final_mapping)}",
            f"{right}={_number_value(normalized_query.right, final_mapping)}",
        ]
        query_answer_lines = [
            _format_query_calculation_line(normalized_query, query_eval, final_mapping, symbol_names, rule_by_operator),
            _format_answer_digits_line(normalized_query, query_eval),
            _format_answer_symbol_decode_line(query_eval, final_mapping, symbol_names),
        ]
    return {
        "trace_kind": "arithmetic",
        "source_rows": _source_copy_rows(examples, query),
        "split_rows": _split_rows(examples, query),
        "operator_slot_rows": [{"id": _equation_label(eq), "op": eq.op} for eq in examples],
        "reserved_operators": " ".join(reserved_operators),
        "normalization_blocks": normalization_blocks,
        "query_op": query.op,
        "seen_ops": " ".join(_ordered_example_operators(examples)),
        "query_fast_path_decision": query_fast_path_decision,
        "query_fast_path_lines": query_fast_path_lines,
        "query_fast_path": query_fast_path,
        "symbol_rows": [{"raw": symbol, "name": name} for symbol, name in symbol_names.items()],
        "normalized_rows": _normalized_equation_rows(examples, symbol_names),
        "query_row": {
            "id": _equation_label(query),
            "raw": query.lhs,
            "normalized": _rename_text(query.lhs, symbol_names),
        },
        "operator_scan_rows": _operator_scan_rows_for_join(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            include_decision=True,
        ),
        "rule_candidate_lines": _trim_section_lines(
            _rule_domain_trace_lines(
                examples=examples,
                query=query,
                join_candidates_by_operator=join_candidates_by_operator,
                initial_rule_by_operator=initial_rule_by_operator,
                initial_mode=result.initial_mode,
                rule_domain_by_operator=rule_domain_by_operator,
                rule_costs_by_operator=rule_costs_by_operator,
            )
        ),
        "search_state_rule_lines": _search_state_rule_trace_lines(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            initial_rule_by_operator=initial_rule_by_operator,
            initial_mode=result.initial_mode,
            rule_domain_by_operator=rule_domain_by_operator,
        ),
        "scan_rows": [
            {
                "check": check_name,
                "equation": _rename_expression_text(eq_text, symbol_names),
                "assignment": _rename_assignment(assignment, symbol_names),
            }
            for check_name, eq_text, assignment in result.scan_rows
        ],
        "deterministic_state": _format_single_state(scan_mapping, symbol_names),
        "initial_pivot_lines": initial_pivot_lines,
        "initial_pivot_score_lines": initial_pivot_score_lines,
        "pivot_rows": _pivot_rows_from_lines(initial_pivot_lines),
        "search_steps": search_steps,
        "query_decode_lines": query_decode_lines,
        "completion_lines": completion_lines,
        "query_value_lines": query_value_lines,
        "query_answer_lines": query_answer_lines,
        "prediction": result.prediction or "",
    }


def _operator_scan_rows_for_join(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
    include_decision: bool,
) -> list[dict[str, str]]:
    """join scan の行を template 用に作る。"""

    rows: list[dict[str, str]] = []
    for op in _ordered_operators(examples, query):
        group = [eq for eq in examples if eq.op == op]
        if not group:
            continue
        candidates = join_candidates_by_operator.get(op, frozenset())
        row = {
            "op": op,
            "join": "keep" if "join" in candidates else "drop",
            "join_swap": "keep" if "join_swap" in candidates else "drop",
        }
        if include_decision:
            rhs_edge = _operator_rhs_edge_summary(group)
            if candidates:
                join_text = "/".join(rule for rule in JOIN_RULE_ORDER if rule in candidates)
                row["decision"] = "sealed_join"
                row["join_check"] = join_text
                row["rhs_edge"] = rhs_edge
            else:
                row["decision"] = "non_join"
                row["join_check"] = "non_join"
                row["rhs_edge"] = rhs_edge
        rows.append(row)
    return rows


def _query_fast_path_context(examples: list[Eq], query: Eq) -> dict[str, object]:
    """query operator の fast path 表示用 context を返す。"""

    if query.op in _ordered_example_operators(examples):
        return {"seen": True, "candidate": None}
    return {"seen": False, "candidate": reducer._apply_join_rule(query, "join")}


def _query_fast_path_decision(examples: list[Eq], query: Eq) -> str:
    """既存 template 用の fast path 判定行を返す。"""

    if query.op in _ordered_example_operators(examples):
        return "query operator is seen; continue"
    return "query operator is unseen but +-*; continue"


def _query_fast_path_lines_from_context(context: dict[str, object]) -> list[str]:
    """古い template 互換用に fast path context を行へ変換する。"""

    if context["seen"]:
        return ["query operator is seen; continue"]
    candidate = str(context["candidate"])
    return [
        "query operator is unseen; try default_join",
        "default_join: AB op CD -> ABCD",
        f"candidate \\boxed{{{candidate}}}",
        "continue search",
    ]


def _operator_rhs_edge_summary(group: list[Eq]) -> str:
    """operator group の RHS edge 種別を短くまとめる。"""

    edges: list[str] = []
    for eq in group:
        edge = _rhs_view(eq).edge
        if edge not in edges:
            edges.append(edge)
    return "/".join(edges) if edges else "none"


def _source_copy_rows(examples: list[Eq], query: Eq) -> list[dict[str, object]]:
    """source copy section 用の raw equation 行を返す。"""

    rows: list[dict[str, object]] = []
    for eq in examples:
        rows.append({"id": _equation_label(eq), "text": f"{eq.lhs} = {eq.rhs}", "is_query": False})
    rows.append({"id": _equation_label(query), "text": f"{query.lhs} = ?", "is_query": True})
    return rows


def _split_rows(examples: list[Eq], query: Eq) -> list[dict[str, object]]:
    """記号をスペース区切りにした slot 行を返す。"""

    rows = [_split_row(eq, is_query=False) for eq in examples]
    rows.append(_split_row(query, is_query=True))
    return rows


def _split_row(eq: Eq, *, is_query: bool) -> dict[str, object]:
    """1 equation を left / op / right / output の slot に分ける。"""

    split_text = _spaced_text(eq.lhs) if is_query else f"{_spaced_text(eq.lhs)} = {_spaced_text(eq.rhs)}"
    return {
        "id": _equation_label(eq),
        "is_query": is_query,
        "split": split_text,
        "left": _spaced_text(eq.a + eq.b),
        "op": eq.op,
        "right": _spaced_text(eq.c + eq.d),
        "output": None if is_query else _spaced_text(eq.rhs),
    }


def _normalization_blocks(
    examples: list[Eq],
    query: Eq,
    symbol_names: dict[str, str],
    reserved_operators: set[str],
) -> list[dict[str, object]]:
    """row ごとに map 更新と正規化を見せるための block を作る。"""

    seen_symbols: set[str] = set()
    blocks = [
        _normalization_block(eq, symbol_names, reserved_operators, seen_symbols, is_query=False) for eq in examples
    ]
    blocks.append(_normalization_block(query, symbol_names, reserved_operators, seen_symbols, is_query=True))
    return blocks


def _normalization_signature_blocks(
    examples: list[Eq],
    query: Eq,
    symbol_names: dict[str, str],
) -> list[dict[str, str]]:
    """section 1 に出す normalized digit slot と signature を返す。"""

    blocks = [_normalization_signature_block(eq, symbol_names, is_query=False) for eq in examples]
    blocks.append(_normalization_signature_block(query, symbol_names, is_query=True))
    return blocks


def _normalization_signature_block(
    eq: Eq,
    symbol_names: dict[str, str],
    *,
    is_query: bool,
) -> dict[str, str]:
    """1 equation の digit slot signature 表示要素を作る。"""

    if is_query:
        return {"slots": "", "signature": ""}
    slots = _rename_text(f"{eq.a}{eq.b}{eq.c}{eq.d}{eq.rhs}", symbol_names)
    return {"slots": slots, "signature": _signature_text(slots)}


def _signature_text(text: str) -> str:
    """文字列の同一文字パターンを A, B, ... の signature に変換する。"""

    mapping: dict[str, str] = {}
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    output: list[str] = []
    for char in text:
        if char not in mapping:
            index = len(mapping)
            mapping[char] = labels[index] if index < len(labels) else f"N{index}"
        output.append(mapping[char])
    return "".join(output)


def _normalization_block(
    eq: Eq,
    symbol_names: dict[str, str],
    reserved_operators: set[str],
    seen_symbols: set[str],
    *,
    is_query: bool,
) -> dict[str, object]:
    """1 equation の raw slot から normalized row までの表示要素を作る。"""

    left = _normalize_slot_part(eq.a + eq.b, symbol_names, reserved_operators, seen_symbols)
    op = _normalize_slot_part(eq.op, symbol_names, reserved_operators, seen_symbols)
    right = _normalize_slot_part(eq.c + eq.d, symbol_names, reserved_operators, seen_symbols)
    output = None if is_query else _normalize_slot_part(eq.rhs, symbol_names, reserved_operators, seen_symbols)
    join_candidates = frozenset() if is_query else _join_rule_names(eq)
    rhs_view = _rhs_view(eq)
    row_text = _rename_text(eq.lhs, symbol_names)
    if not is_query:
        row_text = f"{row_text}={_rename_text(eq.rhs, symbol_names)}"
    return {
        "id": _equation_label(eq),
        "is_query": is_query,
        "left": left,
        "op": op,
        "right": right,
        "output": output,
        "row": row_text,
        "join": "keep" if "join" in join_candidates else "drop",
        "join_swap": "keep" if "join_swap" in join_candidates else "drop",
        "rhs_edge": rhs_view.edge,
        "rhs_mag_len": len(rhs_view.magnitude),
        "current_digit_map": [{"raw": raw, "name": name} for raw, name in symbol_names.items() if raw in seen_symbols],
    }


def _normalize_slot_part(
    text: str,
    symbol_names: dict[str, str],
    reserved_operators: set[str],
    seen_symbols: set[str],
) -> dict[str, object]:
    """slot 内の各 raw 記号を 1 つずつ map に通す。"""

    normalized_symbols: list[str] = []
    steps: list[dict[str, str]] = []
    for symbol in text:
        if symbol in reserved_operators:
            normalized_symbols.append(symbol)
            steps.append({"raw": symbol, "status": "reserved operator"})
            continue
        normalized = symbol_names[symbol]
        normalized_symbols.append(normalized)
        if symbol in seen_symbols:
            status = f"already {normalized}"
        else:
            status = f"new {normalized}"
            seen_symbols.add(symbol)
        steps.append({"raw": symbol, "status": status})
    return {
        "raw": _spaced_text(text),
        "normalized": " ".join(normalized_symbols),
        "steps": steps,
    }


def _spaced_text(text: str) -> str:
    """隣接記号を 1 文字ずつ分けて表示する。"""

    return " ".join(text)


def _pivot_rows_from_lines(lines: list[str]) -> list[dict[str, str]]:
    """pivot table の line 表現を縦持ち template 用に変換する。"""

    rows: list[dict[str, str]] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 4 or parts[0] == "id":
            continue
        rows.append(
            {
                "id": parts[0],
                "pivot_unknown": parts[1],
                "active": parts[2],
                "cost": parts[3],
            }
        )
    return rows


def _normalized_equation_rows(examples: list[Eq], symbol_names: dict[str, str]) -> list[dict[str, object]]:
    """Normalize section の equation 行を template 用に作る。"""

    rows: list[dict[str, object]] = []
    for eq in examples:
        rhs_view = _rhs_view(eq)
        rows.append(
            {
                "id": _equation_label(eq),
                "raw": eq.lhs,
                "rhs": eq.rhs,
                "normalized": _rename_text(eq.lhs, symbol_names),
                "normalized_rhs": _rename_text(eq.rhs, symbol_names),
                "rhs_edge": rhs_view.edge,
                "rhs_mag_len": len(rhs_view.magnitude),
            }
        )
    return rows


def _build_search_step_template_rows(
    *,
    examples: list[Eq],
    query: Eq,
    scan_mapping: dict[str, int],
    selected_steps: list[SelectedStep],
    symbol_names: dict[str, str],
    initial_rule_by_operator: dict[str, str],
    initial_mode: str | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    compact_digit_tables: bool = False,
    visible_precheck_tables: bool = False,
) -> list[dict[str, object]]:
    """search step の表示部品を template 用に作る。"""

    rows: list[dict[str, object]] = []
    trace_rule_by_operator = dict(initial_rule_by_operator)
    trace_mode = initial_mode
    trace_rejections: dict[str, dict[str, str]] = {}
    trace_used_indices: set[int] = set()
    shown_precheck_keys: set[tuple[str, str, int]] = set()
    trace_mapping_candidates: tuple[dict[str, int], ...] = (scan_mapping,)
    search_step_index = 0
    for step in selected_steps:
        selection_lines = _step_selection_trace_lines(
            step=step,
            examples=examples,
            query=query,
            mapping_candidates=trace_mapping_candidates,
            symbol_names=symbol_names,
            rule_by_operator=trace_rule_by_operator,
            selected_mode=trace_mode,
            rejected_rules_by_operator=trace_rejections,
            used_indices=trace_used_indices,
            rule_domain_by_operator=rule_domain_by_operator,
            rule_costs_by_operator=rule_costs_by_operator,
            initial_rule_by_operator=initial_rule_by_operator,
        )
        pivot_lines, _ = _split_step_selection_lines(selection_lines)
        for attempt in step.rule_attempts:
            search_step_index += 1
            step_rule_by_operator = dict(trace_rule_by_operator)
            step_rule_by_operator[attempt.operator] = attempt.rule_name
            offset_name_by_key = _offset_name_by_key_for_rules(step_rule_by_operator)
            rule_lines = _rule_attempt_selection_lines(
                attempt=attempt,
                rule_by_operator=trace_rule_by_operator,
                selected_mode=trace_mode,
                rejected_rules_by_operator=trace_rejections,
                rule_domain_by_operator=rule_domain_by_operator,
                rule_costs_by_operator=rule_costs_by_operator,
                initial_rule_by_operator=initial_rule_by_operator,
            )
            body_lines = _build_rule_attempt_step_lines(
                step_index=search_step_index,
                step=step,
                attempt=attempt,
                examples=examples,
                symbol_names=symbol_names,
                pivot_lines=pivot_lines,
                rule_lines=rule_lines,
                shown_precheck_keys=shown_precheck_keys,
                offset_name_by_key=offset_name_by_key,
                compact_digit_tables=compact_digit_tables,
                visible_precheck_tables=visible_precheck_tables,
            )
            body_lines = _strip_generated_step_heading(body_lines)
            body_core_lines = _strip_step_status_block(body_lines)
            post_lines: list[str] = []
            pivot_score_lines_after: list[str] = []
            state_context = None
            mode_after = None
            rule_group_rows: list[dict[str, str]] = []
            if attempt.status != "keep":
                trace_rejections = _with_rejected_rule(
                    trace_rejections,
                    attempt.operator,
                    attempt.rule_name,
                    attempt.status,
                )
            else:
                normalized = attempt.normalized or step.normalized
                result = attempt.result or step.result
                trace_rule_by_operator[normalized.eq.op] = normalized.rule_name
                trace_mode = attempt.mode_after
                trace_used_indices.add(normalized.eq.index)
                trace_mapping_candidates = result.candidates
                mode_after = _format_mode(attempt.mode_after)
                state_context = _state_template_context(result.candidates, symbol_names, offset_name_by_key)
                rule_group_rows = _rule_group_state_rows(
                    examples=examples,
                    query=query,
                    rule_by_operator=trace_rule_by_operator,
                    selected_mode=trace_mode,
                    rule_domain_by_operator=rule_domain_by_operator,
                    rejected_rules_by_operator=trace_rejections,
                    rule_costs_by_operator=rule_costs_by_operator,
                )
                pivot_score_lines_after = [
                    "",
                    f"Pivot after step {search_step_index}",
                    *_pivot_score_table_trace_lines(
                        examples=examples,
                        query=query,
                        mapping_candidates=trace_mapping_candidates,
                        symbol_names=symbol_names,
                        rule_by_operator=trace_rule_by_operator,
                        rule_domain_by_operator=rule_domain_by_operator,
                        selected_mode=trace_mode,
                        rejected_rules_by_operator=trace_rejections,
                        used_indices=trace_used_indices,
                    ),
                ]
            rows.append(
                {
                    "index": search_step_index,
                    "equation_id": _equation_label((attempt.normalized or step.normalized).eq),
                    "rule_name": attempt.rule_name,
                    "body_lines": body_lines,
                    "body_core_lines": body_core_lines,
                    "post_lines": post_lines,
                    "status": attempt.status,
                    "mode_after": mode_after,
                    "state": state_context,
                    "rule_groups": rule_group_rows,
                    "pivot_score_lines_after": pivot_score_lines_after,
                }
            )
    return rows


def _strip_generated_step_heading(lines: list[str]) -> list[str]:
    """Python 側で作った Step 見出しを Jinja2 側の見出しに置き換える。"""

    if len(lines) >= 2 and lines[0] == "" and lines[1].startswith("Step"):
        return lines[2:]
    if lines and lines[0].startswith("Step"):
        return lines[1:]
    return lines


def _strip_step_status_block(lines: list[str]) -> list[str]:
    """search-state template が描画する step status/state 部分を除く。"""

    try:
        index = lines.index("Step status")
    except ValueError:
        return lines
    return lines[:index]


def _rule_group_state_rows(
    *,
    examples: list[Eq],
    query: Eq,
    rule_by_operator: dict[str, str],
    selected_mode: str | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rejected_rules_by_operator: dict[str, dict[str, str]],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
) -> list[dict[str, str]]:
    """現在 state で選択済み/残りの rule group を operator ごとに返す。"""

    rows: list[dict[str, str]] = []
    for op in _ordered_operators(examples, query):
        if op not in rule_domain_by_operator and op not in rule_by_operator:
            continue
        selected = "none"
        remaining = "none"
        selected_rule = rule_by_operator.get(op)
        if selected_rule is not None:
            selected = _rule_constraint_group(selected_rule)
        else:
            active_rules = _active_supported_rules_for_operator(
                op,
                rule_domain_by_operator,
                selected_mode,
                rule_by_operator=rule_by_operator,
                rejected_rules_by_operator=rejected_rules_by_operator,
            )
            remaining_groups = _active_constraint_groups_in_cost_order(
                active_rules,
                rule_costs_by_operator.get(op, ()),
            )
            if remaining_groups:
                remaining = "/".join(remaining_groups)
        rows.append({"op": op, "selected": selected, "remaining": remaining})
    return rows


def _active_constraint_groups_in_cost_order(
    active_rules: tuple[str, ...],
    rule_costs: tuple[RuleCost, ...],
) -> list[str]:
    """active rule を cost 順に constraint group へ落とす。"""

    active_set = set(active_rules)
    ordered_rules = [cost.rule_name for cost in rule_costs if cost.rule_name in active_set]
    ordered_rules.extend(rule_name for rule_name in active_rules if rule_name not in ordered_rules)
    groups: list[str] = []
    for rule_name in ordered_rules:
        group = _rule_constraint_group(rule_name)
        if group not in groups:
            groups.append(group)
    return groups


def _trim_section_lines(lines: list[str]) -> list[str]:
    """template が section 間の空行を持つため、先頭空行だけ削る。"""

    while lines and lines[0] == "":
        lines = lines[1:]
    return lines


def _require_query(result: SymbolicReducerSolveResult) -> reducer.Eq:
    """trace に必要な query が欠けていれば落とす。"""

    if result.query is None:
        raise ValueError("symbolic reducer trace に query がありません。")
    return result.query


def _query_completion_trace_lines(
    search_log: tuple[SearchLogEntry, ...],
    final_mapping: dict[str, int],
    symbol_names: dict[str, str],
    query: Eq,
    rule_by_operator: dict[str, str],
) -> list[str]:
    """query decode 前に使った all-different completion を trace 行にする。"""

    completion = _last_completion_before_query_success(search_log)
    if completion is None or not completion.detail:
        return []
    raw_symbols = _symbols_from_completion_detail(completion.detail)
    if completion.event == "query_operand_completion":
        operand_lines = _query_operand_completion_attempt_lines(
            raw_symbols,
            final_mapping,
            symbol_names,
            query,
            rule_by_operator,
        )
        if operand_lines:
            return operand_lines
    assignment_lines = []
    for raw_symbol in raw_symbols:
        if raw_symbol not in final_mapping:
            continue
        assignment_lines.append(
            f"remaining {_rename_assignment(f'{raw_symbol}={final_mapping[raw_symbol]}', symbol_names)}"
        )
    if not assignment_lines:
        return []
    return ["all-different completion", "one symbol and one digit remain", *assignment_lines, ""]


def _query_operand_completion_attempt_lines(
    raw_symbols: list[str],
    final_mapping: dict[str, int],
    symbol_names: dict[str, str],
    query: Eq,
    rule_by_operator: dict[str, str],
) -> list[str]:
    """query operand completion の visible trial 行を作る。"""

    if not raw_symbols:
        return []
    before_mapping = {symbol: value for symbol, value in final_mapping.items() if symbol not in raw_symbols}
    candidates = _query_operand_completion_candidates(query, before_mapping, rule_by_operator)
    if not candidates:
        return []

    header_symbols = [_rename_text(symbol, symbol_names) for symbol in raw_symbols]
    available_digits = " ".join(str(digit) for digit in _available_digits(before_mapping))
    offset_name_by_key = _offset_name_by_key_for_rules(rule_by_operator)
    lines = [
        "query operand completion",
        "try unused digits for missing query operands",
        "base row",
        _format_single_state(before_mapping, symbol_names, offset_name_by_key),
        f"missing {' '.join(header_symbols)}",
        f"available {available_digits}",
        f"{' '.join(header_symbols)} output result",
    ]
    for candidate in candidates:
        values = [str(candidate.get(symbol, "NA")) for symbol in raw_symbols]
        evaluation = _eval_arithmetic_query(query, candidate, rule_by_operator)
        output = evaluation.prediction if evaluation.prediction is not None else "N"
        is_final = all(candidate.get(symbol) == final_mapping.get(symbol) for symbol in raw_symbols)
        result = "keep" if is_final else "no_decode"
        lines.append(f"{' '.join(values)} {output} {result}")
    lines.append("")
    return lines


def _last_completion_before_query_success(search_log: tuple[SearchLogEntry, ...]) -> SearchLogEntry | None:
    """成功した query_unique に直接つながった completion event を返す。"""

    latest: SearchLogEntry | None = None
    for entry in search_log:
        if entry.event in {"all_different_completion", "query_operand_completion"}:
            latest = entry
            continue
        if entry.event in {"query_unique", "first_decode_used"}:
            return latest
        latest = None
    return None


def _symbols_from_completion_detail(detail: str) -> list[str]:
    """SearchLogEntry.detail の assignments=... から symbol だけ取り出す。"""

    if not detail.startswith("assignments="):
        return []
    symbols: list[str] = []
    for part in detail.removeprefix("assignments=").split(","):
        if "=" not in part:
            continue
        symbol = part.split("=", 1)[0]
        if symbol and symbol not in symbols:
            symbols.append(symbol)
    return symbols


def _build_trace_lines(
    *,
    examples: list[Eq],
    query: Eq,
    scan_mapping: dict[str, int],
    final_mapping: dict[str, int],
    scan_rows: list[tuple[str, str, str]],
    selected_steps: list[SelectedStep],
    prediction: str,
    rule_by_operator: dict[str, str] | None = None,
    initial_rule_by_operator: dict[str, str] | None = None,
    initial_mode: str | None = None,
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None = None,
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]] | None = None,
    backtrack_events: tuple[SearchEvent, ...] = (),
) -> list[str]:
    """symbolic reducer の trace 行を構築する。"""

    symbol_names = _build_symbol_names(examples, query, selected_steps)
    query_fast_path_decision = (
        "query operator is seen; continue"
        if query.op in _ordered_example_operators(examples)
        else "query operator is unseen but +-*; continue"
    )
    lines: list[str] = [
        "1 Query fast path",
        f"query_op={query.op}",
        f"seen_ops={' '.join(_ordered_example_operators(examples))}",
        query_fast_path_decision,
        "",
        "2 Normalize",
        "symbol normalized",
    ]
    for symbol, name in symbol_names.items():
        lines.append(f"{symbol} {name}")
    lines.extend(["", "id raw normalized rhs_edge rhs_mag_len"])
    for eq in examples:
        rhs_view = _rhs_view(eq)
        lines.append(
            f"{_equation_label(eq)} {eq.lhs}={eq.rhs} "
            f"{_rename_text(eq.lhs, symbol_names)}={_rename_text(eq.rhs, symbol_names)} "
            f"{rhs_view.edge} {len(rhs_view.magnitude)}"
        )
    lines.append(f"{_equation_label(query)} query {query.lhs} {_rename_text(query.lhs, symbol_names)}")
    lines.extend(
        [
            "",
            "3 Operator scan",
            "op join join_swap decision",
        ]
    )
    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    for op in _ordered_operators(examples, query):
        group = [eq for eq in examples if eq.op == op]
        if not group:
            continue
        candidates = join_candidates_by_operator.get(op, frozenset())
        join_status = "keep" if "join" in candidates else "drop"
        join_swap_status = "keep" if "join_swap" in candidates else "drop"
        decision = "sealed_join" if candidates else "non_join"
        lines.append(f"{op} {join_status} {join_swap_status} {decision}")
    lines.extend(
        _rule_domain_trace_lines(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
            initial_rule_by_operator=initial_rule_by_operator or {},
            initial_mode=initial_mode,
            rule_domain_by_operator=rule_domain_by_operator or {},
            rule_costs_by_operator=rule_costs_by_operator or {},
        )
    )
    lines.extend(["", "5 Deterministic scan", "", "check eq assignment"])
    for check_name, eq_text, assignment in scan_rows:
        lines.append(
            f"{check_name} {_rename_expression_text(eq_text, symbol_names)} {_rename_assignment(assignment, symbol_names)}"
        )
    lines.extend(
        [
            "",
            "State after deterministic scan",
            f"{_format_single_state(scan_mapping, symbol_names)}",
            "",
            "6 Pivot selection",
            "pivot_unknown = full_unknown + 0.1*varying",
            "pivot_cost = 30*pivot_unknown + active",
            *_pivot_table_trace_lines(
                examples=examples,
                mapping_candidates=(scan_mapping,),
                symbol_names=symbol_names,
                rule_by_operator=initial_rule_by_operator or {},
                rule_domain_by_operator=rule_domain_by_operator or {},
                selected_mode=initial_mode,
                rejected_rules_by_operator={},
                used_indices=set(),
            ),
        ]
    )
    lines.extend(["", "7 Search"])
    trace_rule_by_operator = dict(initial_rule_by_operator or {})
    trace_mode = initial_mode
    trace_rejections: dict[str, dict[str, str]] = {}
    trace_used_indices: set[int] = set()
    shown_precheck_keys: set[tuple[str, str, int]] = set()
    trace_mapping_candidates: tuple[dict[str, int], ...] = (scan_mapping,)
    search_step_index = 0
    for step in selected_steps:
        selection_lines = _step_selection_trace_lines(
            step=step,
            examples=examples,
            query=query,
            mapping_candidates=trace_mapping_candidates,
            symbol_names=symbol_names,
            rule_by_operator=trace_rule_by_operator,
            selected_mode=trace_mode,
            rejected_rules_by_operator=trace_rejections,
            used_indices=trace_used_indices,
            rule_domain_by_operator=rule_domain_by_operator or {},
            rule_costs_by_operator=rule_costs_by_operator or {},
            initial_rule_by_operator=initial_rule_by_operator or {},
        )
        pivot_lines, _ = _split_step_selection_lines(selection_lines)
        for attempt in step.rule_attempts:
            search_step_index += 1
            rule_lines = _rule_attempt_selection_lines(
                attempt=attempt,
                rule_by_operator=trace_rule_by_operator,
                selected_mode=trace_mode,
                rejected_rules_by_operator=trace_rejections,
                rule_domain_by_operator=rule_domain_by_operator or {},
                rule_costs_by_operator=rule_costs_by_operator or {},
                initial_rule_by_operator=initial_rule_by_operator or {},
            )
            lines.extend(
                _build_rule_attempt_step_lines(
                    step_index=search_step_index,
                    step=step,
                    attempt=attempt,
                    examples=examples,
                    symbol_names=symbol_names,
                    pivot_lines=pivot_lines,
                    rule_lines=rule_lines,
                    shown_precheck_keys=shown_precheck_keys,
                )
            )
            if attempt.status != "keep":
                trace_rejections = _with_rejected_rule(
                    trace_rejections,
                    attempt.operator,
                    attempt.rule_name,
                    attempt.status,
                )
                continue
            normalized = attempt.normalized or step.normalized
            result = attempt.result or step.result
            trace_rule_by_operator[normalized.eq.op] = normalized.rule_name
            trace_mode = attempt.mode_after
            trace_used_indices.add(normalized.eq.index)
            trace_mapping_candidates = result.candidates
    query_eval = _eval_arithmetic_query(query, final_mapping, rule_by_operator)
    lines.extend(["", "8 Query decode", *_query_decode_intro_lines(query, symbol_names, rule_by_operator), ""])
    normalized_query = _normalize_arithmetic_equation(query, rule_by_operator)
    if normalized_query is not None and query_eval.value_text is not None and query_eval.answer_digits is not None:
        left = _rename_text(normalized_query.left, symbol_names)
        right = _rename_text(normalized_query.right, symbol_names)
        lines.extend(
            [
                f"{left}={_number_value(normalized_query.left, final_mapping)}",
                f"{right}={_number_value(normalized_query.right, final_mapping)}",
                "",
                _format_query_calculation_line(
                    normalized_query,
                    query_eval,
                    final_mapping,
                    symbol_names,
                    rule_by_operator,
                ),
                _format_answer_digits_line(normalized_query, query_eval),
                _format_answer_symbol_decode_line(query_eval, final_mapping, symbol_names),
            ]
        )
    lines.extend(["", "I will now return the answer in \\boxed{}", f"\\boxed{{{prediction}}}"])
    return lines


def _build_join_prediction_trace_lines(
    *,
    examples: list[Eq],
    query: Eq,
    prediction: str,
    join_candidates_by_operator: dict[str, frozenset[str]],
) -> list[str]:
    """join 直接予測の trace 行を返す。"""

    seen_ops = reducer._ordered_example_operators(examples)
    direct_join_rule = _select_direct_join_trace_rule(join_candidates_by_operator.get(query.op, frozenset()))
    return [
        "1 Query fast path",
        f"query_op={query.op}",
        f"seen_ops={' '.join(seen_ops) if seen_ops else 'none'}",
        f"query operator is seen; use {direct_join_rule}",
        _direct_join_rule_text(direct_join_rule),
        "I will now return the answer in \\boxed{}",
        f"\\boxed{{{prediction}}}",
    ]


def _rule_domain_trace_lines(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
    initial_rule_by_operator: dict[str, str],
    initial_mode: str | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
) -> list[str]:
    """family と rule cost の trace 行を返す。"""

    examples_by_operator = _examples_by_operator(examples)
    lines = ["", "4 Rule candidates before search", "Family restrictions", "op family evidence"]
    for op in _ordered_operators(examples, query):
        if join_candidates_by_operator.get(op, frozenset()):
            join_text = "/".join(rule for rule in JOIN_RULE_ORDER if rule in join_candidates_by_operator[op])
            lines.append(f"{op} sealed_join {join_text}")
            continue
        group = examples_by_operator.get(op, [])
        if not group:
            continue
        edge = _operator_edge_text(group)
        lines.append(f"{op} {_operator_family(op, group)} {edge}")

    lines.extend(
        [
            "",
            "Active rule cost table",
            "rule_cost = stat_cost + len_cost + surface_cost",
            "op rule group stat_cost len_cost surface_cost cost",
        ]
    )
    unsupported_rows: list[tuple[str, int]] = []
    for op in _ordered_operators(examples, query):
        costs = rule_costs_by_operator.get(op)
        if not costs:
            continue
        active_rules = set(
            _active_supported_rules_for_operator(
                op,
                rule_domain_by_operator,
                initial_mode,
                rule_by_operator=initial_rule_by_operator,
                rejected_rules_by_operator={},
            )
        )
        unsupported_count = sum(1 for cost in costs if cost.rule_name not in SUPPORTED_ARITHMETIC_RULES)
        if unsupported_count:
            unsupported_rows.append((op, unsupported_count))
        for cost in costs:
            if cost.rule_name not in active_rules:
                continue
            lines.append(
                f"{op} {cost.rule_name} {cost.group} {cost.stat_cost} {cost.len_cost} {cost.surface_cost} {cost.total}"
            )
    if unsupported_rows:
        lines.extend(["", "Unsupported rules omitted", "op count"])
        for op, count in unsupported_rows:
            lines.append(f"{op} {count}")
    return lines


def _search_state_rule_trace_lines(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
    initial_rule_by_operator: dict[str, str],
    initial_mode: str | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
) -> list[str]:
    """search_state template 用に full rule cost と operator 別 order を返す。"""

    del join_candidates_by_operator
    examples_by_operator = _examples_by_operator(examples)
    lines = ["3 Rule candidates before search"]

    fixed_order = _supported_rule_cost_order()
    rule_id_by_name = _rule_id_by_name(fixed_order)
    full_costs_by_operator = _full_supported_rule_costs_by_operator(
        examples=examples,
        query=query,
        rule_domain_by_operator=rule_domain_by_operator,
        fixed_order=fixed_order,
    )
    lines.extend(
        [
            "",
            "Rule cost table",
        ]
    )
    for op in _ordered_operators(examples, query):
        costs = full_costs_by_operator.get(op)
        if not costs:
            continue
        group = examples_by_operator.get(op, [])
        active_rules = set(
            _active_supported_rules_for_operator(
                op,
                rule_domain_by_operator,
                initial_mode,
                rule_by_operator=initial_rule_by_operator,
                rejected_rules_by_operator={},
            )
        )
        lines.extend(["", f"{op} {_operator_prior_trace_text(op)}", "id rule group len op_prior stat cost active"])
        for cost in costs:
            rule_id = rule_id_by_name[cost.rule_name]
            if not _rule_allowed_by_rhs_lengths(cost.rule_name, group):
                lines.append(f"{rule_id} {cost.rule_name} {cost.group} reject none none none no")
                continue
            active = "yes" if cost.rule_name in active_rules else "no"
            lines.append(
                f"{rule_id} {cost.rule_name} {cost.group} ok {cost.surface_cost} {cost.stat_cost} {cost.total} {active}"
            )

    lines.extend(["", "Rule cost order by operator"])
    for op in _ordered_operators(examples, query):
        costs = full_costs_by_operator.get(op)
        if not costs:
            continue
        group = examples_by_operator.get(op, [])
        active_rules = set(
            _active_supported_rules_for_operator(
                op,
                rule_domain_by_operator,
                initial_mode,
                rule_by_operator=initial_rule_by_operator,
                rejected_rules_by_operator={},
            )
        )
        ordered_costs = sorted(
            [
                cost
                for cost in costs
                if cost.rule_name in active_rules and _rule_allowed_by_rhs_lengths(cost.rule_name, group)
            ],
            key=_rule_cost_sort_key,
        )
        lines.append(f"{op} {' '.join(rule_id_by_name[cost.rule_name] for cost in ordered_costs)}")
    return lines


def _supported_rule_cost_order() -> tuple[str, ...]:
    """full rule cost table に出す supported rule の固定順を返す。"""

    order = (
        RULE_ADD,
        RULE_FLIP_ADD,
        RULE_MUL,
        RULE_FLIP_MUL,
        RULE_SUB,
        SUB_RULE_PREFIX,
        SUB_RULE_SUFFIX,
        RULE_ABSDIFF,
        RULE_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF,
        RULE_FLIP_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF_SUFFIX,
        RULE_MAXMODMIN,
        RULE_FLIP_MAXMODMIN,
    )
    return tuple(rule_name for rule_name in order if rule_name in SUPPORTED_ARITHMETIC_RULES)


def _rule_id_by_name(rule_names: tuple[str, ...]) -> dict[str, str]:
    """固定順に対応する短い rule id を返す。"""

    return {rule_name: str(index) for index, rule_name in enumerate(rule_names, start=1)}


def _operator_prior_trace_text(op: str) -> str:
    """operator 表面 prior の説明を 1 行にする。"""

    if op == "+":
        return "op_prior favors add"
    if op == "*":
        return "op_prior favors mul"
    if op == "-":
        return "op_prior favors sub/marked_sub"
    return "op_prior none"


def _full_supported_rule_costs_by_operator(
    *,
    examples: list[Eq],
    query: Eq,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    fixed_order: tuple[str, ...],
) -> dict[str, tuple[RuleCost, ...]]:
    """operator ごとに supported 14 rule 全部の cost を固定順で返す。"""

    examples_by_operator = _examples_by_operator(examples)
    costs_by_operator: dict[str, tuple[RuleCost, ...]] = {}
    for op in _ordered_operators(examples, query):
        if op not in rule_domain_by_operator:
            continue
        stat_counts = {rule_name: _numeric_stat_count(rule_name, op) for rule_name in fixed_order}
        max_count = max(stat_counts.values()) if stat_counts else 0
        costs_by_operator[op] = tuple(
            RuleCost(
                rule_name=rule_name,
                group=_rule_group(rule_name),
                stat_count=stat_counts[rule_name],
                stat_cost=_stat_cost(stat_counts[rule_name], max_count),
                len_cost=_len_cost(rule_name, examples_by_operator.get(op, [])),
                surface_cost=_surface_cost(op, rule_name),
            )
            for rule_name in fixed_order
        )
    return costs_by_operator


def _rule_cost_sort_key(cost: RuleCost) -> tuple[int, int, int, int, int]:
    """rule cost の優先順位 key を返す。"""

    return (
        cost.total,
        cost.surface_cost,
        cost.stat_cost,
        cost.len_cost,
        _numeric_priority_rank(cost.rule_name),
    )


def _operator_edge_text(group: list[Eq]) -> str:
    """operator group の RHS edge 情報を 1 行にまとめる。"""

    edges = [view.edge for eq in group if (view := _rhs_view(eq)).edge != "none"]
    if not edges:
        return "rhs_op_edge=none"
    return f"rhs_op_edge={edges[0]}"


def _normalized_equation_rule_lines(arithmetic_mode: str) -> tuple[str, str, str]:
    """mode に応じた正規化説明行を返す。"""

    if arithmetic_mode == MODE_NORMAL:
        return (
            "AB*CD=R becomes AB*CD=R",
            "AB+CD=R becomes AB+CD=R",
            "AB-CD=R becomes AB-CD=R",
        )
    return (
        "AB*CD=R becomes BA*DC=reverse(R)",
        "AB+CD=R becomes BA+DC=reverse(R)",
        "AB-CD=R becomes BA-DC=reverse(R)",
    )


def _format_answer_digits_line(normalized_query: NormalizedEq, query_eval: QueryEvaluation) -> str:
    """query の answer digit 変換を trace 用に返す。"""

    if _rule_outputs_reversed(normalized_query.rule_name):
        return f"output = reverse({query_eval.value_text}) = {query_eval.answer_digits}"
    return f"output = {query_eval.value_text}"


def _format_query_calculation_line(
    normalized_query: NormalizedEq,
    query_eval: QueryEvaluation,
    mapping: dict[str, int],
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str] | None,
) -> str:
    """query の数値計算を途中式つきで trace 用に返す。"""

    left = _rename_text(normalized_query.left, symbol_names)
    right = _rename_text(normalized_query.right, symbol_names)
    left_value = _number_value(normalized_query.left, mapping)
    right_value = _number_value(normalized_query.right, mapping)
    if left_value is None or right_value is None:
        return "query calculation unavailable"
    if _is_maxmodmin_rule(normalized_query.rule_name):
        larger = max(left_value, right_value)
        smaller = min(left_value, right_value)
        return (
            f"max({left},{right})%min({left},{right}) = "
            f"{larger}%{smaller} = {query_eval.value_text}"
        )
    if _is_absdiff_rule(normalized_query.rule_name):
        return f"|{left}-{right}| = |{left_value}-{right_value}| = {query_eval.value_text}"
    if normalized_query.op == "-":
        signed_value = left_value - right_value
        if str(signed_value) == query_eval.value_text:
            return f"{left}-{right} = {left_value}-{right_value} = {query_eval.value_text}"
        return (
            f"{left}-{right} = {left_value}-{right_value} = {signed_value}; "
            f"value = {query_eval.value_text}"
        )
    offset_symbol = _offset_display_name_for_normalized(
        normalized_query,
        _offset_name_by_key_for_rules(rule_by_operator or {}),
    )
    offset_value = _offset_for_mapping(normalized_query, mapping)
    if offset_value and offset_symbol is None:
        offset_text = _format_signed_addend(str(offset_value))
        offset_value_text = _format_signed_addend(str(offset_value))
    elif offset_symbol is not None:
        offset_text = _format_signed_addend(offset_symbol)
        offset_value_text = _format_signed_addend(str(offset_value))
    else:
        offset_text = ""
        offset_value_text = ""
    return (
        f"{left}{normalized_query.op}{right}{offset_text} = "
        f"{left_value}{normalized_query.op}{right_value}{offset_value_text} = {query_eval.value_text}"
    )


def _format_signed_addend(text: str) -> str:
    """加算式の末尾に置く項を符号つきで返す。"""

    if text.startswith("-"):
        return f"+({text})"
    return f"+{text}"


def _format_answer_symbol_decode_line(
    query_eval: QueryEvaluation,
    mapping: dict[str, int],
    symbol_names: dict[str, str],
) -> str:
    """answer digit 列を出力 symbol へ戻す対応を trace 用に返す。"""

    if query_eval.answer_digits is None or query_eval.prediction is None:
        return "digit decode unavailable"
    inverse = {digit: symbol for symbol, digit in mapping.items() if not _is_offset_key(symbol)}
    parts: list[str] = []
    for digit_text in dict.fromkeys(query_eval.answer_digits):
        symbol = inverse.get(int(digit_text))
        if symbol is None:
            continue
        name = symbol_names.get(symbol, symbol)
        parts.append(f"{digit_text}={name}={symbol}" if name != symbol else f"{digit_text}={symbol}")
    prefix = ", ".join(parts) if parts else "no symbol mapping"
    return f"{prefix}, so {query_eval.answer_digits} -> {query_eval.prediction}"


def _step_selection_trace_lines(
    *,
    step: SelectedStep,
    examples: list[Eq],
    query: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
    used_indices: set[int],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    initial_rule_by_operator: dict[str, str],
) -> tuple[str, ...]:
    """この step の pivot/rule 選択理由を短く返す。"""

    pivot_reason = _selected_pivot_reason(
        selected_eq=step.normalized.eq,
        examples=examples,
        query=query,
        mapping_candidates=mapping_candidates,
        rule_by_operator=rule_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
        used_indices=used_indices,
        rule_domain_by_operator=rule_domain_by_operator,
    )
    rule_reason = _selected_rule_reason(
        operator=step.normalized.eq.op,
        rule_name=step.normalized.rule_name,
        rule_by_operator=rule_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        rule_costs_by_operator=rule_costs_by_operator,
        initial_rule_by_operator=initial_rule_by_operator,
    )
    return (
        "Selected pivot",
        f"{_equation_label(step.normalized.eq)} {pivot_reason}",
        "Selected rule",
        f"{step.normalized.eq.op} {step.normalized.rule_name} {rule_reason}",
    )


def _selected_pivot_reason(
    *,
    selected_eq: Eq,
    examples: list[Eq],
    query: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
    used_indices: set[int],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
) -> str:
    """pivot 選択の tie-break を trace 用に返す。"""

    rows: list[tuple[float, int, int, Eq]] = []
    for eq in examples:
        if eq.index in used_indices:
            continue
        unknown_weight = _equation_min_unknown_weight(
            eq,
            mapping_candidates,
            rule_by_operator=rule_by_operator,
            rule_domain_by_operator=rule_domain_by_operator,
            selected_mode=selected_mode,
            rejected_rules_by_operator=rejected_rules_by_operator,
        )
        if unknown_weight is None:
            continue
        active_count = _active_rule_count_for_mode(
            eq.op,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator,
            rejected_rules_by_operator=rejected_rules_by_operator,
        )
        if active_count == 0:
            continue
        query_tie = 0 if eq.op == query.op else 1
        rows.append((_pivot_score(unknown_weight, eq.op, query.op), query_tie, eq.index, eq))
    selected = next((row for row in rows if row[3].index == selected_eq.index), None)
    if selected is None:
        return "selected"
    same_cost = [row for row in rows if row[0] == selected[0]]
    if len(same_cost) == 1:
        return "lowest_cost"
    if any(row[1] != selected[1] for row in same_cost) and selected[1] == 0:
        return "lowest_cost; tie=query_operator"
    return "lowest_cost; tie=prompt_order"


def _selected_rule_reason(
    *,
    operator: str,
    rule_name: str,
    rule_by_operator: dict[str, str],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    initial_rule_by_operator: dict[str, str],
) -> str:
    """rule 選択の tie-break を trace 用に返す。"""

    if initial_rule_by_operator.get(operator) == rule_name:
        return "fixed"
    active_rules = set(
        _active_supported_rules_for_operator(
            operator,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator,
            rejected_rules_by_operator=rejected_rules_by_operator,
        )
    )
    costs = [cost for cost in rule_costs_by_operator.get(operator, ()) if cost.rule_name in active_rules]
    selected = next((cost for cost in costs if cost.rule_name == rule_name), None)
    if selected is None:
        return "selected"
    tied = [cost for cost in costs if cost.total == selected.total]
    if len(tied) > 1:
        return f"lowest_cost={selected.total}; tie=rule_order"
    return f"lowest_cost={selected.total}"


def _rule_attempt_selection_lines(
    *,
    attempt: RuleAttempt,
    rule_by_operator: dict[str, str],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    initial_rule_by_operator: dict[str, str],
) -> tuple[str, str]:
    """rule attempt 1 件の選択理由を trace 行にする。"""

    reason = _selected_rule_reason(
        operator=attempt.operator,
        rule_name=attempt.rule_name,
        rule_by_operator=rule_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        rule_costs_by_operator=rule_costs_by_operator,
        initial_rule_by_operator=initial_rule_by_operator,
    )
    return ("Selected rule", f"{attempt.operator} {attempt.rule_name} {reason}")


def _build_rule_attempt_step_lines(
    *,
    step_index: int,
    step: SelectedStep,
    attempt: RuleAttempt,
    examples: list[Eq],
    symbol_names: dict[str, str],
    pivot_lines: list[str],
    rule_lines: tuple[str, str],
    shown_precheck_keys: set[tuple[str, str, int]] | None = None,
    offset_name_by_key: dict[str, str] | None = None,
    compact_digit_tables: bool = False,
    visible_precheck_tables: bool = False,
    include_status_block: bool = True,
) -> list[str]:
    """rule attempt 1 件を search step 1 件として trace 行にする。"""

    normalized = attempt.normalized or step.normalized
    result = attempt.result
    lines = [
        "",
        f"Step{step_index}: {_equation_label(normalized.eq)} {attempt.rule_name}",
    ]
    precheck_lines = _format_precheck_lines(
        attempt.precheck,
        symbol_names,
        rule_name=attempt.rule_name,
        shown_precheck_keys=shown_precheck_keys,
        offset_name_by_key=offset_name_by_key,
        compact_digit_tables=compact_digit_tables,
        visible_precheck_tables=visible_precheck_tables,
    )
    if precheck_lines:
        lines.extend(precheck_lines)
        lines.append("")
    if result is None:
        if attempt.precheck is not None and attempt.precheck.contradiction:
            lines.append("Reject")
        lines.append("Rows kept: 0")
    else:
        offset_symbol = _offset_display_name_for_normalized(normalized, offset_name_by_key)
        note_lines = _format_reduce_notes(result.notes, symbol_names, offset_symbol)
        if visible_precheck_tables:
            note_lines = [line for line in note_lines if not line.startswith("offset ")]
        if (
            result.header
            and "context candidates" in note_lines
            and _has_context_candidate_rows(result.header, result.rows)
        ):
            lines.extend(
                _format_context_reduce_lines(
                    note_lines,
                    _rename_header(result.header, symbol_names, offset_name_by_key),
                    result.rows,
                    compact_digit_columns=compact_digit_tables,
                )
            )
        else:
            lines.extend(note_lines)
            if result.header:
                if lines and lines[-1] != "":
                    lines.append("")
                lines.extend(
                    _format_reduce_table_lines(
                        _rename_header(result.header, symbol_names, offset_name_by_key),
                        result.rows,
                        compact_digit_columns=compact_digit_tables,
                        solve_formula=_solve_formula_from_note_lines(note_lines),
                        solve_scan_symbols=_solve_scan_symbols_from_note_lines(note_lines),
                        section_solve_formulas=_section_solve_formulas_from_note_lines(note_lines),
                        section_solve_scan_symbols=_section_solve_scan_symbols_from_note_lines(note_lines),
                    )
                )
        lines.append(f"Rows kept: {len(result.candidates)}")
    if include_status_block:
        lines.extend(["", "Step status", attempt.status])
        if attempt.status == "keep" and result is not None:
            lines.extend(
                [
                    f"Mode after step {step_index}",
                    f"{_format_mode(attempt.mode_after)}",
                    "",
                    f"State after step {step_index}",
                ]
            )
            lines.extend(_format_state_lines(result.candidates, symbol_names, offset_name_by_key))
    return lines


def _format_precheck_lines(
    precheck: RulePrecheck | None,
    symbol_names: dict[str, str],
    *,
    rule_name: str,
    shown_precheck_keys: set[tuple[str, str, int]] | None,
    offset_name_by_key: dict[str, str] | None,
    compact_digit_tables: bool = False,
    visible_precheck_tables: bool = False,
) -> list[str]:
    """rule-level precheck の結果を trace 行にする。"""

    if precheck is None or not precheck.rows:
        return []
    if visible_precheck_tables:
        return _format_visible_precheck_table_lines(
            precheck,
            symbol_names,
            rule_name=rule_name,
            shown_precheck_keys=shown_precheck_keys,
            offset_name_by_key=offset_name_by_key,
            compact_digit_tables=compact_digit_tables,
        )
    visible_rows = []
    for row in precheck.rows:
        key = (row.eq.op, rule_name, row.eq.index)
        if shown_precheck_keys is not None and key in shown_precheck_keys:
            continue
        visible_rows.append(row)
        if shown_precheck_keys is not None:
            shown_precheck_keys.add(key)
    if not visible_rows:
        return []
    lines = ["precheck"]
    for row in visible_rows:
        view = _rename_expression_text(row.normalized.text, symbol_names)
        line = f"{_equation_label(row.eq)} {view}"
        if row.assignment is not None:
            line += f" -> {_rename_assignment(row.assignment, symbol_names, offset_name_by_key)}"
        if row.contradiction:
            line += " contradiction"
        lines.append(line)
    return lines


def _format_visible_precheck_table_lines(
    precheck: RulePrecheck,
    symbol_names: dict[str, str],
    *,
    rule_name: str,
    shown_precheck_keys: set[tuple[str, str, int]] | None,
    offset_name_by_key: dict[str, str] | None,
    compact_digit_tables: bool,
) -> list[str]:
    """precheck の候補ごとの keep/drop を visible な表にする。"""

    groups: dict[tuple[str, str, int], list[RulePrecheckRow]] = {}
    for row in precheck.rows:
        key = (row.eq.op, rule_name, row.eq.index)
        groups.setdefault(key, []).append(row)

    lines: list[str] = []
    for key, rows in groups.items():
        if shown_precheck_keys is not None and key in shown_precheck_keys:
            continue
        group_lines = _format_precheck_candidate_group_lines(
            rows,
            symbol_names,
            offset_name_by_key=offset_name_by_key,
            compact_digit_tables=compact_digit_tables,
        )
        if not group_lines:
            continue
        if lines:
            lines.append("")
        lines.extend(group_lines)
        if shown_precheck_keys is not None:
            shown_precheck_keys.add(key)
    return lines


def _format_precheck_candidate_group_lines(
    rows: list[RulePrecheckRow],
    symbol_names: dict[str, str],
    *,
    offset_name_by_key: dict[str, str] | None,
    compact_digit_tables: bool,
) -> list[str]:
    """1 equation 分の precheck 候補表を作る。"""

    table_rows = [row for row in rows if row.input_mapping is not None and row.display_mapping is not None]
    if not table_rows:
        return []
    should_show = any(row.status != "keep" or row.input_mapping != row.display_mapping for row in table_rows)
    if not should_show:
        return []

    header_symbols = _precheck_table_symbols(table_rows, symbol_names, offset_name_by_key)
    if not header_symbols:
        return []
    formatted_rows = []
    for row in table_rows:
        assert row.display_mapping is not None
        row_values = tuple(_precheck_table_value(row.display_mapping, symbol) for symbol in header_symbols)
        result = "keep" if row.status == "keep" else "miss"
        formatted_rows.append((*row_values, result))

    eq = table_rows[0].eq
    normalized = table_rows[0].normalized
    lines = [
        f"Precheck {_equation_label(eq)}",
        _rename_expression_text(normalized.text, symbol_names),
    ]
    need_line = _precheck_need_line(normalized, symbol_names, offset_name_by_key)
    if need_line is not None:
        lines.append(need_line)
    lines.extend(
        _format_reduce_table_lines(
            (*_rename_header(header_symbols, symbol_names, offset_name_by_key), "result"),
            tuple(formatted_rows),
            compact_digit_columns=compact_digit_tables,
        )
    )
    lines.append(f"Rows kept: {sum(1 for row in table_rows if row.status == 'keep')}")
    return lines


def _precheck_need_line(
    normalized: NormalizedEq,
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None,
) -> str | None:
    """precheck が要求する代入条件を 1 行で返す。"""

    parts: list[str] = []
    if normalized.op == "+" and len(normalized.target) == 3:
        parts.append(f"{_rename_symbol(normalized.target[0], symbol_names, offset_name_by_key)}=1")
    if normalized.op == "+" and normalized.left and normalized.right and normalized.target:
        offset_name = _offset_display_name_for_normalized(normalized, offset_name_by_key)
        left_unit = normalized.left[-1]
        right_unit = normalized.right[-1]
        target_unit = normalized.target[-1]
        if target_unit == left_unit:
            parts.append(f"{_rename_symbol(right_unit, symbol_names, offset_name_by_key)}=(-{offset_name})%10")
        if target_unit == right_unit:
            parts.append(f"{_rename_symbol(left_unit, symbol_names, offset_name_by_key)}=(-{offset_name})%10")
    if not parts:
        return None
    return f"need {','.join(parts)}"


def _precheck_table_symbols(
    rows: list[RulePrecheckRow],
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None,
) -> tuple[str, ...]:
    """precheck 表に出す候補識別 symbol を返す。"""

    input_mappings = tuple(row.input_mapping for row in rows if row.input_mapping is not None)
    varying = list(_varying_mapping_symbols(input_mappings))
    changed: list[str] = []
    for row in rows:
        if row.input_mapping is None or row.display_mapping is None:
            continue
        for symbol, value in row.display_mapping.items():
            if symbol.isdigit():
                continue
            if row.input_mapping.get(symbol) == value:
                continue
            if symbol not in varying and symbol not in changed:
                changed.append(symbol)
    symbols = [*varying, *changed]
    return tuple(
        sorted(
            dict.fromkeys(symbols),
            key=lambda symbol: _state_display_symbol_sort_key(symbol, symbol_names, offset_name_by_key),
        )
    )


def _precheck_table_value(mapping: dict[str, int], symbol: str) -> str:
    """precheck 表の 1 cell を返す。"""

    if symbol not in mapping:
        return "NA"
    return str(mapping[symbol])


def _has_context_candidate_rows(header: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> bool:
    """context 候補と pair 試行を分けて表示できる表か判定する。"""

    if len(header) < 4:
        return False
    context_width = len(header) - 3
    return any(all(value == "NA" for value in row[context_width:-1]) for row in rows)


def _format_context_reduce_lines(
    note_lines: list[str],
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    compact_digit_columns: bool = False,
) -> list[str]:
    """m=3/m=4 の context 候補表と pair 試行表を分けて表示する。"""

    context_width = len(header) - 3
    marker = "context candidates"
    if marker in note_lines:
        marker_index = note_lines.index(marker)
        before = note_lines[:marker_index]
        after = note_lines[marker_index + 1 :]
    else:
        before = note_lines
        after = []

    context_rows: list[tuple[str, ...]] = []
    pair_rows: list[tuple[str, ...]] = []
    for row in rows:
        is_context_row = all(value == "NA" for value in row[context_width:-1])
        if is_context_row:
            result = "keep" if row[-1] == "context" else row[-1]
            context_rows.append((*row[:context_width], result))
        else:
            pair_rows.append(row)

    lines = list(before)
    if lines and lines[-1] != "":
        lines.append("")
    lines.append(marker)
    lines.extend(
        _format_reduce_table_lines(
            (*header[:context_width], "result"),
            tuple(context_rows),
            compact_digit_columns=compact_digit_columns,
        )
    )
    pair_markers = {"For kept context rows:", "For existing context rows:"}
    if after and (pair_rows or len(after) != 1 or after[0] not in pair_markers):
        lines.append("")
        lines.extend(after)
    if pair_rows:
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(_format_reduce_table_lines(header, tuple(pair_rows), compact_digit_columns=compact_digit_columns))
    return lines


def _split_step_selection_lines(selection_lines: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """pivot 選択と rule 選択の表示位置を分ける。"""

    if len(selection_lines) >= 4 and selection_lines[0] == "Selected pivot" and selection_lines[2] == "Selected rule":
        return list(selection_lines[:2]), list(selection_lines[2:])
    return list(selection_lines), []


def _format_reduce_table_lines(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    compact_digit_columns: bool = False,
    solve_formula: str | None = None,
    solve_scan_symbols: tuple[str, ...] = (),
    section_solve_formulas: dict[str, str] | None = None,
    section_solve_scan_symbols: dict[str, tuple[str, ...]] | None = None,
) -> list[str]:
    """reducer の候補表を、列を潰さずに表示する。"""

    display_rows = tuple(
        tuple(
            _format_table_cell(header[index] if index < len(header) else "", cell) for index, cell in enumerate(row)
        )
        for row in rows
    )
    if compact_digit_columns and not any(name in _TRACE_TABLE_SECTION_HEADERS for name in header):
        pre_plan = _build_compact_trace_table_plan(
            header,
            display_rows,
            solve_formula=solve_formula,
            solve_scan_symbols=solve_scan_symbols,
        )
        if pre_plan.kind == "carry" and pre_plan.solve_formula is not None:
            return _render_carry_grouped_suffix_full_row_plan(pre_plan.header, pre_plan.rows, pre_plan.solve_formula)
        if pre_plan.kind == "suffix":
            return _render_suffix_encoded_full_row_plan(
                pre_plan.header,
                pre_plan.rows,
                min_suffix_width=2 if solve_formula is not None else 1,
            )
    has_compact_bundle = any(
        _is_expandable_compact_bundle_column(name, display_rows, index) for index, name in enumerate(header)
    )
    display_header = header
    if compact_digit_columns or has_compact_bundle:
        display_header, display_rows = _expand_compact_bundle_columns(display_header, display_rows)
    lines: list[str] = []
    for section, block_header, block_rows in _visible_trace_table_blocks(display_header, display_rows):
        block_solve_formula = section_solve_formulas.get(section, solve_formula) if section_solve_formulas else solve_formula
        block_solve_scan_symbols = (
            section_solve_scan_symbols.get(section, solve_scan_symbols)
            if section_solve_scan_symbols
            else solve_scan_symbols
        )
        if section is not None:
            lines.append(section)
        if compact_digit_columns:
            plan = _build_compact_trace_table_plan(
                block_header,
                block_rows,
                solve_formula=block_solve_formula,
                solve_scan_symbols=block_solve_scan_symbols,
            )
            if plan.kind == "carry" and plan.solve_formula is not None:
                lines.extend(
                    _render_carry_grouped_suffix_full_row_plan(
                        plan.header,
                        plan.rows,
                        plan.solve_formula,
                    )
                )
                continue
            if plan.kind == "suffix":
                lines.extend(
                    _render_suffix_encoded_full_row_plan(
                        plan.header,
                        plan.rows,
                        min_suffix_width=2 if block_solve_formula is not None else 1,
                    )
                )
                continue
            block_header, block_rows = plan.header, plan.rows
        elif has_compact_bundle:
            block_header, block_rows = _compact_digit_na_columns(block_header, block_rows)
            block_header, block_rows = _compact_offset_prefix_columns(block_header, block_rows)
        lines.extend([" ".join(block_header), *(" ".join(row) for row in block_rows)])
    return lines


_TRACE_TABLE_SECTION_HEADERS = {"case", "plan"}
_TRACE_TABLE_ALLOWED_LETTERS = set("abcdefghij")


@dataclass(frozen=True)
class _CompactTraceTablePlan:
    """候補表を描画する前に列の意味を正規化した中間表現。"""

    kind: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    solve_formula: str | None = None
    solve_scan_symbols: tuple[str, ...] = ()


def _build_compact_trace_table_plan(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    solve_formula: str | None,
    solve_scan_symbols: tuple[str, ...],
) -> _CompactTraceTablePlan:
    """full-row 表示の role を一箇所で正規化する。"""

    if solve_formula is not None:
        carry_header, carry_rows = _normalize_carry_grouped_full_row_block(
            header,
            rows,
            solve_formula,
            solve_scan_symbols,
        )
        if _can_carry_group_suffix_encode_full_row_block(carry_header, carry_rows):
            return _CompactTraceTablePlan(
                kind="carry",
                header=carry_header,
                rows=carry_rows,
                solve_formula=solve_formula,
                solve_scan_symbols=solve_scan_symbols,
            )

    compact_header, compact_rows = _compact_digit_na_columns(header, rows)
    compact_header, compact_rows = _compact_offset_prefix_columns(compact_header, compact_rows)
    suffix_header, suffix_rows = _normalize_suffix_assignment_block(
        compact_header,
        compact_rows,
        solved_symbol=_solved_symbol_from_formula(solve_formula) if solve_formula is not None else None,
    )
    if _can_suffix_encode_full_row_block(suffix_header, suffix_rows):
        return _CompactTraceTablePlan(
            kind="suffix",
            header=suffix_header,
            rows=suffix_rows,
            solve_formula=solve_formula,
            solve_scan_symbols=solve_scan_symbols,
        )
    return _CompactTraceTablePlan(kind="raw", header=compact_header, rows=compact_rows)


def _format_suffix_encoded_full_row_block(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    min_suffix_width: int = 1,
    solved_symbol: str | None = None,
) -> list[str] | None:
    """full-row 表を、非 keep status を省いた compact 形式へ圧縮する。"""

    header, rows = _normalize_suffix_assignment_block(header, rows, solved_symbol=solved_symbol)
    if not _can_suffix_encode_full_row_block(header, rows):
        return None
    return _render_suffix_encoded_full_row_plan(header, rows, min_suffix_width=min_suffix_width)


def _render_suffix_encoded_full_row_plan(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    min_suffix_width: int = 1,
) -> list[str]:
    """正規化済み suffix full-row 表を描画する。"""

    assignment_header = header[0]
    encoded_rows: list[str] = [
        assignment_header,
    ]
    previous_assignment: str | None = None
    for assignment, result in rows:
        suffix_status = "keep" if result == "keep" else ""
        row_min_suffix_width = min_suffix_width
        if suffix_status or any(char in {"p", "m"} for char in assignment):
            row_min_suffix_width = max(row_min_suffix_width, 2)
        suffix = (
            assignment
            if previous_assignment is None
            else _changed_suffix(previous_assignment, assignment, min_width=row_min_suffix_width)
        )
        encoded_rows.append(f"{suffix}{suffix_status}")
        previous_assignment = assignment
    return encoded_rows


def _normalize_suffix_assignment_block(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    solved_symbol: str | None = None,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """solve 式を持たない full assignment 表の列順を表示順へそろえる。"""

    merged = _merge_visible_assignment_columns(header, rows, solved_symbol=solved_symbol)
    if merged is not None:
        return merged

    if len(header) >= 3 and header[-1] == "result" and _is_suffix_assignment_header(header[-2]):
        prefix_header = header[:-2]
        assignment_symbols = tuple(header[-2])
        if prefix_header and all(
            len(symbol) == 1 and _is_visible_trace_table_header(symbol) for symbol in prefix_header
        ):
            combined_symbols = tuple(
                sorted(
                    dict.fromkeys((*prefix_header, *assignment_symbols)),
                    key=_full_row_display_symbol_sort_key,
                )
            )
            combined_header, assignment_indices = _ordered_assignment_columns(combined_symbols, solved_symbol)
            normalized_rows: list[tuple[str, str]] = []
            for row in rows:
                if len(row) != len(header) or len(row[-2]) != len(assignment_symbols):
                    return header, rows
                values = dict(zip(assignment_symbols, row[-2], strict=True))
                values.update(zip(prefix_header, row[:-2], strict=True))
                normalized_rows.append(
                    ("".join(_compact_table_cell(values[symbol]) for symbol in combined_symbols), row[-1])
                )
            projected_rows = tuple(
                ("".join(row[0][index] for index in assignment_indices), row[1])
                for row in normalized_rows
            )
            return (combined_header, "result"), tuple(
                sorted(projected_rows, key=lambda row: _assignment_cell_sort_key(combined_header, row[0]))
            )
    if len(header) != 2 or header[1] != "result" or not _is_suffix_assignment_header(header[0]):
        return header, rows
    assignment_header, assignment_indices = _ordered_assignment_columns(tuple(header[0]), solved_symbol)
    normalized_rows = tuple(
        ("".join(row[0][index] for index in assignment_indices), row[1])
        for row in rows
        if len(row) == len(header) and len(row[0]) == len(header[0])
    )
    if len(normalized_rows) != len(rows):
        return header, rows
    return (assignment_header, "result"), tuple(
        sorted(normalized_rows, key=lambda row: _assignment_cell_sort_key(assignment_header, row[0]))
    )


def _merge_visible_assignment_columns(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    solved_symbol: str | None,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]] | None:
    """複数の visible assignment 列を 1 本の full-row assignment に戻す。"""

    if len(header) < 3 or header[-1] != "result":
        return None
    assignment_headers = header[:-1]
    if not all(_is_suffix_assignment_header(name) for name in assignment_headers):
        return None

    symbols = tuple(
        sorted(
            dict.fromkeys(symbol for name in assignment_headers for symbol in name),
            key=_full_row_display_symbol_sort_key,
        )
    )
    if not symbols:
        return None
    assignment_header, assignment_indices = _ordered_assignment_columns(symbols, solved_symbol)
    normalized_rows: list[tuple[str, str]] = []
    for row in rows:
        if len(row) != len(header):
            return None
        values: dict[str, str] = {}
        for column_header, cell in zip(assignment_headers, row[:-1], strict=True):
            if cell == "NA":
                continue
            if len(cell) != len(column_header):
                return None
            for symbol, raw_value in zip(column_header, cell, strict=True):
                value = _compact_table_cell(raw_value)
                previous = values.get(symbol)
                if previous is None or previous == "N" or value != "N":
                    if previous not in {None, "N", value} and value != "N":
                        return None
                    values[symbol] = value
        normalized_assignment = "".join(_compact_table_cell(values.get(symbol, "N")) for symbol in symbols)
        normalized_rows.append(
            (
                "".join(normalized_assignment[index] for index in assignment_indices),
                row[-1],
            )
        )
    return (assignment_header, "result"), tuple(
        sorted(normalized_rows, key=lambda row: _assignment_cell_sort_key(assignment_header, row[0]))
    )


def _format_carry_grouped_suffix_full_row_block(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    solve_formula: str,
    *,
    solve_scan_symbols: tuple[str, ...] = (),
) -> list[str] | None:
    """carry 列を固定し、scan+solve 行だけを suffix-coded で表示する。"""

    header, rows = _normalize_carry_grouped_full_row_block(header, rows, solve_formula, solve_scan_symbols)
    if not _can_carry_group_suffix_encode_full_row_block(header, rows):
        return None
    return _render_carry_grouped_suffix_full_row_plan(header, rows, solve_formula)


def _render_carry_grouped_suffix_full_row_plan(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    solve_formula: str,
) -> list[str]:
    """正規化済み carry grouped full-row 表を描画する。"""

    carry_header = header[:-2]
    assignment_header = header[-2]
    encoded_rows: list[str] = [assignment_header]
    groups: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    group_order: list[tuple[str, ...]] = []
    for row in rows:
        key = row[: len(carry_header)]
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append((row[-2], row[-1]))
    sorted_group_order = sorted(group_order, key=lambda key: _carry_group_sort_key(carry_header, key))
    for group_index, key in enumerate(sorted_group_order):
        if group_index > 0:
            encoded_rows.append("")
        carry_values = dict(zip(carry_header, key, strict=True))
        carry_label = "".join(carry_header) + "".join(key)
        encoded_rows.append(f"{carry_label} {_formula_with_carry_values(solve_formula, carry_values)}")
        previous_assignment: str | None = None
        for assignment, result in sorted(
            groups[key],
            key=lambda item: _assignment_cell_sort_key(assignment_header, item[0]),
        ):
            suffix = (
                assignment
                if previous_assignment is None
                else _changed_suffix(previous_assignment, assignment, min_width=2)
            )
            suffix_status = "keep" if result == "keep" else ""
            encoded_rows.append(f"{suffix}{suffix_status}")
            previous_assignment = assignment
    return encoded_rows


def _normalize_carry_grouped_full_row_block(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    solve_formula: str,
    solve_scan_symbols: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """offset carry と展開済み scan/solve 列を compact 形へ戻す。"""

    solved_symbol = _solved_symbol_from_formula(solve_formula)
    normalized_header = header
    normalized_rows = rows
    if (
        len(header) >= 4
        and header[-1] == "result"
        and _is_offset_display_header(header[0])
        and all(len(name) == 1 and _is_visible_trace_table_header(name) for name in header[1:-1])
    ):
        assignment_header, assignment_indices = _ordered_assignment_columns(header[1:-1], solved_symbol)
        normalized_rows = tuple(
            (row[0], "".join(_compact_table_cell(row[1 + index]) for index in assignment_indices), row[-1])
            for row in rows
            if len(row) == len(header)
        )
        if len(normalized_rows) == len(rows):
            normalized_header = (header[0], assignment_header, "result")
    if (
        len(normalized_header) >= 3
        and normalized_header[-1] == "result"
        and _is_suffix_assignment_header(normalized_header[-2])
    ):
        split_header, split_rows = _split_irrelevant_assignment_symbols_to_carry(
            normalized_header,
            normalized_rows,
            solve_formula=solve_formula,
            solve_scan_symbols=solve_scan_symbols,
            solved_symbol=solved_symbol,
        )
        if split_header != normalized_header or split_rows != normalized_rows:
            return split_header, split_rows
        assignment_header, assignment_indices = _ordered_assignment_columns(tuple(normalized_header[-2]), solved_symbol)
        if assignment_header == normalized_header[-2]:
            return normalized_header, normalized_rows
        normalized_rows = tuple(
            (*row[:-2], "".join(row[-2][index] for index in assignment_indices), row[-1])
            for row in normalized_rows
            if len(row) == len(normalized_header) and len(row[-2]) == len(normalized_header[-2])
        )
        if len(normalized_rows) == len(rows):
            return (*normalized_header[:-2], assignment_header, "result"), normalized_rows
    return normalized_header, normalized_rows


def _split_irrelevant_assignment_symbols_to_carry(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    *,
    solve_formula: str,
    solve_scan_symbols: tuple[str, ...],
    solved_symbol: str | None,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """solve に不要な前段候補値を assignment 列から carry 列へ移す。"""

    carry_header = header[:-2]
    assignment_header = header[-2]
    if not carry_header or not all(len(symbol) == 1 and _is_visible_trace_table_header(symbol) for symbol in carry_header):
        return header, rows
    sorted_carry_header = tuple(sorted(carry_header, key=_full_row_display_symbol_sort_key))
    assignment_symbols = tuple(assignment_header)
    row_symbols = _relevant_assignment_symbols(
        assignment_symbols,
        sorted_carry_header,
        solve_formula=solve_formula,
        solve_scan_symbols=solve_scan_symbols,
        solved_symbol=solved_symbol,
    )
    if not row_symbols or row_symbols == assignment_symbols:
        if sorted_carry_header == carry_header:
            return header, rows
        return _project_carry_symbols(header, rows, sorted_carry_header)
    row_symbol_set = set(row_symbols)
    extra_carry_symbols = tuple(symbol for symbol in assignment_symbols if symbol not in row_symbol_set)
    if not extra_carry_symbols:
        projected_header, projected_rows = _project_carry_symbols(header, rows, sorted_carry_header)
        return (
            *projected_header[:-2],
            "".join(row_symbols),
            "result",
        ), _project_assignment_symbols(projected_rows, assignment_symbols, row_symbols)
    combined_carry = tuple(
        sorted(
            dict.fromkeys((*sorted_carry_header, *extra_carry_symbols)),
            key=_full_row_display_symbol_sort_key,
        )
    )
    split_rows: list[tuple[str, ...]] = []
    for row in rows:
        if len(row) != len(header) or len(row[-2]) != len(assignment_symbols):
            return header, rows
        carry_values = dict(zip(carry_header, row[:-2], strict=True))
        assignment_values = dict(zip(assignment_symbols, row[-2], strict=True))
        values = {**assignment_values, **carry_values}
        split_rows.append(
            (
                *(values.get(symbol, "N") for symbol in combined_carry),
                "".join(assignment_values[symbol] for symbol in row_symbols),
                row[-1],
            )
        )
    return (*combined_carry, "".join(row_symbols), "result"), tuple(split_rows)


def _project_carry_symbols(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
    sorted_carry_header: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """carry 列を表示順へ並べ替える。"""

    carry_header = header[:-2]
    if sorted_carry_header == carry_header:
        return header, rows
    projected_rows: list[tuple[str, ...]] = []
    for row in rows:
        if len(row) != len(header):
            return header, rows
        carry_values = dict(zip(carry_header, row[: len(carry_header)], strict=True))
        projected_rows.append((*(carry_values[symbol] for symbol in sorted_carry_header), *row[-2:]))
    return (*sorted_carry_header, *header[-2:]), tuple(projected_rows)


def _project_assignment_symbols(
    rows: tuple[tuple[str, ...], ...],
    assignment_symbols: tuple[str, ...],
    row_symbols: tuple[str, ...],
) -> tuple[tuple[str, ...], ...]:
    """assignment cell を指定 symbol だけに射影する。"""

    projected: list[tuple[str, ...]] = []
    for row in rows:
        assignment_values = dict(zip(assignment_symbols, row[-2], strict=True))
        projected.append((*row[:-2], "".join(assignment_values[symbol] for symbol in row_symbols), row[-1]))
    return tuple(projected)


def _relevant_assignment_symbols(
    assignment_symbols: tuple[str, ...],
    carry_symbols: tuple[str, ...],
    *,
    solve_formula: str,
    solve_scan_symbols: tuple[str, ...],
    solved_symbol: str | None,
) -> tuple[str, ...]:
    """この step で表に残す scan/formula/solve symbol を返す。"""

    assignment_set = set(assignment_symbols)
    carry_set = set(carry_symbols)
    formula_symbols = _symbols_in_solve_formula(solve_formula)
    row_symbol_set = {
        symbol
        for symbol in (*solve_scan_symbols, *formula_symbols)
        if symbol in assignment_set and symbol not in carry_set and symbol != solved_symbol
    }
    ordered_scan = tuple(sorted(row_symbol_set, key=_full_row_display_symbol_sort_key))
    if solved_symbol is not None and solved_symbol in assignment_set:
        return (*ordered_scan, solved_symbol)
    return ordered_scan


def _symbols_in_solve_formula(formula: str) -> tuple[str, ...]:
    """solve 式に現れる 1 文字 trace symbol を抽出する。"""

    _left, separator, right = formula.partition("=")
    if not separator:
        right = formula
    symbols = [char for char in right if char in _TRACE_TABLE_ALLOWED_LETTERS or char in OFFSET_DISPLAY_NAMES]
    return tuple(dict.fromkeys(symbols))


def _solved_symbol_from_formula(formula: str) -> str | None:
    """solve 式の左辺から solve symbol を返す。"""

    left, separator, _right = formula.partition("=")
    if separator and len(left) == 1:
        return left
    return None


def _ordered_assignment_columns(header: tuple[str, ...], solved_symbol: str | None) -> tuple[str, tuple[int, ...]]:
    """scan を固定順、solve を末尾にした compact header と index を返す。"""

    indexed = tuple(enumerate(header))
    scan = tuple((index, symbol) for index, symbol in indexed if symbol != solved_symbol)
    solve = tuple((index, symbol) for index, symbol in indexed if symbol == solved_symbol)
    ordered = (*sorted(scan, key=lambda item: _full_row_display_symbol_sort_key(item[1])), *solve)
    return "".join(symbol for _index, symbol in ordered), tuple(index for index, _symbol in ordered)


def _full_row_display_symbol_sort_key(symbol: str) -> tuple[int, str]:
    """trace 表示後の full-row symbol を安定順へ並べる。"""

    if symbol == "u":
        return (0, symbol)
    if symbol == "v":
        return (1, symbol)
    return (2, symbol)


def _assignment_cell_sort_key(header: str, assignment: str) -> tuple[tuple[int, int | str], ...]:
    """表示後の assignment cell を、header の左から読める順に並べる。"""

    return tuple(_assignment_value_sort_key(header_char, value) for header_char, value in zip(header, assignment, strict=False))


def _assignment_value_sort_key(header_char: str, value: str) -> tuple[int, int | str]:
    """1 cell の表示値を数字探索順へ変換する。"""

    if value.isdigit():
        return (0, int(value))
    if _is_offset_display_header(header_char):
        if value == "p":
            return (1, 1)
        if value == "m":
            return (1, 2)
    if value == "N":
        return (2, 0)
    return (3, value)


def _carry_group_sort_key(carry_header: tuple[str, ...], key: tuple[str, ...]) -> tuple[tuple[int, int | str], ...]:
    """carry block の表示順を header と同じ順序で固定する。"""

    parts: list[tuple[int, int | str]] = []
    for header_cell, value_cell in zip(carry_header, key, strict=False):
        if len(header_cell) == len(value_cell) and len(header_cell) > 1:
            parts.extend(
                _assignment_value_sort_key(header_char, value)
                for header_char, value in zip(header_cell, value_cell, strict=True)
            )
            continue
        parts.append(_assignment_value_sort_key(header_cell, value_cell))
    return tuple(parts)


def _can_carry_group_suffix_encode_full_row_block(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> bool:
    """carry 付き full-row 表を suffix-coded 表示できるか返す。"""

    if len(header) < 3 or header[-1] != "result" or not rows:
        return False
    assignment_header = header[-2]
    carry_header = header[:-2]
    if not carry_header or not _is_suffix_assignment_header(assignment_header):
        return False
    if len(assignment_header) <= 1:
        return False
    width = len(assignment_header)
    return all(
        len(row) == len(header)
        and all(
            _is_carry_group_cell_for_header(header_cell, cell)
            for header_cell, cell in zip(carry_header, row[: len(carry_header)], strict=True)
        )
        and _is_suffix_assignment_cell(assignment_header, row[-2], width)
        and row[-1] in {FULL_ROW_STATUS_KEEP, "miss", "mismatch", "frac", "range", "used"}
        for row in rows
    )


def _is_carry_group_cell_for_header(header: str, cell: str) -> bool:
    """carry header の幅に対応した carry cell か返す。"""

    if len(header) == 1:
        return _is_carry_group_cell(cell)
    return _is_suffix_assignment_cell(header, cell, len(header))


def _is_carry_group_cell(cell: str) -> bool:
    """carry block 見出しに埋め込める 1 文字 cell か返す。"""

    return len(cell) == 1 and (cell.isdigit() or cell in {"p", "m", "N"})


def _can_suffix_encode_full_row_block(header: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> bool:
    """suffix-coded full-row 表へ変換してよい block か判定する。"""

    if len(header) != 2 or header[1] != "result" or not rows:
        return False
    assignment_header = header[0]
    if not _is_suffix_assignment_header(assignment_header):
        return False
    width = len(assignment_header)
    return all(
        len(row) == 2
        and _is_suffix_assignment_cell(assignment_header, row[0], width)
        and row[1] in {FULL_ROW_STATUS_KEEP, "miss", "mismatch", "frac", "range", "used"}
        for row in rows
    )


def _is_suffix_assignment_header(header: str) -> bool:
    """suffix-coded row の assignment header として扱えるか返す。"""

    if not header or " " in header or "/" in header:
        return False
    return all(char in _TRACE_TABLE_ALLOWED_LETTERS or _is_offset_display_header(char) for char in header)


def _is_suffix_assignment_cell(header: str, cell: str, width: int) -> bool:
    """assignment header に対応する suffix-coded 対象 cell か返す。"""

    if len(cell) != width:
        return False
    for header_char, cell_char in zip(header, cell, strict=True):
        if _is_offset_display_header(header_char):
            if cell_char not in {"0", "p", "m", "N"}:
                return False
            continue
        if not (cell_char.isdigit() or cell_char == "N"):
            return False
    return True


def _changed_suffix(previous: str, current: str, *, min_width: int = 1) -> str:
    """前 row と共通する prefix を落とした suffix を返す。"""

    prefix_length = 0
    for left, right in zip(previous, current, strict=True):
        if left != right:
            break
        prefix_length += 1
    suffix = current[prefix_length:]
    if len(suffix) >= min_width:
        return suffix
    return current[max(0, len(current) - min_width) :]


def _solve_formula_from_note_lines(note_lines: list[str]) -> str | None:
    """表示済み note から solve 変数の式を拾う。"""

    solved_symbol: str | None = None
    for line in note_lines:
        if line.startswith("fix ") and ", solve " in line:
            solved_symbol = line.rsplit(", solve ", 1)[1]
            continue
        if solved_symbol is not None and line.startswith(f"{solved_symbol}="):
            return line
    return None


def _solve_scan_symbols_from_note_lines(note_lines: list[str]) -> tuple[str, ...]:
    """表示済み note の `fix ...` から scan symbol を拾う。"""

    for line in note_lines:
        if not line.startswith("fix ") or ", solve " not in line:
            continue
        fixed_text = line.removeprefix("fix ").split(", solve ", 1)[0]
        if fixed_text == "-":
            return ()
        return tuple(char for char in fixed_text if char in _TRACE_TABLE_ALLOWED_LETTERS or char in OFFSET_DISPLAY_NAMES)
    return ()


def _section_solve_formulas_from_note_lines(note_lines: list[str]) -> dict[str, str]:
    """case section ごとの solve 式を拾う。"""

    formulas, _scan_symbols = _section_solve_context_from_note_lines(note_lines)
    return formulas


def _section_solve_scan_symbols_from_note_lines(note_lines: list[str]) -> dict[str, tuple[str, ...]]:
    """case section ごとの scan symbol を拾う。"""

    _formulas, scan_symbols = _section_solve_context_from_note_lines(note_lines)
    return scan_symbols


def _section_solve_context_from_note_lines(
    note_lines: list[str],
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """`>=` / `<=` のような分岐ごとに、直後の solve 情報を対応づける。"""

    formulas: dict[str, str] = {}
    scan_symbols_by_section: dict[str, tuple[str, ...]] = {}
    current_section: str | None = None
    solved_symbol: str | None = None
    scan_symbols: tuple[str, ...] = ()
    for line in note_lines:
        case_section = _case_section_from_note_line(line)
        if case_section is not None:
            current_section = case_section
            solved_symbol = None
            scan_symbols = ()
            continue
        if line.startswith("fix ") and ", solve " in line:
            solved_symbol = line.rsplit(", solve ", 1)[1]
            scan_symbols = _scan_symbols_from_fix_line(line)
            continue
        if current_section is not None and solved_symbol is not None and line.startswith(f"{solved_symbol}="):
            formulas[current_section] = line
            scan_symbols_by_section[current_section] = scan_symbols
            solved_symbol = None
    return formulas, scan_symbols_by_section


def _case_section_from_note_line(line: str) -> str | None:
    """section 見出しとして使う比較 note から、表の section 名を返す。"""

    if " " in line or line[:1].isdigit():
        return None
    if ">=" in line:
        return ">="
    if "<=" in line:
        return "<="
    return None


def _scan_symbols_from_fix_line(line: str) -> tuple[str, ...]:
    """`fix ..., solve ...` 行から scan symbol を返す。"""

    fixed_text = line.removeprefix("fix ").split(", solve ", 1)[0]
    if fixed_text == "-":
        return ()
    return tuple(char for char in fixed_text if char in _TRACE_TABLE_ALLOWED_LETTERS or char in OFFSET_DISPLAY_NAMES)


def _formula_with_carry_values(formula: str, carry_values: dict[str, str]) -> str:
    """carry 値を solve 式へ代入し、単純な線形式を短くする。"""

    left, separator, right = formula.partition("=")
    if not separator:
        return formula
    return f"{left}={_simplify_formula_rhs(right, carry_values)}"


def _simplify_formula_rhs(expression: str, carry_values: dict[str, str]) -> str:
    """線形式 RHS の carry 項を定数へ寄せる。"""

    inner = expression
    divisor = ""
    if expression.startswith("(") and ")/" in expression:
        close_index = expression.rfind(")/")
        inner = expression[1:close_index]
        divisor = expression[close_index + 2 :]
    simplified = _simplify_linear_sum(inner, carry_values)
    if not divisor:
        return simplified
    return f"({simplified})/{divisor}"


def _simplify_linear_sum(expression: str, carry_values: dict[str, str]) -> str:
    """+/- だけの compact 線形式で、既知 carry 項と定数をまとめる。"""

    constant = 0
    kept_terms: list[tuple[int, str]] = []
    for sign, token in _split_signed_sum_terms(expression):
        if token.isdigit():
            constant += sign * int(token)
            continue
        carry_value = _carry_token_value(token, carry_values)
        if carry_value is not None:
            coefficient, value = carry_value
            constant += sign * coefficient * value
            continue
        kept_terms.append((sign, token))
    parts: list[str] = []
    if constant != 0 or not kept_terms:
        parts.append(str(constant))
    for sign, token in kept_terms:
        if not parts:
            parts.append(token if sign > 0 else f"-{token}")
            continue
        parts.append(f"+{token}" if sign > 0 else f"-{token}")
    return "".join(parts)


def _split_signed_sum_terms(expression: str) -> tuple[tuple[int, str], ...]:
    """compact な a-b+10c を signed term に分ける。"""

    terms: list[tuple[int, str]] = []
    sign = 1
    start = 0
    if expression.startswith("-"):
        sign = -1
        start = 1
    elif expression.startswith("+"):
        start = 1
    index = start
    while index <= len(expression):
        if index == len(expression) or expression[index] in "+-":
            token = expression[start:index]
            if token:
                terms.append((sign, token))
            if index < len(expression):
                sign = 1 if expression[index] == "+" else -1
            start = index + 1
        index += 1
    return tuple(terms)


def _carry_token_value(token: str, carry_values: dict[str, str]) -> tuple[int, int] | None:
    """term が carry 変数だけの項なら係数と値を返す。"""

    for symbol, text_value in carry_values.items():
        value = _carry_cell_numeric_value(text_value)
        if value is None or not token.endswith(symbol):
            continue
        coefficient_text = token[: -len(symbol)]
        if coefficient_text == "":
            return (1, value)
        if coefficient_text.isdigit():
            return (int(coefficient_text), value)
    return None


def _carry_cell_numeric_value(value: str) -> int | None:
    """carry cell の 1 文字表示を整数へ戻す。"""

    if value == "p":
        return 1
    if value == "m":
        return -1
    if value.isdigit():
        return int(value)
    return None


def _visible_trace_table_blocks(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str | None, tuple[str, ...], tuple[tuple[str, ...], ...]], ...]:
    """trace 表を section 分割し、digit/state に必要な列だけへ絞る。"""

    section_indices = tuple(index for index, name in enumerate(header) if name in _TRACE_TABLE_SECTION_HEADERS)
    value_indices = tuple(index for index, name in enumerate(header) if _is_visible_trace_table_header(name))
    visible_header = tuple(header[index] for index in value_indices)
    if not section_indices:
        return ((None, visible_header, _project_rows(rows, value_indices)),)

    grouped_rows: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    group_order: list[tuple[str, ...]] = []
    for row in rows:
        key = tuple(row[index] if index < len(row) else "NA" for index in section_indices)
        if key not in grouped_rows:
            grouped_rows[key] = []
            group_order.append(key)
        grouped_rows[key].append(row)
    blocks: list[tuple[str | None, tuple[str, ...], tuple[tuple[str, ...], ...]]] = []
    for key in group_order:
        block_rows = _project_rows(tuple(grouped_rows[key]), value_indices)
        block_header, block_rows = _drop_all_na_trace_columns(visible_header, block_rows)
        blocks.append((" ".join(key), block_header, block_rows))
    return tuple(blocks)


def _drop_all_na_trace_columns(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """section block 内で一度も値を持たない union 列を落とす。"""

    keep_indices = tuple(
        index
        for index, name in enumerate(header)
        if name == "result" or any(index < len(row) and row[index] != "NA" for row in rows)
    )
    return tuple(header[index] for index in keep_indices), _project_rows(rows, keep_indices)


def _project_rows(rows: tuple[tuple[str, ...], ...], indices: tuple[int, ...]) -> tuple[tuple[str, ...], ...]:
    """指定列だけを取り出した row 群を返す。"""

    return tuple(tuple(row[index] if index < len(row) else "NA" for index in indices) for row in rows)


def _is_visible_trace_table_header(name: str) -> bool:
    """trace 表に出してよい列名かを返す。"""

    if name == "result" or _is_offset_display_header(name):
        return True
    if len(name) == 1:
        return name in _TRACE_TABLE_ALLOWED_LETTERS
    return all(_is_visible_trace_table_header(char) for char in name)


def _format_table_cell(header: str, cell: str) -> str:
    """table cell を header に合わせて trace 表示へ整える。"""

    if _is_offset_display_header(header) and cell not in {"NA", "result"}:
        try:
            value = int(cell)
        except ValueError:
            return cell
        return _format_offset_value(value)
    return cell


def _compact_offset_prefix_columns(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """offset 列と直後の compact digit 列を結合する。"""

    new_header: list[str] = []
    new_rows: list[list[str]] = [[] for _row in rows]
    index = 0
    while index < len(header):
        if (
            _is_offset_display_header(header[index])
            and index + 1 < len(header)
            and _is_compact_bundle_column(header[index + 1], rows, index + 1)
        ):
            new_header.append(header[index] + header[index + 1])
            for row_index, row in enumerate(rows):
                new_rows[row_index].append(_compact_table_cell(row[index]) + _compact_table_cell(row[index + 1]))
            index += 2
            continue
        new_header.append(header[index])
        for row_index, row in enumerate(rows):
            if index < len(row):
                new_rows[row_index].append(row[index])
        index += 1
    return tuple(new_header), tuple(tuple(row) for row in new_rows)


_COMPACT_BUNDLE_HEADER_LITERALS = {
    "case",
    "digits",
    "id",
    "k",
    "max",
    "min",
    "op",
    "output",
    "plan",
    "prior",
    "rem",
    "remaining",
    "result",
    "score",
    "selected",
    "unknown",
}


def _expand_compact_bundle_columns(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """compact 済み symbol bundle を一度 1 symbol 列へ戻す。"""

    new_header: list[str] = []
    new_rows: list[list[str]] = [[] for _row in rows]
    for index, name in enumerate(header):
        if _is_expandable_compact_bundle_column(name, rows, index):
            new_header.extend(name)
            for row_index, row in enumerate(rows):
                new_rows[row_index].extend(row[index])
            continue
        new_header.append(name)
        for row_index, row in enumerate(rows):
            if index < len(row):
                new_rows[row_index].append(row[index])
    return tuple(new_header), tuple(tuple(row) for row in new_rows)


def _is_expandable_compact_bundle_column(header: str, rows: tuple[tuple[str, ...], ...], index: int) -> bool:
    """compact symbol bundle として安全に展開できる列かを返す。"""

    if not rows or len(header) <= 1 or header in _COMPACT_BUNDLE_HEADER_LITERALS or " " in header:
        return False
    if not header.isalpha():
        return False
    return all(index < len(row) and _is_compact_bundle_cell(row[index], len(header)) for row in rows)


def _is_compact_bundle_column(header: str, rows: tuple[tuple[str, ...], ...], index: int) -> bool:
    """直前の offset 値と結合してよい compact 表示列かを返す。"""

    if not rows or len(header) <= 1 or header == "result" or " " in header:
        return False
    return all(index < len(row) and _is_compact_bundle_cell(row[index], len(header)) for row in rows)


def _is_compact_bundle_cell(value: str, width: int) -> bool:
    """compact 済み digit/NA 列の cell かを返す。"""

    return len(value) == width and all(char.isdigit() or char == "N" for char in value)


def _compact_table_cell(value: str) -> str:
    """結合済み table cell 内では NA を N にする。"""

    return "N" if value == "NA" else value


def _is_offset_display_header(header: str) -> bool:
    """table header が offset 表示名かを返す。"""

    return header == "o" or header in OFFSET_DISPLAY_NAMES


def _compact_digit_na_columns(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """1 文字 header かつ digit/NA だけの連続列を結合する。"""

    compact_ranges = _digit_na_column_ranges(header, rows)
    if not compact_ranges:
        return header, rows
    range_by_start = {start: end for start, end in compact_ranges}
    skipped = {index for start, end in compact_ranges for index in range(start + 1, end)}
    new_header: list[str] = []
    new_rows: list[list[str]] = [[] for _ in rows]
    index = 0
    while index < len(header):
        if index in range_by_start:
            end = range_by_start[index]
            new_header.append("".join(header[index:end]))
            for row_index, row in enumerate(rows):
                new_rows[row_index].append("".join(_compact_digit_na_cell(cell) for cell in row[index:end]))
            index = end
            continue
        if index not in skipped:
            new_header.append(header[index])
            for row_index, row in enumerate(rows):
                new_rows[row_index].append(row[index])
        index += 1
    return tuple(new_header), tuple(tuple(row) for row in new_rows)


def _digit_na_column_ranges(
    header: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[tuple[int, int], ...]:
    """結合できる連続列範囲を返す。end は exclusive。"""

    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for index, name in enumerate(header):
        is_compactable = (
            len(name) == 1
            and name.isalpha()
            and all(index < len(row) and _is_digit_na_cell(row[index]) for row in rows)
        )
        if is_compactable and start is None:
            start = index
        if (not is_compactable or index == len(header) - 1) and start is not None:
            end = index + 1 if is_compactable and index == len(header) - 1 else index
            if end - start >= 2:
                ranges.append((start, end))
            start = None
    return tuple(ranges)


def _is_digit_na_cell(value: str) -> bool:
    """trace table で 1 文字に圧縮できる cell かを返す。"""

    return value in {"NA", "N"} or (len(value) == 1 and value.isdigit())


def _compact_digit_na_cell(value: str) -> str:
    """NA を N に、それ以外をそのまま 1 文字として返す。"""

    return "N" if value == "NA" else value


def _format_reduce_notes(
    notes: tuple[str, ...],
    symbol_names: dict[str, str] | None = None,
    offset_symbol: str | None = None,
) -> list[str]:
    """reducer note から solver 内部の m ラベルを除いて表示する。"""

    symbol_names = symbol_names or {}
    is_maxmodmin_note = "maxmodmin" in notes
    formatted: list[str] = []
    for note in notes:
        if note == "algebra":
            continue
        if note.startswith("case "):
            formatted.append(_format_case_note(note.removeprefix("case "), symbol_names))
            continue
        if note in {
            "large=max(left,right)",
            "small=min(left,right)",
            "large=k*small+rem",
            "0<=rem<small",
            "max=k*min+rem",
            "0<=rem<min",
        }:
            formatted.append(note)
            continue
        if note.startswith("offset o ") and offset_symbol is not None:
            formatted.append(note.replace("offset o ", f"offset {offset_symbol} ", 1).replace("0,+1,-1", "0,p,m"))
            continue
        if note.startswith("unknown="):
            continue
        if note == "split score":
            if formatted and formatted[-1] != "":
                formatted.append("")
            formatted.append(note)
            continue
        if note.startswith("solve ") and " | ctx " in note and formatted and formatted[-1] not in ("", "split score"):
            formatted.append("")
        if note.startswith("Choose solve ") and formatted and formatted[-1] != "":
            formatted.append("")
        if note.startswith("expr="):
            expression = note.removeprefix("expr=")
            if is_maxmodmin_note:
                formatted.append(_rename_maxmodmin_expression(expression, symbol_names))
            else:
                formatted.append(_rename_algebra_expression(expression, symbol_names, offset_symbol))
            continue
        if note.startswith("m="):
            _label, _sep, rest = note.partition(" ")
            if rest == "algebra":
                continue
            if rest:
                formatted.append(_rename_note_symbols(rest, symbol_names, offset_symbol))
            continue
        formatted.append(_rename_note_symbols(note, symbol_names, offset_symbol))
    return _sort_split_score_rows(formatted)


def _format_case_note(text: str, symbol_names: dict[str, str]) -> str:
    """absdiff の大小向き note を、比較記号を保って表示する。"""

    for operator in (">=", "<="):
        if operator not in text:
            continue
        left, right = text.split(operator, maxsplit=1)
        return f"{_rename_text(left, symbol_names)}{operator}{_rename_text(right, symbol_names)}"
    return _rename_text(text, symbol_names)


def _rename_maxmodmin_expression(text: str, symbol_names: dict[str, str]) -> str:
    """maxmodmin の人工 `%` operator と raw `%` symbol を分けて表示する。"""

    left_and_right, separator, target = text.partition("=")
    left, op_separator, right = left_and_right.partition("%")
    if not separator or not op_separator:
        return _rename_text(text, symbol_names)
    return (
        f"{_rename_text(left, symbol_names)}%{_rename_text(right, symbol_names)}={_rename_text(target, symbol_names)}"
    )


def _sort_split_score_rows(lines: list[str]) -> list[str]:
    """ctx score table の行を表示 label の lex 順へ並べる。"""

    sorted_lines: list[str] = []
    index = 0
    while index < len(lines):
        sorted_lines.append(lines[index])
        if lines[index] != "ctx eff ctx_span pair_span s":
            index += 1
            continue
        index += 1
        rows: list[str] = []
        while index < len(lines) and _looks_like_split_score_row(lines[index]):
            rows.append(lines[index])
            index += 1
        sorted_lines.extend(sorted(rows, key=lambda row: row.split(" ", 1)[0]))
    return sorted_lines


def _rename_algebra_expression(text: str, symbol_names: dict[str, str], offset_symbol: str | None = None) -> str:
    """生成した algebra 式の構文記号を残し、変数だけ置換する。"""

    syntax = set("0123456789+-=*, ")
    reserved_words = {
        "ceil",
        "floor",
        "target",
        "ctx",
        "pair",
        "cap",
        "gcd",
        "divides",
        "in",
        "range",
        "min",
        "max",
        "of",
        "after",
        "each",
        "row",
    }
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isalpha():
            end = index + 1
            while end < len(text) and text[end].isalpha():
                end += 1
            token = text[index:end]
            if token in reserved_words:
                chars.append(token)
            elif token == "o" and offset_symbol is not None:
                chars.append(offset_symbol)
            elif len(token) == 1:
                chars.append(symbol_names.get(token, token))
            else:
                chars.extend(symbol_names.get(token_char, token_char) for token_char in token)
            index = end
            continue
        if char == TRACE_OPEN_PAREN:
            chars.append("(")
        elif char == TRACE_CLOSE_PAREN:
            chars.append(")")
        elif char == TRACE_DIV:
            chars.append("/")
        elif char == TRACE_LE:
            chars.append("<=")
        elif char in syntax:
            chars.append(char)
        else:
            chars.append(symbol_names.get(char, char))
        index += 1
    return "".join(chars)


def _rename_note_symbols(note: str, symbol_names: dict[str, str], offset_symbol: str | None = None) -> str:
    """note 内の context/pair symbol だけを置換する。"""

    if note.startswith("solve ") and " | ctx " in note:
        has_colon = note.endswith(":")
        body = note.removesuffix(":").removeprefix("solve ")
        prefix, context = body.split(" | ctx ", 1)
        suffix = ":" if has_colon else ""
        return f"solve {_rename_text(prefix, symbol_names)} | ctx {_rename_text(context, symbol_names)}{suffix}"
    if note.startswith("Choose solve ") and ", ctx " in note:
        body = note.removeprefix("Choose solve ").removesuffix(".")
        solve_text, context_text = body.split(", ctx ", 1)
        return f"Choose solve {_rename_text(solve_text, symbol_names)}, ctx {_rename_text(context_text, symbol_names)}."
    if note.startswith("Choose solve ") and note.endswith("; existing rows supply ctx."):
        solve_text = note.removeprefix("Choose solve ").removesuffix("; existing rows supply ctx.")
        return f"Choose solve {_rename_text(solve_text, symbol_names)}; existing rows supply ctx."
    if note.startswith("Choose ctx "):
        context_text = note.removeprefix("Choose ctx ").removesuffix(".")
        renamed = _rename_context_label(context_text, symbol_names)
        return f"Choose ctx {renamed}."
    if note.startswith("case "):
        case_text = note.removeprefix("case ")
        if ">=" in case_text:
            left, right = case_text.split(">=", 1)
            return f"case {_rename_algebra_expression(left, symbol_names, offset_symbol)}>={_rename_algebra_expression(right, symbol_names, offset_symbol)}"
        if "<=" in case_text:
            left, right = case_text.split("<=", 1)
            return f"case {_rename_algebra_expression(left, symbol_names, offset_symbol)}<={_rename_algebra_expression(right, symbol_names, offset_symbol)}"
        return "case " + _rename_text(case_text, symbol_names)
    if note.startswith("fix ") and ", solve " in note:
        fixed, solved = note.removeprefix("fix ").split(", solve ", 1)
        return f"fix {_rename_text(fixed, symbol_names)}, solve {_rename_text(solved, symbol_names)}"
    if note.startswith("vary "):
        varying = note.removeprefix("vary ")
        return f"vary {_rename_text(varying, symbol_names)}"
    if note.startswith("Use ") and note.endswith(" first:"):
        symbol = note.removeprefix("Use ").removesuffix(" first:")
        return f"Use {_rename_text(symbol, symbol_names)} first:"
    if note.startswith("Use ") and note.endswith(":"):
        symbol = note.removeprefix("Use ").removesuffix(":")
        return f"Use {_rename_text(symbol, symbol_names)}:"
    if note.startswith("Scan ") and "; compute " in note and note.endswith("."):
        body = note.removeprefix("Scan ").removesuffix(".")
        first, second = body.split("; compute ", 1)
        return f"Scan {_rename_text(first, symbol_names)}; compute {_rename_text(second, symbol_names)}."
    if note.startswith("s="):
        return "s=" + _rename_algebra_expression(note.removeprefix("s="), symbol_names, offset_symbol)
    if _looks_like_mul_split_score_row(note):
        solve_text, context_text, rest = note.split(" ", 2)
        renamed_context = context_text if context_text in {"-", "row"} else _rename_text(context_text, symbol_names)
        return f"{_rename_text(solve_text, symbol_names)} {renamed_context} {rest}"
    if _looks_like_maxmodmin_value_count_row(note):
        value_text, count = note.split(" ", 1)
        return f"{_rename_text(value_text, symbol_names)} {count}"
    if _looks_like_maxmodmin_split_score_row(note):
        side, solve_text, context_text, expression, score = note.split(" ", 4)
        renamed_context = ",".join(_rename_text(part, symbol_names) for part in context_text.split(","))
        return f"{side} {solve_text} {renamed_context} {_rename_maxmodmin_score_expression(expression, symbol_names)} {score}"
    if note.startswith("max=") and " solve=" in note:
        return note
    if _looks_like_split_score_row(note):
        context, rest = note.split(" ", 1)
        renamed = _rename_context_label(context, symbol_names)
        return f"{renamed} {rest}"
    if note.startswith(("ctx=", "pair=", "target=")):
        label, expression = note.split("=", 1)
        return f"{label}={_rename_algebra_expression(expression, symbol_names, offset_symbol)}"
    if note.startswith("ctx+pair="):
        expression = note.removeprefix("ctx+pair=")
        return f"ctx+pair={_rename_algebra_expression(expression, symbol_names, offset_symbol)}"
    if TRACE_LE in note:
        return "<=".join(_rename_algebra_expression(part, symbol_names, offset_symbol) for part in note.split(TRACE_LE))
    if note.startswith("gcd(") and " divides " in note:
        left, right = note.split(" divides ", 1)
        return f"{_rename_gcd_call(left, symbol_names, offset_symbol)} divides {_rename_algebra_expression(right, symbol_names, offset_symbol)}"
    if note.startswith("gcd(") and "=" in note:
        left, right = note.split("=", 1)
        return f"{_rename_gcd_call(left, symbol_names, offset_symbol)}={_rename_algebra_expression(right, symbol_names, offset_symbol)}"
    if " divisible by " in note:
        left, right = note.split(" divisible by ", 1)
        return f"{_rename_algebra_expression(left, symbol_names, offset_symbol)} divisible by {_rename_algebra_expression(right, symbol_names, offset_symbol)}"
    if note.startswith("min/max of "):
        return "min/max of " + _rename_algebra_expression(note.removeprefix("min/max of "), symbol_names, offset_symbol)
    if "≡" in note and " mod" in note:
        left, rest = note.split("≡", 1)
        right, mod_text = rest.split(" mod", 1)
        return f"{_rename_algebra_expression(left, symbol_names, offset_symbol)}≡{_rename_algebra_expression(right, symbol_names, offset_symbol)} mod{mod_text}"
    if "=" in note and not note.startswith(("rule_cost", "pivot_cost", "pivot_score")):
        left, right = note.split("=", 1)
        return f"{_rename_algebra_expression(left, symbol_names, offset_symbol)}={_rename_algebra_expression(right, symbol_names, offset_symbol)}"
    if note.startswith("context="):
        return "context=" + _rename_text(note.removeprefix("context="), symbol_names)
    if note.startswith("pair="):
        pair_text, separator, rest = note.partition(" ")
        renamed_pair = "pair=" + _rename_text(pair_text.removeprefix("pair="), symbol_names)
        return renamed_pair + (separator + rest if separator else "")
    return note


def _rename_context_label(context_text: str, symbol_names: dict[str, str]) -> str:
    """m=5 の context 解法順だけ残し、短い context は従来通り lex 表示にする。"""

    renamed = _rename_text(context_text, symbol_names)
    if len(renamed) <= 2:
        return "".join(sorted(renamed))
    return renamed


def _rename_gcd_call(text: str, symbol_names: dict[str, str], offset_symbol: str | None = None) -> str:
    """gcd の絶対値バーを保ったまま、中の symbol だけを置換する。"""

    if not text.startswith("gcd(") or not text.endswith(")"):
        return _rename_algebra_expression(text, symbol_names, offset_symbol)
    body = text.removeprefix("gcd(").removesuffix(")")
    args = body.split(",")
    renamed_args = []
    for arg in args:
        if arg.startswith("|") and arg.endswith("|"):
            renamed_args.append("|" + _rename_algebra_expression(arg[1:-1], symbol_names, offset_symbol) + "|")
        else:
            renamed_args.append(_rename_algebra_expression(arg, symbol_names, offset_symbol))
    return f"gcd({','.join(renamed_args)})"


def _looks_like_split_score_row(note: str) -> bool:
    """ctx score table のデータ行か判定する。"""

    parts = note.split()
    return len(parts) == 5 and parts[1].isdigit() and parts[2].isdigit() and parts[3].isdigit() and parts[4].isdigit()


def _looks_like_mul_split_score_row(note: str) -> bool:
    """mul split score table のデータ行か判定する。"""

    parts = note.split()
    return len(parts) == 6 and parts[2].isdigit() and parts[3].isdigit() and parts[4].isdigit() and parts[5].isdigit()


def _looks_like_maxmodmin_value_count_row(note: str) -> bool:
    """maxmodmin の value count 行か判定する。"""

    parts = note.split()
    return len(parts) == 2 and parts[1].isdigit()


def _looks_like_maxmodmin_split_score_row(note: str) -> bool:
    """maxmodmin split score table のデータ行か判定する。"""

    parts = note.split()
    if len(parts) != 5 or not parts[4].isdigit():
        return False
    return parts[0] in {"left", "right"} and parts[1] in {"rem", "min", "max"} and "," in parts[2]


def _rename_maxmodmin_score_expression(expression: str, symbol_names: dict[str, str]) -> str:
    """maxmodmin score table の式を、quotient k を保ったまま rename する。"""

    renamed: list[str] = []
    for char in expression:
        if char == TRACE_MOD:
            renamed.append("%")
        elif char == "k" or char in "0123456789=+*,":
            renamed.append(char)
        else:
            renamed.append(symbol_names.get(char, char))
    return "".join(renamed)


def _pivot_table_trace_lines(
    *,
    examples: list[Eq],
    mapping_candidates: tuple[dict[str, int], ...],
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str] | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]] | None = None,
    used_indices: set[int] | None = None,
) -> list[str]:
    """互換 template 用の pivot cost table を返す。"""

    lines = ["id pivot_unknown active cost"]
    for eq in examples:
        if used_indices is not None and eq.index in used_indices:
            continue
        active_rules = _active_supported_rules_for_operator(
            eq.op,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator or {},
            rejected_rules_by_operator=rejected_rules_by_operator or {},
        )
        if not active_rules:
            continue
        display_rules = dict(rule_by_operator or {})
        if eq.op not in display_rules and len(active_rules) == 1:
            display_rules[eq.op] = active_rules[0]
        normalized = _normalize_arithmetic_equation(eq, display_rules)
        if normalized is not None:
            unknown_weight = _equation_unknown_weight(normalized, mapping_candidates)
        else:
            unknowns = _unique_non_digit_symbols([eq.a, eq.b, eq.c, eq.d, *eq.rhs])
            unknown_weight = _symbol_unknown_weight(unknowns, mapping_candidates)
        active_count = len(active_rules)
        pivot_cost = 30 * unknown_weight + active_count
        lines.append(
            f"{_equation_label(eq)} {_format_weight(unknown_weight)} {active_count} {_format_weight(pivot_cost)}"
        )
    if len(lines) == 1:
        lines.append("none")
    return lines


def _pivot_score_table_trace_lines(
    *,
    examples: list[Eq],
    query: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str] | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]] | None = None,
    used_indices: set[int] | None = None,
) -> list[str]:
    """pivot-prior template 用の pivot score table を返す。"""

    lines = ["id unknown prior score"]
    for eq in examples:
        if used_indices is not None and eq.index in used_indices:
            continue
        active_rules = _active_supported_rules_for_operator(
            eq.op,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator or {},
            rejected_rules_by_operator=rejected_rules_by_operator or {},
        )
        if not active_rules:
            continue
        display_rules = dict(rule_by_operator or {})
        if eq.op not in display_rules and len(active_rules) == 1:
            display_rules[eq.op] = active_rules[0]
        normalized = _normalize_arithmetic_equation(eq, display_rules)
        if normalized is not None:
            unknown_weight = _equation_unknown_weight(normalized, mapping_candidates)
        else:
            unknowns = _unique_non_digit_symbols([eq.a, eq.b, eq.c, eq.d, *eq.rhs])
            unknown_weight = _symbol_unknown_weight(unknowns, mapping_candidates)
        prior = _operator_pivot_prior(eq.op, query.op)
        pivot_score = _pivot_score(unknown_weight, eq.op, query.op)
        lines.append(
            f"{_equation_label(eq)} {_format_weight(unknown_weight)} {_format_weight(prior)} {_format_weight(pivot_score)}"
        )
    if len(lines) == 1:
        lines.append("none")
    return lines


def _format_weight(value: float) -> str:
    """小数を含む cost 用の数値を短く表示する。"""

    if value.is_integer():
        return str(int(value))
    return f"{value:.10g}"


def _rename_header(
    header: tuple[str, ...],
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> tuple[str, ...]:
    """table header の symbol だけを letter に置き換える。"""

    return tuple(_rename_header_item(item, symbol_names, offset_name_by_key) for item in header)


def _rename_header_item(
    item: str,
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> str:
    """単一 symbol または compact symbol bundle の header 表示名を返す。"""

    if item in symbol_names or _is_offset_key(item):
        return _rename_symbol(item, symbol_names, offset_name_by_key)
    if len(item) > 1 and all(symbol in symbol_names for symbol in item):
        return "".join(_rename_symbol(symbol, symbol_names, offset_name_by_key) for symbol in item)
    return _rename_symbol(item, symbol_names, offset_name_by_key)


def _rename_symbol(
    symbol: str,
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> str:
    """trace に出す単一 symbol 名を返す。"""

    if _is_offset_key(symbol):
        return (offset_name_by_key or {}).get(symbol, "o")
    return symbol_names.get(symbol, symbol)


def _build_symbol_names(
    examples: list[Eq],
    query: Eq,
    selected_steps: list[SelectedStep],
    reserved_names: set[str] | None = None,
) -> dict[str, str]:
    """trace で使う symbol -> letter の対応を決める。"""

    reserved_names = reserved_names or set()
    operator_symbols = {eq.op for eq in examples}
    operator_symbols.add(query.op)
    ordered_symbols: list[str] = []
    for eq in examples:
        _append_symbols(ordered_symbols, eq, operator_symbols)
    _append_symbols(ordered_symbols, query, operator_symbols)
    for step in selected_steps:
        _append_symbols(ordered_symbols, step.normalized.eq, operator_symbols)
    letters = "".join(letter for letter in "abcdefghijklmnopqrstuvwxyz" if letter not in reserved_names)
    return {symbol: letters[index] for index, symbol in enumerate(ordered_symbols)}


def _offset_name_by_key_for_rules(rule_by_operator: dict[str, str]) -> dict[str, str]:
    """現在仮定している rule group から offset 表示名を決める。"""

    names: dict[str, str] = {}
    for operator, rule_name in rule_by_operator.items():
        if not _rule_supports_offset(rule_name):
            continue
        names[_offset_key(operator)] = _offset_display_name_for_rule(rule_name)
    return names


def _offset_display_name_for_rule(rule_name: str) -> str:
    """add 系 offset と mul 系 offset を別の 1 文字で表示する。"""

    group = _rule_group(rule_name)
    if group == "mul":
        return OFFSET_DISPLAY_NAMES[1]
    return OFFSET_DISPLAY_NAMES[0]


def _offset_display_name_for_normalized(
    normalized: NormalizedEq,
    offset_name_by_key: dict[str, str] | None,
) -> str | None:
    """現在の rule attempt で使う offset 表示名を返す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return None
    return (offset_name_by_key or {}).get(_offset_key(normalized.eq.op), "o")


def _append_symbols(ordered_symbols: list[str], eq: Eq, operator_symbols: set[str]) -> None:
    """eq に出る digit symbol を順序保持で追加する。"""

    for symbol in [eq.a, eq.b, eq.c, eq.d, *eq.rhs]:
        if symbol in operator_symbols or symbol in ordered_symbols:
            continue
        ordered_symbols.append(symbol)


def _format_equation(
    eq: Eq,
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str] | None = None,
) -> str:
    """example を trace 用に正規化して表示する。"""

    normalized = _normalize_arithmetic_equation(eq, rule_by_operator)
    if normalized is None:
        return f"{_rename_text(eq.lhs, symbol_names)}={_rename_text(eq.rhs, symbol_names)}"
    return _rename_expression_text(normalized.text, symbol_names)


def _format_query(
    query: Eq,
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str] | None = None,
) -> str:
    """query を trace 用に表示する。"""

    normalized = _normalize_arithmetic_equation(query, rule_by_operator)
    if normalized is None:
        return _rename_text(query.lhs, symbol_names)
    return _rename_text(f"{normalized.left}{normalized.op}{normalized.right}", symbol_names)


def _equation_label(eq: Eq) -> str:
    """prompt 内の equation を A, B, C, ... で参照する。"""

    index = eq.index
    label = ""
    while True:
        label = chr(ord("A") + index % 26) + label
        index = index // 26 - 1
        if index < 0:
            return label


def _query_decode_intro_lines(
    query: Eq,
    symbol_names: dict[str, str],
    rule_by_operator: dict[str, str] | None,
) -> list[str]:
    """query decode の raw / normalized / rule view を返す。"""

    normalized = _normalize_arithmetic_equation(query, rule_by_operator)
    lines = [f"query {_equation_label(query)}"]
    if normalized is None:
        return lines
    lines.append(f"rule {query.op} {normalized.rule_name}")
    lines.append(f"view {_rename_text(f'{normalized.left}{normalized.op}{normalized.right}', symbol_names)}")
    return lines


def _rename_expression_text(text: str, symbol_names: dict[str, str]) -> str:
    """expression text 内の symbol を letter に置き換える。"""

    return _rename_text(text, symbol_names)


def _rename_text(text: str, symbol_names: dict[str, str]) -> str:
    """text 内の known symbol を letter に置き換える。"""

    return "".join(symbol_names.get(char, char) for char in text)


def _rename_assignment(
    assignment: str,
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> str:
    """assignment 文字列を rename する。"""

    if assignment == "none":
        return assignment
    parts: list[str] = []
    for item in assignment.split():
        symbol, digit = item.split("=", 1)
        try:
            value = _format_mapping_value(symbol, int(digit))
        except ValueError:
            value = digit
        parts.append(f"{_rename_symbol(symbol, symbol_names, offset_name_by_key)}={value}")
    return " ".join(parts)


def _format_single_state(
    mapping: dict[str, int],
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> str:
    """単一 mapping を trace 用に表示する。"""

    ordered = [
        (_rename_symbol(symbol, symbol_names, offset_name_by_key), _format_mapping_value(symbol, mapping[symbol]))
        for symbol in sorted(
            mapping,
            key=lambda symbol: _state_display_symbol_sort_key(symbol, symbol_names, offset_name_by_key),
        )
    ]
    if not ordered:
        return "none"
    return " ".join(f"{symbol}={value}" for symbol, value in ordered)


def _format_state_lines(
    mappings: tuple[dict[str, int], ...],
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> list[str]:
    """複数 mapping の現在状態を trace 用に表示する。"""

    context = _state_template_context(mappings, symbol_names, offset_name_by_key)
    if context["empty"]:
        return ["none"]
    lines = [f"fixed {context['fixed']}"]
    varying_header = context["varying_header"]
    varying_row_texts = context["varying_row_texts"]
    if not varying_header:
        return lines
    lines.append("varying")
    lines.append(str(varying_header))
    lines.extend(str(row) for row in varying_row_texts)
    return lines


def _state_template_context(
    mappings: tuple[dict[str, int], ...],
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None = None,
) -> dict[str, object]:
    """Jinja2 template 用の state 表示 context を作る。"""

    if not mappings:
        return {
            "empty": True,
            "fixed": "none",
            "varying_symbols": [],
            "varying_rows": [],
            "varying_header": "",
            "varying_row_texts": [],
        }
    if len(mappings) == 1:
        return {
            "empty": False,
            "fixed": _format_single_state(mappings[0], symbol_names, offset_name_by_key),
            "varying_symbols": [],
            "varying_rows": [],
            "varying_header": "",
            "varying_row_texts": [],
        }

    common = _common_mapping(mappings)
    varying_symbols = tuple(
        sorted(
            _varying_mapping_symbols(mappings),
            key=lambda symbol: _state_display_symbol_sort_key(symbol, symbol_names, offset_name_by_key),
        )
    )
    if not varying_symbols:
        return {
            "empty": False,
            "fixed": _format_single_state(common, symbol_names, offset_name_by_key),
            "varying_symbols": [],
            "varying_rows": [],
            "varying_header": "",
            "varying_row_texts": [],
        }
    display_symbols = [_rename_symbol(symbol, symbol_names, offset_name_by_key) for symbol in varying_symbols]
    rows = [
        row
        for _key, row in sorted(
            (
                (
                    _state_row_sort_key(mapping, varying_symbols),
                    [_format_mapping_value(symbol, mapping[symbol]) if symbol in mapping else "none" for symbol in varying_symbols],
                )
                for mapping in mappings
            ),
            key=lambda item: item[0],
        )
    ]
    return {
        "empty": False,
        "fixed": _format_single_state(common, symbol_names, offset_name_by_key),
        "varying_symbols": display_symbols,
        "varying_rows": rows,
        "varying_header": _compact_state_cells(display_symbols),
        "varying_row_texts": [_compact_state_cells(row) for row in rows],
    }


def _compact_state_cells(cells: list[str]) -> str:
    """1 文字 cell だけの state 表を詰めて表示する。"""

    if cells and all(len(cell) == 1 for cell in cells):
        return "".join(cells)
    return " ".join(cells)


def _common_mapping(mappings: tuple[dict[str, int], ...]) -> dict[str, int]:
    """全 mapping で同じ値を持つ symbol だけを返す。"""

    if not mappings:
        return {}
    symbols = sorted(
        {symbol for mapping in mappings for symbol in mapping},
        key=lambda symbol: _state_display_symbol_sort_key(symbol, {}, None),
    )
    common: dict[str, int] = {}
    for symbol in symbols:
        values = {mapping.get(symbol) for mapping in mappings}
        if len(values) == 1:
            value = next(iter(values))
            if value is not None:
                common[symbol] = value
    return common


def _state_row_sort_key(mapping: dict[str, int], symbols: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    """varying state の row を、表示 symbol 順に実値昇順で並べる key を返す。"""

    key: list[tuple[int, int]] = []
    for symbol in symbols:
        if symbol not in mapping:
            key.append((1, 0))
            continue
        if _is_offset_key(symbol):
            key.append((0, _offset_display_sort_value(mapping[symbol])))
            continue
        key.append((0, mapping[symbol]))
    return tuple(key)


def _offset_display_sort_value(value: int) -> int:
    """offset の表示順を 0,p,m にそろえる。"""

    if value == 0:
        return 0
    if value > 0:
        return 1
    return 2


def _state_display_symbol_sort_key(
    symbol: str,
    symbol_names: dict[str, str],
    offset_name_by_key: dict[str, str] | None,
) -> tuple[int, str]:
    """state 表示の symbol を、表示名の `u/v -> alphabetic` 順にする。"""

    display = _rename_symbol(symbol, symbol_names, offset_name_by_key)
    if display == "u":
        return (0, display)
    if display == "v":
        return (1, display)
    return (2, display)


def _format_mapping_value(symbol: str, value: int) -> str:
    """mapping value を trace 表示向けに整える。"""

    if _is_offset_key(symbol):
        return _format_offset_value(value)
    return str(value)


def _format_offset_value(value: int) -> str:
    """offset 値を 1 文字の trace 表示へ変換する。"""

    if value > 0:
        return "p"
    if value < 0:
        return "m"
    return "0"


__all__ = [
    "SYMBOLIC_REDUCER_EXHAUSTIVE_U4_PRECHECK_TRACE_TEMPLATE_PATH",
    "SYMBOLIC_REDUCER_EXHAUSTIVE_U4_TRACE_TEMPLATE_PATH",
    "SYMBOLIC_REDUCER_TRACE_TEMPLATE_PATH",
    "build_symbolic_reducer_solve_details",
    "build_symbolic_reducer_template_variables",
    "render_symbolic_reducer_trace_lines",
    "solve_equation_transformation_symbolic_reducer_catalog_pivot_details",
    "solve_equation_transformation_symbolic_reducer_details",
    "solve_equation_transformation_symbolic_reducer_exhaustive_upto4_details",
    "_format_reduce_notes",
]


def solve_equation_transformation_symbolic_reducer_details(prompt: str) -> EquationTransformationSolveDetails:
    """prompt を solver core で解き、Jinja2 trace を返す。"""

    return build_symbolic_reducer_solve_details(reducer.solve_equation_transformation_symbolic_reducer_result(prompt))


def solve_equation_transformation_symbolic_reducer_catalog_pivot_details(
    prompt: str,
) -> EquationTransformationSolveDetails:
    """catalog local rows pivot の symbolic reducer trace を返す。"""

    return build_symbolic_reducer_solve_details(
        reducer.solve_equation_transformation_symbolic_reducer_catalog_pivot_result(prompt)
    )


def solve_equation_transformation_symbolic_reducer_exhaustive_upto4_details(
    prompt: str,
) -> EquationTransformationSolveDetails:
    """unknown<=4 全列挙 strategy の symbolic reducer trace を返す。"""

    return build_symbolic_reducer_solve_details(
        reducer.solve_equation_transformation_symbolic_reducer_exhaustive_upto4_result(prompt),
        template_path=SYMBOLIC_REDUCER_EXHAUSTIVE_U4_TRACE_TEMPLATE_PATH,
    )
