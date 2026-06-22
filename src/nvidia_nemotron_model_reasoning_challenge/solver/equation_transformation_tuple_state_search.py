from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, StrictUndefined

import nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer as reducer_core
import nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer_trace as reducer_trace
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    EquationTransformationSolveDetails,
)

QUERY_PREFIX = "Now, determine the result for:"
REPO_ROOT = Path(__file__).resolve().parents[3]
TUPLE_STATE_SEARCH_TRACE_TEMPLATE_PATH = (
    REPO_ROOT
    / "configs/generate/templates/equation_transformation/"
    "trace_reasoning_symbolic_reducer_search_order_tuple_state_en_v1.j2"
)

RULE_MUL = "mul"
RULE_MUL_P1 = "mul_p1"
RULE_MUL_M1 = "mul_m1"
RULE_ADD = "add"
RULE_ADD_P1 = "add_p1"
RULE_ADD_M1 = "add_m1"
RULE_SUB = "sub"
RULE_FLIP_MUL = "flip_mul"
RULE_FLIP_MUL_P1 = "flip_mul_p1"
RULE_FLIP_MUL_M1 = "flip_mul_m1"
RULE_FLIP_ADD = "flip_add"
RULE_FLIP_ADD_P1 = "flip_add_p1"
RULE_FLIP_ADD_M1 = "flip_add_m1"
RULE_MAXMODMIN = "maxmodmin"
RULE_FLIP_MAXMODMIN = "flip_maxmodmin"
RULE_ABSDIFF = "absdiff"
RULE_ABSDIFF_PREFIX = "absdiff_prefix"
RULE_FLIP_ABSDIFF = "flip_absdiff"
RULE_FLIP_ABSDIFF_PREFIX = "flip_absdiff_prefix"
RULE_FLIP_ABSDIFF_SUFFIX = "flip_absdiff_suffix"
SUB_RULE_PREFIX = "flip_sub_prefix"
SUB_RULE_SUFFIX = "flip_sub_suffix"

ARITHMETIC_RULE_ORDER = (
    RULE_MUL,
    RULE_MUL_P1,
    RULE_MUL_M1,
    RULE_FLIP_MUL,
    RULE_FLIP_MUL_P1,
    RULE_FLIP_MUL_M1,
    RULE_ADD,
    RULE_ADD_P1,
    RULE_ADD_M1,
    RULE_FLIP_ADD,
    RULE_FLIP_ADD_P1,
    RULE_FLIP_ADD_M1,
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
JOIN_RULE_ORDER = ("join", "join_swap")
SURFACE_PRIOR_QUERY_OPERATORS = frozenset({"+", "-", "*"})
DIGIT_ORDER_ASC = tuple(range(10))
DIGIT_ORDER_DESC = tuple(range(9, -1, -1))


@dataclass(frozen=True)
class TupleStateEq:
    """5 文字 lhs の equation 1 本を表す。"""

    lhs: str
    rhs: str
    op: str
    a: str
    b: str
    c: str
    d: str
    index: int


@dataclass(frozen=True)
class TupleStateNormalizedEq:
    """tuple-state search の rule 適用後 equation を表す。"""

    eq: TupleStateEq
    rule_name: str
    left: str
    op: str
    right: str
    target: str

    @property
    def text(self) -> str:
        """trace 用の正規化済み equation 文字列を返す。"""

        return f"{self.left}{self.op}{self.right}={self.target}"


NormalizeRuleFn = Callable[["TupleStateRuleSpec", TupleStateEq, dict[str, str] | None], TupleStateNormalizedEq]


@dataclass(frozen=True)
class TupleStateRuleSpec:
    """tuple-state search 用 rule の metadata と正規化処理をまとめる。"""

    name: str
    group: str
    normalizer: NormalizeRuleFn
    outputs_reversed: bool = False
    offset: int = 0
    can_emit_prefix_sign: bool = False
    can_emit_suffix_sign: bool = False

    def normalize(
        self,
        eq: TupleStateEq,
        rule_by_operator: dict[str, str] | None = None,
    ) -> TupleStateNormalizedEq:
        """この rule を eq に適用した正規化済み equation を返す。"""

        return self.normalizer(self, eq, rule_by_operator)


@dataclass(frozen=True)
class RhsView:
    """RHS の operator marker と本体を分けた表現。"""

    edge: str
    magnitude: str


@dataclass(frozen=True)
class QueryEvaluation:
    """query 評価結果を保持する。"""

    prediction: str | None
    value_text: str | None
    answer_digits: str | None
    missing_digits: tuple[int, ...] = ()


@dataclass(frozen=True)
class TupleStateCandidateRow:
    """注目式 1 本の tuple/state 行と対応 mapping 群を表す。"""

    tuple_text: str
    state_text: str
    mappings: tuple[dict[str, int], ...]


@dataclass(frozen=True)
class TupleStateSearchAttempt:
    """trace に出す search attempt 1 回分を表す。"""

    index: int
    equation: TupleStateEq
    rule_name: str
    reason: str
    normalized: TupleStateNormalizedEq
    rows: tuple[dict[str, str], ...]
    keep_row_ids: tuple[str, ...]
    rows_listed: int
    rows_keep: int
    rows_drop: int
    status: str
    state_after: tuple[dict[str, int], ...]


@dataclass(frozen=True)
class TupleStateSearchLogEntry:
    """DFS が実際に入った branch と戻りを trace 用に保持する。"""

    kind: str
    attempt_id: int
    depth: int
    parent_attempt_id: int | None
    attempt: TupleStateSearchAttempt | None = None
    decision: str | None = None
    order_rows: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class _CoreRuleTraceContext:
    """core の rule event と、その直前の branch state を保持する。"""

    step: reducer_core.SelectedStep
    event: reducer_core.SearchLogEntry | None
    selected_mode: str | None
    preferred_rule_by_operator: dict[str, str]
    selected_rule_by_operator: dict[str, str]
    rejected_rules_by_operator: dict[str, dict[str, str]]
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None


@dataclass(frozen=True)
class _CoreCandidateOrderItem:
    """core trace 用 Candidate order の 1 行分を保持する。"""

    rule_name: str
    rows_keep: int
    rows_listed: int
    eq_index: int
    rule_order: int
    status: str
    reason: str
    attempt: TupleStateSearchAttempt | None = None


@dataclass
class _CoreReplayState:
    """core search_log を tuple/state trace として再生するための branch state。"""

    previous_mappings: tuple[dict[str, int], ...]
    selected_mode: str | None
    selected_rule_by_operator: dict[str, str]
    rejected_rules_by_operator: dict[str, dict[str, str]]
    parent_attempt_id: int | None


@dataclass(frozen=True)
class TupleStateSearchResult:
    """tuple-state search の結果と trace 用 state を保持する。"""

    prediction: str | None
    trace_kind: str
    examples: tuple[TupleStateEq, ...] = ()
    query: TupleStateEq | None = None
    selected_steps: tuple[TupleStateSearchAttempt, ...] = ()
    search_log: tuple[TupleStateSearchLogEntry, ...] = ()
    final_mapping: dict[str, int] | None = None
    rule_by_operator: dict[str, str] | None = None
    join_candidates_by_operator: dict[str, frozenset[str]] | None = None
    core_result: object | None = None
    message: str | None = None


@dataclass(frozen=True)
class _SearchPath:
    """再帰 search が見つけた解候補を保持する。"""

    prediction: str
    query_mapping: dict[str, int]
    steps: tuple[TupleStateSearchAttempt, ...]
    rule_by_operator: dict[str, str]


def _normalize_mul_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """通常向きの掛け算 rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="*", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_mul_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """flip 向きの掛け算 rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(
        eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="*", right=eq.d + eq.c, target=eq.rhs[::-1]
    )


def _normalize_add_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """通常向きの足し算 rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="+", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_add_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """flip 向きの足し算 rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(
        eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="+", right=eq.d + eq.c, target=eq.rhs[::-1]
    )


def _normalize_sub_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """通常向きの引き算 rule を正規化する。"""

    del rule_by_operator
    if eq.rhs.startswith(eq.op):
        return TupleStateNormalizedEq(
            eq=eq, rule_name=spec.name, left=eq.c + eq.d, op="-", right=eq.a + eq.b, target=eq.rhs[1:]
        )
    return TupleStateNormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="-", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_marked_sub_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """flip 向きで operator marker を持てる引き算 rule を正規化する。"""

    selected_rule = _selected_marked_sub_rule(eq, spec.name, rule_by_operator)
    if selected_rule == SUB_RULE_SUFFIX and eq.rhs.endswith(eq.op):
        return TupleStateNormalizedEq(
            eq=eq, rule_name=spec.name, left=eq.d + eq.c, op="-", right=eq.b + eq.a, target=eq.rhs[:-1][::-1]
        )
    if selected_rule == SUB_RULE_PREFIX and eq.rhs.startswith(eq.op):
        return TupleStateNormalizedEq(
            eq=eq, rule_name=spec.name, left=eq.d + eq.c, op="-", right=eq.b + eq.a, target=eq.rhs[1:][::-1]
        )
    return TupleStateNormalizedEq(eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="-", right=eq.d + eq.c, target=eq.rhs[::-1])


def _normalize_absdiff_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """通常向きの絶対差 rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(
        eq=eq,
        rule_name=spec.name,
        left=eq.a + eq.b,
        op="-",
        right=eq.c + eq.d,
        target=_rhs_view(eq).magnitude,
    )


def _normalize_flip_absdiff_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """flip 向きの絶対差 rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(
        eq=eq,
        rule_name=spec.name,
        left=eq.b + eq.a,
        op="-",
        right=eq.d + eq.c,
        target=_rhs_view(eq).magnitude[::-1],
    )


def _normalize_maxmodmin_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """通常向きの max mod min rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="%", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_maxmodmin_rule(
    spec: TupleStateRuleSpec,
    eq: TupleStateEq,
    rule_by_operator: dict[str, str] | None,
) -> TupleStateNormalizedEq:
    """flip 向きの max mod min rule を正規化する。"""

    del rule_by_operator
    return TupleStateNormalizedEq(
        eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="%", right=eq.d + eq.c, target=eq.rhs[::-1]
    )


TUPLE_STATE_RULE_SPECS: dict[str, TupleStateRuleSpec] = {
    RULE_MUL: TupleStateRuleSpec(RULE_MUL, "mul", _normalize_mul_rule),
    RULE_MUL_P1: TupleStateRuleSpec(RULE_MUL_P1, "mul", _normalize_mul_rule, offset=1),
    RULE_MUL_M1: TupleStateRuleSpec(RULE_MUL_M1, "mul", _normalize_mul_rule, offset=-1),
    RULE_FLIP_MUL: TupleStateRuleSpec(RULE_FLIP_MUL, "mul", _normalize_flip_mul_rule, outputs_reversed=True),
    RULE_FLIP_MUL_P1: TupleStateRuleSpec(
        RULE_FLIP_MUL_P1, "mul", _normalize_flip_mul_rule, outputs_reversed=True, offset=1
    ),
    RULE_FLIP_MUL_M1: TupleStateRuleSpec(
        RULE_FLIP_MUL_M1, "mul", _normalize_flip_mul_rule, outputs_reversed=True, offset=-1
    ),
    RULE_ADD: TupleStateRuleSpec(RULE_ADD, "add", _normalize_add_rule),
    RULE_ADD_P1: TupleStateRuleSpec(RULE_ADD_P1, "add", _normalize_add_rule, offset=1),
    RULE_ADD_M1: TupleStateRuleSpec(RULE_ADD_M1, "add", _normalize_add_rule, offset=-1),
    RULE_FLIP_ADD: TupleStateRuleSpec(RULE_FLIP_ADD, "add", _normalize_flip_add_rule, outputs_reversed=True),
    RULE_FLIP_ADD_P1: TupleStateRuleSpec(
        RULE_FLIP_ADD_P1, "add", _normalize_flip_add_rule, outputs_reversed=True, offset=1
    ),
    RULE_FLIP_ADD_M1: TupleStateRuleSpec(
        RULE_FLIP_ADD_M1, "add", _normalize_flip_add_rule, outputs_reversed=True, offset=-1
    ),
    RULE_SUB: TupleStateRuleSpec(RULE_SUB, "sub", _normalize_sub_rule),
    SUB_RULE_PREFIX: TupleStateRuleSpec(
        SUB_RULE_PREFIX,
        "marked_sub",
        _normalize_flip_marked_sub_rule,
        outputs_reversed=True,
        can_emit_prefix_sign=True,
    ),
    SUB_RULE_SUFFIX: TupleStateRuleSpec(
        SUB_RULE_SUFFIX,
        "marked_sub",
        _normalize_flip_marked_sub_rule,
        outputs_reversed=True,
        can_emit_suffix_sign=True,
    ),
    RULE_ABSDIFF: TupleStateRuleSpec(RULE_ABSDIFF, "sub", _normalize_absdiff_rule),
    RULE_ABSDIFF_PREFIX: TupleStateRuleSpec(
        RULE_ABSDIFF_PREFIX, "sub", _normalize_absdiff_rule, can_emit_prefix_sign=True
    ),
    RULE_FLIP_ABSDIFF: TupleStateRuleSpec(
        RULE_FLIP_ABSDIFF, "sub", _normalize_flip_absdiff_rule, outputs_reversed=True
    ),
    RULE_FLIP_ABSDIFF_PREFIX: TupleStateRuleSpec(
        RULE_FLIP_ABSDIFF_PREFIX,
        "sub",
        _normalize_flip_absdiff_rule,
        outputs_reversed=True,
        can_emit_prefix_sign=True,
    ),
    RULE_FLIP_ABSDIFF_SUFFIX: TupleStateRuleSpec(
        RULE_FLIP_ABSDIFF_SUFFIX,
        "sub",
        _normalize_flip_absdiff_rule,
        outputs_reversed=True,
        can_emit_suffix_sign=True,
    ),
    RULE_MAXMODMIN: TupleStateRuleSpec(RULE_MAXMODMIN, "sub", _normalize_maxmodmin_rule),
    RULE_FLIP_MAXMODMIN: TupleStateRuleSpec(
        RULE_FLIP_MAXMODMIN, "sub", _normalize_flip_maxmodmin_rule, outputs_reversed=True
    ),
}


def solve_equation_transformation_tuple_state_search(prompt: str) -> str | None:
    """tuple-state search で pure-symbol equation transformation を解く。"""

    return solve_equation_transformation_tuple_state_search_result(prompt).prediction


def solve_equation_transformation_tuple_state_search_details(prompt: str) -> EquationTransformationSolveDetails:
    """tuple-state search の trace 付き詳細を返す。"""

    result = solve_equation_transformation_tuple_state_search_result(prompt)
    return EquationTransformationSolveDetails(
        prediction=result.prediction,
        trace_lines=render_tuple_state_search_trace_lines(result),
    )


def solve_equation_transformation_tuple_state_search_result(prompt: str) -> TupleStateSearchResult:
    """solver core は reducer に委譲し、tuple/state は trace 表示だけで使う。"""

    core_result = reducer_core.solve_equation_transformation_symbolic_reducer_result(prompt)
    return _tuple_state_result_from_core(core_result)


def _tuple_state_result_from_core(
    core_result: reducer_core.SymbolicReducerSolveResult,
) -> TupleStateSearchResult:
    """reducer core の結果を tuple-state trace renderer 用 result に変換する。"""

    examples = tuple(_tuple_eq_from_core(eq) for eq in core_result.examples)
    query = _tuple_eq_from_core(core_result.query) if core_result.query is not None else None
    join_candidates_by_operator = core_result.join_candidates_by_operator
    if join_candidates_by_operator is None and query is not None:
        join_candidates_by_operator = _collect_join_candidates_by_operator(list(examples))
    final_mapping = _mapping_without_internal_keys(core_result.final_mapping or {})
    return TupleStateSearchResult(
        prediction=core_result.prediction,
        trace_kind=core_result.trace_kind,
        examples=examples,
        query=query,
        selected_steps=(),
        search_log=(),
        final_mapping=final_mapping,
        rule_by_operator=_tuple_rule_map_from_core(core_result.rule_by_operator or {}, core_result.final_mapping or {}),
        join_candidates_by_operator=join_candidates_by_operator,
        core_result=core_result,
        message=core_result.message,
    )


def _tuple_eq_from_core(eq: reducer_core.Eq) -> TupleStateEq:
    """reducer の Eq を tuple-state 側の Eq に写す。"""

    return TupleStateEq(
        lhs=eq.lhs,
        rhs=eq.rhs,
        op=eq.op,
        a=eq.a,
        b=eq.b,
        c=eq.c,
        d=eq.d,
        index=eq.index,
    )


def _mapping_without_internal_keys(mapping: dict[str, int]) -> dict[str, int]:
    """offset など digit symbol ではない内部 key を除く。"""

    return {symbol: value for symbol, value in mapping.items() if not symbol.startswith("__")}


def _tuple_rule_map_from_core(rule_by_operator: dict[str, str], mapping: dict[str, int]) -> dict[str, str]:
    """reducer の rule map を tuple-state の rule 名へ写す。"""

    converted: dict[str, str] = {}
    for operator, rule_name in rule_by_operator.items():
        converted[operator] = _tuple_rule_name_from_core_rule_and_offset(
            rule_name,
            mapping.get(_core_offset_key(operator), 0),
        )
    return converted


def _core_offset_key(operator: str) -> str:
    """reducer core が使う operator 別 offset key を返す。"""

    return f"{reducer_core.OFFSET_KEY_PREFIX}{operator}"


def _tuple_rule_name_from_core_rule_and_offset(rule_name: str, offset: int | None) -> str:
    """offset 付き reducer rule を tuple-state の pm1 rule 名へ変換する。"""

    if offset == 1:
        return {
            RULE_ADD: RULE_ADD_P1,
            RULE_FLIP_ADD: RULE_FLIP_ADD_P1,
            RULE_MUL: RULE_MUL_P1,
            RULE_FLIP_MUL: RULE_FLIP_MUL_P1,
        }.get(rule_name, rule_name)
    if offset == -1:
        return {
            RULE_ADD: RULE_ADD_M1,
            RULE_FLIP_ADD: RULE_FLIP_ADD_M1,
            RULE_MUL: RULE_MUL_M1,
            RULE_FLIP_MUL: RULE_FLIP_MUL_M1,
        }.get(rule_name, rule_name)
    return rule_name


def render_tuple_state_search_trace_lines(
    result: TupleStateSearchResult,
    *,
    template_path: Path = TUPLE_STATE_SEARCH_TRACE_TEMPLATE_PATH,
) -> tuple[str, ...]:
    """tuple-state search result を Jinja2 trace 行に変換する。"""

    template_text = template_path.read_text(encoding="utf-8")
    environment = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
    template = environment.from_string(template_text)
    rendered = template.render(**build_tuple_state_search_template_variables(result))
    return tuple(rendered.rstrip("\n").splitlines())


def build_tuple_state_search_template_variables(result: TupleStateSearchResult) -> dict[str, object]:
    """tuple-state search template に渡す構造化変数を作る。"""

    if result.trace_kind == "message":
        return {"trace_kind": "message", "message": result.message or "No trace"}
    if isinstance(result.core_result, reducer_core.SymbolicReducerSolveResult):
        variables = reducer_trace.build_symbolic_reducer_template_variables(
            result.core_result,
            compact_digit_tables=True,
        )
        if result.core_result.trace_kind == "arithmetic":
            symbol_names = _symbol_names_from_rows(variables.get("symbol_rows", []))
            variables["search_state_rule_lines"] = _tuple_state_rule_trace_lines_from_base(
                variables.get("search_state_rule_lines", [])
            )
            variables["initial_pivot_score_lines"] = _tuple_state_pivot_score_lines_from_base(
                variables.get("initial_pivot_score_lines", [])
            )
            variables["search_log_entries"] = _core_search_log_entry_variables(result.core_result, symbol_names)
            variables["completion_lines"] = _tuple_state_completion_lines_from_base(
                variables.get("completion_lines", []),
                symbol_names,
            )
            query_eval_lines = _tuple_state_query_eval_lines(result, symbol_names)
            if query_eval_lines is not None:
                variables["query_decode_lines"] = query_eval_lines[0]
                variables["query_value_lines"] = query_eval_lines[1]
                variables["query_answer_lines"] = query_eval_lines[2]
        return variables
    if result.query is None:
        return {"trace_kind": "message", "message": "No query"}

    examples = list(result.examples)
    query = result.query
    symbol_names = _build_symbol_names(examples, query)
    split_rows = _split_rows(examples, query)
    normalization_blocks = [_normalization_block(row, symbol_names) for row in [*examples, query]]
    seen_ops = " ".join(_ordered_example_operators(examples))
    join_candidates_by_operator = result.join_candidates_by_operator or _collect_join_candidates_by_operator(examples)
    direct_join_candidates = join_candidates_by_operator.get(query.op, frozenset())
    direct_join_rule = (
        _select_direct_join_trace_rule(direct_join_candidates) if result.trace_kind == "direct_join" else "join"
    )
    variables: dict[str, object] = {
        "trace_kind": result.trace_kind,
        "split_rows": split_rows,
        "normalization_blocks": normalization_blocks,
        "symbol_rows": [{"raw": raw, "name": name} for raw, name in symbol_names.items()],
        "seen_ops": seen_ops,
        "query_op": query.op,
        "reserved_operators": " ".join(_ordered_reserved_operators(examples, query)),
        "operator_scan_rows": _operator_scan_rows_for_join(
            examples=examples,
            query=query,
            join_candidates_by_operator=join_candidates_by_operator,
        ),
        "query_fast_path": {
            "seen": query.op in _ordered_example_operators(examples),
            "candidate": _apply_join_rule(query, "join"),
        },
        "direct_join_rule": direct_join_rule,
        "direct_join_rule_text": _direct_join_rule_text(direct_join_rule),
        "search_state_rule_lines": _rule_table_lines(),
        "search_policy_lines": _search_policy_lines(),
        "search_log_entries": _search_log_entry_variables(result, symbol_names),
        "query_decode_lines": _query_decode_lines(result, symbol_names),
        "completion_lines": [],
        "query_value_lines": _query_value_lines(result),
        "query_answer_lines": _query_answer_lines(result),
        "prediction": result.prediction or "",
    }
    return variables


def _symbol_names_from_rows(rows: object) -> dict[str, str]:
    """reducer trace の symbol_rows から raw->表示名 mapping を復元する。"""

    symbol_names: dict[str, str] = {}
    if not isinstance(rows, list):
        return symbol_names
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw = row.get("raw")
        name = row.get("name")
        if isinstance(raw, str) and isinstance(name, str):
            symbol_names[raw] = name
    return symbol_names


def _tuple_state_rule_trace_lines_from_base(base_lines: object) -> list[str]:
    """reducer の cost 表を tuple-state rule の明示行に変換する。"""

    if not isinstance(base_lines, list):
        return []

    lines: list[str] = []
    row_id = 1
    in_rule_table = False
    in_order_section = False
    current_operator: str | None = None
    expanded_ids_by_operator: dict[str, dict[str, list[int]]] = {}
    for line in base_lines:
        if not isinstance(line, str):
            continue

        parts = line.split()
        if len(parts) >= 2 and parts[1] == "op_prior":
            current_operator = parts[0]
            expanded_ids_by_operator.setdefault(current_operator, {})

        if line == "Rule cost order by operator":
            lines.append(line)
            in_rule_table = False
            in_order_section = True
            continue

        if in_order_section and len(parts) >= 2 and parts[0] in expanded_ids_by_operator:
            expanded_ids: list[int] = []
            for base_id in parts[1:]:
                expanded_ids.extend(expanded_ids_by_operator[parts[0]].get(base_id, []))
            lines.append(f"{parts[0]} {' '.join(str(value) for value in expanded_ids)}")
            continue

        if line == "id rule group len op_prior stat cost active":
            lines.append("id rule group valid op_prior stat total active")
            row_id = 1
            in_rule_table = True
            continue

        if in_rule_table and len(parts) == 8 and parts[0].isdigit():
            _base_id, rule_name, group, len_text, op_prior, stat, cost, active = parts
            new_ids: list[int] = []
            for alias in _tuple_rule_aliases_for_core_rule(rule_name):
                new_ids.append(row_id)
                lines.append(
                    f"{row_id} {alias} {_tuple_trace_rule_group(alias, group)} "
                    f"{len_text} {op_prior} {stat} {cost} {active}"
                )
                row_id += 1
            if current_operator is not None:
                expanded_ids_by_operator.setdefault(current_operator, {})[parts[0]] = new_ids
            continue

        lines.append(line)
    return lines


def _tuple_state_pivot_score_lines_from_base(base_lines: object) -> list[str]:
    """pivot 表の列名を tuple-state trace 向けに明示化する。"""

    if not isinstance(base_lines, list):
        return []
    lines: list[str] = []
    for line in base_lines:
        if not isinstance(line, str):
            continue
        if line == "id unknown prior score":
            lines.append("id unknown_weight operator_bonus score")
            continue
        lines.append(line)
    return lines


def _tuple_state_completion_lines_from_base(base_lines: object, symbol_names: dict[str, str]) -> list[str]:
    """reducer 由来 completion 行から tuple-state に出さない内部 offset assignment を除く。"""

    if not isinstance(base_lines, list):
        return []
    display_symbols = set(symbol_names.values())
    lines: list[str] = []
    for line in base_lines:
        if not isinstance(line, str):
            continue
        parts = line.split()
        if parts and all("=" in part for part in parts):
            kept = [part for part in parts if part.split("=", maxsplit=1)[0] in display_symbols]
            if kept:
                lines.append(" ".join(kept))
            continue
        lines.append(line)
    return lines


def _tuple_state_query_eval_lines(
    result: TupleStateSearchResult,
    symbol_names: dict[str, str],
) -> tuple[list[str], list[str], list[str]] | None:
    """tuple-state rule 名に合わせた query decode / value / answer 行を返す。"""

    query = result.query
    if query is None or result.prediction is None:
        return None
    rule_by_operator = dict(result.rule_by_operator or {})
    rule_name = rule_by_operator.get(query.op)
    if rule_name not in TUPLE_STATE_RULE_SPECS:
        return None
    mapping = dict(result.final_mapping or {})
    normalized = TUPLE_STATE_RULE_SPECS[rule_name].normalize(query, rule_by_operator)
    left_value = _number_value(normalized.left, mapping)
    right_value = _number_value(normalized.right, mapping)
    evaluation = _eval_arithmetic_query(query, mapping, rule_by_operator)
    if left_value is None or right_value is None or evaluation.value_text is None or evaluation.answer_digits is None:
        return None

    left = _rename_value_text(normalized.left, symbol_names)
    right = _rename_value_text(normalized.right, symbol_names)
    query_decode_lines = [
        f"query {_eq_display_label(query)}",
        f"rule {query.op} {rule_name}",
        f"view {_rename_normalized_view_text(normalized, symbol_names)}",
    ]
    query_value_lines = [f"{left}={left_value}", f"{right}={right_value}"]
    query_answer_lines = [
        _format_tuple_query_calculation_line(
            normalized,
            evaluation,
            mapping,
            symbol_names,
        ),
        _format_tuple_answer_digits_line(normalized, evaluation),
        _format_tuple_symbol_decode_line(evaluation, mapping, symbol_names, result.prediction),
    ]
    return query_decode_lines, query_value_lines, query_answer_lines


def _format_tuple_query_calculation_line(
    normalized: TupleStateNormalizedEq,
    evaluation: QueryEvaluation,
    mapping: dict[str, int],
    symbol_names: dict[str, str],
) -> str:
    """tuple-state rule の offset 分離に合わせて query 計算行を返す。"""

    left = _rename_value_text(normalized.left, symbol_names)
    right = _rename_value_text(normalized.right, symbol_names)
    left_value = _number_value(normalized.left, mapping)
    right_value = _number_value(normalized.right, mapping)
    if left_value is None or right_value is None or evaluation.value_text is None:
        return "query calculation unavailable"
    if normalized.op == "%":
        larger = max(left_value, right_value)
        smaller = min(left_value, right_value)
        return f"max({left},{right})%min({left},{right}) = {larger}%{smaller} = {evaluation.value_text}"
    if _is_absdiff_rule(normalized.rule_name):
        return f"|{left}-{right}| = |{left_value}-{right_value}| = {evaluation.value_text}"
    if normalized.op == "-":
        signed_value = left_value - right_value
        if str(signed_value) == evaluation.value_text:
            return f"{left}-{right} = {left_value}-{right_value} = {evaluation.value_text}"
        return f"{left}-{right} = {left_value}-{right_value} = {signed_value}; value = {evaluation.value_text}"
    offset = TUPLE_STATE_RULE_SPECS[normalized.rule_name].offset
    offset_text = "" if offset == 0 else _format_tuple_signed_addend(str(offset))
    return (
        f"{left}{normalized.op}{right}{offset_text} = "
        f"{left_value}{normalized.op}{right_value}{offset_text} = {evaluation.value_text}"
    )


def _format_tuple_answer_digits_line(normalized: TupleStateNormalizedEq, evaluation: QueryEvaluation) -> str:
    """tuple-state query の数値 output 行を返す。"""

    if evaluation.value_text is None or evaluation.answer_digits is None:
        return "output unavailable"
    if TUPLE_STATE_RULE_SPECS[normalized.rule_name].outputs_reversed:
        return f"output = reverse({evaluation.value_text}) = {evaluation.answer_digits}"
    return f"output = {evaluation.value_text}"


def _format_tuple_symbol_decode_line(
    evaluation: QueryEvaluation,
    mapping: dict[str, int],
    symbol_names: dict[str, str],
    prediction: str,
) -> str:
    """answer digit から raw symbol への decode 行を返す。"""

    if evaluation.answer_digits is None:
        return f"decoded output = {prediction}"
    inverse = {digit: symbol for symbol, digit in mapping.items()}
    parts: list[str] = []
    seen_digits: set[str] = set()
    for digit_char in evaluation.answer_digits:
        if digit_char in seen_digits:
            continue
        seen_digits.add(digit_char)
        symbol = inverse.get(int(digit_char))
        if symbol is None:
            return f"decoded output = {prediction}"
        parts.append(f"{digit_char}={_rename_symbol(symbol, symbol_names)}={symbol}")
    return f"{', '.join(parts)}, so {evaluation.answer_digits} -> {prediction}"


def _format_tuple_signed_addend(text: str) -> str:
    """加算・乗算 offset を符号つき項として返す。"""

    if text.startswith("-"):
        return f"+({text})"
    return f"+{text}"


def _tuple_trace_rule_group(rule_name: str, fallback: str) -> str:
    """tuple-state rule の表示用 group を返す。"""

    spec = TUPLE_STATE_RULE_SPECS.get(rule_name)
    return spec.group if spec is not None else fallback


def _solve_arithmetic_tuple_state_search(
    examples: list[TupleStateEq],
    query: TupleStateEq,
    *,
    join_candidates_by_operator: dict[str, frozenset[str]],
) -> TupleStateSearchResult:
    """visible tuple/state row だけで状態を進める arithmetic search を行う。"""

    arithmetic_examples = [
        example for example in examples if not join_candidates_by_operator.get(example.op, frozenset())
    ]
    search_log: list[TupleStateSearchLogEntry] = []
    attempt_counter = [0]
    path = _find_search_path(
        examples=arithmetic_examples,
        query=query,
        used_indices=frozenset(),
        mappings=({},),
        rule_by_operator={},
        step_index=1,
        search_log=search_log,
        attempt_counter=attempt_counter,
        parent_attempt_id=None,
    )
    if path is None:
        return TupleStateSearchResult(
            prediction=None,
            trace_kind="arithmetic",
            examples=tuple(examples),
            query=query,
            selected_steps=(),
            search_log=tuple(search_log),
            final_mapping={},
            rule_by_operator={},
            join_candidates_by_operator=join_candidates_by_operator,
        )
    return TupleStateSearchResult(
        prediction=path.prediction,
        trace_kind="arithmetic",
        examples=tuple(examples),
        query=query,
        selected_steps=path.steps,
        search_log=tuple(search_log),
        final_mapping=path.query_mapping,
        rule_by_operator=path.rule_by_operator,
        join_candidates_by_operator=join_candidates_by_operator,
    )


def _find_search_path(
    *,
    examples: list[TupleStateEq],
    query: TupleStateEq,
    used_indices: frozenset[int],
    mappings: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str],
    step_index: int,
    search_log: list[TupleStateSearchLogEntry],
    attempt_counter: list[int],
    parent_attempt_id: int | None,
) -> _SearchPath | None:
    """visible keep 行だけで進める depth-first search を行う。"""

    evaluation, query_mapping = _eval_unique_query(query, mappings, rule_by_operator)
    if evaluation is not None and evaluation.prediction is not None and query_mapping is not None:
        return _SearchPath(
            prediction=evaluation.prediction,
            query_mapping=query_mapping,
            steps=(),
            rule_by_operator=dict(rule_by_operator),
        )
    if len(used_indices) >= len(examples):
        return None

    attempts: list[tuple[int, int, int, int, TupleStateSearchAttempt]] = []
    for eq in examples:
        if eq.index in used_indices:
            continue
        rules = (rule_by_operator[eq.op],) if eq.op in rule_by_operator else ARITHMETIC_RULE_ORDER
        for rule_order, rule_name in enumerate(rules):
            attempt = _build_attempt(eq, rule_name, mappings, step_index=step_index, reason="visible_rows")
            if attempt.rows_keep:
                attempts.append((attempt.rows_keep, attempt.rows_listed, eq.index, rule_order, attempt))
    ordered_attempts = sorted(attempts, key=lambda item: item[:4])
    if ordered_attempts:
        search_log.append(
            TupleStateSearchLogEntry(
                kind="candidate_order",
                attempt_id=0,
                depth=step_index,
                parent_attempt_id=parent_attempt_id,
                order_rows=_candidate_order_rows(ordered_attempts),
            )
        )
    for _rows_keep, _rows_listed, _eq_index, _rule_order, attempt in ordered_attempts:
        next_rule_by_operator = dict(rule_by_operator)
        if attempt.equation.op in next_rule_by_operator and next_rule_by_operator[attempt.equation.op] != attempt.rule_name:
            continue
        attempt_counter[0] += 1
        attempt_id = attempt_counter[0]
        search_log.append(
            TupleStateSearchLogEntry(
                kind="attempt",
                attempt_id=attempt_id,
                depth=step_index,
                parent_attempt_id=parent_attempt_id,
                attempt=attempt,
            )
        )
        next_rule_by_operator[attempt.equation.op] = attempt.rule_name
        child = _find_search_path(
            examples=examples,
            query=query,
            used_indices=frozenset({*used_indices, attempt.equation.index}),
            mappings=attempt.state_after,
            rule_by_operator=next_rule_by_operator,
            step_index=step_index + 1,
            search_log=search_log,
            attempt_counter=attempt_counter,
            parent_attempt_id=attempt_id,
        )
        if child is not None:
            search_log.append(
                TupleStateSearchLogEntry(
                    kind="branch_result",
                    attempt_id=attempt_id,
                    depth=step_index,
                    parent_attempt_id=parent_attempt_id,
                    decision="accept",
                )
            )
            return _SearchPath(
                prediction=child.prediction,
                query_mapping=child.query_mapping,
                steps=(attempt, *child.steps),
                rule_by_operator=child.rule_by_operator,
            )
        search_log.append(
            TupleStateSearchLogEntry(
                kind="branch_result",
                attempt_id=attempt_id,
                depth=step_index,
                parent_attempt_id=parent_attempt_id,
                decision="backtrack",
            )
        )
    return None


def _candidate_order_rows(
    attempts: list[tuple[int, int, int, int, TupleStateSearchAttempt]],
) -> tuple[dict[str, str], ...]:
    """DFS が使う lexicographic cost 順を trace 表示用に変換する。"""

    rows: list[dict[str, str]] = []
    for rank, (rows_keep, rows_listed, eq_index, rule_order, attempt) in enumerate(attempts, start=1):
        rows.append(
            {
                "rank": str(rank),
                "equation_id": _eq_display_label(attempt.equation),
                "rule_name": attempt.rule_name,
                "status": "try",
                "rows_keep": str(rows_keep),
                "rows_listed": str(rows_listed),
                "eq_order": str(eq_index + 1),
                "rule_order": str(rule_order + 1),
                "reason": "-",
            }
        )
    return tuple(rows)


def _core_candidate_order_rows(items: list[_CoreCandidateOrderItem]) -> tuple[dict[str, str], ...]:
    """core trace の Candidate order 行を template 表示用に変換する。"""

    rows: list[dict[str, str]] = []
    for rank, item in enumerate(items, start=1):
        rows.append(
            {
                "rank": str(rank),
                "equation_id": f"eq{item.eq_index + 1}",
                "rule_name": item.rule_name,
                "status": item.status,
                "rows_keep": str(item.rows_keep),
                "rows_listed": str(item.rows_listed),
                "eq_order": str(item.eq_index + 1),
                "rule_order": str(item.rule_order + 1),
                "reason": item.reason,
            }
        )
    return tuple(rows)


def _build_attempt(
    eq: TupleStateEq,
    rule_name: str,
    previous_mappings: tuple[dict[str, int], ...],
    *,
    step_index: int,
    reason: str,
) -> TupleStateSearchAttempt:
    """1 つの eq/rule attempt について候補行と keep/drop を作る。"""

    normalized = TUPLE_STATE_RULE_SPECS[rule_name].normalize(eq, None)
    candidate_rows = _enumerated_tuple_state_candidate_rows(normalized)
    rendered_rows: list[dict[str, str]] = []
    keep_ids: list[str] = []
    keep_mappings: list[dict[str, int]] = []
    for row_index, row in enumerate(candidate_rows, start=1):
        merged = _merge_with_previous_candidates(row.mappings, previous_mappings)
        status = "keep" if merged else "reject"
        row_id = str(row_index)
        if merged:
            keep_ids.append(row_id)
            keep_mappings.extend(merged)
        rendered_rows.append(
            {
                "id": row_id,
                "tuple": row.tuple_text,
                "state": row.state_text,
                "status": status,
            }
        )
    state_after = _deduplicate_candidate_mappings(keep_mappings)
    return TupleStateSearchAttempt(
        index=step_index,
        equation=eq,
        rule_name=rule_name,
        reason=reason,
        normalized=normalized,
        rows=tuple(rendered_rows),
        keep_row_ids=tuple(keep_ids),
        rows_listed=len(rendered_rows),
        rows_keep=len(keep_ids),
        rows_drop=len(rendered_rows) - len(keep_ids),
        status="keep" if keep_ids else "contradiction",
        state_after=state_after,
    )


def _build_rejected_attempt(
    eq: TupleStateEq,
    rule_name: str,
    *,
    step_index: int,
    reason: str,
) -> TupleStateSearchAttempt:
    """候補列挙を行わない reject 専用 attempt を作る。"""

    normalized = TUPLE_STATE_RULE_SPECS[rule_name].normalize(eq, None)
    return TupleStateSearchAttempt(
        index=step_index,
        equation=eq,
        rule_name=rule_name,
        reason=reason,
        normalized=normalized,
        rows=(),
        keep_row_ids=(),
        rows_listed=0,
        rows_keep=0,
        rows_drop=0,
        status="contradiction",
        state_after=(),
    )


def _build_combined_attempt(
    eq: TupleStateEq,
    display_rule_name: str,
    rule_names: tuple[str, ...],
    previous_mappings: tuple[dict[str, int], ...],
    *,
    step_index: int,
    reason: str,
) -> TupleStateSearchAttempt:
    """offset 未確定の core rule を、複数 tuple-state rule の和として表示する。"""

    normalized = TUPLE_STATE_RULE_SPECS[display_rule_name].normalize(eq, None)
    rendered_rows: list[dict[str, str]] = []
    keep_ids: list[str] = []
    keep_mappings: list[dict[str, int]] = []
    row_index = 0
    for rule_name in rule_names:
        attempt = _build_attempt(eq, rule_name, previous_mappings, step_index=step_index, reason=reason)
        for row in attempt.rows:
            row_index += 1
            row_id = str(row_index)
            status = str(row["status"])
            if status == "keep":
                keep_ids.append(row_id)
            rendered_rows.append(
                {
                    "id": row_id,
                    "tuple": str(row["tuple"]),
                    "state": str(row["state"]),
                    "status": status,
                }
            )
        keep_mappings.extend(attempt.state_after)
    state_after = _deduplicate_candidate_mappings(keep_mappings)
    return TupleStateSearchAttempt(
        index=step_index,
        equation=eq,
        rule_name=display_rule_name,
        reason=reason,
        normalized=normalized,
        rows=tuple(rendered_rows),
        keep_row_ids=tuple(keep_ids),
        rows_listed=len(rendered_rows),
        rows_keep=len(keep_ids),
        rows_drop=len(rendered_rows) - len(keep_ids),
        status="keep" if keep_ids else "contradiction",
        state_after=state_after,
    )


def _enumerated_tuple_state_candidate_rows(normalized: TupleStateNormalizedEq) -> tuple[TupleStateCandidateRow, ...]:
    """注目式の signature と rule だけから tuple/state 候補を列挙する。"""

    tuple_symbols = tuple(f"{normalized.left}{normalized.right}{normalized.target}")
    _signature, state_symbols, _labels = _tuple_state_signature(tuple_symbols)
    rows: dict[tuple[str, str], list[dict[str, int]]] = {}
    for _left_value, left_mapping in _iter_operand_value_mappings(normalized.left, {}):
        for _right_value, right_mapping in _iter_operand_value_mappings(normalized.right, left_mapping):
            for value_text in _render_arithmetic_value_texts(normalized, right_mapping):
                candidate, _reason = _match_digits_with_reason(normalized.target, value_text, right_mapping)
                if candidate is None:
                    continue
                if not _tuple_state_candidate_complete(candidate, tuple_symbols, state_symbols):
                    continue
                tuple_text = _compact_tuple_state_values(tuple_symbols, candidate)
                state_text = _compact_tuple_state_values(state_symbols, candidate)
                rows.setdefault((tuple_text, state_text), []).append(candidate)
    return tuple(
        TupleStateCandidateRow(tuple_text=key[0], state_text=key[1], mappings=_deduplicate_candidate_mappings(value))
        for key, value in sorted(rows.items())
    )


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


def _merge_candidate_mapping(base_mapping: dict[str, int], update_mapping: dict[str, int]) -> dict[str, int] | None:
    """既存 mapping と update が両立すれば merged mapping を返す。"""

    merged = dict(base_mapping)
    for symbol, digit in update_mapping.items():
        if symbol.isdigit():
            if int(symbol) != digit:
                return None
            continue
        if symbol in merged:
            if merged[symbol] != digit:
                return None
            continue
        if digit in set(merged.values()):
            return None
        merged[symbol] = digit
    return merged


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


def _parse_prompt(prompt: str) -> tuple[list[TupleStateEq], TupleStateEq] | None:
    """prompt から len=5 の examples と query を取り出す。"""

    examples: list[TupleStateEq] = []
    query_lhs: str | None = None
    for line in prompt.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(QUERY_PREFIX):
            query_lhs = stripped.removeprefix(QUERY_PREFIX).strip()
            continue
        if " = " not in stripped:
            continue
        lhs, rhs = stripped.split(" = ", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if len(lhs) == 5:
            examples.append(_make_eq(lhs, rhs, len(examples)))
    if query_lhs is None or len(query_lhs) != 5 or not examples:
        return None
    return examples, _make_eq(query_lhs, "", len(examples))


def _make_eq(lhs: str, rhs: str, index: int) -> TupleStateEq:
    """lhs を AB?CD として分解する。"""

    return TupleStateEq(lhs=lhs, rhs=rhs, op=lhs[2], a=lhs[0], b=lhs[1], c=lhs[3], d=lhs[4], index=index)


def _is_literal_numeric(examples: list[TupleStateEq], query: TupleStateEq) -> bool:
    """全 operand が数字だけなら literal numeric とみなす。"""

    chars: list[str] = []
    for eq in [*examples, query]:
        chars.extend([eq.a, eq.b, eq.c, eq.d])
    return all(char.isdigit() for char in chars)


def _apply_join_rule(eq: TupleStateEq, rule_name: str) -> str:
    """join 系 rule を lhs へ直接適用する。"""

    if rule_name == "join":
        return eq.a + eq.b + eq.c + eq.d
    if rule_name == "join_swap":
        return eq.c + eq.d + eq.a + eq.b
    raise ValueError(f"unsupported join rule: {rule_name}")


def _join_rule_names(eq: TupleStateEq) -> frozenset[str]:
    """example が満たす join 系 rule 名を返す。"""

    return frozenset(rule_name for rule_name in JOIN_RULE_ORDER if _apply_join_rule(eq, rule_name) == eq.rhs)


def _collect_join_candidates_by_operator(examples: list[TupleStateEq]) -> dict[str, frozenset[str]]:
    """operator ごとの join 候補を intersection で集約する。"""

    candidates_by_operator: dict[str, frozenset[str]] = {}
    for eq in examples:
        local_candidates = _join_rule_names(eq)
        previous = candidates_by_operator.get(eq.op)
        if previous is None:
            candidates_by_operator[eq.op] = local_candidates
            continue
        candidates_by_operator[eq.op] = previous & local_candidates
    return candidates_by_operator


def _choose_join_prediction(query: TupleStateEq, join_candidates: frozenset[str]) -> str:
    """join 候補から予測を選ぶ。曖昧なら join を優先する。"""

    predictions = {_apply_join_rule(query, rule_name) for rule_name in join_candidates}
    if len(predictions) == 1:
        return next(iter(predictions))
    return _apply_join_rule(query, "join")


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


def _rhs_view(eq: TupleStateEq) -> RhsView:
    """RHS 端の operator echo を sign marker として分離する。"""

    if eq.rhs.startswith(eq.op):
        return RhsView(edge="prefix", magnitude=eq.rhs[1:])
    if eq.rhs.endswith(eq.op):
        return RhsView(edge="suffix", magnitude=eq.rhs[:-1])
    return RhsView(edge="none", magnitude=eq.rhs)


def _selected_marked_sub_rule(
    eq: TupleStateEq,
    default_rule: str,
    rule_by_operator: dict[str, str] | None,
) -> str:
    """RHS marker と仮定 rule から marked sub の向きを返す。"""

    if eq.rhs.endswith(eq.op) and not eq.rhs.startswith(eq.op):
        return SUB_RULE_SUFFIX
    if eq.rhs.startswith(eq.op):
        return SUB_RULE_PREFIX
    if rule_by_operator is not None and eq.op in rule_by_operator:
        return rule_by_operator[eq.op]
    return default_rule


def _iter_operand_value_mappings(text: str, mapping: dict[str, int]) -> tuple[tuple[int, dict[str, int]], ...]:
    """2 桁 operand text が取りうる値と mapping を返す。"""

    unknown_symbols = tuple(_ordered_unknown_symbols([*text], mapping))
    if not unknown_symbols:
        value = _number_value(text, mapping)
        return () if value is None else ((value, dict(mapping)),)
    rows: list[tuple[int, dict[str, int]]] = []
    for values in itertools.permutations(_available_digits_asc(mapping), len(unknown_symbols)):
        candidate = dict(mapping)
        if not _assign_many(candidate, list(unknown_symbols), values):
            continue
        digits = "".join(symbol if symbol.isdigit() else str(candidate[symbol]) for symbol in text)
        rows.append((int(digits), candidate))
    return tuple(rows)


def _render_arithmetic_value(normalized: TupleStateNormalizedEq, mapping: dict[str, int]) -> str | None:
    """normalized equation の左辺 value を文字列化する。"""

    left_value = _number_value(normalized.left, mapping)
    right_value = _number_value(normalized.right, mapping)
    if left_value is None or right_value is None:
        return None
    offset = TUPLE_STATE_RULE_SPECS[normalized.rule_name].offset
    if normalized.op == "+":
        return str(left_value + right_value + offset)
    if normalized.op == "*":
        return str(left_value * right_value + offset)
    if normalized.op == "-":
        if _is_absdiff_rule(normalized.rule_name):
            return str(abs(left_value - right_value))
        value = left_value - right_value
        return str(value) if value >= 0 else None
    if normalized.op == "%":
        smaller = min(left_value, right_value)
        if smaller == 0:
            return None
        return str(max(left_value, right_value) % smaller)
    return None


def _render_arithmetic_value_texts(normalized: TupleStateNormalizedEq, mapping: dict[str, int]) -> tuple[str, ...]:
    """target 桁への 0 埋め候補も含めて左辺 value 文字列を返す。"""

    value_text = _render_arithmetic_value(normalized, mapping)
    if value_text is None:
        return ()
    texts = [value_text]
    if len(value_text) < len(normalized.target):
        texts.append(value_text.zfill(len(normalized.target)))
    return tuple(dict.fromkeys(text for text in texts if len(text) == len(normalized.target)))


def _number_value(text: str, mapping: dict[str, int]) -> int | None:
    """symbol 数字列を int に変換する。"""

    digits: list[str] = []
    for symbol in text:
        if symbol.isdigit():
            digits.append(symbol)
        elif symbol in mapping:
            digits.append(str(mapping[symbol]))
        else:
            return None
    return int("".join(digits))


def _match_digits_with_reason(
    target: str,
    digits: str | None,
    mapping: dict[str, int],
) -> tuple[dict[str, int] | None, str]:
    """target symbol 列と digits の照合結果と理由を返す。"""

    if digits is None or len(target) != len(digits) or not digits.isdigit():
        return None, "length"
    seen_digits_by_symbol: dict[str, int] = {}
    for symbol, digit_text in zip(target, digits, strict=True):
        if symbol.isdigit():
            continue
        digit = int(digit_text)
        if symbol in seen_digits_by_symbol and seen_digits_by_symbol[symbol] != digit:
            return None, "repeat"
        seen_digits_by_symbol[symbol] = digit
    candidate = dict(mapping)
    for symbol, digit_text in zip(target, digits, strict=True):
        digit = int(digit_text)
        if symbol.isdigit():
            if int(symbol) != digit:
                return None, "digit"
            continue
        if symbol in candidate:
            if candidate[symbol] != digit:
                return None, "repeat"
            continue
        if digit in set(candidate.values()):
            return None, "used"
        candidate[symbol] = digit
    return candidate, "match"


def _eval_unique_query(
    query: TupleStateEq,
    mappings: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str],
) -> tuple[QueryEvaluation | None, dict[str, int] | None]:
    """候補 mapping 群の query prediction が一意なら返す。"""

    predictions: dict[str, tuple[QueryEvaluation, dict[str, int]]] = {}
    for mapping in mappings:
        for query_mapping in _query_operand_completion_candidates(query, mapping, rule_by_operator):
            evaluation = _eval_arithmetic_query(query, query_mapping, rule_by_operator)
            if evaluation.prediction is None:
                continue
            predictions.setdefault(evaluation.prediction, (evaluation, query_mapping))
    if len(predictions) == 1:
        return next(iter(predictions.values()))
    return None, None


def _eval_arithmetic_query(
    query: TupleStateEq,
    mapping: dict[str, int],
    rule_by_operator: dict[str, str],
) -> QueryEvaluation:
    """query を fixed arithmetic rule で評価する。"""

    rule_name = rule_by_operator.get(query.op)
    if rule_name is None:
        return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
    normalized = TUPLE_STATE_RULE_SPECS[rule_name].normalize(query, rule_by_operator)
    left_value = _number_value(normalized.left, mapping)
    right_value = _number_value(normalized.right, mapping)
    if left_value is None or right_value is None:
        return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
    if normalized.op in {"+", "*", "%"} or _is_absdiff_rule(rule_name):
        value_text = _render_arithmetic_value(normalized, mapping)
        if value_text is None or not value_text.isdigit():
            return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
        answer_digits = value_text[::-1] if TUPLE_STATE_RULE_SPECS[rule_name].outputs_reversed else value_text
        encoded = _encode_query_digits(answer_digits, mapping, value_text=value_text)
        if encoded.prediction is None:
            return encoded
        if rule_name in {RULE_ABSDIFF_PREFIX, RULE_FLIP_ABSDIFF_PREFIX} and value_text != "0":
            return QueryEvaluation(prediction=query.op + encoded.prediction, value_text=value_text, answer_digits=answer_digits)
        if rule_name == RULE_FLIP_ABSDIFF_SUFFIX and value_text != "0":
            return QueryEvaluation(prediction=encoded.prediction + query.op, value_text=value_text, answer_digits=answer_digits)
        return encoded
    if normalized.op == "-":
        value = left_value - right_value
        value_text = str(abs(value))
        answer_digits = value_text[::-1] if TUPLE_STATE_RULE_SPECS[rule_name].outputs_reversed else value_text
        encoded = _encode_query_digits(answer_digits, mapping, value_text=value_text)
        if encoded.prediction is None:
            return encoded
        if value < 0:
            if rule_name == SUB_RULE_SUFFIX:
                return QueryEvaluation(prediction=encoded.prediction + query.op, value_text=value_text, answer_digits=answer_digits)
            return QueryEvaluation(prediction=query.op + encoded.prediction, value_text=value_text, answer_digits=answer_digits)
        return encoded
    return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)


def _query_operand_completion_candidates(
    query: TupleStateEq,
    mapping: dict[str, int],
    rule_by_operator: dict[str, str],
) -> tuple[dict[str, int], ...]:
    """query operand の未割当 symbol だけを未使用 digit で試す。"""

    rule_name = rule_by_operator.get(query.op)
    if rule_name is None:
        return (mapping,)
    normalized = TUPLE_STATE_RULE_SPECS[rule_name].normalize(query, rule_by_operator)
    missing_symbols = _ordered_unknown_symbols([*normalized.left, *normalized.right], mapping)
    if not missing_symbols:
        return (mapping,)
    available_digits = _available_digits_desc(mapping)
    if len(missing_symbols) > len(available_digits):
        return ()
    candidates: list[dict[str, int]] = []
    for values in itertools.permutations(available_digits, len(missing_symbols)):
        updated = dict(mapping)
        if _assign_many(updated, missing_symbols, values):
            candidates.append(updated)
    return tuple(candidates)


def _encode_query_digits(answer_digits: str, mapping: dict[str, int], *, value_text: str) -> QueryEvaluation:
    """数字列を現在の inverse mapping で symbol へ戻す。"""

    inverse = {digit: symbol for symbol, digit in mapping.items()}
    chars: list[str] = []
    missing_digits: list[int] = []
    for digit_text in answer_digits:
        digit = int(digit_text)
        symbol = inverse.get(digit)
        if symbol is None:
            missing_digits.append(digit)
            continue
        chars.append(symbol)
    if missing_digits:
        return QueryEvaluation(
            prediction=None,
            value_text=value_text,
            answer_digits=answer_digits,
            missing_digits=tuple(dict.fromkeys(missing_digits)),
        )
    return QueryEvaluation(prediction="".join(chars), value_text=value_text, answer_digits=answer_digits)


def _is_absdiff_rule(rule_name: str) -> bool:
    """rule 名が absdiff 系かを返す。"""

    return rule_name in {
        RULE_ABSDIFF,
        RULE_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF,
        RULE_FLIP_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF_SUFFIX,
    }


def _tuple_state_candidate_complete(
    mapping: dict[str, int],
    tuple_symbols: tuple[str, ...],
    state_symbols: tuple[str, ...],
) -> bool:
    """tuple/state に必要な symbol がすべて割り当て済みか返す。"""

    return all(symbol.isdigit() or symbol in mapping for symbol in itertools.chain(tuple_symbols, state_symbols))


def _tuple_state_signature(tuple_symbols: tuple[str, ...]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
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
    return "".join(signature_parts), tuple(label_by_symbol), tuple(label_by_symbol.values())


def _compact_tuple_state_values(symbols: tuple[str, ...], mapping: dict[str, int]) -> str:
    """symbol 列を mapping の digit 列に変換して詰めて表示する。"""

    return "".join(symbol if symbol.isdigit() else str(mapping[symbol]) for symbol in symbols)


def _assign_many(mapping: dict[str, int], symbols: list[str], values: tuple[int, ...]) -> bool:
    """複数 symbol へ digit を割り当てる。"""

    for symbol, value in zip(symbols, values, strict=True):
        if symbol in mapping and mapping[symbol] != value:
            return False
        if symbol not in mapping and value in set(mapping.values()):
            return False
        mapping[symbol] = value
    return True


def _ordered_unknown_symbols(symbols: list[str], mapping: dict[str, int]) -> list[str]:
    """symbols から未割当の非 digit symbol を順序保持で返す。"""

    unknown: list[str] = []
    for symbol in symbols:
        if symbol.isdigit() or symbol in mapping or symbol in unknown:
            continue
        unknown.append(symbol)
    return unknown


def _available_digits_asc(mapping: dict[str, int]) -> tuple[int, ...]:
    """未使用 digit を昇順で返す。"""

    used = set(mapping.values())
    return tuple(digit for digit in DIGIT_ORDER_ASC if digit not in used)


def _available_digits_desc(mapping: dict[str, int]) -> tuple[int, ...]:
    """未使用 digit を降順で返す。"""

    used = set(mapping.values())
    return tuple(digit for digit in DIGIT_ORDER_DESC if digit not in used)


def _build_symbol_names(examples: list[TupleStateEq], query: TupleStateEq) -> dict[str, str]:
    """trace 表示用の raw symbol -> 小文字名 mapping を作る。"""

    raw_symbols: list[str] = []
    for eq in [*examples, query]:
        raw_symbols.extend([eq.a, eq.b, eq.c, eq.d])
        raw_symbols.extend(_rhs_view(eq).magnitude)
    names = "abcdefghijklmnopqrstuvwxyz"
    result: dict[str, str] = {}
    for symbol in raw_symbols:
        if symbol.isdigit() or symbol in result:
            continue
        result[symbol] = names[len(result)] if len(result) < len(names) else f"s{len(result)}"
    return result


def _split_rows(examples: list[TupleStateEq], query: TupleStateEq) -> list[dict[str, object]]:
    """template 用の split row を作る。"""

    rows: list[dict[str, object]] = []
    for eq in [*examples, query]:
        rows.append(
            {
                "id": _eq_display_label(eq),
                "is_query": eq is query,
                "split": f"{eq.a}{eq.b} {eq.op} {eq.c}{eq.d}",
                "left": eq.a + eq.b,
                "op": eq.op,
                "right": eq.c + eq.d,
                "output": None if eq is query else eq.rhs,
            }
        )
    return rows


def _normalization_block(eq: TupleStateEq, symbol_names: dict[str, str]) -> dict[str, object]:
    """template section 1 用の normalize block を作る。"""

    seen: set[str] = set()
    left_steps = _map_steps(eq.a + eq.b, symbol_names, reserved_ops={eq.op}, seen=seen)
    right_steps = _map_steps(eq.c + eq.d, symbol_names, reserved_ops={eq.op}, seen=seen)
    output_steps = None if eq.rhs == "" else {"steps": _map_steps(eq.rhs, symbol_names, reserved_ops={eq.op}, seen=seen)}
    output_text = "" if eq.rhs == "" else "=" + _rename_text(eq.rhs, symbol_names, reserved_ops={eq.op})
    return {
        "left": {"steps": left_steps},
        "op": {"steps": [{"raw": eq.op, "status": "reserved operator"}]},
        "right": {"steps": right_steps},
        "output": output_steps,
        "row": f"{_rename_text(eq.a + eq.b, symbol_names, reserved_ops={eq.op})}{eq.op}"
        f"{_rename_text(eq.c + eq.d, symbol_names, reserved_ops={eq.op})}{output_text}",
        "signature": _base_signature(eq),
        "join": f"{_rename_text(eq.a + eq.b + eq.c + eq.d, symbol_names, reserved_ops={eq.op})}",
        "join_swap": f"{_rename_text(eq.c + eq.d + eq.a + eq.b, symbol_names, reserved_ops={eq.op})}",
        "rhs_edge": _rhs_view(eq).edge,
        "rhs_mag_len": len(_rhs_view(eq).magnitude),
    }


def _base_signature(eq: TupleStateEq) -> str:
    """section 1 用に lhs と RHS magnitude の初出 pattern を返す。"""

    symbols = [eq.a, eq.b, eq.c, eq.d]
    if eq.rhs:
        symbols.extend(_rhs_view(eq).magnitude)
    signature, _state_symbols, _state_labels = _tuple_state_signature(tuple(symbols))
    return signature


def _map_steps(
    text: str,
    symbol_names: dict[str, str],
    *,
    reserved_ops: set[str],
    seen: set[str],
) -> list[dict[str, str]]:
    """文字列 text の map step を返す。"""

    steps: list[dict[str, str]] = []
    for raw in text:
        if raw in reserved_ops:
            steps.append({"raw": raw, "status": "reserved operator"})
            continue
        name = symbol_names.get(raw)
        if name is None:
            steps.append({"raw": raw, "status": "digit"})
            continue
        status = f"already {name}" if raw in seen else f"new {name}"
        steps.append({"raw": raw, "status": status})
        seen.add(raw)
    return steps


def _search_log_entry_variables(
    result: TupleStateSearchResult,
    symbol_names: dict[str, str],
) -> list[dict[str, object]]:
    """solver core の探索 log を tuple/state 表示用 dict に変換する。"""

    if result.search_log:
        return _dfs_search_log_entry_variables(result, symbol_names)
    if isinstance(result.core_result, reducer_core.SymbolicReducerSolveResult):
        return _core_search_log_entry_variables(result.core_result, symbol_names)
    return []


def _dfs_search_log_entry_variables(
    result: TupleStateSearchResult,
    symbol_names: dict[str, str],
) -> list[dict[str, object]]:
    """旧 DFS の attempt / return log を template 用 dict に変換する。"""

    variables: list[dict[str, object]] = []
    for entry in result.search_log:
        if entry.kind == "candidate_order":
            variables.append(
                {
                    "kind": "candidate_order",
                    "depth": entry.depth,
                    "parent_attempt_id": entry.parent_attempt_id,
                    "parent_label": "none" if entry.parent_attempt_id is None else f"Step{entry.parent_attempt_id}",
                    "rows": list(entry.order_rows),
                }
            )
            continue
        if entry.kind == "branch_result":
            variables.append(
                {
                    "kind": "branch_result",
                    "attempt_id": entry.attempt_id,
                    "depth": entry.depth,
                    "parent_attempt_id": entry.parent_attempt_id,
                    "decision": entry.decision or "unknown",
                }
            )
            continue
        attempt = entry.attempt
        if attempt is None:
            continue
        variables.append(_attempt_entry_variable(entry, attempt, symbol_names))
    return variables


def _core_search_log_entry_variables(
    core_result: reducer_core.SymbolicReducerSolveResult,
    symbol_names: dict[str, str],
) -> list[dict[str, object]]:
    """reducer core の search_log を tuple/state 行に展開する。"""

    if core_result.trace_kind != "arithmetic":
        return []
    variables: list[dict[str, object]] = []
    states: dict[int, _CoreReplayState] = {0: _initial_core_replay_state(core_result)}
    pivot_reason_by_depth: dict[int, str] = {}
    attempt_id = 0
    emitted_synthetic_rejections: set[tuple[int, str, str]] = set()

    for event in core_result.search_log:
        if event.event == "select_equation":
            pivot_reason_by_depth[event.depth] = event.detail or "search"
            continue
        if event.event in {"child_backtrack", "child_budget_backtrack"}:
            state = states.get(event.depth)
            if state is not None and event.operator is not None and event.rule_name is not None:
                _mark_core_rule_rejected(
                    state,
                    event.operator,
                    event.rule_name,
                    "budget_backtrack" if event.event == "child_budget_backtrack" else "backtrack",
                )
            continue
        if event.event not in _CORE_RULE_EVENTS:
            continue

        state = states.get(event.depth)
        eq = _core_event_tuple_eq(core_result, event)
        if state is None or eq is None or event.rule_name is None:
            continue

        selected_rule = _tuple_rule_name_from_core_rule_and_offset(event.rule_name, 0)
        selected_rule_names = _tuple_rule_names_from_core_rule_name(event.rule_name)
        core_status = _core_event_status(event)
        reason = pivot_reason_by_depth.get(event.depth, "search_log")
        ordered_items = _core_order_items_for_event(
            core_result=core_result,
            event=event,
            state=state,
            eq=eq,
            selected_rule=selected_rule,
            selected_rule_names=selected_rule_names,
            core_status=core_status,
            step_index=attempt_id + 1,
            reason=reason,
        )
        if ordered_items:
            variables.append(
                {
                    "kind": "candidate_order",
                    "depth": attempt_id + 1,
                    "parent_attempt_id": state.parent_attempt_id,
                    "parent_label": "none"
                    if state.parent_attempt_id is None
                    else f"Step{state.parent_attempt_id}",
                    "rows": list(_core_candidate_order_rows(ordered_items)),
                }
            )
        selected_item = _select_core_order_item(ordered_items, selected_rule)
        for item in ordered_items:
            if item is selected_item:
                break
            if item.status != "reject" or not _should_emit_rejected_candidate_step(item.reason):
                continue
            rejection_key = (eq.index, item.rule_name, item.reason)
            if rejection_key in emitted_synthetic_rejections:
                continue
            emitted_synthetic_rejections.add(rejection_key)
            attempt_id += 1
            rejected_attempt = item.attempt or _build_rejected_attempt(
                eq,
                item.rule_name,
                step_index=attempt_id,
                reason=reason,
            )
            variables.append(
                _attempt_entry_variable(
                    TupleStateSearchLogEntry(
                        kind="attempt",
                        attempt_id=attempt_id,
                        depth=attempt_id,
                        parent_attempt_id=state.parent_attempt_id,
                        attempt=rejected_attempt,
                    ),
                    rejected_attempt,
                    symbol_names,
                    status_override="contradiction",
                    reject_reason=item.reason,
                    hide_rows=True,
                )
            )
        selected_attempt = _select_core_rendered_attempt(ordered_items, selected_rule)
        if selected_attempt is None:
            continue
        attempt_id += 1
        entry = TupleStateSearchLogEntry(
            kind="attempt",
            attempt_id=attempt_id,
            depth=attempt_id,
            parent_attempt_id=state.parent_attempt_id,
            attempt=selected_attempt,
        )
        reject_reason = _core_event_reject_reason(event)
        variables.append(
            _attempt_entry_variable(
                entry,
                selected_attempt,
                symbol_names,
                status_override=core_status,
                reject_reason=reject_reason,
                hide_rows=core_status != "keep",
            )
        )
        if core_status != "keep":
            _mark_core_rule_rejected(state, eq.op, event.rule_name, reject_reason or "contradiction")
            continue
        states[event.depth + 1] = _child_core_replay_state(
            parent=state,
            operator=eq.op,
            rule_name=event.rule_name,
            selected_mode=event.selected_mode,
            previous_mappings=selected_attempt.state_after,
            parent_attempt_id=attempt_id,
        )
    return variables


def _initial_core_replay_state(core_result: reducer_core.SymbolicReducerSolveResult) -> _CoreReplayState:
    """core trace 再生の root state を作る。"""

    return _CoreReplayState(
        previous_mappings=_normal_mapping_candidates((core_result.scan_mapping or {},)),
        selected_mode=core_result.initial_mode,
        selected_rule_by_operator={},
        rejected_rules_by_operator={},
        parent_attempt_id=None,
    )


def _child_core_replay_state(
    *,
    parent: _CoreReplayState,
    operator: str,
    rule_name: str,
    selected_mode: str | None,
    previous_mappings: tuple[dict[str, int], ...],
    parent_attempt_id: int,
) -> _CoreReplayState:
    """rule_keep 後の子 branch state を作る。"""

    selected_rule_by_operator = dict(parent.selected_rule_by_operator)
    selected_rule_by_operator[operator] = rule_name
    return _CoreReplayState(
        previous_mappings=_normal_mapping_candidates(previous_mappings),
        selected_mode=selected_mode,
        selected_rule_by_operator=selected_rule_by_operator,
        rejected_rules_by_operator=_copy_rejected_rules(parent.rejected_rules_by_operator),
        parent_attempt_id=parent_attempt_id,
    )


def _mark_core_rule_rejected(
    state: _CoreReplayState,
    operator: str,
    rule_name: str,
    reason: str,
) -> None:
    """現在 branch で試行済み rule を Candidate order の reject 理由に反映する。"""

    state.rejected_rules_by_operator.setdefault(operator, {})[rule_name] = reason


def _core_event_tuple_eq(
    core_result: reducer_core.SymbolicReducerSolveResult,
    event: reducer_core.SearchLogEntry,
) -> TupleStateEq | None:
    """search_log event が指す example equation を tuple-state 側に写す。"""

    if event.equation_lhs is None or event.operator is None:
        return None
    for eq in core_result.examples:
        if eq.lhs == event.equation_lhs and eq.op == event.operator:
            return _tuple_eq_from_core(eq)
    return None


def _core_event_status(event: reducer_core.SearchLogEntry) -> str:
    """core search_log event から attempt status を返す。"""

    return "keep" if event.event == "rule_keep" else "contradiction"


def _core_order_items_for_event(
    *,
    core_result: reducer_core.SymbolicReducerSolveResult,
    event: reducer_core.SearchLogEntry,
    state: _CoreReplayState,
    eq: TupleStateEq,
    selected_rule: str,
    selected_rule_names: tuple[str, ...],
    core_status: str,
    step_index: int,
    reason: str,
) -> list[_CoreCandidateOrderItem]:
    """1 件の core rule event に対する Candidate order 行を作る。"""

    ordered_items: list[_CoreCandidateOrderItem] = []
    order_rules = _tuple_rule_attempt_order_for_core_step(core_result, eq.op, selected_rule)
    for rule_order, rule_name in enumerate(order_rules):
        if rule_name not in TUPLE_STATE_RULE_SPECS:
            continue
        rejection_reason = _core_candidate_rejection_reason_from_state(
            event=event,
            selected_mode=state.selected_mode,
            preferred_rule_by_operator=core_result.initial_rule_by_operator or {},
            selected_rule_by_operator=state.selected_rule_by_operator,
            rejected_rules_by_operator=state.rejected_rules_by_operator,
            rule_domain_by_operator=core_result.rule_domain_by_operator,
            operator=eq.op,
            rule_name=rule_name,
            selected_rule=selected_rule,
        )
        attempt: TupleStateSearchAttempt | None = None
        if rejection_reason is None:
            if rule_name == selected_rule and core_status == "keep" and len(selected_rule_names) > 1:
                attempt = _build_combined_attempt(
                    eq,
                    display_rule_name=selected_rule,
                    rule_names=selected_rule_names,
                    previous_mappings=state.previous_mappings,
                    step_index=step_index,
                    reason=reason,
                )
            else:
                attempt = _build_attempt(
                    eq,
                    rule_name,
                    state.previous_mappings,
                    step_index=step_index,
                    reason=reason,
                )
        elif rule_name == selected_rule:
            attempt = _build_rejected_attempt(eq, rule_name, step_index=step_index, reason=reason)
        if rejection_reason is not None:
            ordered_items.append(
                _CoreCandidateOrderItem(
                    rule_name=rule_name,
                    rows_keep=0,
                    rows_listed=0,
                    eq_index=eq.index,
                    rule_order=rule_order,
                    status="reject",
                    reason=rejection_reason,
                    attempt=attempt,
                )
            )
            continue
        if attempt is None:
            continue
        ordered_items.append(
            _CoreCandidateOrderItem(
                rule_name=rule_name,
                rows_keep=attempt.rows_keep,
                rows_listed=attempt.rows_listed,
                eq_index=eq.index,
                rule_order=rule_order,
                status="try",
                reason="-",
                attempt=attempt,
            )
        )
    if not ordered_items and selected_rule in TUPLE_STATE_RULE_SPECS:
        attempt = _build_attempt(
            eq,
            selected_rule,
            state.previous_mappings,
            step_index=step_index,
            reason=reason,
        )
        ordered_items.append(
            _CoreCandidateOrderItem(
                rule_name=selected_rule,
                rows_keep=attempt.rows_keep,
                rows_listed=attempt.rows_listed,
                eq_index=eq.index,
                rule_order=0,
                status="try",
                reason="-",
                attempt=attempt,
            )
        )
    ordered_items.sort(key=lambda item: (item.eq_index, item.rule_order))
    return ordered_items


def _core_candidate_rejection_reason_from_state(
    *,
    event: reducer_core.SearchLogEntry | None,
    selected_mode: str | None,
    preferred_rule_by_operator: dict[str, str],
    selected_rule_by_operator: dict[str, str],
    rejected_rules_by_operator: dict[str, dict[str, str]],
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None,
    operator: str,
    rule_name: str,
    selected_rule: str,
) -> str | None:
    """replay state で candidate order 行が落ちる理由を返す。"""

    if rule_name == selected_rule:
        event_reason = _core_event_reject_reason(event)
        if event_reason:
            return event_reason
    base_rule = _tuple_base_core_rule_name(rule_name)
    explicit_rejection = rejected_rules_by_operator.get(operator, {}).get(base_rule)
    if explicit_rejection is not None:
        return explicit_rejection
    effective_rules = reducer_core._merge_rule_maps(
        preferred_rule_by_operator,
        selected_rule_by_operator,
    )
    selected_for_operator = selected_rule_by_operator.get(operator)
    reducer_reason = reducer_core._rule_rejection_reason(
        operator=operator,
        rule_name=base_rule,
        selected_mode=selected_mode,
        rule_by_operator=effective_rules,
        rejected_rules_by_operator=rejected_rules_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
    )
    if reducer_reason is not None:
        return reducer_reason
    if selected_for_operator is not None and base_rule != selected_for_operator:
        return f"fixed_rule={selected_for_operator}"
    return None


def _attempt_entry_variable(
    entry: TupleStateSearchLogEntry,
    attempt: TupleStateSearchAttempt,
    symbol_names: dict[str, str],
    *,
    status_override: str | None = None,
    reject_reason: str | None = None,
    hide_rows: bool = False,
) -> dict[str, object]:
    """1 attempt の tuple/state 表示用 dict を作る。"""

    tuple_symbols = tuple(f"{attempt.normalized.left}{attempt.normalized.right}{attempt.normalized.target}")
    signature, _state_symbols, state_labels = _tuple_state_signature(tuple_symbols)
    rows = [] if hide_rows else list(attempt.rows)
    rows_listed = 0 if hide_rows else attempt.rows_listed
    keep_row_lines = ["none"] if hide_rows else _search_order_keep_row_lines(list(attempt.keep_row_ids))
    rows_keep = 0 if hide_rows else attempt.rows_keep
    rows_drop = 0 if hide_rows else attempt.rows_drop
    return {
        "kind": "attempt",
        "attempt_id": entry.attempt_id,
        "depth": entry.depth,
        "parent_attempt_id": entry.parent_attempt_id,
        "parent_label": "none" if entry.parent_attempt_id is None else f"Step{entry.parent_attempt_id}",
        "index": attempt.index,
        "equation_id": _eq_display_label(attempt.equation),
        "rule_name": attempt.rule_name,
        "reason": attempt.reason,
        "normalized": _rename_normalized_text(attempt.normalized, symbol_names),
        "signature": signature,
        "slots": "".join(_rename_symbol(symbol, symbol_names) for symbol in tuple_symbols),
        "state_slots": "".join(label.lower() for label in state_labels),
        "rows": rows,
        "rows_listed": rows_listed,
        "keep_row_lines": keep_row_lines,
        "rows_keep": rows_keep,
        "rows_drop": rows_drop,
        "status": status_override or attempt.status,
        "reject_reason": reject_reason or "",
    }


def _select_rendered_attempt(
    ordered_attempts: list[tuple[int, int, int, int, TupleStateSearchAttempt]],
    selected_rule: str,
) -> TupleStateSearchAttempt | None:
    """表示候補の中から reducer core が選んだ rule の attempt を返す。"""

    for _rows_keep, _rows_listed, _eq_index, _rule_order, attempt in ordered_attempts:
        if attempt.rule_name == selected_rule:
            return attempt
    return ordered_attempts[0][4] if ordered_attempts else None


def _select_core_rendered_attempt(
    ordered_items: list[_CoreCandidateOrderItem],
    selected_rule: str,
) -> TupleStateSearchAttempt | None:
    """core trace の候補表から表示対象の attempt を返す。"""

    first_attempt: TupleStateSearchAttempt | None = None
    for item in ordered_items:
        if first_attempt is None and item.attempt is not None:
            first_attempt = item.attempt
        if item.rule_name == selected_rule and item.attempt is not None:
            return item.attempt
    return first_attempt


def _select_core_order_item(
    ordered_items: list[_CoreCandidateOrderItem],
    selected_rule: str,
) -> _CoreCandidateOrderItem | None:
    """core trace の候補表から selected rule の行を返す。"""

    for item in ordered_items:
        if item.rule_name == selected_rule:
            return item
    return None


def _should_emit_rejected_candidate_step(reason: str) -> bool:
    """候補列挙なしの reject Step として明示する理由かを判定する。"""

    return reason == "mode" or reason.startswith("fixed_rule=") or reason.startswith("used_group=")


_CORE_RULE_EVENTS = frozenset(
    {
        "rule_precheck_contradiction",
        "rule_reduce_contradiction",
        "rule_reduce_budget_exhausted",
        "rule_keep",
    }
)


def _core_rule_trace_contexts(core_result: reducer_core.SymbolicReducerSolveResult) -> list[_CoreRuleTraceContext]:
    """selected step ごとに、core rule event 直前の branch state を復元する。"""

    contexts: list[_CoreRuleTraceContext] = []
    selected_mode = core_result.initial_mode
    preferred_rule_by_operator = dict(core_result.initial_rule_by_operator or {})
    selected_rule_by_operator: dict[str, str] = {}
    rejected_rules_by_operator: dict[str, dict[str, str]] = {}
    search_log_index = 0
    search_log = list(core_result.search_log)
    for step in core_result.selected_steps:
        match_index, event = _find_matching_core_rule_event(search_log, search_log_index, step)
        contexts.append(
            _CoreRuleTraceContext(
                step=step,
                event=event,
                selected_mode=selected_mode,
                preferred_rule_by_operator=dict(preferred_rule_by_operator),
                selected_rule_by_operator=dict(selected_rule_by_operator),
                rejected_rules_by_operator=_copy_rejected_rules(rejected_rules_by_operator),
                rule_domain_by_operator=core_result.rule_domain_by_operator,
            )
        )
        if event is not None:
            _apply_core_rule_event_state(
                event,
                selected_rule_by_operator=selected_rule_by_operator,
                rejected_rules_by_operator=rejected_rules_by_operator,
            )
            if event.event == "rule_keep":
                selected_mode = event.selected_mode
            search_log_index = match_index + 1
        else:
            _apply_core_step_state(
                step,
                selected_rule_by_operator=selected_rule_by_operator,
                rejected_rules_by_operator=rejected_rules_by_operator,
            )
            if _core_step_status(step) == "keep":
                selected_mode = step.mode_after
    return contexts


def _find_matching_core_rule_event(
    search_log: list[reducer_core.SearchLogEntry],
    start_index: int,
    step: reducer_core.SelectedStep,
) -> tuple[int, reducer_core.SearchLogEntry | None]:
    """selected step に対応する core rule event を search_log から探す。"""

    for index in range(start_index, len(search_log)):
        event = search_log[index]
        if not _core_rule_event_matches_step(event, step):
            continue
        return index, event
    return len(search_log), None


def _core_rule_event_matches_step(
    event: reducer_core.SearchLogEntry,
    step: reducer_core.SelectedStep,
) -> bool:
    """search log の rule event が selected step と同じ試行かを判定する。"""

    if event.event not in _CORE_RULE_EVENTS:
        return False
    eq = step.normalized.eq
    return event.operator == eq.op and event.equation_lhs == eq.lhs and event.rule_name == step.normalized.rule_name


def _copy_rejected_rules(
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    """rejected rule state を浅い値コピーにする。"""

    return {operator: dict(rules) for operator, rules in rejected_rules_by_operator.items()}


def _apply_core_rule_event_state(
    event: reducer_core.SearchLogEntry,
    *,
    selected_rule_by_operator: dict[str, str],
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> None:
    """core rule event の結果を branch state に反映する。"""

    if event.operator is None or event.rule_name is None:
        return
    if event.event == "rule_keep":
        selected_rule_by_operator[event.operator] = event.rule_name
        return
    if event.event == "rule_reduce_budget_exhausted":
        rejected_rules_by_operator.setdefault(event.operator, {})[event.rule_name] = "budget_exhausted"
        return
    if event.event in {"rule_precheck_contradiction", "rule_reduce_contradiction"}:
        rejected_rules_by_operator.setdefault(event.operator, {})[event.rule_name] = "contradiction"


def _apply_core_step_state(
    step: reducer_core.SelectedStep,
    *,
    selected_rule_by_operator: dict[str, str],
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> None:
    """search_log が欠けた場合の selected step state 更新を行う。"""

    eq = step.normalized.eq
    if _core_step_status(step) == "keep":
        selected_rule_by_operator[eq.op] = step.normalized.rule_name
        return
    rejected_rules_by_operator.setdefault(eq.op, {})[step.normalized.rule_name] = "contradiction"


def _core_candidate_rejection_reason(
    *,
    context: _CoreRuleTraceContext,
    operator: str,
    rule_name: str,
    selected_rule: str,
) -> str | None:
    """現在の branch state で candidate order 行が落ちる理由を返す。"""

    if rule_name == selected_rule:
        event_reason = _core_event_reject_reason(context.event)
        if event_reason:
            return event_reason
    base_rule = _tuple_base_core_rule_name(rule_name)
    explicit_rejection = context.rejected_rules_by_operator.get(operator, {}).get(base_rule)
    if explicit_rejection is not None:
        return explicit_rejection
    effective_rules = reducer_core._merge_rule_maps(
        context.preferred_rule_by_operator,
        context.selected_rule_by_operator,
    )
    selected_for_operator = context.selected_rule_by_operator.get(operator)
    reducer_reason = reducer_core._rule_rejection_reason(
        operator=operator,
        rule_name=rule_name,
        selected_mode=context.selected_mode,
        rule_by_operator=effective_rules,
        rejected_rules_by_operator=context.rejected_rules_by_operator,
        rule_domain_by_operator=context.rule_domain_by_operator,
    )
    if reducer_reason is not None:
        return reducer_reason
    if selected_for_operator is not None and base_rule != selected_for_operator:
        return f"fixed_rule={selected_for_operator}"
    return None


def _core_event_reject_reason(event: reducer_core.SearchLogEntry | None) -> str | None:
    """core event 名を trace に出す reject reason へ変換する。"""

    if event is None:
        return None
    if event.event == "rule_precheck_contradiction":
        return "precheck_contradiction"
    if event.event == "rule_reduce_contradiction":
        return "reduce_contradiction"
    if event.event == "rule_reduce_budget_exhausted":
        return "budget_exhausted"
    return None


def _core_step_status_from_event(
    event: reducer_core.SearchLogEntry | None,
    step: reducer_core.SelectedStep,
) -> str:
    """core event を優先して step status を返す。"""

    if event is None:
        return _core_step_status(step)
    if event.event == "rule_keep":
        return "keep"
    if event.event in {
        "rule_precheck_contradiction",
        "rule_reduce_contradiction",
        "rule_reduce_budget_exhausted",
    }:
        return "contradiction"
    return _core_step_status(step)


def _tuple_base_core_rule_name(rule_name: str) -> str:
    """tuple-state の pm1 rule 名を reducer core の base rule 名へ戻す。"""

    return {
        RULE_ADD_P1: RULE_ADD,
        RULE_ADD_M1: RULE_ADD,
        RULE_FLIP_ADD_P1: RULE_FLIP_ADD,
        RULE_FLIP_ADD_M1: RULE_FLIP_ADD,
        RULE_MUL_P1: RULE_MUL,
        RULE_MUL_M1: RULE_MUL,
        RULE_FLIP_MUL_P1: RULE_FLIP_MUL,
        RULE_FLIP_MUL_M1: RULE_FLIP_MUL,
    }.get(rule_name, rule_name)


def _normal_mapping_candidates(mappings: tuple[dict[str, int], ...]) -> tuple[dict[str, int], ...]:
    """core mapping 群から tuple/state の digit mapping 群だけを取り出す。"""

    stripped = [_mapping_without_internal_keys(mapping) for mapping in mappings]
    return _deduplicate_candidate_mappings(stripped) or ({},)


def _tuple_rule_name_from_core_step(step: reducer_core.SelectedStep) -> str:
    """SelectedStep の固定 offset から tuple-state rule 名を決める。"""

    offsets = _core_step_offset_values(step)
    offset = next(iter(offsets)) if len(offsets) == 1 else 0
    return _tuple_rule_name_from_core_rule_and_offset(step.normalized.rule_name, offset)


def _tuple_rule_names_from_core_step(step: reducer_core.SelectedStep) -> tuple[str, ...]:
    """SelectedStep の候補 offset 群に対応する tuple-state rule 名を返す。"""

    offsets = _core_step_offset_values(step)
    ordered_offsets = tuple(offset for offset in (0, 1, -1) if offset in offsets)
    return tuple(
        dict.fromkeys(
            _tuple_rule_name_from_core_rule_and_offset(step.normalized.rule_name, offset)
            for offset in ordered_offsets
        )
    )


def _tuple_rule_names_from_core_rule_name(rule_name: str) -> tuple[str, ...]:
    """core rule 名に対応する tuple-state rule 名を返す。"""

    return tuple(rule for rule in _tuple_rule_aliases_for_core_rule(rule_name) if rule in TUPLE_STATE_RULE_SPECS)


def _core_step_offset_values(step: reducer_core.SelectedStep) -> set[int]:
    """step の candidates に現れる offset 値を集める。"""

    key = _core_offset_key(step.normalized.eq.op)
    candidates = step.result.candidates
    if not candidates:
        return {0}
    values = {mapping.get(key, 0) for mapping in candidates}
    return values or {0}


def _tuple_rule_attempt_order_for_core_step(
    core_result: reducer_core.SymbolicReducerSolveResult,
    operator: str,
    selected_rule: str,
) -> tuple[str, ...]:
    """core の固定 rule cost 順を tuple-state の pm1 分離 rule 順に広げる。"""

    ordered: list[str] = []
    for cost in (core_result.rule_costs_by_operator or {}).get(operator, ()):
        for rule_name in _tuple_rule_aliases_for_core_rule(cost.rule_name):
            if rule_name not in ordered:
                ordered.append(rule_name)
    if selected_rule not in ordered:
        ordered.append(selected_rule)
    return tuple(ordered)


def _tuple_active_core_rules_for_operator(
    core_result: reducer_core.SymbolicReducerSolveResult,
    operator: str,
) -> set[str]:
    """core の初期 active rule 集合を operator ごとに返す。"""

    if core_result.rule_domain_by_operator is None:
        return set()
    return set(
        reducer_core._active_supported_rules_for_operator(
            operator,
            core_result.rule_domain_by_operator,
            core_result.initial_mode,
            rule_by_operator=core_result.initial_rule_by_operator or {},
            rejected_rules_by_operator={},
        )
    )


def _tuple_rule_aliases_for_core_rule(rule_name: str) -> tuple[str, ...]:
    """offset をまとめる reducer rule を tuple-state 側の分離 rule 群に広げる。"""

    if rule_name == RULE_ADD:
        return (RULE_ADD, RULE_ADD_P1, RULE_ADD_M1)
    if rule_name == RULE_FLIP_ADD:
        return (RULE_FLIP_ADD, RULE_FLIP_ADD_P1, RULE_FLIP_ADD_M1)
    if rule_name == RULE_MUL:
        return (RULE_MUL, RULE_MUL_P1, RULE_MUL_M1)
    if rule_name == RULE_FLIP_MUL:
        return (RULE_FLIP_MUL, RULE_FLIP_MUL_P1, RULE_FLIP_MUL_M1)
    return (rule_name,)


def _core_step_status(step: reducer_core.SelectedStep) -> str:
    """SelectedStep の主 attempt status を返す。"""

    if not step.rule_attempts:
        return "keep"
    return step.rule_attempts[0].status


def _rule_table_lines() -> list[str]:
    """trace section 3 に出す固定 rule inventory を返す。"""

    lines = ["3 Rule inventory", "rules " + " ".join(ARITHMETIC_RULE_ORDER)]
    return lines


def _search_policy_lines() -> list[str]:
    """tuple-state search の選択規則を trace に出す。"""

    return [
        "attempt = unused equation plus one rule",
        "rows = candidates from that equation signature only",
        "keep = rows compatible with previous kept states",
        "cost = rows_keep, rows_listed, equation order, rule order; smaller first",
        "trace lists every DFS attempt and decision",
    ]


def _query_decode_lines(result: TupleStateSearchResult, symbol_names: dict[str, str]) -> list[str]:
    """query decode section の行を返す。"""

    if result.query is None:
        return ["query none"]
    rule = (result.rule_by_operator or {}).get(result.query.op)
    query_text = _rename_text(result.query.lhs, symbol_names, reserved_ops={result.query.op})
    if rule is None:
        return [f"query {query_text}", "query_rule none"]
    return [f"query {query_text}", f"query_rule {rule}"]


def _query_value_lines(result: TupleStateSearchResult) -> list[str]:
    """query value 表示行を返す。"""

    if result.prediction is None:
        return ["query_value none"]
    return [f"candidate \\boxed{{{result.prediction}}}"]


def _query_answer_lines(result: TupleStateSearchResult) -> list[str]:
    """query answer 表示行を返す。"""

    if result.prediction is None:
        return []
    return [f"answer \\boxed{{{result.prediction}}}"]


def _operator_scan_rows_for_join(
    *,
    examples: list[TupleStateEq],
    query: TupleStateEq,
    join_candidates_by_operator: dict[str, frozenset[str]],
) -> list[dict[str, str]]:
    """join scan の行を template 用に作る。"""

    rows: list[dict[str, str]] = []
    for op in _ordered_operators(examples, query):
        group = [eq for eq in examples if eq.op == op]
        if not group:
            continue
        candidates = join_candidates_by_operator.get(op, frozenset())
        join_check = "/".join(rule for rule in JOIN_RULE_ORDER if rule in candidates) if candidates else "non_join"
        rows.append(
            {
                "op": op,
                "join": "keep" if "join" in candidates else "drop",
                "join_swap": "keep" if "join_swap" in candidates else "drop",
                "decision": "sealed_join" if candidates else "non_join",
                "join_check": join_check,
                "rhs_edge": _operator_rhs_edge_summary(group),
            }
        )
    return rows


def _operator_rhs_edge_summary(group: list[TupleStateEq]) -> str:
    """operator group の RHS edge 種別を短くまとめる。"""

    edges: list[str] = []
    for eq in group:
        edge = _rhs_view(eq).edge
        if edge not in edges:
            edges.append(edge)
    return "/".join(edges) if edges else "none"


def _ordered_example_operators(examples: list[TupleStateEq]) -> tuple[str, ...]:
    """examples に出た operator を順序付きで返す。"""

    return tuple(dict.fromkeys(eq.op for eq in examples))


def _ordered_operators(examples: list[TupleStateEq], query: TupleStateEq) -> tuple[str, ...]:
    """examples と query に出る operator を順序付きで返す。"""

    return tuple(dict.fromkeys([*(eq.op for eq in examples), query.op]))


def _ordered_reserved_operators(examples: list[TupleStateEq], query: TupleStateEq) -> tuple[str, ...]:
    """operator として予約する raw symbol を順序付きで返す。"""

    return _ordered_operators(examples, query)


def _search_order_keep_row_lines(keep_row_ids: list[str], *, chunk_size: int = 32) -> list[str]:
    """keep row id を短い行に分割する。"""

    if not keep_row_ids:
        return ["none"]
    return [" ".join(keep_row_ids[index : index + chunk_size]) for index in range(0, len(keep_row_ids), chunk_size)]


def _eq_display_label(eq: TupleStateEq) -> str:
    """式参照用の eq1, eq2, ... ラベルを返す。"""

    return f"eq{eq.index + 1}"


def _rename_expression_text(text: str, symbol_names: dict[str, str]) -> str:
    """正規化済み equation の raw symbol を表示名に変換する。"""

    reserved = {"+", "-", "*", "%", "="}
    return "".join(_rename_symbol(symbol, symbol_names, reserved=reserved) for symbol in text)


def _rename_normalized_text(normalized: TupleStateNormalizedEq, symbol_names: dict[str, str]) -> str:
    """構造化された normalized equation を、演算子位置だけ残して表示名に変換する。"""

    return f"{_rename_normalized_view_text(normalized, symbol_names)}={_rename_value_text(normalized.target, symbol_names)}"


def _rename_normalized_view_text(normalized: TupleStateNormalizedEq, symbol_names: dict[str, str]) -> str:
    """構造化された normalized equation の左辺 view を表示名に変換する。"""

    return f"{_rename_value_text(normalized.left, symbol_names)}{normalized.op}{_rename_value_text(normalized.right, symbol_names)}"


def _rename_value_text(text: str, symbol_names: dict[str, str]) -> str:
    """operand / target 内の raw symbol を、演算子予約なしで表示名に変換する。"""

    return "".join(_rename_symbol(symbol, symbol_names, reserved=set()) for symbol in text)


def _rename_text(text: str, symbol_names: dict[str, str], *, reserved_ops: set[str]) -> str:
    """任意の raw text を表示名に変換する。"""

    return "".join(_rename_symbol(symbol, symbol_names, reserved=reserved_ops) for symbol in text)


def _rename_symbol(symbol: str, symbol_names: dict[str, str], *, reserved: set[str] | None = None) -> str:
    """1 symbol を表示名に変換する。"""

    if reserved is not None and symbol in reserved:
        return symbol
    if symbol.isdigit():
        return symbol
    return symbol_names.get(symbol, symbol)


__all__ = [
    "TUPLE_STATE_RULE_SPECS",
    "TupleStateSearchResult",
    "build_tuple_state_search_template_variables",
    "render_tuple_state_search_trace_lines",
    "solve_equation_transformation_tuple_state_search",
    "solve_equation_transformation_tuple_state_search_details",
    "solve_equation_transformation_tuple_state_search_result",
]
