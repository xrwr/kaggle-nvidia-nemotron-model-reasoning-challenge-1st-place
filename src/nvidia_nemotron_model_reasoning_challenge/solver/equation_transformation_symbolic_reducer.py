from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, gcd, isqrt

import nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 as numeric24
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    EquationTransformationSolveDetails,
)

QUERY_PREFIX = "Now, determine the result for:"
MODE_NORMAL = "normal"
MODE_FLIP = "flip"
MODE_UNRESOLVED = "unset"
MODE_CONFLICT = "conflict"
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
UNSUPPORTED_RULES_AS_CONTRADICTION = "unsupported_rule"
FIXED_ARITHMETIC_RULES = {"*": RULE_FLIP_MUL, "+": RULE_FLIP_ADD, "-": SUB_RULE_PREFIX}
JOIN_RULE_ORDER = ("join", "join_swap")
JOIN_RULE_SET = frozenset(JOIN_RULE_ORDER)
PREFERRED_RHS_LENGTHS_BY_GROUP = {
    "add": frozenset({2, 3}),
    "sub": frozenset({1, 2}),
    "marked_sub": frozenset({1, 2}),
    "mul": frozenset({3, 4}),
}
OPERATOR_PRIOR_MISMATCH_COST = 2
DIGIT_ORDER_DESC = tuple(range(9, -1, -1))
KEEP_LIMIT_PER_EQUATION = 200
TRIAL_BUDGET_PER_EQUATION = 200
VARYING_SYMBOL_WEIGHT = 0.1
PIVOT_OPERATOR_PRIOR = 0.5
PIVOT_PRIOR_OPERATORS = frozenset({"+", "-", "*"})
OFFSET_KEY_PREFIX = "__offset__"
OFFSET_VALUES = (0, 1, -1)
SURFACE_PRIOR_QUERY_OPERATORS = frozenset({"+", "-", "*"})
TRACE_OPEN_PAREN = "\x00"
TRACE_CLOSE_PAREN = "\x01"
TRACE_DIV = "\x02"
TRACE_LE = "\x03"
TRACE_MOD = "\x04"
LINEAR_CASE_EMPTY = "empty"
LINEAR_CASE_SINGLE_M0 = "single_m0"
LINEAR_CASE_SINGLE_M1 = "single_m1"
LINEAR_CASE_SINGLE_M2 = "single_m2"
LINEAR_CASE_SINGLE_M3 = "single_m3"
LINEAR_CASE_SINGLE_M4 = "single_m4"
LINEAR_CASE_SINGLE_M5 = "single_m5"
LINEAR_CASE_SINGLE_HIGH_M = "single_high_m"
LINEAR_CASE_MANY_M1 = "many_m1"
LINEAR_CASE_MANY_M2 = "many_m2"
LINEAR_CASE_MANY_ROWWISE = "many_rowwise"
LINEAR_STRATEGY_BUDGETED = "budgeted"
LINEAR_STRATEGY_EXHAUSTIVE_U4 = "exhaustive_upto4"
PIVOT_STRATEGY_UNKNOWN_WEIGHT = "unknown_weight"
PIVOT_STRATEGY_CATALOG_LOCAL_ROWS = "catalog_local_rows"
CATALOG_PIVOT_MISSING_ROWS = 1_000_000_000
EXHAUSTIVE_LINEAR_MAX_UNKNOWN = 4
EXHAUSTIVE_ASSIGNMENT_MAX_UNKNOWN = 3
EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN = 4
FULL_ROW_STATUS_KEEP = "keep"
FULL_ROW_STATUS_MISMATCH = "miss"
FULL_ROW_STATUS_FRAC = "frac"
FULL_ROW_STATUS_RANGE = "range"
FULL_ROW_STATUS_USED = "used"


@dataclass(frozen=True)
class Eq:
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
class NormalizedEq:
    """arithmetic rule 適用後の数式を表す。"""

    eq: Eq
    rule_name: str
    left: str
    op: str
    right: str
    target: str

    @property
    def text(self) -> str:
        """trace 用の正規化済み equation 文字列を返す。"""

        return f"{self.left}{self.op}{self.right}={self.target}"


NormalizeRuleFn = Callable[["ArithmeticRuleSpec", Eq, dict[str, str] | None], NormalizedEq | None]


@dataclass(frozen=True)
class ArithmeticRuleSpec:
    """arithmetic rule の metadata と正規化処理をまとめる。"""

    name: str
    group: str
    mode: str | None
    reducer_kind: str
    preferred_rhs_lengths: frozenset[int]
    normalizer: NormalizeRuleFn
    can_emit_prefix_sign: bool = False
    can_emit_suffix_sign: bool = False
    outputs_reversed: bool = False

    def normalize(self, eq: Eq, rule_by_operator: dict[str, str] | None = None) -> NormalizedEq | None:
        """この rule を eq に適用した正規化済み equation を返す。"""

        return self.normalizer(self, eq, rule_by_operator)


def _normalize_mul_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """通常向きの掛け算 rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="*", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_mul_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """flip 向きの掛け算 rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="*", right=eq.d + eq.c, target=eq.rhs[::-1])


def _normalize_maxmodmin_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """通常向きの max mod min rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="%", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_maxmodmin_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """flip 向きの max mod min rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="%", right=eq.d + eq.c, target=eq.rhs[::-1])


def _normalize_add_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """通常向きの足し算 rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="+", right=eq.c + eq.d, target=eq.rhs)


def _normalize_flip_add_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """flip 向きの足し算 rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="+", right=eq.d + eq.c, target=eq.rhs[::-1])


def _normalize_sub_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """通常向きの引き算 rule を正規化する。"""

    del rule_by_operator
    if eq.rhs.startswith(eq.op):
        return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.c + eq.d, op="-", right=eq.a + eq.b, target=eq.rhs[1:])
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.a + eq.b, op="-", right=eq.c + eq.d, target=eq.rhs)


def _normalize_absdiff_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """通常向きの絶対差 rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(
        eq=eq,
        rule_name=spec.name,
        left=eq.a + eq.b,
        op="-",
        right=eq.c + eq.d,
        target=_rhs_view(eq).magnitude,
    )


def _normalize_flip_absdiff_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """flip 向きの絶対差 rule を正規化する。"""

    del rule_by_operator
    return NormalizedEq(
        eq=eq,
        rule_name=spec.name,
        left=eq.b + eq.a,
        op="-",
        right=eq.d + eq.c,
        target=_rhs_view(eq).magnitude[::-1],
    )


def _normalize_flip_marked_sub_rule(
    spec: ArithmeticRuleSpec,
    eq: Eq,
    rule_by_operator: dict[str, str] | None,
) -> NormalizedEq:
    """flip 向きで operator marker を持てる引き算 rule を正規化する。"""

    selected_rule = _selected_marked_sub_rule(eq, spec.name, rule_by_operator)
    if selected_rule == SUB_RULE_SUFFIX and eq.rhs.endswith(eq.op):
        return NormalizedEq(
            eq=eq, rule_name=spec.name, left=eq.d + eq.c, op="-", right=eq.b + eq.a, target=eq.rhs[:-1][::-1]
        )
    if selected_rule == SUB_RULE_PREFIX and eq.rhs.startswith(eq.op):
        return NormalizedEq(
            eq=eq, rule_name=spec.name, left=eq.d + eq.c, op="-", right=eq.b + eq.a, target=eq.rhs[1:][::-1]
        )
    return NormalizedEq(eq=eq, rule_name=spec.name, left=eq.b + eq.a, op="-", right=eq.d + eq.c, target=eq.rhs[::-1])


def _selected_marked_sub_rule(
    eq: Eq,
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


ARITHMETIC_RULE_SPECS: dict[str, ArithmeticRuleSpec] = {
    RULE_MUL: ArithmeticRuleSpec(
        name=RULE_MUL,
        group="mul",
        mode=MODE_NORMAL,
        reducer_kind="mul",
        preferred_rhs_lengths=frozenset({3, 4}),
        normalizer=_normalize_mul_rule,
    ),
    RULE_FLIP_MUL: ArithmeticRuleSpec(
        name=RULE_FLIP_MUL,
        group="mul",
        mode=MODE_FLIP,
        reducer_kind="mul",
        preferred_rhs_lengths=frozenset({3, 4}),
        normalizer=_normalize_flip_mul_rule,
        outputs_reversed=True,
    ),
    RULE_MAXMODMIN: ArithmeticRuleSpec(
        name=RULE_MAXMODMIN,
        group="sub",
        mode=MODE_NORMAL,
        reducer_kind="maxmodmin",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_maxmodmin_rule,
    ),
    RULE_FLIP_MAXMODMIN: ArithmeticRuleSpec(
        name=RULE_FLIP_MAXMODMIN,
        group="sub",
        mode=MODE_FLIP,
        reducer_kind="maxmodmin",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_flip_maxmodmin_rule,
        outputs_reversed=True,
    ),
    RULE_ADD: ArithmeticRuleSpec(
        name=RULE_ADD,
        group="add",
        mode=MODE_NORMAL,
        reducer_kind="linear",
        preferred_rhs_lengths=frozenset({2, 3}),
        normalizer=_normalize_add_rule,
    ),
    RULE_FLIP_ADD: ArithmeticRuleSpec(
        name=RULE_FLIP_ADD,
        group="add",
        mode=MODE_FLIP,
        reducer_kind="linear",
        preferred_rhs_lengths=frozenset({2, 3}),
        normalizer=_normalize_flip_add_rule,
        outputs_reversed=True,
    ),
    RULE_SUB: ArithmeticRuleSpec(
        name=RULE_SUB,
        group="sub",
        mode=MODE_NORMAL,
        reducer_kind="linear",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_sub_rule,
        can_emit_prefix_sign=True,
    ),
    RULE_ABSDIFF: ArithmeticRuleSpec(
        name=RULE_ABSDIFF,
        group="sub",
        mode=MODE_NORMAL,
        reducer_kind="absdiff",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_absdiff_rule,
    ),
    RULE_ABSDIFF_PREFIX: ArithmeticRuleSpec(
        name=RULE_ABSDIFF_PREFIX,
        group="sub",
        mode=MODE_NORMAL,
        reducer_kind="absdiff",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_absdiff_rule,
        can_emit_prefix_sign=True,
    ),
    SUB_RULE_PREFIX: ArithmeticRuleSpec(
        name=SUB_RULE_PREFIX,
        group="marked_sub",
        mode=MODE_FLIP,
        reducer_kind="linear",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_flip_marked_sub_rule,
        can_emit_prefix_sign=True,
        outputs_reversed=True,
    ),
    SUB_RULE_SUFFIX: ArithmeticRuleSpec(
        name=SUB_RULE_SUFFIX,
        group="marked_sub",
        mode=MODE_FLIP,
        reducer_kind="linear",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_flip_marked_sub_rule,
        can_emit_suffix_sign=True,
        outputs_reversed=True,
    ),
    RULE_FLIP_ABSDIFF: ArithmeticRuleSpec(
        name=RULE_FLIP_ABSDIFF,
        group="sub",
        mode=MODE_FLIP,
        reducer_kind="absdiff",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_flip_absdiff_rule,
        outputs_reversed=True,
    ),
    RULE_FLIP_ABSDIFF_PREFIX: ArithmeticRuleSpec(
        name=RULE_FLIP_ABSDIFF_PREFIX,
        group="sub",
        mode=MODE_FLIP,
        reducer_kind="absdiff",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_flip_absdiff_rule,
        can_emit_prefix_sign=True,
        outputs_reversed=True,
    ),
    RULE_FLIP_ABSDIFF_SUFFIX: ArithmeticRuleSpec(
        name=RULE_FLIP_ABSDIFF_SUFFIX,
        group="sub",
        mode=MODE_FLIP,
        reducer_kind="absdiff",
        preferred_rhs_lengths=frozenset({1, 2}),
        normalizer=_normalize_flip_absdiff_rule,
        can_emit_suffix_sign=True,
        outputs_reversed=True,
    ),
}
SUPPORTED_ARITHMETIC_RULES = frozenset(ARITHMETIC_RULE_SPECS)


@dataclass(frozen=True)
class ReduceResult:
    """1 本の equation reducer を適用した結果。"""

    mapping: dict[str, int] | None
    trials: int
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    candidates: tuple[dict[str, int], ...] = ()
    notes: tuple[str, ...] = ()
    truncated: bool = False
    full_rows: bool = False


@dataclass(frozen=True)
class LinearState:
    """既知 digit を代入した後の線形式。"""

    coeff: dict[str, int]
    target: int
    unknown: tuple[str, ...]


@dataclass(frozen=True)
class PairPlan:
    """2 変数合同式 reducer の可視試行。"""

    first: str
    second: str
    rows: tuple[tuple[str, str, str], ...]
    trials: int
    note: str


@dataclass(frozen=True)
class SplitScore:
    """m=3/m=4 の split 選択に使う軽量 score。"""

    solve_symbols: tuple[str, ...]
    context_symbols: tuple[str, ...]
    solve_items: tuple[tuple[str, int], ...]
    context_items: tuple[tuple[str, int], ...]
    solve_gcd: int
    q: int
    eff: int
    context_span: int
    solve_span: int
    base: int
    score: int


@dataclass(frozen=True)
class MaxModMinPlan:
    """max mod min reducer の向きと生成経路を表す。"""

    side: str
    path: str
    large_text: str
    small_text: str
    rem_text: str


@dataclass(frozen=True)
class MaxModMinPlanScore:
    """max mod min plan の実行前 score を表す。"""

    plan: MaxModMinPlan
    solve_label: str
    context_texts: tuple[str, ...]
    equation: str
    score: int


@dataclass(frozen=True)
class MaxModMinPlanRun:
    """max mod min reducer の 1 plan 実行結果。"""

    plan: MaxModMinPlan
    result: ReduceResult


@dataclass(frozen=True)
class QueryEvaluation:
    """query の評価結果を保持する。"""

    prediction: str | None
    value_text: str | None
    answer_digits: str | None
    missing_digits: tuple[int, ...] = ()


@dataclass(frozen=True)
class RhsView:
    """RHS の符号 marker と本体を分けた表現。"""

    edge: str
    magnitude: str


@dataclass(frozen=True)
class RuleCost:
    """rule selection に使う cost の内訳。"""

    rule_name: str
    group: str
    stat_count: int
    stat_cost: int
    len_cost: int
    surface_cost: int = 0

    @property
    def total(self) -> int:
        """合計 cost を返す。"""

        return self.stat_cost + self.len_cost + self.surface_cost


@dataclass(frozen=True)
class SearchEvent:
    """子探索で試した rule の終了状態。"""

    operator: str
    lhs: str
    rule_name: str
    status: str
    depth: int


@dataclass(frozen=True)
class SearchLogEntry:
    """探索診断用の runtime log。正解情報は持たない。"""

    event: str
    depth: int
    candidate_count: int
    used_count: int
    selected_mode: str | None
    rule_state: tuple[tuple[str, str], ...] = ()
    equation_lhs: str | None = None
    operator: str | None = None
    rule_name: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class RulePrecheckRow:
    """rule-level precheck で確認した equation 1 行。"""

    eq: Eq
    normalized: NormalizedEq
    assignment: str | None = None
    input_mapping: dict[str, int] | None = None
    display_mapping: dict[str, int] | None = None
    contradiction: bool = False
    status: str | None = None


@dataclass(frozen=True)
class RulePrecheck:
    """rule 仮定直後に同じ operator の式から得た軽量検査結果。"""

    rows: tuple[RulePrecheckRow, ...]
    candidates: tuple[dict[str, int], ...]
    contradiction: bool = False


@dataclass(frozen=True)
class RuleAttempt:
    """1 equation 内で試した rule の結果。"""

    operator: str
    lhs: str
    rule_name: str
    status: str
    normalized: NormalizedEq | None = None
    result: ReduceResult | None = None
    mode_after: str | None = None
    precheck: RulePrecheck | None = None


@dataclass(frozen=True)
class SelectedStep:
    """search loop で採用した equation reduction の記録。"""

    normalized: NormalizedEq
    reason: str
    result: ReduceResult
    rule_attempts: tuple[RuleAttempt, ...]
    mode_after: str | None = None


@dataclass(frozen=True)
class SearchOutcome:
    """式単位 backtracking 後の探索結果。"""

    prediction: str | None
    query_mapping: dict[str, int] | None
    final_mapping: dict[str, int]
    candidate_mappings: tuple[dict[str, int], ...]
    rule_by_operator: dict[str, str]
    selected_steps: tuple[SelectedStep, ...]


@dataclass(frozen=True)
class SymbolicReducerSolveResult:
    """solver core の結果と trace renderer 用の構造化入力を保持する。"""

    prediction: str | None
    trace_kind: str
    message: str | None = None
    examples: tuple[Eq, ...] = ()
    query: Eq | None = None
    join_candidates_by_operator: dict[str, frozenset[str]] | None = None
    scan_mapping: dict[str, int] | None = None
    final_mapping: dict[str, int] | None = None
    scan_rows: tuple[tuple[str, str, str], ...] = ()
    selected_steps: tuple[SelectedStep, ...] = ()
    rule_by_operator: dict[str, str] | None = None
    initial_rule_by_operator: dict[str, str] | None = None
    initial_mode: str | None = None
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None = None
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]] | None = None
    backtrack_events: tuple[SearchEvent, ...] = ()
    search_log: tuple[SearchLogEntry, ...] = ()


def solve_equation_transformation_symbolic_reducer(prompt: str) -> str | None:
    """pure-symbol equation transformation を symbolic reducer で解く。"""

    return solve_equation_transformation_symbolic_reducer_result(prompt).prediction


def solve_equation_transformation_symbolic_reducer_catalog_pivot(prompt: str) -> str | None:
    """catalog local rows で pivot を選ぶ symbolic reducer で解く。"""

    return solve_equation_transformation_symbolic_reducer_catalog_pivot_result(prompt).prediction


def solve_equation_transformation_symbolic_reducer_exhaustive_upto4(prompt: str) -> str | None:
    """unknown<=4 の線形式だけ全列挙する symbolic reducer で解く。"""

    return solve_equation_transformation_symbolic_reducer_exhaustive_upto4_result(prompt).prediction


def solve_equation_transformation_symbolic_reducer_details(prompt: str) -> EquationTransformationSolveDetails:
    """pure-symbol equation transformation を解き、trace renderer で trace 行を返す。"""

    from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer_trace import (
        build_symbolic_reducer_solve_details,
    )

    return build_symbolic_reducer_solve_details(solve_equation_transformation_symbolic_reducer_result(prompt))


def solve_equation_transformation_symbolic_reducer_exhaustive_upto4_result(
    prompt: str,
) -> SymbolicReducerSolveResult:
    """unknown<=4 の線形式だけ全列挙する symbolic reducer 結果を返す。"""

    return solve_equation_transformation_symbolic_reducer_result(
        prompt,
        linear_strategy=LINEAR_STRATEGY_EXHAUSTIVE_U4,
    )


def solve_equation_transformation_symbolic_reducer_catalog_pivot_result(
    prompt: str,
    *,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
) -> SymbolicReducerSolveResult:
    """catalog local rows で pivot を選ぶ symbolic reducer 結果を返す。"""

    return solve_equation_transformation_symbolic_reducer_result(
        prompt,
        linear_strategy=linear_strategy,
        pivot_strategy=PIVOT_STRATEGY_CATALOG_LOCAL_ROWS,
    )


def solve_equation_transformation_symbolic_reducer_result(
    prompt: str,
    *,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
    pivot_strategy: str = PIVOT_STRATEGY_UNKNOWN_WEIGHT,
) -> SymbolicReducerSolveResult:
    """pure-symbol equation transformation を解き、表示前の結果だけを返す。"""

    _validate_linear_strategy(linear_strategy)
    _validate_pivot_strategy(pivot_strategy)
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return SymbolicReducerSolveResult(
            prediction=None,
            trace_kind="message",
            message="Parse failed",
        )
    examples, query = parsed
    if _is_literal_numeric(examples, query):
        return SymbolicReducerSolveResult(
            prediction=None,
            trace_kind="message",
            message="This symbolic reducer skips literal numeric prompts",
        )
    query_fast_path = _solve_unseen_query_operator_fast_path(examples, query)
    if query_fast_path is not None:
        return query_fast_path

    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    join_details = _solve_direct_join_if_available(
        examples=examples,
        query=query,
        join_candidates_by_operator=join_candidates_by_operator,
    )
    if join_details is not None:
        return join_details
    return _solve_arithmetic_reducer_result(
        examples=examples,
        query=query,
        join_candidates_by_operator=join_candidates_by_operator,
        linear_strategy=linear_strategy,
        pivot_strategy=pivot_strategy,
    )


def _validate_linear_strategy(linear_strategy: str) -> None:
    """linear reducer の strategy 名を検証する。"""

    if linear_strategy not in {LINEAR_STRATEGY_BUDGETED, LINEAR_STRATEGY_EXHAUSTIVE_U4}:
        raise ValueError(f"未知の linear_strategy です: {linear_strategy}")


def _validate_pivot_strategy(pivot_strategy: str) -> None:
    """pivot strategy 名を検証する。"""

    if pivot_strategy not in {PIVOT_STRATEGY_UNKNOWN_WEIGHT, PIVOT_STRATEGY_CATALOG_LOCAL_ROWS}:
        raise ValueError(f"未知の pivot_strategy です: {pivot_strategy}")


def _solve_direct_join_if_available(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
) -> SymbolicReducerSolveResult | None:
    """query operator が join と確定できる場合だけ直接解く。"""

    query_join_candidates = join_candidates_by_operator.get(query.op, frozenset())
    if not query_join_candidates:
        return None
    prediction = _choose_join_prediction(query, query_join_candidates)
    return SymbolicReducerSolveResult(
        prediction=prediction,
        trace_kind="direct_join",
        examples=tuple(examples),
        query=query,
        join_candidates_by_operator=join_candidates_by_operator,
    )


def _solve_arithmetic_reducer_result(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
    pivot_strategy: str = PIVOT_STRATEGY_UNKNOWN_WEIGHT,
) -> SymbolicReducerSolveResult:
    """join 以外の operator を fixed arithmetic reducer で解く。"""

    rule_domain_by_operator = _build_rule_domain_by_operator(
        examples=examples,
        query=query,
        join_candidates_by_operator=join_candidates_by_operator,
    )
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
        if example.op in rule_domain_by_operator and not join_candidates_by_operator.get(example.op, frozenset())
    ]
    allow_unseen_query_rule_prior = (
        query.op not in _ordered_example_operators(examples) and query.op in SURFACE_PRIOR_QUERY_OPERATORS
    )
    mapping, scan_rows = _run_deterministic_scan(arithmetic_examples, initial_rule_by_operator)
    scan_mapping = dict(mapping)
    all_digit_symbols = _problem_digit_symbols(examples, query)
    backtrack_events: list[SearchEvent] = []
    search_log: list[SearchLogEntry] = []
    trace_steps: list[SelectedStep] = []
    outcome = _search_equation_stack(
        arithmetic_examples=arithmetic_examples,
        query=query,
        all_digit_symbols=all_digit_symbols,
        preferred_rule_by_operator=initial_rule_by_operator,
        selected_rule_by_operator={},
        selected_mode=initial_mode,
        candidate_mappings=(mapping,),
        used_indices=frozenset(),
        selected_steps=(),
        rule_costs_by_operator=rule_costs_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        rejected_rules_by_operator={},
        backtrack_events=backtrack_events,
        search_log=search_log,
        trace_steps=trace_steps,
        allow_unseen_query_rule_prior=allow_unseen_query_rule_prior,
        linear_strategy=linear_strategy,
        pivot_strategy=pivot_strategy,
    )
    if outcome is None or outcome.prediction is None:
        fallback_rules = _with_inferred_query_rule(
            query=query,
            rule_by_operator=initial_rule_by_operator,
            rule_costs_by_operator=rule_costs_by_operator,
            rule_domain_by_operator=rule_domain_by_operator,
            selected_mode=initial_mode,
            rejected_rules_by_operator={},
            allow_unseen_query_rule_prior=allow_unseen_query_rule_prior,
        )
        query_eval, query_mapping = _eval_first_arithmetic_query_candidate(
            query,
            (mapping,),
            fallback_rules,
        )
        prediction = query_eval.prediction if query_eval is not None and query_eval.prediction is not None else None
        if prediction is None:
            prediction = _apply_join_rule(query, "join")
        final_mapping = query_mapping if query_mapping is not None else mapping
        selected_steps = tuple(trace_steps)
        final_rule_by_operator = fallback_rules
    else:
        prediction = outcome.prediction
        final_mapping = outcome.query_mapping if outcome.query_mapping is not None else outcome.final_mapping
        selected_steps = outcome.selected_steps
        final_rule_by_operator = outcome.rule_by_operator

    return SymbolicReducerSolveResult(
        prediction=prediction,
        trace_kind="arithmetic",
        examples=tuple(examples),
        query=query,
        scan_mapping=scan_mapping,
        final_mapping=final_mapping,
        scan_rows=tuple(scan_rows),
        selected_steps=tuple(selected_steps),
        rule_by_operator=final_rule_by_operator,
        initial_rule_by_operator=initial_rule_by_operator,
        initial_mode=initial_mode,
        rule_domain_by_operator=rule_domain_by_operator,
        rule_costs_by_operator=rule_costs_by_operator,
        backtrack_events=tuple(backtrack_events),
        search_log=tuple(search_log),
    )


def _parse_prompt(prompt: str) -> tuple[list[Eq], Eq] | None:
    """prompt から len=5 の examples と query を取り出す。"""

    examples: list[Eq] = []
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


def _make_eq(lhs: str, rhs: str, index: int) -> Eq:
    """lhs を AB?CD として分解する。"""

    return Eq(lhs=lhs, rhs=rhs, op=lhs[2], a=lhs[0], b=lhs[1], c=lhs[3], d=lhs[4], index=index)


def _problem_digit_symbols(examples: list[Eq], query: Eq) -> tuple[str, ...]:
    """prompt 上で digit symbol として扱える文字を順序付きで返す。"""

    symbols: list[str] = []
    for equation in examples:
        symbols.extend([equation.a, equation.b, equation.c, equation.d])
        symbols.extend(_rhs_view(equation).magnitude)
    symbols.extend([query.a, query.b, query.c, query.d])
    return tuple(_unique_non_digit_symbols(symbols))


def _is_literal_numeric(examples: list[Eq], query: Eq) -> bool:
    """全 operand が数字だけなら literal numeric とみなす。"""

    chars: list[str] = []
    for eq in [*examples, query]:
        chars.extend([eq.a, eq.b, eq.c, eq.d])
    return all(char.isdigit() for char in chars)


def _solve_unseen_query_operator_fast_path(
    examples: list[Eq],
    query: Eq,
) -> SymbolicReducerSolveResult | None:
    """query operator が examples にない場合は default join で即答する。"""

    seen_ops = _ordered_example_operators(examples)
    if query.op in seen_ops:
        return None
    if query.op in SURFACE_PRIOR_QUERY_OPERATORS:
        return None
    prediction = _apply_join_rule(query, "join")
    return SymbolicReducerSolveResult(
        prediction=prediction,
        trace_kind="unseen_default_join",
        examples=tuple(examples),
        query=query,
    )


def _ordered_example_operators(examples: list[Eq]) -> list[str]:
    """examples に出る operator を出現順で返す。"""

    operators: list[str] = []
    for eq in examples:
        if eq.op not in operators:
            operators.append(eq.op)
    return operators


def _apply_join_rule(eq: Eq, rule_name: str) -> str:
    """join 系 rule を lhs へ直接適用する。"""

    if rule_name == "join":
        return eq.a + eq.b + eq.c + eq.d
    if rule_name == "join_swap":
        return eq.c + eq.d + eq.a + eq.b
    raise ValueError(f"unsupported join rule: {rule_name}")


def _join_rule_names(eq: Eq) -> frozenset[str]:
    """example が満たす join 系 rule 名を返す。"""

    return frozenset(rule_name for rule_name in JOIN_RULE_ORDER if _apply_join_rule(eq, rule_name) == eq.rhs)


def _collect_join_candidates_by_operator(examples: list[Eq]) -> dict[str, frozenset[str]]:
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


def _choose_join_prediction(query: Eq, join_candidates: frozenset[str]) -> str:
    """join 候補から予測を選ぶ。曖昧なら join を優先する。"""

    predictions = {_apply_join_rule(query, rule_name) for rule_name in join_candidates}
    if len(predictions) == 1:
        return next(iter(predictions))
    return _apply_join_rule(query, "join")


def _build_rule_domain_by_operator(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
) -> dict[str, tuple[str, ...]]:
    """operator ごとの active 24-rule domain を作る。"""

    domains: dict[str, tuple[str, ...]] = {}
    examples_by_operator = _examples_by_operator(examples)
    for op in _ordered_operators(examples, query):
        if join_candidates_by_operator.get(op, frozenset()):
            continue
        group = examples_by_operator.get(op, [])
        if not group:
            if op != query.op or op not in SURFACE_PRIOR_QUERY_OPERATORS:
                continue
        family = _operator_family(op, group)
        active_rules: list[str] = []
        for rule_spec in numeric24.RULE_SPECS_BY_PRIORITY:
            rule_name = rule_spec.name
            if rule_name in JOIN_RULE_SET:
                continue
            if not _rule_allowed_by_family_and_sign(rule_name, family, group):
                continue
            if not _rule_allowed_by_rhs_lengths(rule_name, group):
                continue
            active_rules.append(rule_name)
        domains[op] = tuple(active_rules)
    return domains


def _examples_by_operator(examples: list[Eq]) -> dict[str, list[Eq]]:
    """operator ごとに examples をまとめる。"""

    groups: dict[str, list[Eq]] = {}
    for eq in examples:
        groups.setdefault(eq.op, []).append(eq)
    return groups


def _operator_family(op: str, group: list[Eq]) -> str:
    """join scan 後の non-join family を返す。"""

    if any(_rhs_view(eq).edge != "none" for eq in group):
        return "marked_sub"
    return "open_non_join"


def _rhs_view(eq: Eq) -> RhsView:
    """RHS 端の operator echo を sign marker として分離する。"""

    if eq.rhs.startswith(eq.op):
        return RhsView(edge="prefix", magnitude=eq.rhs[1:])
    if eq.rhs.endswith(eq.op):
        return RhsView(edge="suffix", magnitude=eq.rhs[:-1])
    return RhsView(edge="none", magnitude=eq.rhs)


def _rule_allowed_by_family_and_sign(rule_name: str, family: str, group: list[Eq]) -> bool:
    """family と RHS sign marker の位置から rule を hard reject する。"""

    if not _rule_allowed_by_edge_classes(rule_name, group):
        return False
    if family == "marked_sub" and not _rule_can_emit_sign(rule_name):
        return False
    for eq in group:
        edge = _rhs_view(eq).edge
        if edge == "prefix" and not _rule_can_emit_prefix_sign(rule_name):
            return False
        if edge == "suffix" and not _rule_can_emit_suffix_sign(rule_name):
            return False
    return True


def _rule_allowed_by_rhs_lengths(rule_name: str, group: list[Eq]) -> bool:
    """RHS magnitude 長から rule を hard reject できるかを返す。"""

    if not group:
        return True
    allowed_lengths = PREFERRED_RHS_LENGTHS_BY_GROUP.get(_rule_group(rule_name), frozenset())
    if not allowed_lengths:
        return True
    return all(len(_rhs_view(eq).magnitude) in allowed_lengths for eq in group)


def _rule_allowed_by_edge_classes(rule_name: str, group: list[Eq]) -> bool:
    """RHS 端 marker とゼロ行の見た目から diff/sub 系 rule を絞る。"""

    if not group:
        return True
    classes = {_edge_class_for_rule(rule_name, eq) for eq in group}
    if None in classes:
        return True
    allowed = _allowed_edge_classes_for_rule(rule_name)
    return bool(allowed) and all(edge_class in allowed for edge_class in classes if edge_class is not None)


def _edge_class_for_rule(rule_name: str, eq: Eq) -> str | None:
    """rule から見た RHS edge class を返す。算術差分系以外は None。"""

    if rule_name not in _EXPLICIT_DIFF_EDGE_RULES:
        return None
    edge = _rhs_view(eq).edge
    if edge == "prefix":
        return "P"
    if edge == "suffix":
        return "S"
    return "N0" if _rule_has_visible_zero_difference(rule_name, eq) else "N+"


def _rule_has_visible_zero_difference(rule_name: str, eq: Eq) -> bool:
    """式の見た目だけで差分が 0 と分かるかを返す。"""

    if _rule_mode(rule_name) == MODE_FLIP:
        return eq.b + eq.a == eq.d + eq.c
    return eq.a + eq.b == eq.c + eq.d


def _allowed_edge_classes_for_rule(rule_name: str) -> frozenset[str]:
    """diff/sub 系 rule が受け入れる edge class 集合を返す。"""

    if rule_name in {RULE_SUB, SUB_RULE_PREFIX}:
        return frozenset({"N0", "N+", "P"})
    if rule_name == SUB_RULE_SUFFIX:
        return frozenset({"N0", "N+", "S"})
    if rule_name in {RULE_ABSDIFF, RULE_FLIP_ABSDIFF}:
        return frozenset({"N0", "N+"})
    if rule_name in {RULE_ABSDIFF_PREFIX, RULE_FLIP_ABSDIFF_PREFIX}:
        return frozenset({"N0", "P"})
    if rule_name == RULE_FLIP_ABSDIFF_SUFFIX:
        return frozenset({"N0", "S"})
    return frozenset()


_EXPLICIT_DIFF_EDGE_RULES = frozenset(
    {
        RULE_SUB,
        SUB_RULE_PREFIX,
        SUB_RULE_SUFFIX,
        RULE_ABSDIFF,
        RULE_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF,
        RULE_FLIP_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF_SUFFIX,
    }
)


def _rule_can_emit_sign(rule_name: str) -> bool:
    """rule が operator echo の sign marker を出せるかを返す。"""

    return _rule_can_emit_prefix_sign(rule_name) or _rule_can_emit_suffix_sign(rule_name)


def _rule_can_emit_prefix_sign(rule_name: str) -> bool:
    """rule が prefix sign marker を出せるかを返す。"""

    if rule_name in ARITHMETIC_RULE_SPECS:
        return ARITHMETIC_RULE_SPECS[rule_name].can_emit_prefix_sign
    return rule_name in {"absdiff_prefix", "flip_sub_prefix", "flip_absdiff_prefix"}


def _rule_can_emit_suffix_sign(rule_name: str) -> bool:
    """rule が suffix sign marker を出せるかを返す。"""

    if rule_name in ARITHMETIC_RULE_SPECS:
        return ARITHMETIC_RULE_SPECS[rule_name].can_emit_suffix_sign
    return rule_name in {"flip_sub_suffix", "flip_absdiff_suffix"}


def _build_rule_costs_by_operator(
    examples: list[Eq],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
) -> dict[str, tuple[RuleCost, ...]]:
    """operator ごとの rule cost table を作る。"""

    examples_by_operator = _examples_by_operator(examples)
    costs_by_operator: dict[str, tuple[RuleCost, ...]] = {}
    for op, rules in rule_domain_by_operator.items():
        stat_counts = {_rule_name: _numeric_stat_count(_rule_name, op) for _rule_name in rules}
        max_count = max(stat_counts.values()) if stat_counts else 0
        costs: list[RuleCost] = []
        for rule_name in rules:
            group = _rule_group(rule_name)
            costs.append(
                RuleCost(
                    rule_name=rule_name,
                    group=group,
                    stat_count=stat_counts[rule_name],
                    stat_cost=_stat_cost(stat_counts[rule_name], max_count),
                    len_cost=_len_cost(rule_name, examples_by_operator.get(op, [])),
                    surface_cost=_surface_cost(op, rule_name),
                )
            )
        costs.sort(
            key=lambda cost: (
                cost.total,
                cost.surface_cost,
                cost.stat_cost,
                cost.len_cost,
                _numeric_priority_rank(cost.rule_name),
            )
        )
        costs_by_operator[op] = tuple(costs)
    return costs_by_operator


def _numeric_stat_count(rule_name: str, op: str) -> int:
    """numeric24 の support size と operator prior を trace 用 count にする。"""

    support_size = numeric24.RULE_SPEC_BY_NAME[rule_name].support_size
    prior_offset = numeric24.NUMERIC24_PRIORITY_CONFIG.operator_prior_offsets.get(op, {}).get(rule_name, 0)
    prior_bonus = max(0, -prior_offset)
    return support_size + prior_bonus


def _numeric_priority_rank(rule_name: str) -> int:
    """numeric24 priority rank を返す。"""

    return numeric24.RULE_PRIORITY_BY_NAME.get(rule_name, 999)


def _stat_cost(count: int, max_count: int) -> int:
    """bucket 化した stat cost を返す。"""

    if max_count == 0 or count == 0:
        return 3
    if count == max_count:
        return 0
    if 2 * count >= max_count:
        return 1
    return 2


def _len_cost(rule_name: str, group: list[Eq]) -> int:
    """rule group の preferred RHS 長から外れる examples 数を返す。"""

    spec = ARITHMETIC_RULE_SPECS.get(rule_name)
    preferred = (
        spec.preferred_rhs_lengths
        if spec is not None
        else PREFERRED_RHS_LENGTHS_BY_GROUP.get(_rule_group(rule_name), frozenset())
    )
    if not preferred:
        return 0
    return sum(1 for eq in group if len(_rhs_view(eq).magnitude) not in preferred)


def _surface_cost(op: str, rule_name: str) -> int:
    """operator の見た目と rule group がずれる場合の prior cost を返す。"""

    group = _rule_group(rule_name)
    if op == "+":
        return 0 if group == "add" else OPERATOR_PRIOR_MISMATCH_COST
    if op == "*":
        return 0 if group == "mul" else OPERATOR_PRIOR_MISMATCH_COST
    if op == "-":
        return 0 if group in {"sub", "marked_sub"} else OPERATOR_PRIOR_MISMATCH_COST
    return 0


def _rule_group(rule_name: str) -> str:
    """rule 名を今回の粗い group に落とす。"""

    if rule_name in JOIN_RULE_SET:
        return "join"
    if rule_name in ARITHMETIC_RULE_SPECS:
        return ARITHMETIC_RULE_SPECS[rule_name].group
    if "mul" in rule_name:
        return "mul"
    if "add" in rule_name:
        return "add"
    if _rule_can_emit_sign(rule_name):
        return "marked_sub"
    return "sub"


def _rule_constraint_group(rule_name: str) -> str:
    """同一問題内で重複禁止に使う粗い group を返す。"""

    group = _rule_group(rule_name)
    if group in {"sub", "marked_sub"}:
        return "sub"
    return group


def _used_non_join_constraint_groups(
    rule_by_operator: dict[str, str],
    *,
    excluding_operator: str | None = None,
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None = None,
) -> set[str]:
    """すでに他 operator に割り当てた non-join group を返す。"""

    groups: set[str] = set()
    for operator, rule_name in rule_by_operator.items():
        if operator == excluding_operator:
            continue
        group = _rule_constraint_group(rule_name)
        if group != "join":
            groups.add(group)
    for operator, domain in (rule_domain_by_operator or {}).items():
        if operator == excluding_operator or operator in rule_by_operator:
            continue
        mandatory_group = _mandatory_constraint_group(domain)
        if mandatory_group is not None and mandatory_group != "join":
            groups.add(mandatory_group)
    return groups


def _mandatory_constraint_group(rule_domain: tuple[str, ...]) -> str | None:
    """domain 全体が 1 つの constraint group だけを許すならその group を返す。"""

    groups = {_rule_constraint_group(rule_name) for rule_name in rule_domain if rule_name not in JOIN_RULE_SET}
    groups.discard("join")
    if len(groups) != 1:
        return None
    return next(iter(groups))


def _rule_rejection_reason(
    *,
    operator: str,
    rule_name: str,
    selected_mode: str | None,
    rule_by_operator: dict[str, str],
    rejected_rules_by_operator: dict[str, dict[str, str]],
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None = None,
) -> str | None:
    """現在 state で rule を active から外す理由を返す。"""

    explicit_rejection = rejected_rules_by_operator.get(operator, {}).get(rule_name)
    if explicit_rejection is not None:
        return explicit_rejection
    if not _rule_allowed_by_mode(rule_name, selected_mode):
        return "mode"
    group = _rule_constraint_group(rule_name)
    used_groups = _used_non_join_constraint_groups(
        rule_by_operator,
        excluding_operator=operator,
        rule_domain_by_operator=rule_domain_by_operator,
    )
    if group != "join" and group in used_groups:
        return f"used_group={group}"
    return None


def _rule_mode(rule_name: str) -> str | None:
    """rule 名から normal / flip mode を返す。"""

    if rule_name in ARITHMETIC_RULE_SPECS:
        return ARITHMETIC_RULE_SPECS[rule_name].mode
    if rule_name.startswith("flip_"):
        return MODE_FLIP
    if rule_name in numeric24.RULE_SPEC_BY_NAME and rule_name not in JOIN_RULE_SET:
        return MODE_NORMAL
    return None


def _mode_from_rule_map(rule_by_operator: dict[str, str]) -> str | None:
    """選択済み rule 群から mode を返す。矛盾すれば conflict を返す。"""

    modes = {_rule_mode(rule_name) for rule_name in rule_by_operator.values()}
    modes.discard(None)
    if not modes:
        return None
    if len(modes) == 1:
        return next(iter(modes))
    return MODE_CONFLICT


def _merge_mode(current_mode: str | None, rule_name: str) -> str:
    """現在 mode と新しい rule の mode を合成する。"""

    rule_mode = _rule_mode(rule_name)
    if rule_mode is None:
        return current_mode or MODE_UNRESOLVED
    if current_mode in {None, MODE_UNRESOLVED}:
        return rule_mode
    if current_mode == rule_mode:
        return current_mode
    return MODE_CONFLICT


def _rule_allowed_by_mode(rule_name: str, selected_mode: str | None) -> bool:
    """mode 確定後に反対 mode の rule を落とす。"""

    if selected_mode in {None, MODE_UNRESOLVED}:
        return True
    return _rule_mode(rule_name) in {None, selected_mode}


def _rule_allowed_by_search_state(
    rule_name: str,
    selected_mode: str | None,
    *,
    allow_unset_sub: bool = False,
) -> bool:
    """現在の mode state で探索対象にできる rule かを返す。"""

    del allow_unset_sub
    return _rule_allowed_by_mode(rule_name, selected_mode)


def _format_mode(mode: str | None) -> str:
    """trace 用に mode を短く表示する。"""

    return mode or MODE_UNRESOLVED


def _build_arithmetic_rule_by_operator(
    *,
    examples: list[Eq],
    query: Eq,
    join_candidates_by_operator: dict[str, frozenset[str]],
) -> dict[str, str]:
    """探索前に確定できる arithmetic rule を返す。

    RHS edge は具体 rule の確定ではなく domain restriction として扱う。
    """

    del examples, query, join_candidates_by_operator
    return {}


def _choose_supported_rule_from_domain(
    *,
    preferred_rule: str | None,
    rule_domain: tuple[str, ...],
    rule_costs: tuple[RuleCost, ...],
) -> str | None:
    """domain 内で実装済みの rule を選ぶ。未実装 rule は矛盾扱いで飛ばす。"""

    domain = set(rule_domain)
    if preferred_rule is None:
        return None
    if preferred_rule in domain and preferred_rule in SUPPORTED_ARITHMETIC_RULES:
        return preferred_rule
    for cost in rule_costs:
        if cost.rule_name not in SUPPORTED_ARITHMETIC_RULES:
            continue
        if cost.rule_name not in domain:
            continue
        return cost.rule_name
    return None


def _ordered_operators(examples: list[Eq], query: Eq) -> list[str]:
    """prompt に出る operator を出現順で返す。"""

    operators: list[str] = []
    for eq in examples:
        if eq.op not in operators:
            operators.append(eq.op)
    if query.op not in operators:
        operators.append(query.op)
    return operators


def _infer_surface_mode(examples: list[Eq], join_candidates_by_operator: dict[str, frozenset[str]]) -> str:
    """式の見た目から normal / flip mode を選ぶ。曖昧なら flip に倒す。"""

    has_normal = False
    has_flip = False
    operators: list[str] = []
    for eq in examples:
        if eq.op not in operators:
            operators.append(eq.op)
    for op in operators:
        if join_candidates_by_operator.get(op, frozenset()):
            continue
        group = [eq for eq in examples if eq.op == op]
        normal_signal, flip_signal = _surface_mode_signals(group)
        has_normal = has_normal or normal_signal
        has_flip = has_flip or flip_signal
    if has_normal and not has_flip:
        return MODE_NORMAL
    return MODE_FLIP


def _surface_mode_trace_rows(examples: list[Eq], query: Eq, arithmetic_mode: str) -> list[str]:
    """mode 判定の根拠を trace 行にする。"""

    join_candidates_by_operator = _collect_join_candidates_by_operator(examples)
    rows: list[str] = []
    for op in _ordered_operators(examples, query):
        group = [eq for eq in examples if eq.op == op]
        if not group:
            continue
        join_candidates = join_candidates_by_operator.get(op, frozenset())
        if join_candidates:
            join_text = "/".join(rule for rule in JOIN_RULE_ORDER if rule in join_candidates)
            rows.append(f"{op} {join_text} skip skip {_join_evidence_text(group[0], join_text)}")
            continue
        normal_signal, flip_signal = _surface_mode_signals(group)
        rows.append(
            f"{op} none {_yes_no(normal_signal)} {_yes_no(flip_signal)} "
            f"{_surface_mode_evidence_text(group, normal_signal, flip_signal, arithmetic_mode)}"
        )
    return rows


def _join_evidence_text(eq: Eq, join_text: str) -> str:
    """join 判定の根拠を短く返す。"""

    return f"{eq.lhs}={eq.rhs} matches {join_text}"


def _surface_mode_evidence_text(
    group: list[Eq],
    normal_signal: bool,
    flip_signal: bool,
    arithmetic_mode: str,
) -> str:
    """normal / flip signal の根拠を短く返す。"""

    three_digit = [eq for eq in group if len(eq.rhs) == 3]
    if normal_signal and three_digit and len({eq.rhs[0] for eq in three_digit}) == 1:
        return f"3-digit RHS first symbol is {three_digit[0].rhs[0]} in this operator group"
    if flip_signal and three_digit and len({eq.rhs[-1] for eq in three_digit}) == 1:
        return f"3-digit RHS last symbol is {three_digit[0].rhs[-1]} in this operator group"
    if normal_signal:
        return "RHS last symbol matches the right edge of an input number"
    if flip_signal:
        return "RHS first symbol matches the left edge of an input number"
    return f"no surface signal; mode={arithmetic_mode} is inherited"


def _yes_no(value: bool) -> str:
    """bool を trace 用の yes/no にする。"""

    return "yes" if value else "no"


def _surface_mode_signals(group: list[Eq]) -> tuple[bool, bool]:
    """operator group から normal / flip の surface signal を返す。"""

    has_normal = False
    has_flip = False
    three_digit = [eq for eq in group if len(eq.rhs) == 3]
    if three_digit:
        normal_add = len({eq.rhs[0] for eq in three_digit}) == 1
        flip_add = len({eq.rhs[-1] for eq in three_digit}) == 1
        if normal_add and not flip_add:
            has_normal = True
        if flip_add and not normal_add:
            has_flip = True
    normal_unit = any(eq.rhs and eq.rhs[-1] in {eq.b, eq.d} for eq in group)
    flip_unit = any(eq.rhs and eq.rhs[0] in {eq.a, eq.c} for eq in group)
    if normal_unit and not flip_unit:
        has_normal = True
    if flip_unit and not normal_unit:
        has_flip = True
    return has_normal, has_flip


def _infer_fixed_arithmetic_rule(op: str, group: list[Eq], arithmetic_mode: str) -> str:
    """固定 operator の rule を RHS の符号位置で補正する。"""

    if op == "-":
        inferred = _infer_sub_rule_from_sign(op, group)
        if inferred is not None:
            return inferred
    return _fixed_rule_for_mode(op, arithmetic_mode)


def _fixed_rule_for_mode(op: str, arithmetic_mode: str) -> str:
    """固定 operator に mode を反映した rule を返す。"""

    if arithmetic_mode == MODE_NORMAL:
        return {"*": RULE_MUL, "+": RULE_ADD, "-": RULE_SUB}[op]
    return FIXED_ARITHMETIC_RULES[op]


def _infer_unknown_arithmetic_rule(
    op: str,
    group: list[Eq],
    used_families: set[str],
    arithmetic_mode: str,
) -> str | None:
    """join が切れた unknown operator に低コスト rule を 1 つだけ割り当てる。"""

    if not group:
        return None
    sign_rule = _infer_sub_rule_from_sign(op, group)
    if sign_rule is not None:
        return sign_rule if "sub" not in used_families else None
    if any(len(eq.rhs) == 3 for eq in group):
        carry_index = 0 if arithmetic_mode == MODE_NORMAL else -1
        carry_symbols = {eq.rhs[carry_index] for eq in group if len(eq.rhs) == 3}
        if len(carry_symbols) == 1 and "add" not in used_families:
            return RULE_ADD if arithmetic_mode == MODE_NORMAL else RULE_FLIP_ADD
        return None
    if any(len(eq.rhs) == 4 for eq in group) and "mul" not in used_families:
        return RULE_MUL if arithmetic_mode == MODE_NORMAL else RULE_FLIP_MUL
    return None


def _infer_sub_rule_from_sign(op: str, group: list[Eq]) -> str | None:
    """RHS の符号位置から sub rule を推定する。"""

    inferred: str | None = None
    for eq in group:
        if eq.rhs.endswith(op) and not eq.rhs.startswith(op):
            return SUB_RULE_SUFFIX
        if eq.rhs.startswith(op):
            inferred = SUB_RULE_PREFIX
    return inferred


def _rule_for_equation(eq: Eq, rule_by_operator: dict[str, str] | None) -> str | None:
    """eq に使う arithmetic rule を返す。"""

    if rule_by_operator is not None:
        return rule_by_operator.get(eq.op)
    return FIXED_ARITHMETIC_RULES.get(eq.op)


def _sub_rule_for_equation(eq: Eq, rule_by_operator: dict[str, str] | None) -> str:
    """example の RHS を優先して sub rule を返す。"""

    return _selected_marked_sub_rule(eq, SUB_RULE_PREFIX, rule_by_operator)


def _normalize_arithmetic_equation(
    eq: Eq,
    rule_by_operator: dict[str, str] | None = None,
) -> NormalizedEq | None:
    """fixed arithmetic rule を使う equation を正規化する。"""

    rule = _rule_for_equation(eq, rule_by_operator)
    spec = ARITHMETIC_RULE_SPECS.get(rule or "")
    if spec is None:
        return None
    return spec.normalize(eq, rule_by_operator)


def _run_deterministic_scan(
    examples: list[Eq],
    rule_by_operator: dict[str, str] | None = None,
) -> tuple[dict[str, int], list[tuple[str, str, str]]]:
    """add/sub の deterministic assignment を fixpoint まで適用する。"""

    mapping: dict[str, int] = {}
    rows: list[tuple[str, str, str]] = []
    changed = True
    while changed:
        changed = False
        for eq in examples:
            normalized = _normalize_arithmetic_equation(eq, rule_by_operator)
            if normalized is None:
                continue
            emitted_rows, did_change = _scan_equation_once(normalized, mapping)
            if emitted_rows and not rows:
                rows.extend(emitted_rows)
            elif emitted_rows and rows and len(rows) < len(_initial_scan_rows(examples, rule_by_operator)):
                rows.extend(emitted_rows)
            changed = changed or did_change
        if rows:
            # trace では初回 scan 条件だけを表示する。
            break
    if not rows:
        rows = _initial_scan_rows(examples, rule_by_operator)
    return mapping, rows


def _initial_scan_rows(
    examples: list[Eq],
    rule_by_operator: dict[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """trace 用に deterministic scan 条件を 1 回ぶん列挙する。"""

    rows: list[tuple[str, str, str]] = []
    dummy_mapping: dict[str, int] = {}
    for eq in examples:
        normalized = _normalize_arithmetic_equation(eq, rule_by_operator)
        if normalized is None:
            continue
        emitted, _changed = _scan_equation_once(normalized, dummy_mapping)
        rows.extend(emitted)
    return rows


def _scan_equation_once(normalized: NormalizedEq, mapping: dict[str, int]) -> tuple[list[tuple[str, str, str]], bool]:
    """1 equation から deterministic assignment を拾う。"""

    rows: list[tuple[str, str, str]] = []
    changed = False
    if normalized.op == "+":
        if len(normalized.target) == 3:
            assignment, did_change = _assign_digit(mapping, normalized.target[0], 1)
            rows.append(("add_3digit_carry", normalized.text, assignment or "none"))
            changed = changed or did_change
        unit_assignment = "none"
        if normalized.target and normalized.target[-1] == normalized.eq.a:
            unit_assignment, did_change = _assign_digit(mapping, normalized.eq.c, 0)
            changed = changed or did_change
        elif normalized.target and normalized.target[-1] == normalized.eq.c:
            unit_assignment, did_change = _assign_digit(mapping, normalized.eq.a, 0)
            changed = changed or did_change
        rows.append(("add_unit_selflink", normalized.text, unit_assignment or "none"))
    if normalized.op == "-":
        unit_assignment = "none"
        if normalized.target:
            left_unit = normalized.left[-1]
            right_unit = normalized.right[-1]
            if normalized.target[-1] == left_unit:
                unit_assignment, did_change = _assign_digit(mapping, right_unit, 0)
                changed = changed or did_change
        rows.append(("sub_unit_selflink", normalized.text, unit_assignment or "none"))
    return rows, changed


def _assign_digit(mapping: dict[str, int], symbol: str, digit: int) -> tuple[str | None, bool]:
    """bijection を保って symbol=digit を追加する。"""

    if symbol.isdigit():
        return (None, False) if int(symbol) != digit else (f"{symbol}={digit}", False)
    if symbol in mapping:
        return (f"{symbol}={digit}", False) if mapping[symbol] == digit else (None, False)
    if digit in _used_digit_values(mapping):
        return None, False
    mapping[symbol] = digit
    return f"{symbol}={digit}", True


def _select_next_equation(
    examples: list[Eq],
    query: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    used_indices: set[int],
    rule_by_operator: dict[str, str] | None = None,
    rule_domain_by_operator: dict[str, tuple[str, ...]] | None = None,
    selected_mode: str | None = None,
    rejected_rules_by_operator: dict[str, dict[str, str]] | None = None,
    continuation_operator: str | None = None,
    pivot_strategy: str = PIVOT_STRATEGY_UNKNOWN_WEIGHT,
    catalog_row_counts: Mapping[tuple[str, str], int] | None = None,
) -> tuple[str, Eq] | None:
    """現在の state から次に reducer を当てる equation を 1 本選ぶ。"""

    if pivot_strategy == PIVOT_STRATEGY_CATALOG_LOCAL_ROWS:
        return _select_next_equation_catalog_local_rows(
            examples=examples,
            query=query,
            mapping_candidates=mapping_candidates,
            used_indices=used_indices,
            rule_by_operator=rule_by_operator,
            rule_domain_by_operator=rule_domain_by_operator or {},
            selected_mode=selected_mode,
            rejected_rules_by_operator=rejected_rules_by_operator or {},
            continuation_operator=continuation_operator,
            catalog_row_counts=catalog_row_counts,
        )

    candidates: list[tuple[int, float, int, int, Eq]] = []
    for eq in examples:
        if eq.index in used_indices:
            continue
        unknown_weight = _equation_min_unknown_weight(
            eq,
            mapping_candidates,
            rule_by_operator=rule_by_operator,
            rule_domain_by_operator=rule_domain_by_operator or {},
            selected_mode=selected_mode,
            rejected_rules_by_operator=rejected_rules_by_operator or {},
        )
        if unknown_weight is None:
            continue
        active_count = _active_rule_count_for_mode(
            eq.op,
            rule_domain_by_operator or {},
            selected_mode,
            rule_by_operator=rule_by_operator or {},
            rejected_rules_by_operator=rejected_rules_by_operator or {},
        )
        if active_count == 0:
            continue
        pivot_score = _pivot_score(unknown_weight, eq.op, query.op)
        continuation_tie = 0 if continuation_operator is not None and eq.op == continuation_operator else 1
        query_tie = 0 if eq.op == query.op else 1
        candidates.append((continuation_tie, pivot_score, query_tie, eq.index, eq))
    if not candidates:
        return None
    continuation_tie, _pivot_score_value, query_tie, _index, equation = min(candidates)
    if continuation_tie == 0:
        return "same_operator_continuation", equation
    return ("query_op_fewest_unknowns" if query_tie == 0 else "fewest_unknowns"), equation


def _select_next_equation_catalog_local_rows(
    *,
    examples: list[Eq],
    query: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    used_indices: set[int],
    rule_by_operator: dict[str, str] | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
    continuation_operator: str | None,
    catalog_row_counts: Mapping[tuple[str, str], int] | None,
) -> tuple[str, Eq] | None:
    """catalog の local row 数を主軸に次の equation を選ぶ。"""

    row_counts = catalog_row_counts if catalog_row_counts is not None else _numeric24_signature_row_counts()
    state_symbols = _state_symbols_from_mapping_candidates(mapping_candidates)
    candidates: list[tuple[int, int, int, int, int, float, int, int, str, Eq]] = []
    for eq in examples:
        if eq.index in used_indices:
            continue
        active_rules = _active_supported_rules_for_operator(
            eq.op,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator or {},
            rejected_rules_by_operator=rejected_rules_by_operator,
        )
        if not active_rules:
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
        signature = _catalog_signature_for_equation(eq)
        rule_rows = [
            (_catalog_local_rows_for_rule_signature(row_counts, rule_name, signature), index, rule_name)
            for index, rule_name in enumerate(active_rules)
        ]
        local_rows, _rule_index, best_rule = min(rule_rows)
        eq_symbols = set(_equation_catalog_symbols(eq))
        shared = len(eq_symbols & state_symbols)
        new = len(eq_symbols - state_symbols)
        shared_miss = 1 if state_symbols and shared == 0 else 0
        continuation_tie = 0 if continuation_operator is not None and eq.op == continuation_operator else 1
        query_tie = 0 if eq.op == query.op else 1
        candidates.append(
            (
                shared_miss,
                local_rows,
                new,
                -shared,
                continuation_tie,
                _pivot_score(unknown_weight, eq.op, query.op),
                query_tie,
                eq.index,
                best_rule,
                eq,
            )
        )
    if not candidates:
        return None
    shared_miss, local_rows, new, neg_shared, _continuation_tie, _unknown_score, _query_tie, _index, rule_name, eq = min(
        candidates
    )
    shared = -neg_shared
    rows_text = "missing" if local_rows == CATALOG_PIVOT_MISSING_ROWS else str(local_rows)
    reason = f"catalog_local_rows:{rule_name}:rows={rows_text}:shared={shared}:new={new}:miss={shared_miss}"
    return reason, eq


def _catalog_signature_for_equation(eq: Eq) -> str:
    """visible equation の left/right/output から catalog signature を作る。"""

    rhs_view = _rhs_view(eq)
    if rhs_view.edge == "prefix":
        rhs_text = f"-{rhs_view.magnitude}"
    elif rhs_view.edge == "suffix":
        rhs_text = f"{rhs_view.magnitude}-"
    else:
        rhs_text = rhs_view.magnitude
    return _canonical_symbol_signature(eq.a + eq.b + eq.c + eq.d + rhs_text)


def _catalog_local_rows_for_rule_signature(
    row_counts: Mapping[tuple[str, str], int],
    rule_name: str,
    signature: str,
) -> int:
    """reducer rule と signature に対応する local row 数を返す。"""

    return row_counts.get((rule_name, signature), CATALOG_PIVOT_MISSING_ROWS)


def _canonical_symbol_signature(text: str) -> str:
    """任意の symbol 列を初出順 A,B,C,... の equality pattern に変換する。"""

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    label_by_symbol: dict[str, str] = {}
    parts: list[str] = []
    for symbol in text:
        if symbol == "-":
            parts.append("-")
            continue
        label = label_by_symbol.get(symbol)
        if label is None:
            index = len(label_by_symbol)
            label = labels[index] if index < len(labels) else f"N{index}"
            label_by_symbol[symbol] = label
        parts.append(label)
    return "".join(parts)


def _equation_catalog_symbols(eq: Eq) -> tuple[str, ...]:
    """catalog signature に現れる非 digit symbol を重複なしで返す。"""

    return tuple(_unique_non_digit_symbols([*eq.a, *eq.b, *eq.c, *eq.d, *_rhs_view(eq).magnitude]))


def _state_symbols_from_mapping_candidates(mapping_candidates: tuple[dict[str, int], ...]) -> set[str]:
    """現在の候補 state に含まれる symbol 集合を返す。"""

    symbols: set[str] = set()
    for mapping in mapping_candidates:
        for symbol in mapping:
            if symbol.isdigit() or _is_offset_key(symbol):
                continue
            symbols.add(symbol)
    return symbols


@lru_cache(maxsize=1)
def _numeric24_signature_row_counts() -> Mapping[tuple[str, str], int]:
    """22-rule catalog の row count index を返す。"""

    from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_signature_catalog import (
        build_signature_row_count_index,
    )

    return build_signature_row_count_index()


def _equation_min_unknown_weight(
    eq: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    *,
    rule_by_operator: dict[str, str] | None,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> float | None:
    """未確定 rule の式も含め、使用可能 rule で最小の未知数を返す。"""

    if rule_by_operator is not None and eq.op in rule_by_operator:
        rule_name = rule_by_operator[eq.op]
        if (
            _rule_rejection_reason(
                operator=eq.op,
                rule_name=rule_name,
                selected_mode=selected_mode,
                rule_by_operator=rule_by_operator,
                rejected_rules_by_operator=rejected_rules_by_operator,
                rule_domain_by_operator=rule_domain_by_operator,
            )
            is not None
        ):
            return None
        normalized = _normalize_arithmetic_equation(eq, rule_by_operator)
        if normalized is None:
            return None
        return _equation_unknown_weight(normalized, mapping_candidates)
    counts: list[float] = []
    for rule_name in rule_domain_by_operator.get(eq.op, ()):
        if rule_name not in SUPPORTED_ARITHMETIC_RULES:
            continue
        if (
            _rule_rejection_reason(
                operator=eq.op,
                rule_name=rule_name,
                selected_mode=selected_mode,
                rule_by_operator=rule_by_operator or {},
                rejected_rules_by_operator=rejected_rules_by_operator,
                rule_domain_by_operator=rule_domain_by_operator,
            )
            is not None
        ):
            continue
        normalized = _normalize_arithmetic_equation(eq, {eq.op: rule_name})
        if normalized is None:
            continue
        counts.append(_equation_unknown_weight(normalized, mapping_candidates))
    if not counts:
        return None
    return min(counts)


def _search_equation_stack(
    *,
    arithmetic_examples: list[Eq],
    query: Eq,
    all_digit_symbols: tuple[str, ...],
    preferred_rule_by_operator: dict[str, str],
    selected_rule_by_operator: dict[str, str],
    selected_mode: str | None,
    candidate_mappings: tuple[dict[str, int], ...],
    used_indices: frozenset[int],
    selected_steps: tuple[SelectedStep, ...],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    rejected_rules_by_operator: dict[str, dict[str, str]],
    backtrack_events: list[SearchEvent],
    search_log: list[SearchLogEntry],
    trace_steps: list[SelectedStep],
    allow_unseen_query_rule_prior: bool,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
    pivot_strategy: str = PIVOT_STRATEGY_UNKNOWN_WEIGHT,
    search_depth: int = 0,
) -> SearchOutcome | None:
    """式単位の choice point を積み、後続式が全滅したら前の式へ戻る。"""

    if not candidate_mappings:
        _append_search_log(
            search_log,
            event="candidate_empty",
            depth=search_depth,
            candidate_mappings=candidate_mappings,
            used_indices=used_indices,
            selected_mode=selected_mode,
            rule_by_operator=_merge_rule_maps(preferred_rule_by_operator, selected_rule_by_operator),
        )
        return None
    if selected_mode == MODE_CONFLICT:
        _append_search_log(
            search_log,
            event="mode_conflict",
            depth=search_depth,
            candidate_mappings=candidate_mappings,
            used_indices=used_indices,
            selected_mode=selected_mode,
            rule_by_operator=_merge_rule_maps(preferred_rule_by_operator, selected_rule_by_operator),
        )
        return None
    effective_rules = _merge_rule_maps(preferred_rule_by_operator, selected_rule_by_operator)
    decode_rules = _with_inferred_query_rule(
        query=query,
        rule_by_operator=effective_rules,
        rule_costs_by_operator=rule_costs_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
        allow_unseen_query_rule_prior=allow_unseen_query_rule_prior,
    )
    query_candidate_mappings, completion_detail = _complete_singleton_all_different_candidates(
        candidate_mappings,
        all_digit_symbols,
    )
    if completion_detail is not None:
        _append_search_log(
            search_log,
            event="all_different_completion",
            depth=search_depth,
            candidate_mappings=query_candidate_mappings,
            used_indices=used_indices,
            selected_mode=selected_mode,
            rule_by_operator=decode_rules,
            detail=completion_detail,
        )
    query_eval, query_mapping = _eval_unique_arithmetic_query_candidates(query, query_candidate_mappings, decode_rules)
    if query_eval is not None and query_eval.prediction is not None:
        _append_search_log(
            search_log,
            event="query_unique",
            depth=search_depth,
            candidate_mappings=query_candidate_mappings,
            used_indices=used_indices,
            selected_mode=selected_mode,
            rule_by_operator=decode_rules,
            detail=f"prediction_count=1 decodable=1 missing=none prediction={query_eval.prediction}",
        )
        return SearchOutcome(
            prediction=query_eval.prediction,
            query_mapping=query_mapping,
            final_mapping=query_mapping if query_mapping is not None else candidate_mappings[0],
            candidate_mappings=query_candidate_mappings,
            rule_by_operator=decode_rules,
            selected_steps=tuple(trace_steps),
        )
    _append_search_log(
        search_log,
        event="query_pending",
        depth=search_depth,
        candidate_mappings=candidate_mappings,
        used_indices=used_indices,
        selected_mode=selected_mode,
        rule_by_operator=decode_rules,
        detail=_query_decode_status_text(query, query_candidate_mappings, decode_rules),
    )

    selected = _select_next_equation(
        arithmetic_examples,
        query,
        candidate_mappings,
        set(used_indices),
        effective_rules,
        rule_domain_by_operator,
        selected_mode,
        rejected_rules_by_operator,
        continuation_operator=selected_steps[-1].normalized.eq.op if selected_steps else None,
        pivot_strategy=pivot_strategy,
    )
    if selected is None:
        _append_search_log(
            search_log,
            event="no_pivot",
            depth=search_depth,
            candidate_mappings=candidate_mappings,
            used_indices=used_indices,
            selected_mode=selected_mode,
            rule_by_operator=effective_rules,
            detail=_no_pivot_status_text(
                arithmetic_examples=arithmetic_examples,
                query=query,
                mapping_candidates=candidate_mappings,
                decode_mapping_candidates=query_candidate_mappings,
                used_indices=used_indices,
                rule_by_operator=decode_rules,
                rule_domain_by_operator=rule_domain_by_operator,
                selected_mode=selected_mode,
                rejected_rules_by_operator=rejected_rules_by_operator,
            ),
        )
        query_eval, query_mapping = _eval_first_arithmetic_query_candidate(
            query, query_candidate_mappings, decode_rules
        )
        if query_eval is None or query_eval.prediction is None:
            _append_search_log(
                search_log,
                event="first_decode_failed",
                depth=search_depth,
                candidate_mappings=query_candidate_mappings,
                used_indices=used_indices,
                selected_mode=selected_mode,
                rule_by_operator=decode_rules,
                detail=_query_decode_status_text(query, query_candidate_mappings, decode_rules),
            )
            return None
        completion_detail = _query_operand_completion_detail(
            query, query_candidate_mappings, query_mapping, decode_rules
        )
        if completion_detail is not None and query_mapping is not None:
            _append_search_log(
                search_log,
                event="query_operand_completion",
                depth=search_depth,
                candidate_mappings=(query_mapping,),
                used_indices=used_indices,
                selected_mode=selected_mode,
                rule_by_operator=decode_rules,
                detail=completion_detail,
            )
        _append_search_log(
            search_log,
            event="first_decode_used",
            depth=search_depth,
            candidate_mappings=candidate_mappings,
            used_indices=used_indices,
            selected_mode=selected_mode,
            rule_by_operator=decode_rules,
            detail=f"prediction={query_eval.prediction}",
        )
        return SearchOutcome(
            prediction=query_eval.prediction,
            query_mapping=query_mapping,
            final_mapping=query_mapping if query_mapping is not None else candidate_mappings[0],
            candidate_mappings=query_candidate_mappings,
            rule_by_operator=decode_rules,
            selected_steps=tuple(trace_steps),
        )

    reason, equation = selected
    _append_search_log(
        search_log,
        event="select_equation",
        depth=search_depth,
        candidate_mappings=candidate_mappings,
        used_indices=used_indices,
        selected_mode=selected_mode,
        rule_by_operator=effective_rules,
        equation=equation,
        detail=reason,
    )
    for rule_name in _equation_rule_attempt_order_for_search(
        equation.op,
        preferred_rule_by_operator,
        selected_rule_by_operator,
        rule_costs_by_operator,
        rule_domain_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
    ):
        trial_selected_rules = dict(selected_rule_by_operator)
        trial_selected_rules[equation.op] = rule_name
        trial_rules = _merge_rule_maps(preferred_rule_by_operator, trial_selected_rules)
        precheck = _run_rule_level_precheck(
            equations=[eq for eq in arithmetic_examples if eq.op == equation.op and eq.index not in used_indices],
            rule_name=rule_name,
            trial_rules=trial_rules,
            candidate_mappings=candidate_mappings,
        )
        if precheck.contradiction or not precheck.candidates:
            normalized = _normalize_arithmetic_equation(equation, trial_rules)
            trial_mode = _merge_mode(selected_mode, rule_name)
            _append_search_log(
                search_log,
                event="rule_precheck_contradiction",
                depth=search_depth,
                candidate_mappings=precheck.candidates,
                used_indices=used_indices,
                selected_mode=trial_mode,
                rule_by_operator=trial_rules,
                equation=equation,
                rule_name=rule_name,
                detail=f"precheck_rows={len(precheck.rows)}",
            )
            attempt = RuleAttempt(
                equation.op,
                equation.lhs,
                rule_name,
                "contradiction",
                normalized=normalized,
                result=None,
                mode_after=trial_mode,
                precheck=precheck,
            )
            _append_trace_step(trace_steps, normalized, reason, None, attempt)
            backtrack_events.append(SearchEvent(equation.op, equation.lhs, rule_name, "contradiction", search_depth))
            rejected_rules_by_operator = _with_rejected_rule(
                rejected_rules_by_operator,
                equation.op,
                rule_name,
                "contradiction",
            )
            continue
        trial_mode, normalized, result, has_candidates = _try_reduce_rule_attempt(
            equation=equation,
            rule_name=rule_name,
            trial_rules=trial_rules,
            selected_mode=selected_mode,
            candidate_mappings=precheck.candidates,
            linear_strategy=linear_strategy,
        )
        if normalized is None or result is None or not has_candidates:
            reduce_event = (
                "rule_reduce_budget_exhausted"
                if result is not None and result.truncated
                else "rule_reduce_contradiction"
            )
            _append_search_log(
                search_log,
                event=reduce_event,
                depth=search_depth,
                candidate_mappings=result.candidates if result is not None else (),
                used_indices=used_indices,
                selected_mode=trial_mode,
                rule_by_operator=trial_rules,
                equation=equation,
                rule_name=rule_name,
                detail=_reduce_result_summary(result),
            )
            attempt = RuleAttempt(
                equation.op,
                equation.lhs,
                rule_name,
                "contradiction",
                normalized=normalized,
                result=result,
                mode_after=trial_mode,
                precheck=precheck,
            )
            _append_trace_step(trace_steps, normalized, reason, result, attempt)
            backtrack_events.append(
                SearchEvent(
                    equation.op,
                    equation.lhs,
                    rule_name,
                    "budget_exhausted" if reduce_event == "rule_reduce_budget_exhausted" else "contradiction",
                    search_depth,
                )
            )
            if reduce_event != "rule_reduce_budget_exhausted":
                rejected_rules_by_operator = _with_rejected_rule(
                    rejected_rules_by_operator,
                    equation.op,
                    rule_name,
                    "contradiction",
                )
            continue
        _append_search_log(
            search_log,
            event="rule_keep",
            depth=search_depth,
            candidate_mappings=result.candidates,
            used_indices=used_indices,
            selected_mode=trial_mode,
            rule_by_operator=trial_rules,
            equation=equation,
            rule_name=rule_name,
            detail=_reduce_result_summary(result),
        )
        keep_attempt = RuleAttempt(
            equation.op,
            equation.lhs,
            rule_name,
            "keep",
            normalized=normalized,
            result=result,
            mode_after=trial_mode,
            precheck=precheck,
        )
        step = SelectedStep(
            normalized=normalized,
            reason=reason,
            result=result,
            rule_attempts=(keep_attempt,),
            mode_after=trial_mode,
        )
        child_trace_steps = [*trace_steps, step]
        child = _search_equation_stack(
            arithmetic_examples=arithmetic_examples,
            query=query,
            all_digit_symbols=all_digit_symbols,
            preferred_rule_by_operator=preferred_rule_by_operator,
            selected_rule_by_operator=trial_selected_rules,
            selected_mode=trial_mode,
            candidate_mappings=result.candidates,
            used_indices=frozenset({*used_indices, equation.index}),
            selected_steps=(*selected_steps, step),
            rule_costs_by_operator=rule_costs_by_operator,
            rule_domain_by_operator=rule_domain_by_operator,
            rejected_rules_by_operator=rejected_rules_by_operator,
            backtrack_events=backtrack_events,
            search_log=search_log,
            trace_steps=child_trace_steps,
            allow_unseen_query_rule_prior=allow_unseen_query_rule_prior,
            linear_strategy=linear_strategy,
            pivot_strategy=pivot_strategy,
            search_depth=search_depth + 1,
        )
        if child is not None and child.prediction is not None:
            return child
        child_event = "child_budget_backtrack" if result.truncated else "child_backtrack"
        _append_search_log(
            search_log,
            event=child_event,
            depth=search_depth,
            candidate_mappings=result.candidates,
            used_indices=frozenset({*used_indices, equation.index}),
            selected_mode=trial_mode,
            rule_by_operator=trial_rules,
            equation=equation,
            rule_name=rule_name,
            detail="child returned no prediction after truncated candidates"
            if result.truncated
            else "child returned no prediction",
        )
        backtrack_events.append(
            SearchEvent(
                equation.op,
                equation.lhs,
                rule_name,
                "budget_backtrack" if result.truncated else "backtrack",
                search_depth,
            )
        )
        if not result.truncated:
            rejected_rules_by_operator = _with_rejected_rule(
                rejected_rules_by_operator,
                equation.op,
                rule_name,
                "backtrack",
            )
    _append_search_log(
        search_log,
        event="rules_exhausted",
        depth=search_depth,
        candidate_mappings=candidate_mappings,
        used_indices=used_indices,
        selected_mode=selected_mode,
        rule_by_operator=effective_rules,
        equation=equation,
        detail="no remaining active rule for selected equation",
    )
    return None


def _append_search_log(
    search_log: list[SearchLogEntry],
    *,
    event: str,
    depth: int,
    candidate_mappings: tuple[dict[str, int], ...],
    used_indices: frozenset[int] | set[int],
    selected_mode: str | None,
    rule_by_operator: dict[str, str],
    equation: Eq | None = None,
    rule_name: str | None = None,
    detail: str | None = None,
) -> None:
    """探索状態を正解非依存の診断 log として保存する。"""

    search_log.append(
        SearchLogEntry(
            event=event,
            depth=depth,
            candidate_count=len(candidate_mappings),
            used_count=len(used_indices),
            selected_mode=selected_mode,
            rule_state=tuple(sorted(rule_by_operator.items())),
            equation_lhs=equation.lhs if equation is not None else None,
            operator=equation.op if equation is not None else None,
            rule_name=rule_name,
            detail=detail,
        )
    )


def _reduce_result_summary(result: ReduceResult | None) -> str:
    """ReduceResult を短い診断文字列にする。"""

    if result is None:
        return "result=none"
    truncated = "yes" if result.truncated else "no"
    return f"rows={len(result.rows)} candidates={len(result.candidates)} trials={result.trials} truncated={truncated}"


def _query_decode_status_text(
    query: Eq,
    mappings: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str] | None,
) -> str:
    """query decode の状態を正解非依存で要約する。"""

    prediction_count = 0
    decodable = 0
    missing_digits: list[str] = []
    missing_operand_symbols: list[str] = []
    operand_missing = 0
    rule_missing = 0
    predictions: set[str] = set()
    for mapping in mappings:
        normalized = _normalize_arithmetic_equation(query, rule_by_operator)
        if normalized is None:
            rule_missing += 1
            continue
        left_value = _number_value(normalized.left, mapping)
        right_value = _number_value(normalized.right, mapping)
        if left_value is None or right_value is None:
            operand_missing += 1
            missing_operand_symbols.extend(_missing_operand_symbols(normalized, mapping))
            continue
        evaluation = _eval_arithmetic_query(query, mapping, rule_by_operator)
        if evaluation.prediction is None:
            missing_digits.extend(str(digit) for digit in evaluation.missing_digits)
            continue
        decodable += 1
        predictions.add(evaluation.prediction)
    prediction_count = len(predictions)
    missing = ",".join(dict.fromkeys(missing_digits)) if missing_digits else "none"
    operand_symbols = ",".join(dict.fromkeys(missing_operand_symbols)) if missing_operand_symbols else "none"
    return (
        f"prediction_count={prediction_count} decodable={decodable} "
        f"rule_missing={rule_missing} operand_missing={operand_missing} "
        f"operand_symbols={operand_symbols} missing={missing}"
    )


def _missing_operand_symbols(normalized: NormalizedEq, mapping: dict[str, int]) -> list[str]:
    """query operand のうち、まだ digit が決まっていない symbol を返す。"""

    symbols: list[str] = []
    for symbol in normalized.left + normalized.right:
        if symbol.isdigit() or symbol in mapping or _is_offset_key(symbol):
            continue
        if symbol not in symbols:
            symbols.append(symbol)
    return symbols


def _no_pivot_status_text(
    *,
    arithmetic_examples: list[Eq],
    query: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    decode_mapping_candidates: tuple[dict[str, int], ...],
    used_indices: frozenset[int] | set[int],
    rule_by_operator: dict[str, str],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> str:
    """no_pivot の停止理由を decode と pivot blocker に分けて要約する。"""

    decode_status = _query_decode_status_text(query, decode_mapping_candidates, rule_by_operator)
    blocker_status = _pivot_blocker_status_text(
        arithmetic_examples=arithmetic_examples,
        mapping_candidates=mapping_candidates,
        used_indices=used_indices,
        rule_by_operator=rule_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
    )
    return f"decode: {decode_status}; pivot_blockers: {blocker_status}"


def _pivot_blocker_status_text(
    *,
    arithmetic_examples: list[Eq],
    mapping_candidates: tuple[dict[str, int], ...],
    used_indices: frozenset[int] | set[int],
    rule_by_operator: dict[str, str],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> str:
    """残り equation が pivot に選ばれない理由を短く返す。"""

    rows: list[str] = []
    for equation in arithmetic_examples:
        if equation.index in used_indices:
            continue
        rows.append(
            _equation_pivot_blocker_text(
                equation=equation,
                mapping_candidates=mapping_candidates,
                rule_by_operator=rule_by_operator,
                rule_domain_by_operator=rule_domain_by_operator,
                selected_mode=selected_mode,
                rejected_rules_by_operator=rejected_rules_by_operator,
            )
        )
    return "none" if not rows else " | ".join(rows)


def _equation_pivot_blocker_text(
    *,
    equation: Eq,
    mapping_candidates: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> str:
    """1 equation が pivot 候補から落ちる理由を返す。"""

    active_rules = _active_supported_rules_for_operator(
        equation.op,
        rule_domain_by_operator,
        selected_mode,
        rule_by_operator=rule_by_operator,
        rejected_rules_by_operator=rejected_rules_by_operator,
    )
    unknown_weight = _equation_min_unknown_weight(
        equation,
        mapping_candidates,
        rule_by_operator=rule_by_operator,
        rule_domain_by_operator=rule_domain_by_operator,
        selected_mode=selected_mode,
        rejected_rules_by_operator=rejected_rules_by_operator,
    )
    if active_rules and unknown_weight is not None:
        return f"{equation.lhs}:active={len(active_rules)} unknown={unknown_weight}"
    if not active_rules:
        return f"{equation.lhs}:active=0 {_operator_rule_blocker_summary(equation.op, rule_by_operator, rule_domain_by_operator, selected_mode, rejected_rules_by_operator)}"
    return f"{equation.lhs}:no_unknown_weight active={len(active_rules)}"


def _operator_rule_blocker_summary(
    operator: str,
    rule_by_operator: dict[str, str],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
) -> str:
    """operator の active rule が 0 になった理由を集約する。"""

    reasons: dict[str, int] = {}
    fixed_rule = rule_by_operator.get(operator)
    domain = (fixed_rule,) if fixed_rule is not None else rule_domain_by_operator.get(operator, ())
    for rule_name in domain:
        if rule_name not in SUPPORTED_ARITHMETIC_RULES:
            reason = UNSUPPORTED_RULES_AS_CONTRADICTION
        else:
            reason = (
                _rule_rejection_reason(
                    operator=operator,
                    rule_name=rule_name,
                    selected_mode=selected_mode,
                    rule_by_operator=rule_by_operator,
                    rejected_rules_by_operator=rejected_rules_by_operator,
                    rule_domain_by_operator=rule_domain_by_operator,
                )
                or "not_blocked"
            )
        reasons[reason] = reasons.get(reason, 0) + 1
    if not reasons:
        return "domain=empty"
    return ",".join(f"{reason}={count}" for reason, count in sorted(reasons.items()))


def _append_trace_step(
    trace_steps: list[SelectedStep],
    normalized: NormalizedEq | None,
    reason: str,
    result: ReduceResult | None,
    attempt: RuleAttempt,
) -> None:
    """DFS の rule attempt 1 件を trace step として保存する。"""

    if normalized is None:
        return
    step_result = result or ReduceResult(mapping=None, trials=0, header=(), rows=())
    trace_steps.append(
        SelectedStep(
            normalized=normalized,
            reason=reason,
            result=step_result,
            rule_attempts=(attempt,),
            mode_after=attempt.mode_after,
        )
    )


def _with_rejected_rule(
    rejected_rules_by_operator: dict[str, dict[str, str]],
    operator: str,
    rule_name: str,
    reason: str,
) -> dict[str, dict[str, str]]:
    """rule rejection を branch-local state として追加する。"""

    updated = {op: dict(rules) for op, rules in rejected_rules_by_operator.items()}
    updated.setdefault(operator, {})[rule_name] = reason
    return updated


def _try_reduce_rule_attempt(
    *,
    equation: Eq,
    rule_name: str,
    trial_rules: dict[str, str],
    selected_mode: str | None,
    candidate_mappings: tuple[dict[str, int], ...],
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
) -> tuple[str, NormalizedEq | None, ReduceResult | None, bool]:
    """rule 1 件を仮定して equation reduction を試す。"""

    trial_mode = _merge_mode(selected_mode, rule_name)
    if trial_mode == MODE_CONFLICT:
        return trial_mode, None, None, False
    normalized = _normalize_arithmetic_equation(equation, trial_rules)
    if normalized is None:
        return trial_mode, None, None, False
    result = _reduce_equation_budgeted(normalized, candidate_mappings, linear_strategy=linear_strategy)
    return trial_mode, normalized, result, bool(result.candidates)


def _run_rule_level_precheck(
    *,
    equations: list[Eq],
    rule_name: str,
    trial_rules: dict[str, str],
    candidate_mappings: tuple[dict[str, int], ...],
) -> RulePrecheck:
    """rule を仮定した直後に、同じ operator の全式で軽量矛盾検査を行う。"""

    candidates = tuple(dict(mapping) for mapping in candidate_mappings)
    rows: list[RulePrecheckRow] = []
    if not _rule_has_precheck(rule_name):
        return RulePrecheck(rows=(), candidates=candidates)
    for equation in equations:
        normalized = _normalize_arithmetic_equation(equation, trial_rules)
        if normalized is None:
            return RulePrecheck(rows=tuple(rows), candidates=(), contradiction=True)
        if _rule_supports_offset(rule_name):
            candidates = _expand_offset_candidates(normalized, candidates)
        has_assignment = False
        next_candidates: list[dict[str, int]] = []
        for mapping in candidates:
            assignments = _forced_precheck_assignments(normalized, mapping)
            if not assignments:
                next_candidates.append(mapping)
                continue
            has_assignment = True
            updated: dict[str, int] | None = dict(mapping)
            display_mapping = dict(mapping)
            for symbol, digit in assignments:
                if not symbol.isdigit() and symbol not in display_mapping:
                    display_mapping[symbol] = digit
                if updated is None:
                    break
                updated = _assign_digit_copy(updated, symbol, digit)
            offset_assignment = _offset_assignment(normalized, mapping)
            assignment_parts = [f"{symbol}={digit}" for symbol, digit in assignments]
            if offset_assignment is not None:
                assignment_parts.insert(0, offset_assignment)
            assignment_text = " ".join(assignment_parts)
            contradiction = updated is None
            rows.append(
                RulePrecheckRow(
                    equation,
                    normalized,
                    assignment=assignment_text,
                    input_mapping=dict(mapping),
                    display_mapping=display_mapping,
                    contradiction=contradiction,
                    status="drop" if contradiction else "keep",
                )
            )
            if updated is not None:
                next_candidates.append(updated)
        if not has_assignment:
            if len(equations) >= 2:
                rows.append(RulePrecheckRow(equation, normalized))
            continue
        contradiction = not next_candidates
        candidates = tuple(next_candidates)
        if contradiction:
            return RulePrecheck(rows=tuple(rows), candidates=(), contradiction=True)
    return RulePrecheck(rows=tuple(rows), candidates=candidates)


def _rule_has_precheck(rule_name: str) -> bool:
    """現時点で rule-level precheck を実装している rule かを返す。"""

    spec = ARITHMETIC_RULE_SPECS.get(rule_name)
    return spec is not None and spec.reducer_kind == "linear"


def _forced_precheck_assignments(
    normalized: NormalizedEq,
    mapping: dict[str, int] | None = None,
) -> tuple[tuple[str, int], ...]:
    """式の形だけで決まる digit assignment を返す。"""

    mapping = mapping or {}
    offset = _offset_for_mapping(normalized, mapping)
    assignments: list[tuple[str, int]] = []
    if normalized.op == "+" and len(normalized.target) == 3:
        _append_forced_assignment(assignments, normalized.target[0], 1)
    if normalized.op == "+" and normalized.left and normalized.right and normalized.target:
        left_unit = normalized.left[-1]
        right_unit = normalized.right[-1]
        target_unit = normalized.target[-1]
        if target_unit == left_unit:
            _append_forced_assignment(assignments, right_unit, (-offset) % 10)
        if target_unit == right_unit:
            _append_forced_assignment(assignments, left_unit, (-offset) % 10)
    return tuple(assignments)


def _offset_assignment(normalized: NormalizedEq, mapping: dict[str, int]) -> str | None:
    """trace 用の offset assignment を返す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return None
    key = _offset_key(normalized.eq.op)
    if key not in mapping:
        return None
    return f"{key}={mapping[key]}"


def _append_forced_assignment(assignments: list[tuple[str, int]], symbol: str, digit: int) -> None:
    """同じ forced assignment を重複して表示しない。"""

    if (symbol, digit) not in assignments:
        assignments.append((symbol, digit))


def _assign_digit_copy(mapping: dict[str, int], symbol: str, digit: int) -> dict[str, int] | None:
    """mapping を壊さずに symbol=digit を追加する。矛盾なら None。"""

    if symbol.isdigit():
        return dict(mapping) if int(symbol) == digit else None
    if symbol in mapping:
        return dict(mapping) if mapping[symbol] == digit else None
    if digit in _used_digit_values(mapping):
        return None
    updated = dict(mapping)
    updated[symbol] = digit
    return updated


def _offset_key(operator: str) -> str:
    """operator ごとの pm1 offset を mapping 上で保持する key を返す。"""

    return f"{OFFSET_KEY_PREFIX}{operator}"


def _is_offset_key(symbol: str) -> bool:
    """mapping key が pm1 offset かを返す。"""

    return symbol.startswith(OFFSET_KEY_PREFIX)


def _display_symbol(symbol: str) -> str:
    """trace 表示用の symbol 名を返す。"""

    return "o" if _is_offset_key(symbol) else symbol


def _rule_supports_offset(rule_name: str) -> bool:
    """pm1 offset を同一 step 内で変数として試す rule かを返す。"""

    return rule_name in {RULE_ADD, RULE_FLIP_ADD, RULE_MUL, RULE_FLIP_MUL}


def _offset_for_mapping(normalized: NormalizedEq, mapping: dict[str, int]) -> int:
    """normalized equation に対応する offset を mapping から返す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return 0
    return mapping.get(_offset_key(normalized.eq.op), 0)


def _offset_candidates_for_mapping(normalized: NormalizedEq, mapping: dict[str, int]) -> tuple[int, ...]:
    """mapping 上でまだ offset が未確定なら 0,+1,-1 を返す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return (0,)
    key = _offset_key(normalized.eq.op)
    if key in mapping:
        return (mapping[key],)
    return OFFSET_VALUES


def _expand_offset_candidates(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> tuple[dict[str, int], ...]:
    """add/mul 系 rule の offset domain を mapping candidate に展開する。"""

    if not _rule_supports_offset(normalized.rule_name):
        return mapping_candidates
    key = _offset_key(normalized.eq.op)
    expanded: list[dict[str, int]] = []
    for mapping in mapping_candidates:
        if key in mapping:
            expanded.append(dict(mapping))
            continue
        for offset in OFFSET_VALUES:
            updated = dict(mapping)
            updated[key] = offset
            expanded.append(updated)
    return tuple(expanded)


def _used_digit_values(mapping: dict[str, int]) -> set[int]:
    """offset を除いた使用済み digit 集合を返す。"""

    return {value for symbol, value in mapping.items() if not _is_offset_key(symbol)}


def _complete_singleton_all_different_candidates(
    mapping_candidates: tuple[dict[str, int], ...],
    all_digit_symbols: tuple[str, ...],
) -> tuple[tuple[dict[str, int], ...], str | None]:
    """全 digit symbol が10種類ある場合だけ、一意に残った symbol を補完する。"""

    if len(all_digit_symbols) != 10:
        return mapping_candidates, None
    completed: list[dict[str, int]] = []
    assignment_parts: list[str] = []
    changed = False
    for mapping in mapping_candidates:
        updated = dict(mapping)
        non_offset_mapping = _mapping_without_offset_symbol_keys(updated)
        unassigned_symbols = [symbol for symbol in all_digit_symbols if symbol not in non_offset_mapping]
        unused_digits = [digit for digit in range(10) if digit not in non_offset_mapping.values()]
        if len(unassigned_symbols) == 1 and len(unused_digits) == 1:
            symbol = unassigned_symbols[0]
            digit = unused_digits[0]
            updated[symbol] = digit
            assignment_parts.append(f"{symbol}={digit}")
            changed = True
        _append_unique_mapping(completed, updated)
    if not changed:
        return mapping_candidates, None
    assignments = ",".join(dict.fromkeys(assignment_parts))
    return tuple(completed), f"assignments={assignments}"


def _mapping_without_offset_symbol_keys(mapping: dict[str, int]) -> dict[str, int]:
    """offset key を除いた digit symbol mapping を返す。"""

    return {symbol: value for symbol, value in mapping.items() if not _is_offset_key(symbol)}


def _mapping_without_offset(_normalized: NormalizedEq, mapping: dict[str, int]) -> dict[str, int]:
    """trace の式変形では offset を digit 代入として扱わない。"""

    return _mapping_without_offset_symbol_keys(mapping)


def _merge_rule_maps(
    preferred_rule_by_operator: dict[str, str],
    selected_rule_by_operator: dict[str, str],
) -> dict[str, str]:
    """preferred rule に探索中の選択済み rule を重ねる。"""

    merged = dict(preferred_rule_by_operator)
    merged.update(selected_rule_by_operator)
    return merged


def _with_inferred_query_rule(
    *,
    query: Eq,
    rule_by_operator: dict[str, str],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]],
    allow_unseen_query_rule_prior: bool,
) -> dict[str, str]:
    """unseen の +-* query に、残った rule のうち cost 最小のものを仮置きする。"""

    if not allow_unseen_query_rule_prior or query.op in rule_by_operator:
        return rule_by_operator
    active = set(
        _active_supported_rules_for_operator(
            query.op,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator,
            rejected_rules_by_operator=rejected_rules_by_operator,
        )
    )
    for cost in rule_costs_by_operator.get(query.op, ()):
        if cost.rule_name in active:
            updated = dict(rule_by_operator)
            updated[query.op] = cost.rule_name
            return updated
    return rule_by_operator


def _equation_rule_attempt_order_for_search(
    operator: str,
    preferred_rule_by_operator: dict[str, str],
    selected_rule_by_operator: dict[str, str],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    *,
    selected_mode: str | None,
    rejected_rules_by_operator: dict[str, dict[str, str]] | None = None,
) -> tuple[str, ...]:
    """search stack 用の rule 試行順を返す。既に選んだ operator は固定する。"""

    selected_rule = selected_rule_by_operator.get(operator)
    if selected_rule is not None:
        if selected_rule not in SUPPORTED_ARITHMETIC_RULES:
            return ()
        return (
            (selected_rule,)
            if _rule_rejection_reason(
                operator=operator,
                rule_name=selected_rule,
                selected_mode=selected_mode,
                rule_by_operator=_merge_rule_maps(preferred_rule_by_operator, selected_rule_by_operator),
                rejected_rules_by_operator=rejected_rules_by_operator or {},
                rule_domain_by_operator=rule_domain_by_operator,
            )
            is None
            else ()
        )
    effective_rules = _merge_rule_maps(preferred_rule_by_operator, selected_rule_by_operator)
    active_rules = set(
        _active_supported_rules_for_operator(
            operator,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=effective_rules,
            rejected_rules_by_operator=rejected_rules_by_operator or {},
        )
    )
    return tuple(
        rule_name
        for rule_name in _equation_rule_attempt_order(operator, preferred_rule_by_operator, rule_costs_by_operator)
        if rule_name in active_rules
    )


def _equation_rule_attempt_order(
    operator: str,
    rule_by_operator: dict[str, str],
    rule_costs_by_operator: dict[str, tuple[RuleCost, ...]],
) -> tuple[str, ...]:
    """式内で試す rule を、現在の仮定を先頭にして cost 順で返す。"""

    ordered: list[str] = []
    current = rule_by_operator.get(operator)
    if current in SUPPORTED_ARITHMETIC_RULES:
        ordered.append(current)
    for cost in rule_costs_by_operator.get(operator, ()):
        if cost.rule_name not in SUPPORTED_ARITHMETIC_RULES:
            continue
        if cost.rule_name in ordered:
            continue
        ordered.append(cost.rule_name)
    return tuple(ordered)


def _equation_unknown_count(normalized: NormalizedEq, mapping: dict[str, int]) -> int:
    """現在の mapping で equation に残る未知 symbol 数を返す。"""

    return len(_ordered_unknown_symbols(_equation_effective_symbols(normalized), mapping))


def _equation_effective_symbols(normalized: NormalizedEq) -> list[str]:
    """式変形後に実際に値へ影響する symbol を、元の出現順で返す。"""

    raw_symbols = _unique_non_digit_symbols([*normalized.left, *normalized.right, *normalized.target])
    spec = ARITHMETIC_RULE_SPECS.get(normalized.rule_name)
    reducer_kind = spec.reducer_kind if spec is not None else None
    if reducer_kind in {"linear", "absdiff"}:
        coeff_symbols = {
            symbol
            for symbol, coefficient in _linear_coefficients(normalized).items()
            if coefficient != 0 and not symbol.isdigit() and not _is_offset_key(symbol)
        }
        return [symbol for symbol in raw_symbols if symbol in coeff_symbols]
    if reducer_kind == "mul":
        polynomial = _mul_polynomial_coefficients(normalized)
        polynomial_symbols = {
            symbol
            for term, coefficient in polynomial.items()
            if coefficient != 0
            for symbol in term
            if not symbol.isdigit() and not _is_offset_key(symbol)
        }
        extra_symbols = sorted(symbol for symbol in polynomial_symbols if symbol not in raw_symbols)
        return [symbol for symbol in raw_symbols if symbol in polynomial_symbols] + extra_symbols
    return raw_symbols


def _reduce_equation_budgeted(
    normalized: NormalizedEq,
    mappings: dict[str, int] | tuple[dict[str, int], ...],
    *,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
) -> ReduceResult:
    """1 equation を keep 数と試行数の上限つきで reduce する。"""

    _validate_linear_strategy(linear_strategy)
    spec = ARITHMETIC_RULE_SPECS.get(normalized.rule_name)
    reducer_kind = spec.reducer_kind if spec is not None else None
    mapping_candidates = _as_mapping_tuple(mappings)
    if linear_strategy == LINEAR_STRATEGY_EXHAUSTIVE_U4:
        exhaustive_result = _try_reduce_equation_exhaustive_upto4(
            normalized,
            mapping_candidates,
            reducer_kind,
        )
        if exhaustive_result is not None:
            return exhaustive_result
    if reducer_kind == "mul":
        return _reduce_with_offsets(normalized, mapping_candidates, _reduce_mul_budgeted)
    if reducer_kind == "linear":
        return _reduce_with_offsets(
            normalized,
            mapping_candidates,
            lambda equation, candidates: _reduce_linear_budgeted(
                equation,
                candidates,
                linear_strategy=linear_strategy,
            ),
            candidate_limit=None if linear_strategy == LINEAR_STRATEGY_EXHAUSTIVE_U4 else KEEP_LIMIT_PER_EQUATION,
        )
    if reducer_kind == "absdiff":
        return _reduce_absdiff_budgeted(normalized, mapping_candidates, linear_strategy=linear_strategy)
    if reducer_kind == "maxmodmin":
        return _reduce_maxmodmin_budgeted(normalized, mapping_candidates)
    return ReduceResult(mapping=None, trials=0, header=(), rows=())


def _try_reduce_equation_exhaustive_upto4(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    reducer_kind: str | None,
) -> ReduceResult | None:
    """exhaustive_u4 専用の full-row reducer を適用できるなら返す。"""

    if not mapping_candidates:
        return ReduceResult(mapping=None, trials=0, header=(), rows=())
    if _rule_supports_offset(normalized.rule_name):
        if not _can_reduce_equation_exhaustive_upto4_without_offsets(normalized, mapping_candidates, reducer_kind):
            return None
        return _reduce_with_offsets(
            normalized,
            mapping_candidates,
            lambda equation, candidates: _reduce_equation_exhaustive_upto4_without_offsets(
                equation,
                _as_mapping_tuple(candidates),
                reducer_kind,
            ),
            candidate_limit=None,
        )
    return _reduce_equation_exhaustive_upto4_without_offsets(normalized, mapping_candidates, reducer_kind)


def _can_reduce_equation_exhaustive_upto4_without_offsets(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    reducer_kind: str | None,
) -> bool:
    """offset wrapper に渡す前に exhaustive 専用 reducer の対応可否を判定する。"""

    max_unknown = _max_unknown_count(normalized, mapping_candidates)
    if max_unknown <= EXHAUSTIVE_ASSIGNMENT_MAX_UNKNOWN:
        return True
    if reducer_kind == "maxmodmin" and max_unknown <= EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN:
        return True
    if reducer_kind == "linear" and max_unknown <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN:
        return True
    if reducer_kind == "absdiff" and max_unknown <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN:
        return True
    return reducer_kind == "mul" and max_unknown <= EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN


def _reduce_equation_exhaustive_upto4_without_offsets(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    reducer_kind: str | None,
) -> ReduceResult | None:
    """offset 分岐内で full-row reducer を選ぶ。"""

    max_unknown = _max_unknown_count(normalized, mapping_candidates)
    if reducer_kind == "linear" and max_unknown <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN:
        return _reduce_linear_budgeted(
            normalized,
            mapping_candidates,
            linear_strategy=LINEAR_STRATEGY_EXHAUSTIVE_U4,
        )
    if reducer_kind == "absdiff" and max_unknown <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN:
        return _reduce_absdiff_budgeted(
            normalized,
            mapping_candidates,
            linear_strategy=LINEAR_STRATEGY_EXHAUSTIVE_U4,
        )
    assignment_result = _try_reduce_full_assignment_upto3(normalized, mapping_candidates, reducer_kind)
    if assignment_result is not None:
        return assignment_result
    if reducer_kind == "maxmodmin" and max_unknown <= EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN:
        return _try_reduce_full_assignment(
            normalized,
            mapping_candidates,
            max_unknown=EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN,
            note_prefix="full assignment maxmodmin rows",
        )
    if reducer_kind == "linear":
        return _reduce_linear_budgeted(
            normalized,
            mapping_candidates,
            linear_strategy=LINEAR_STRATEGY_EXHAUSTIVE_U4,
        )
    if reducer_kind == "mul" and _max_unknown_count(normalized, mapping_candidates) <= EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN:
        return _reduce_mul_exhaustive_inverse_upto4(normalized, mapping_candidates)
    return None


def _try_reduce_full_assignment_upto3(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    reducer_kind: str | None,
) -> ReduceResult | None:
    """unknown<=3 なら全 unknown を列挙して式を直接検査する。"""

    del reducer_kind
    return _try_reduce_full_assignment(
        normalized,
        mapping_candidates,
        max_unknown=EXHAUSTIVE_ASSIGNMENT_MAX_UNKNOWN,
        note_prefix="full assignment rows",
    )


def _try_reduce_full_assignment(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    *,
    max_unknown: int,
    note_prefix: str,
) -> ReduceResult | None:
    """指定 unknown 数以下なら全 unknown を列挙して式を直接検査する。"""

    unknowns_by_mapping = _exhaustive_unknowns_by_mapping(normalized, mapping_candidates)
    if not unknowns_by_mapping:
        return None
    if any(len(unknowns) > max_unknown for unknowns in unknowns_by_mapping):
        return None
    if any(unknowns != unknowns_by_mapping[0] for unknowns in unknowns_by_mapping):
        return None

    assignment_symbols = unknowns_by_mapping[0]
    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    local_header = _compact_symbol_header(assignment_symbols)
    header = (*prefix_symbols, *((local_header,) if local_header else ()), "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for mapping in mapping_candidates:
        row_prefix = tuple(str(mapping.get(symbol, "NA")) for symbol in prefix_symbols)
        for values in itertools.permutations(_available_digits_for_full_rows(mapping), len(assignment_symbols)):
            candidate = dict(mapping)
            if not _assign_many(candidate, list(assignment_symbols), values):
                continue
            trials += 1
            next_mapping, result = _finalize_exhaustive_assignment_candidate(normalized, candidate)
            row = (*row_prefix, _exhaustive_assignment_row_text(candidate, assignment_symbols), result)
            if not assignment_symbols:
                row = (*row_prefix, result)
            rows.append(row)
            if next_mapping is not None:
                _append_unique_mapping(candidates, next_mapping)
    notes = (
        note_prefix,
        *_full_assignment_derivation_notes(normalized, mapping_candidates),
        f"vary {_compact_symbol_header(assignment_symbols) if assignment_symbols else '-'}",
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes, truncated=False, full_rows=True)


def _full_assignment_derivation_notes(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> tuple[str, ...]:
    """full assignment rows の検査式を trace に出す。"""

    spec = ARITHMETIC_RULE_SPECS.get(normalized.rule_name)
    reducer_kind = spec.reducer_kind if spec is not None else None
    if reducer_kind == "linear":
        return _linear_many_derivation_notes(normalized, mapping_candidates)
    if reducer_kind == "mul":
        return _mul_derivation_notes(
            normalized,
            _mul_polynomial_coefficients(normalized),
            _common_fixed_mapping(mapping_candidates),
        )
    if reducer_kind == "maxmodmin":
        return (
            "maxmodmin",
            f"expr={normalized.text}",
            "max=k*min+rem",
            "0<=rem<min",
        )
    return (f"expr={normalized.text}",)


def _raw_exhaustive_unknowns_by_mapping(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> tuple[tuple[str, ...], ...]:
    """式面に出る未割当 symbol を、キャンセル有無に関係なく返す。"""

    symbols = [*normalized.left, *normalized.right, *normalized.target]
    return tuple(tuple(_ordered_unknown_symbols(symbols, mapping)) for mapping in mapping_candidates)


def _reduce_mul_exhaustive_inverse_upto4(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> ReduceResult:
    """mul unknown=4 を二次方程式なしの 1 digit inverse solve で列挙する。"""

    unknowns_by_mapping = _exhaustive_unknowns_by_mapping(normalized, mapping_candidates)
    if (
        not unknowns_by_mapping
        or any(unknowns != unknowns_by_mapping[0] for unknowns in unknowns_by_mapping)
        or any(len(unknowns) != EXHAUSTIVE_MUL_INVERSE_MAX_UNKNOWN for unknowns in unknowns_by_mapping)
    ):
        return _make_reduce_result(
            [],
            0,
            ("result",),
            [("no_plan",)],
            notes=("mul no_linear_solve",),
            truncated=False,
        )
    unknowns = unknowns_by_mapping[0]
    polynomial = _mul_polynomial_coefficients(normalized)
    solved_symbol = _select_mul_exhaustive_solved_symbol(normalized, polynomial, mapping_candidates, unknowns)
    if solved_symbol is None:
        return _make_reduce_result(
            [],
            0,
            ("result",),
            [("no_plan",)],
            notes=("mul no_linear_solve",),
            truncated=False,
        )

    rest_symbols = tuple(symbol for symbol in unknowns if symbol != solved_symbol)
    display_symbols = _exhaustive_display_symbols(unknowns, solved_symbol)
    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    header = (*prefix_symbols, _compact_symbol_header(display_symbols), "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for mapping in mapping_candidates:
        row_prefix = tuple(str(mapping.get(symbol, "NA")) for symbol in prefix_symbols)
        for rest_values in itertools.permutations(_available_digits_for_full_rows(mapping), len(rest_symbols)):
            candidate = dict(mapping)
            if not _assign_many(candidate, list(rest_symbols), rest_values):
                continue
            trials += 1
            solved_text, result, next_mapping = _solve_exhaustive_mul_inverse_row(
                normalized=normalized,
                polynomial=polynomial,
                mapping=candidate,
                display_symbols=display_symbols,
                solved_symbol=solved_symbol,
            )
            rows.append(
                (
                    *row_prefix,
                    _exhaustive_row_text(candidate, display_symbols, solved_symbol, solved_text),
                    result,
                )
            )
            if next_mapping is not None:
                _append_unique_mapping(candidates, next_mapping)
    notes = (
        "algebra",
        *_mul_derivation_notes(normalized, polynomial, _common_fixed_mapping(mapping_candidates)),
        "",
        f"fix {_compact_symbol_header(rest_symbols)}, solve {solved_symbol}",
        *_mul_exhaustive_inverse_formula_notes(polynomial, solved_symbol),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes, truncated=False, full_rows=True)


def _exhaustive_unknowns_by_mapping(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> tuple[tuple[str, ...], ...]:
    """mapping ごとの未割当 symbol を式内順で返す。"""

    symbols = _equation_effective_symbols(normalized)
    return tuple(tuple(_ordered_unknown_symbols(symbols, mapping)) for mapping in mapping_candidates)


def _max_unknown_count(normalized: NormalizedEq, mapping_candidates: tuple[dict[str, int], ...]) -> int:
    """mapping 候補群で最大の unknown 数を返す。"""

    return max((len(unknowns) for unknowns in _exhaustive_unknowns_by_mapping(normalized, mapping_candidates)), default=0)


def _exhaustive_assignment_row_text(mapping: dict[str, int], symbols: tuple[str, ...]) -> str:
    """full assignment table の compact row 文字列を返す。"""

    return "".join(str(mapping.get(symbol, "N")) for symbol in symbols)


def _finalize_exhaustive_assignment_candidate(
    normalized: NormalizedEq,
    candidate: dict[str, int],
) -> tuple[dict[str, int] | None, str]:
    """全 assignment 済み row を rule に対して検査する。"""

    spec = ARITHMETIC_RULE_SPECS.get(normalized.rule_name)
    reducer_kind = spec.reducer_kind if spec is not None else None
    if reducer_kind == "linear":
        next_mapping, result = _finalize_linear_candidate(normalized, _linear_coefficients(normalized), candidate)
    elif reducer_kind == "mul":
        next_mapping, result = _finalize_mul_candidate(normalized, candidate)
    else:
        value_text = _render_arithmetic_value(normalized, candidate)
        next_mapping, result = _match_digits_with_reason(normalized.target, value_text, candidate)
    return next_mapping, _full_row_status_from_match_result(result)


def _full_row_status_from_match_result(result: str) -> str:
    """既存 matcher の理由を full-row 用 status に寄せる。"""

    if result in {"keep", "match"}:
        return FULL_ROW_STATUS_KEEP
    if result == "frac":
        return FULL_ROW_STATUS_FRAC
    if result in {"length", "range", "square"}:
        return FULL_ROW_STATUS_RANGE
    if result == "used":
        return FULL_ROW_STATUS_USED
    return FULL_ROW_STATUS_MISMATCH


def _select_mul_exhaustive_solved_symbol(
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    mapping_candidates: tuple[dict[str, int], ...],
    unknowns: tuple[str, ...],
) -> str | None:
    """mul inverse で二次にならない solve symbol を選ぶ。"""

    target_order = {
        symbol: index
        for index, symbol in enumerate(_unique_non_digit_symbols(list(normalized.target)))
        if symbol in unknowns
    }
    expression_order = {symbol: index for index, symbol in enumerate(unknowns)}
    candidates: list[str] = []
    for symbol in unknowns:
        if all(_symbol_degree_after_substitution(polynomial, mapping, symbol) <= 1 for mapping in mapping_candidates):
            candidates.append(symbol)
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda symbol: (
            symbol not in target_order,
            target_order.get(symbol, 999),
            expression_order[symbol],
        ),
    )


def _symbol_degree_after_substitution(
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    symbol: str,
) -> int:
    """既知 mapping を代入した後の指定 symbol の次数を返す。"""

    reduced = _substitute_polynomial(polynomial, mapping)
    return max((term.count(symbol) for term in reduced), default=0)


def _solve_exhaustive_mul_inverse_row(
    *,
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    display_symbols: tuple[str, ...],
    solved_symbol: str,
) -> tuple[str, str, dict[str, int] | None]:
    """mul inverse full-row の 1 行を解く。"""

    del display_symbols
    linear, constant = _linear_coefficients_for_single_symbol(polynomial, mapping, solved_symbol)
    if linear == 0:
        return "N", FULL_ROW_STATUS_MISMATCH, None
    numerator = -constant
    if numerator % linear != 0:
        return "N", FULL_ROW_STATUS_FRAC, None
    solved_value = numerator // linear
    if solved_value < 0 or solved_value > 9:
        return "N", FULL_ROW_STATUS_RANGE, None
    if solved_value in _used_digit_values(mapping):
        return str(solved_value), FULL_ROW_STATUS_USED, None
    candidate = dict(mapping)
    candidate[solved_symbol] = solved_value
    next_mapping, result = _finalize_mul_candidate(normalized, candidate)
    return str(solved_value), _full_row_status_from_match_result(result), next_mapping


def _linear_coefficients_for_single_symbol(
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    symbol: str,
) -> tuple[int, int]:
    """他の unknown を固定した後の linear*symbol+constant を返す。"""

    reduced = _substitute_polynomial(polynomial, mapping)
    linear = 0
    constant = 0
    for term, coefficient in reduced.items():
        degree = term.count(symbol)
        if degree == 0:
            constant += coefficient
            continue
        if degree == 1 and len(term) == 1:
            linear += coefficient
            continue
        return 0, 1
    return linear, constant


def _mul_exhaustive_inverse_formula_notes(
    polynomial: dict[tuple[str, ...], int],
    solved_symbol: str,
) -> tuple[str, ...]:
    """mul inverse の solve 式を簡潔に示す。"""

    if any(term.count(solved_symbol) > 1 for term in polynomial):
        return ("degree>1 skip",)
    formula = _mul_linear_inverse_formula(polynomial, solved_symbol)
    if formula is None:
        return ("no_linear_solve",)
    return (formula,)


def _mul_linear_inverse_formula(polynomial: dict[tuple[str, ...], int], solved_symbol: str) -> str | None:
    """mul inverse の `coeff*symbol+ctx=0` を symbol=... の形にする。"""

    coefficient_poly: dict[tuple[str, ...], int] = {}
    context_poly: dict[tuple[str, ...], int] = {}
    for term, coefficient in polynomial.items():
        degree = term.count(solved_symbol)
        if degree == 0:
            _poly_add_term(context_poly, term, coefficient)
            continue
        if degree != 1:
            return None
        remaining = list(term)
        remaining.remove(solved_symbol)
        _poly_add_term(coefficient_poly, tuple(remaining), coefficient)
    if not coefficient_poly:
        return None
    numerator = _polynomial_expr(_negate_polynomial(context_poly))
    denominator = _polynomial_expr(coefficient_poly)
    if denominator == "1":
        return f"{solved_symbol}={numerator}"
    if denominator == "-1":
        return f"{solved_symbol}={_polynomial_expr(context_poly)}"
    return f"{solved_symbol}={_wrap_dividend_expr(numerator)}{TRACE_DIV}{_wrap_divisor_expr(denominator)}"


def _wrap_divisor_expr(expression: str) -> str:
    """trace 用に分母のまとまりを保つ。"""

    if "+" not in expression and "-" not in expression[1:] and TRACE_DIV not in expression:
        return expression
    return _parenthesize_expr(expression)


def _reduce_absdiff_budgeted(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    *,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
) -> ReduceResult:
    """絶対差 rule を 2 つの差分ケースとして可視に reduce する。"""

    if not mapping_candidates:
        return ReduceResult(mapping=None, trials=0, header=(), rows=())
    forward = normalized
    reverse = NormalizedEq(
        eq=normalized.eq,
        rule_name=normalized.rule_name,
        left=normalized.right,
        op="-",
        right=normalized.left,
        target=normalized.target,
    )
    cases = (
        (">=", f"case {normalized.left}>={normalized.right}", forward),
        ("<=", f"case {normalized.left}<={normalized.right}", reverse),
    )
    row_symbols: list[str] = []
    row_records: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    notes: list[str] = [
        f"diff={normalized.left}-{normalized.right}",
        f"target={normalized.target}",
    ]
    candidates: list[dict[str, int]] = []
    trials = 0
    truncated = False
    case_full_rows: list[bool] = []
    for case_label, case_note, case_normalized in cases:
        result = _reduce_linear_budgeted(case_normalized, mapping_candidates, linear_strategy=linear_strategy)
        truncated = truncated or result.truncated
        case_full_rows.append(result.full_rows)
        notes.extend(("", case_note, *result.notes))
        for symbol in result.header[:-1]:
            if symbol not in row_symbols:
                row_symbols.append(symbol)
        visible_rows = result.rows or ((*("NA" for _symbol in result.header[:-1]), "range"),)
        row_records.extend((case_label, result.header, row) for row in visible_rows)
        trials += result.trials
        for candidate in result.candidates:
            _append_unique_mapping(candidates, candidate)
            if linear_strategy != LINEAR_STRATEGY_EXHAUSTIVE_U4 and len(candidates) >= KEEP_LIMIT_PER_EQUATION:
                truncated = True
                break
        if linear_strategy != LINEAR_STRATEGY_EXHAUSTIVE_U4 and _linear_plan_done(candidates, trials):
            break
    header = ("case", *row_symbols, "result")
    rows = tuple(
        _absdiff_row_to_union_header(case_label, source_header, row, row_symbols)
        for case_label, source_header, row in row_records
    )
    return ReduceResult(
        mapping=candidates[0] if candidates else None,
        trials=trials,
        header=header,
        rows=rows,
        candidates=tuple(candidates),
        notes=tuple(notes),
        truncated=truncated,
        full_rows=len(case_full_rows) == len(cases) and all(case_full_rows) and not truncated,
    )


def _absdiff_row_to_union_header(
    case_label: str,
    source_header: tuple[str, ...],
    row: tuple[str, ...],
    row_symbols: list[str],
) -> tuple[str, ...]:
    """absdiff の各 case row を共通 header へそろえる。"""

    values = {symbol: value for symbol, value in zip(source_header, row, strict=False)}
    result = values.get("result", row[-1] if row else "mismatch")
    return (case_label, *(values.get(symbol, "NA") for symbol in row_symbols), result)


def _reduce_maxmodmin_budgeted(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> ReduceResult:
    """max(left,right) % min(left,right) を向きと生成経路に分けて reduce する。"""

    if not mapping_candidates:
        return ReduceResult(mapping=None, trials=0, header=(), rows=())
    if len(normalized.target) > 2:
        return ReduceResult(
            mapping=None,
            trials=0,
            header=("result",),
            rows=(),
            candidates=(),
            notes=("maxmodmin", "target length > 2"),
        )
    value_counts = _maxmodmin_value_counts(normalized, mapping_candidates)
    plan_scores = tuple(_score_maxmodmin_plan(plan, value_counts) for plan in _maxmodmin_plans(normalized))
    best_score = min(score.score for score in plan_scores)
    selected_scores = tuple(score for score in plan_scores if score.score == best_score)
    selected = _run_maxmodmin_selected_plans(normalized, mapping_candidates, selected_scores)
    notes = _maxmodmin_reduce_notes(normalized, value_counts, plan_scores, selected_scores)
    return ReduceResult(
        mapping=selected.result.mapping,
        trials=selected.result.trials,
        header=selected.result.header,
        rows=selected.result.rows,
        candidates=selected.result.candidates,
        notes=notes,
        truncated=selected.result.truncated,
    )


def _maxmodmin_plans(normalized: NormalizedEq) -> tuple[MaxModMinPlan, ...]:
    """左右どちらが大きいかと、どの値を先に作るかの plan を返す。"""

    return (
        MaxModMinPlan("left>=right", "large_small_to_rem", normalized.left, normalized.right, normalized.target),
        MaxModMinPlan("left>=right", "large_rem_to_small", normalized.left, normalized.right, normalized.target),
        MaxModMinPlan("left>=right", "small_rem_to_large", normalized.left, normalized.right, normalized.target),
        MaxModMinPlan("right>=left", "large_small_to_rem", normalized.right, normalized.left, normalized.target),
        MaxModMinPlan("right>=left", "large_rem_to_small", normalized.right, normalized.left, normalized.target),
        MaxModMinPlan("right>=left", "small_rem_to_large", normalized.right, normalized.left, normalized.target),
    )


def _maxmodmin_value_counts(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> dict[str, int]:
    """maxmodmin の score 用に、各値の per-row 上限個数を返す。"""

    return {
        normalized.left: _maxmodmin_text_count(normalized.left, mapping_candidates, operand=True),
        normalized.right: _maxmodmin_text_count(normalized.right, mapping_candidates, operand=True),
        normalized.target: _maxmodmin_text_count(normalized.target, mapping_candidates, operand=False),
    }


def _maxmodmin_text_count(
    text: str,
    mapping_candidates: tuple[dict[str, int], ...],
    *,
    operand: bool,
) -> int:
    """1 current row 内で text が取りうる値の上限を返す。"""

    if not mapping_candidates:
        return 0
    return max(
        len(_iter_text_value_mappings(text, mapping, allow_leading_zero=operand)) for mapping in mapping_candidates
    )


def _score_maxmodmin_plan(
    plan: MaxModMinPlan,
    value_counts: dict[str, int],
) -> MaxModMinPlanScore:
    """maxmodmin plan を ctx_count で score 化する。"""

    solve_label = _maxmodmin_plan_solve_label(plan)
    context_texts = _maxmodmin_plan_context_texts(plan)
    score = 1
    for text in context_texts:
        score *= value_counts.get(text, 0)
    return MaxModMinPlanScore(
        plan=plan,
        solve_label=solve_label,
        context_texts=context_texts,
        equation=_maxmodmin_plan_equation(plan, solve_label),
        score=score,
    )


def _maxmodmin_plan_solve_label(plan: MaxModMinPlan) -> str:
    """plan が式から求める値の label を返す。"""

    if plan.path == "large_small_to_rem":
        return "rem"
    if plan.path == "large_rem_to_small":
        return "min"
    return "max"


def _maxmodmin_plan_context_texts(plan: MaxModMinPlan) -> tuple[str, ...]:
    """plan の context 側に置く値を返す。"""

    if plan.path == "large_small_to_rem":
        return (plan.large_text, plan.small_text)
    if plan.path == "large_rem_to_small":
        return (plan.large_text, plan.rem_text)
    return (plan.small_text, plan.rem_text)


def _maxmodmin_plan_equation(plan: MaxModMinPlan, solve_label: str) -> str:
    """score table に出す maxmodmin の短い式を返す。"""

    if solve_label == "rem":
        return f"{plan.rem_text}={plan.large_text}{TRACE_MOD}{plan.small_text}"
    return f"{plan.large_text}=k*{plan.small_text}+{plan.rem_text}"


def _maxmodmin_side_label(plan: MaxModMinPlan) -> str:
    """max が左右どちらかを短く返す。"""

    return "left" if plan.side == "left>=right" else "right"


def _maxmodmin_context_label(score: MaxModMinPlanScore) -> str:
    """score table 用の context label を返す。"""

    return ",".join(score.context_texts)


def _maxmodmin_plan_label(score: MaxModMinPlanScore) -> str:
    """複数 tied plan の row を区別する label を返す。"""

    return f"{_maxmodmin_side_label(score.plan)}_{score.solve_label}"


def _run_maxmodmin_selected_plans(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    selected_scores: tuple[MaxModMinPlanScore, ...],
) -> MaxModMinPlanRun:
    """score 最小の maxmodmin plan 群だけを実行し、必要なら plan 列で集約する。"""

    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    row_symbols = _maxmodmin_row_symbols(normalized, mapping_candidates, prefix_symbols)
    base_header = (*row_symbols, "min", "rem", "max", "k", "result")
    include_plan = len(selected_scores) > 1
    header = ("plan", *base_header) if include_plan else base_header
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    truncated = False
    first_run: MaxModMinPlanRun | None = None

    for score in selected_scores:
        remaining_budget = TRIAL_BUDGET_PER_EQUATION - trials
        if remaining_budget <= 0:
            truncated = True
            break
        run = _run_maxmodmin_plan(
            normalized,
            mapping_candidates,
            score.plan,
            row_symbols=row_symbols,
            trial_budget=remaining_budget,
        )
        if first_run is None:
            first_run = run
        plan_rows = run.result.rows
        if include_plan:
            plan_label = _maxmodmin_plan_label(score)
            rows.extend((plan_label, *row) for row in plan_rows)
        else:
            rows.extend(plan_rows)
        for candidate in run.result.candidates:
            _append_unique_mapping(candidates, candidate)
        trials += run.result.trials
        truncated = truncated or run.result.truncated
        if _linear_plan_done(candidates, trials):
            break

    result = ReduceResult(
        mapping=candidates[0] if candidates else None,
        trials=trials,
        header=header,
        rows=tuple(rows),
        candidates=tuple(candidates),
        truncated=truncated,
    )
    return MaxModMinPlanRun(
        plan=first_run.plan if first_run is not None else selected_scores[0].plan,
        result=result,
    )


def _run_maxmodmin_plan(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    plan: MaxModMinPlan,
    *,
    row_symbols: tuple[str, ...] | None = None,
    trial_budget: int = TRIAL_BUDGET_PER_EQUATION,
) -> MaxModMinPlanRun:
    """maxmodmin plan 1 個を、可視 row 上限つきで実行する。"""

    if row_symbols is None:
        prefix_symbols = _varying_mapping_symbols(mapping_candidates)
        row_symbols = _maxmodmin_row_symbols(normalized, mapping_candidates, prefix_symbols)
    header = (*row_symbols, "min", "rem", "max", "k", "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    truncated = False
    for mapping in mapping_candidates:
        remaining_budget = trial_budget - trials
        if remaining_budget <= 0:
            truncated = True
            break
        if plan.path == "large_small_to_rem":
            added = _append_maxmodmin_large_small_rows(
                plan, mapping, row_symbols, rows, candidates, trial_budget=remaining_budget
            )
        elif plan.path == "large_rem_to_small":
            added = _append_maxmodmin_large_rem_rows(
                plan, mapping, row_symbols, rows, candidates, trial_budget=remaining_budget
            )
        else:
            added = _append_maxmodmin_small_rem_rows(
                plan, mapping, row_symbols, rows, candidates, trial_budget=remaining_budget
            )
        trials += added
        if _linear_plan_done(candidates, trials):
            break
    result = _make_reduce_result(candidates, trials, header, rows)
    return MaxModMinPlanRun(
        plan=plan,
        result=ReduceResult(
            mapping=result.mapping,
            trials=result.trials,
            header=result.header,
            rows=result.rows,
            candidates=result.candidates,
            notes=result.notes,
            truncated=result.truncated or truncated,
        ),
    )


def _maxmodmin_row_symbols(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    prefix_symbols: tuple[str, ...],
) -> tuple[str, ...]:
    """maxmodmin の row に出す digit symbol を返す。"""

    common_mapping = _common_fixed_mapping(mapping_candidates)
    symbols = _unique_non_digit_symbols([*normalized.left, *normalized.right, *normalized.target])
    local_symbols = tuple(symbol for symbol in symbols if symbol not in common_mapping and symbol not in prefix_symbols)
    return (*prefix_symbols, *local_symbols)


def _append_maxmodmin_large_small_rows(
    plan: MaxModMinPlan,
    mapping: dict[str, int],
    row_symbols: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
    *,
    trial_budget: int = TRIAL_BUDGET_PER_EQUATION,
) -> int:
    """large と small を先に作り、余りを target に照合する。"""

    trials = 0
    for large_value, large_mapping in _iter_operand_value_mappings(plan.large_text, mapping):
        for small_value, small_mapping in _iter_operand_value_mappings(plan.small_text, large_mapping):
            if trials >= trial_budget:
                return trials
            if small_value == 0 or large_value < small_value:
                _append_maxmodmin_row(
                    rows,
                    row_symbols,
                    mapping=small_mapping,
                    plan=plan,
                    large_value=large_value,
                    small_value=small_value,
                    rem_value=None,
                    q_value=None,
                    result="range",
                )
                trials += 1
                continue
            rem_value = large_value % small_value
            q_value = large_value // small_value
            next_mapping, result = _match_output_value(plan.rem_text, rem_value, small_mapping)
            _append_maxmodmin_row(
                rows,
                row_symbols,
                mapping=next_mapping or small_mapping,
                plan=plan,
                large_value=large_value,
                small_value=small_value,
                rem_value=rem_value,
                q_value=q_value,
                result="keep" if next_mapping is not None else result,
            )
            if next_mapping is not None:
                _append_unique_mapping(candidates, next_mapping)
            trials += 1
            if _linear_plan_done(candidates, trials):
                return trials
    return trials


def _append_maxmodmin_large_rem_rows(
    plan: MaxModMinPlan,
    mapping: dict[str, int],
    row_symbols: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
    *,
    trial_budget: int = TRIAL_BUDGET_PER_EQUATION,
) -> int:
    """large と rem を先に作り、large=k*small+rem から small を候補化する。"""

    trials = 0
    for large_value, large_mapping in _iter_operand_value_mappings(plan.large_text, mapping):
        for rem_value, rem_mapping in _iter_output_value_mappings(plan.rem_text, large_mapping):
            if trials >= trial_budget:
                return trials
            if rem_value >= large_value:
                _append_maxmodmin_row(
                    rows,
                    row_symbols,
                    mapping=rem_mapping,
                    plan=plan,
                    large_value=large_value,
                    small_value=None,
                    rem_value=rem_value,
                    q_value=None,
                    result="range",
                )
                trials += 1
                continue
            small_values = tuple(
                small_value
                for small_value in _positive_divisors_desc(large_value - rem_value)
                if rem_value < small_value <= large_value
            )
            if not small_values:
                _append_maxmodmin_row(
                    rows,
                    row_symbols,
                    mapping=rem_mapping,
                    plan=plan,
                    large_value=large_value,
                    small_value=None,
                    rem_value=rem_value,
                    q_value=None,
                    result="range",
                )
                trials += 1
                continue
            for small_value in small_values:
                if trials >= trial_budget:
                    return trials
                q_value = (large_value - rem_value) // small_value
                next_mapping, result = _match_operand_value(plan.small_text, small_value, rem_mapping)
                _append_maxmodmin_row(
                    rows,
                    row_symbols,
                    mapping=next_mapping or rem_mapping,
                    plan=plan,
                    large_value=large_value,
                    small_value=small_value,
                    rem_value=rem_value,
                    q_value=q_value,
                    result="keep" if next_mapping is not None else result,
                )
                if next_mapping is not None:
                    _append_unique_mapping(candidates, next_mapping)
                trials += 1
                if _linear_plan_done(candidates, trials):
                    return trials
    return trials


def _append_maxmodmin_small_rem_rows(
    plan: MaxModMinPlan,
    mapping: dict[str, int],
    row_symbols: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
    *,
    trial_budget: int = TRIAL_BUDGET_PER_EQUATION,
) -> int:
    """small と rem を先に作り、q を動かして large を候補化する。"""

    trials = 0
    for small_value, small_mapping in _iter_operand_value_mappings(plan.small_text, mapping):
        if trials >= trial_budget:
            return trials
        if small_value == 0:
            _append_maxmodmin_range_row(rows, row_symbols, mapping=small_mapping, plan=plan, small_value=small_value)
            trials += 1
            continue
        added = _append_maxmodmin_small_rem_for_value(
            plan,
            small_value,
            small_mapping,
            row_symbols,
            rows,
            candidates,
            trial_budget=trial_budget - trials,
        )
        trials += added
        if _linear_plan_done(candidates, trials):
            return trials
    return trials


def _append_maxmodmin_small_rem_for_value(
    plan: MaxModMinPlan,
    small_value: int,
    small_mapping: dict[str, int],
    row_symbols: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
    *,
    trial_budget: int,
) -> int:
    """固定した small について rem と q を動かし、large を候補化する。"""

    trials = 0
    for rem_value, rem_mapping in _iter_output_value_mappings(plan.rem_text, small_mapping):
        if trials >= trial_budget:
            return trials
        if rem_value >= small_value:
            _append_maxmodmin_range_row(
                rows,
                row_symbols,
                mapping=rem_mapping,
                plan=plan,
                small_value=small_value,
                rem_value=rem_value,
            )
            trials += 1
            continue
        max_q = (99 - rem_value) // small_value
        if max_q <= 0:
            _append_maxmodmin_range_row(
                rows,
                row_symbols,
                mapping=rem_mapping,
                plan=plan,
                small_value=small_value,
                rem_value=rem_value,
            )
            trials += 1
            continue
        for q_value in range(max_q, 0, -1):
            if trials >= trial_budget:
                return trials
            large_value = q_value * small_value + rem_value
            if large_value < small_value:
                continue
            next_mapping, result = _match_operand_value(plan.large_text, large_value, rem_mapping)
            _append_maxmodmin_row(
                rows,
                row_symbols,
                mapping=next_mapping or rem_mapping,
                plan=plan,
                large_value=large_value,
                small_value=small_value,
                rem_value=rem_value,
                q_value=q_value,
                result="keep" if next_mapping is not None else result,
            )
            if next_mapping is not None:
                _append_unique_mapping(candidates, next_mapping)
            trials += 1
            if _linear_plan_done(candidates, trials):
                return trials
    return trials


def _append_maxmodmin_range_row(
    rows: list[tuple[str, ...]],
    row_symbols: tuple[str, ...],
    *,
    mapping: dict[str, int],
    plan: MaxModMinPlan,
    small_value: int | None,
    rem_value: int | None = None,
) -> None:
    """maxmodmin の range 棄却 row を追加する。"""

    _append_maxmodmin_row(
        rows,
        row_symbols,
        mapping=mapping,
        plan=plan,
        large_value=None,
        small_value=small_value,
        rem_value=rem_value,
        q_value=None,
        result="range",
    )


def _append_maxmodmin_row(
    rows: list[tuple[str, ...]],
    row_symbols: tuple[str, ...],
    *,
    mapping: dict[str, int],
    plan: MaxModMinPlan,
    large_value: int | None,
    small_value: int | None,
    rem_value: int | None,
    q_value: int | None,
    result: str,
) -> None:
    """maxmodmin の試行 1 行を表示用 row に追加する。"""

    display_mapping = dict(mapping)
    if large_value is not None:
        display_mapping.update(_value_digits_for_text(plan.large_text, large_value, operand=True))
    if small_value is not None:
        display_mapping.update(_value_digits_for_text(plan.small_text, small_value, operand=True))
    if rem_value is not None:
        display_mapping.update(_value_digits_for_text(plan.rem_text, rem_value, operand=False))
    row = tuple(str(display_mapping.get(symbol, "NA")) for symbol in row_symbols)
    rows.append(
        (
            *row,
            "NA" if small_value is None else str(small_value),
            "NA" if rem_value is None else str(rem_value),
            "NA" if large_value is None else str(large_value),
            "NA" if q_value is None else str(q_value),
            result,
        )
    )


def _iter_operand_value_mappings(text: str, mapping: dict[str, int]) -> tuple[tuple[int, dict[str, int]], ...]:
    """2 桁 operand text が取りうる値と mapping を返す。"""

    return _iter_text_value_mappings(text, mapping, allow_leading_zero=True)


def _iter_output_value_mappings(text: str, mapping: dict[str, int]) -> tuple[tuple[int, dict[str, int]], ...]:
    """RHS 数字列 text が取りうる値と mapping を返す。先頭 0 の多桁出力は使わない。"""

    rows: list[tuple[int, dict[str, int]]] = []
    for value, candidate in _iter_text_value_mappings(text, mapping, allow_leading_zero=False):
        value_text = str(value)
        if len(value_text) == len(text):
            rows.append((value, candidate))
    return tuple(rows)


def _iter_text_value_mappings(
    text: str,
    mapping: dict[str, int],
    *,
    allow_leading_zero: bool,
) -> tuple[tuple[int, dict[str, int]], ...]:
    """text の未知 symbol を all-different に割り当てた値候補を返す。"""

    unknown_symbols = tuple(_ordered_unknown_symbols([*text], mapping))
    if not unknown_symbols:
        value = _number_value(text, mapping)
        if value is None:
            return ()
        digits = _digits_for_current_text(text, mapping)
        if not allow_leading_zero and len(digits) > 1 and digits.startswith("0"):
            return ()
        return ((value, dict(mapping)),)
    rows: list[tuple[int, dict[str, int]]] = []
    for values in itertools.permutations(_available_digits(mapping), len(unknown_symbols)):
        candidate = dict(mapping)
        if not _assign_many(candidate, list(unknown_symbols), values):
            continue
        digits = _digits_for_current_text(text, candidate)
        if not allow_leading_zero and len(digits) > 1 and digits.startswith("0"):
            continue
        rows.append((int(digits), candidate))
    return tuple(rows)


def _digits_for_current_text(text: str, mapping: dict[str, int]) -> str:
    """割当済み text を digit 文字列にする。"""

    return "".join(symbol if symbol.isdigit() else str(mapping[symbol]) for symbol in text)


def _match_operand_value(text: str, value: int, mapping: dict[str, int]) -> tuple[dict[str, int] | None, str]:
    """operand text を 2 桁値に照合する。"""

    digits = f"{value:0{len(text)}d}"
    if len(digits) != len(text):
        return None, "length"
    return _match_value_digits(text, digits, mapping)


def _match_output_value(text: str, value: int, mapping: dict[str, int]) -> tuple[dict[str, int] | None, str]:
    """RHS text を数値の通常表記に照合する。"""

    return _match_value_digits(text, str(value), mapping)


def _match_value_digits(text: str, digits: str, mapping: dict[str, int]) -> tuple[dict[str, int] | None, str]:
    """任意の digit 列 text と digits を照合する。"""

    if len(text) != len(digits) or not digits.isdigit():
        return None, "length"
    candidate = dict(mapping)
    seen: dict[str, int] = {}
    for symbol, digit_text in zip(text, digits, strict=True):
        digit = int(digit_text)
        if symbol.isdigit():
            if int(symbol) != digit:
                return None, "digit"
            continue
        if symbol in seen and seen[symbol] != digit:
            return None, "repeat"
        seen[symbol] = digit
        updated = _assign_digit_copy(candidate, symbol, digit)
        if updated is None:
            return None, "repeat" if symbol in candidate else "used"
        candidate = updated
    return candidate, "match"


def _value_digits_for_text(text: str, value: int, *, operand: bool) -> dict[str, int]:
    """trace row 表示用に value から text 上の symbol digit を作る。"""

    digits = f"{value:0{len(text)}d}" if operand else str(value)
    if len(digits) != len(text):
        return {}
    result: dict[str, int] = {}
    for symbol, digit_text in zip(text, digits, strict=True):
        if not symbol.isdigit():
            result[symbol] = int(digit_text)
    return result


def _positive_divisors_desc(value: int) -> tuple[int, ...]:
    """正の約数を降順で返す。"""

    if value <= 0:
        return ()
    small: list[int] = []
    large: list[int] = []
    for divisor in range(1, isqrt(value) + 1):
        if value % divisor != 0:
            continue
        small.append(divisor)
        pair = value // divisor
        if pair != divisor:
            large.append(pair)
    return tuple(sorted((*small, *large), reverse=True))


def _maxmodmin_reduce_notes(
    normalized: NormalizedEq,
    value_counts: dict[str, int],
    plan_scores: tuple[MaxModMinPlanScore, ...],
    selected_scores: tuple[MaxModMinPlanScore, ...],
) -> tuple[str, ...]:
    """maxmodmin reducer の trace notes を返す。"""

    score_rows = tuple(
        f"{_maxmodmin_side_label(score.plan)} {score.solve_label} "
        f"{_maxmodmin_context_label(score)} {score.equation} {score.score}"
        for score in plan_scores
    )
    value_rows = tuple(
        f"{text} {value_counts[text]}"
        for text in (normalized.left, normalized.right, normalized.target)
        if text in value_counts
    )
    choose_lines = (
        (
            "Choose tied plans:",
            *tuple(f"max={_maxmodmin_side_label(score.plan)} solve={score.solve_label}" for score in selected_scores),
        )
        if len(selected_scores) > 1
        else (f"Choose max={_maxmodmin_side_label(selected_scores[0].plan)} solve={selected_scores[0].solve_label}.",)
    )
    return (
        "maxmodmin",
        f"expr={normalized.text}",
        "max=k*min+rem",
        "0<=rem<min",
        "split score",
        "s=ctx_count",
        "ctx_count=upper bound per row",
        "",
        "value count",
        *value_rows,
        "",
        "max solve ctx equation s",
        *score_rows,
        "",
        *choose_lines,
    )


def _reduce_with_offsets(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    reducer: Callable[[NormalizedEq, dict[str, int] | tuple[dict[str, int], ...]], ReduceResult],
    *,
    candidate_limit: int | None = KEEP_LIMIT_PER_EQUATION,
) -> ReduceResult:
    """pm1 offset を同じ rule attempt 内でまとめて試す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return reducer(normalized, mapping_candidates)
    key = _offset_key(normalized.eq.op)
    candidates: list[dict[str, int]] = []
    row_records: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    row_symbols: list[str] = []
    notes: tuple[str, ...] = ()
    trials = 0
    truncated = False
    child_full_rows = True
    for offset in OFFSET_VALUES:
        offset_group = tuple(
            _with_offset(mapping, key, offset)
            for mapping in mapping_candidates
            if _mapping_accepts_offset(mapping, key, offset)
        )
        if not offset_group:
            continue
        result = reducer(normalized, offset_group)
        fixed_mapping = _common_fixed_mapping(offset_group)
        child_full_rows = child_full_rows and result.full_rows
        for symbol in result.header[:-1]:
            if symbol not in row_symbols:
                row_symbols.append(symbol)
        if not notes:
            notes = result.notes
        truncated = truncated or result.truncated
        row_records.extend((str(offset), result.header, row, fixed_mapping) for row in result.rows)
        trials += result.trials
        for candidate in result.candidates:
            _append_unique_mapping(candidates, candidate)
            if candidate_limit is not None and len(candidates) >= candidate_limit:
                truncated = True
                break
        # offset は同じ rule attempt 内の小さな branch として扱う。
        # 1つ目の offset が trial budget に達しても、他の offset を hidden に落とさない。
        if candidate_limit is not None and len(candidates) >= candidate_limit:
            break
    header = (key, *row_symbols, "result")
    rows = tuple(
        _offset_row_to_union_header(offset, source_header, row, row_symbols, fixed_mapping)
        for offset, source_header, row, fixed_mapping in row_records
    )
    notes = _replace_offset_solve_formula_notes(normalized, mapping_candidates, tuple(row_symbols), notes)
    return ReduceResult(
        mapping=candidates[0] if candidates else None,
        trials=trials,
        header=header,
        rows=rows,
        candidates=tuple(candidates),
        notes=("offset o in 0,+1,-1", *notes),
        truncated=truncated,
        full_rows=child_full_rows and not truncated,
    )


def _replace_offset_solve_formula_notes(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    row_symbols: tuple[str, ...],
    notes: tuple[str, ...],
) -> tuple[str, ...]:
    """offset 分岐をまとめた表では solve 式にも offset 変数を戻す。"""

    if not _rule_supports_offset(normalized.rule_name) or not notes:
        return notes
    spec = ARITHMETIC_RULE_SPECS.get(normalized.rule_name)
    if spec is None or spec.reducer_kind != "linear":
        return notes
    key = _offset_key(normalized.eq.op)
    offset_values = {mapping.get(key) for mapping in mapping_candidates}
    if len(offset_values) == 1 and None not in offset_values:
        return notes
    solved_symbol = _solved_symbol_from_notes(notes)
    if solved_symbol is None:
        return notes
    coeff = _linear_coefficients(normalized)
    if solved_symbol not in coeff:
        return notes
    state = _linear_state(coeff, _common_fixed_mapping(mapping_candidates), offset=0)
    state = LinearState(coeff={**state.coeff, key: 1}, target=state.target, unknown=(*state.unknown, key))
    formula = _exhaustive_solve_formula_notes(
        state,
        solved_symbol,
        tuple(symbol for symbol in state.unknown if symbol != solved_symbol),
    )[0]
    replaced: list[str] = []
    did_replace = False
    for note in notes:
        if not did_replace and note.startswith(f"{solved_symbol}="):
            replaced.append(formula)
            did_replace = True
            continue
        replaced.append(note)
    return tuple(replaced)


def _solved_symbol_from_notes(notes: tuple[str, ...]) -> str | None:
    """reduce notes の `fix ..., solve x` から solve 対象を読む。"""

    for note in notes:
        if note.startswith("fix ") and ", solve " in note:
            return note.rsplit(", solve ", 1)[1]
    return None


def _offset_row_to_union_header(
    offset: str,
    source_header: tuple[str, ...],
    row: tuple[str, ...],
    row_symbols: list[str],
    fixed_mapping: dict[str, int],
) -> tuple[str, ...]:
    """offset branch ごとに異なる row を union header へそろえる。"""

    values = {symbol: value for symbol, value in zip(source_header, row, strict=False)}
    result = values.get("result", row[-1] if row else "mismatch")
    return (offset, *(_offset_union_value(values, fixed_mapping, symbol) for symbol in row_symbols), result)


def _offset_union_value(values: dict[str, str], fixed_mapping: dict[str, int], symbol: str) -> str:
    """offset branch の union 表で省略された固定値を補う。"""

    if symbol in values:
        return values[symbol]
    if symbol in fixed_mapping:
        return str(fixed_mapping[symbol])
    return "NA"


def _mapping_accepts_offset(mapping: dict[str, int], key: str, offset: int) -> bool:
    """mapping が指定 offset branch に属するかを返す。"""

    return key not in mapping or mapping[key] == offset


def _with_offset(mapping: dict[str, int], key: str, offset: int) -> dict[str, int]:
    """mapping に offset を入れた copy を返す。"""

    updated = dict(mapping)
    updated[key] = offset
    return updated


def _reduce_mul_budgeted(
    normalized: NormalizedEq,
    mappings: dict[str, int] | tuple[dict[str, int], ...],
) -> ReduceResult:
    """掛け算 equation を ctx 固定後の線形問題として reduce する。"""

    mapping_candidates = _as_mapping_tuple(mappings)
    if not mapping_candidates:
        return ReduceResult(mapping=None, trials=0, header=(), rows=())
    polynomial = _mul_polynomial_coefficients(normalized)
    symbol_order = tuple(_unique_non_digit_symbols([*normalized.left, *normalized.right, *normalized.target]))
    reference_mapping = mapping_candidates[0]
    note_mapping = _common_fixed_mapping(mapping_candidates)
    scores = _mul_split_scores(polynomial, symbol_order, reference_mapping)
    if not scores:
        quadratic_tail = _reduce_mul_univariate_tail(normalized, polynomial, symbol_order, mapping_candidates)
        if quadratic_tail is not None:
            return quadratic_tail
        return _reduce_mul_linear_tail(normalized, polynomial, symbol_order, mapping_candidates)
    selected = min(scores, key=lambda score: (score.score, _split_solve_label(score), _split_context_label(score)))
    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    context_symbols = tuple(symbol for symbol in selected.context_symbols if symbol not in prefix_symbols)
    pair_order = selected.solve_symbols
    header = (*prefix_symbols, *context_symbols, *pair_order, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for mapping in mapping_candidates:
        for context_mapping, context_row in _mul_context_entries(
            polynomial=polynomial,
            symbol_order=symbol_order,
            mapping=mapping,
            prefix_symbols=prefix_symbols,
            context_symbols=context_symbols,
            pair_order=pair_order,
        ):
            if context_mapping is None:
                rows.append(context_row)
                trials += 1
                continue
            added_trials = _append_mul_context_rows(
                normalized=normalized,
                polynomial=polynomial,
                symbol_order=symbol_order,
                context_mapping=context_mapping,
                prefix_symbols=prefix_symbols,
                context_symbols=context_symbols,
                pair_order=pair_order,
                rows=rows,
                candidates=candidates,
            )
            trials += added_trials
            if _linear_plan_done(candidates, trials):
                notes = _mul_reduce_notes(
                    normalized,
                    polynomial,
                    note_mapping,
                    scores,
                    selected,
                    row_context=bool(prefix_symbols and not context_symbols),
                )
                return _make_reduce_result(candidates, trials, header, rows, notes=notes)
    notes = _mul_reduce_notes(
        normalized,
        polynomial,
        note_mapping,
        scores,
        selected,
        row_context=bool(prefix_symbols and not context_symbols),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _reduce_mul_linear_tail(
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping_candidates: tuple[dict[str, int], ...],
) -> ReduceResult:
    """掛け算がすでに線形の末尾問題ならそのまま exact solve する。"""

    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    states = tuple(_polynomial_linear_state(polynomial, mapping, symbol_order) for mapping in mapping_candidates)
    local_symbols = tuple(
        symbol
        for symbol in symbol_order
        if any(state is not None and symbol in state.unknown for state in states) and symbol not in prefix_symbols
    )
    if len(local_symbols) > 1:
        return _make_reduce_result([], 0, ("result",), [("no_plan",)], notes=("mul no_plan",))
    header = (*prefix_symbols, *local_symbols, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for mapping, state in zip(mapping_candidates, states, strict=True):
        row_prefix = tuple(str(mapping.get(symbol, "NA")) for symbol in prefix_symbols)
        if state is None or len(state.unknown) > 1:
            rows.append((*row_prefix, *("NA" for _symbol in local_symbols), "no_plan"))
            trials += 1
            continue
        if not state.unknown:
            next_mapping, result = _finalize_mul_candidate(normalized, mapping)
            rows.append((*row_prefix, *("NA" for _symbol in local_symbols), result))
            if next_mapping is not None:
                _append_unique_mapping(candidates, next_mapping)
            trials += 1
            continue
        trials += _append_mul_single_unknown_row(
            normalized,
            mapping,
            state,
            state.unknown[0],
            local_symbols,
            row_prefix,
            rows,
            candidates,
        )
        if _linear_plan_done(candidates, trials):
            break
    common_mapping = _common_fixed_mapping(mapping_candidates)
    notes = (
        "algebra",
        *_mul_derivation_notes(normalized, polynomial, common_mapping),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _reduce_mul_univariate_tail(
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping_candidates: tuple[dict[str, int], ...],
) -> ReduceResult | None:
    """2変数 solve にできない unknown<=2 の二次式を ctx 固定で reduce する。"""

    plans = _mul_univariate_tail_plans(polynomial, symbol_order, mapping_candidates)
    if not plans:
        return None
    solve_symbol, context_symbol = min(plans, key=lambda item: (item[2], item[1] or "", item[0]))[:2]
    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    header = (
        *prefix_symbols,
        *((context_symbol,) if context_symbol is not None and context_symbol not in prefix_symbols else ()),
        "D",
        solve_symbol,
        "result",
    )
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for mapping in mapping_candidates:
        row_prefix = tuple(str(mapping.get(symbol, "NA")) for symbol in prefix_symbols)
        if context_symbol is None or context_symbol in mapping:
            context_mapping = mapping
            context_prefix = (
                () if context_symbol is None or context_symbol in prefix_symbols else (str(mapping[context_symbol]),)
            )
            trials += _append_mul_univariate_rows(
                normalized=normalized,
                polynomial=polynomial,
                symbol_order=symbol_order,
                mapping=context_mapping,
                solve_symbol=solve_symbol,
                row_prefix=(*row_prefix, *context_prefix),
                rows=rows,
                candidates=candidates,
            )
            if _linear_plan_done(candidates, trials):
                break
            continue
        for context_digit in _available_digits(mapping):
            context_mapping = _assign_digit_copy(mapping, context_symbol, context_digit)
            if context_mapping is None:
                continue
            context_prefix = () if context_symbol in prefix_symbols else (str(context_digit),)
            added = _append_mul_univariate_rows(
                normalized=normalized,
                polynomial=polynomial,
                symbol_order=symbol_order,
                mapping=context_mapping,
                solve_symbol=solve_symbol,
                row_prefix=(*row_prefix, *context_prefix),
                rows=rows,
                candidates=candidates,
            )
            trials += added
            if _linear_plan_done(candidates, trials):
                break
        if _linear_plan_done(candidates, trials):
            break
    common_mapping = _common_fixed_mapping(mapping_candidates)
    notes = (
        "algebra",
        *_mul_derivation_notes(normalized, polynomial, common_mapping),
        _mul_univariate_choose_note(solve_symbol, context_symbol),
        "For each context row:",
        f"K2*{solve_symbol}*{solve_symbol}+K1*{solve_symbol}+K0=0",
        "D=K1*K1-4*K2*K0",
        "D must be a square.",
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _mul_univariate_tail_plans(
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping_candidates: tuple[dict[str, int], ...],
) -> tuple[tuple[str, str | None, int], ...]:
    """unknown<=2 で単変数二次へ落とせる solve/context 候補を返す。"""

    if not mapping_candidates:
        return ()
    reference = mapping_candidates[0]
    reduced = _substitute_polynomial(polynomial, reference)
    unknown = tuple(
        symbol for symbol in symbol_order if symbol not in reference and _symbol_occurs_in_polynomial(reduced, symbol)
    )
    if not unknown or len(unknown) > 2:
        return ()
    plans: list[tuple[str, str | None, int]] = []
    if len(unknown) == 1:
        solve_symbol = unknown[0]
        if _univariate_coefficients(reduced, solve_symbol) is not None and _polynomial_degree(reduced) > 1:
            plans.append((solve_symbol, None, 1))
        return tuple(plans)
    for context_symbol in unknown:
        solve_symbol = next(symbol for symbol in unknown if symbol != context_symbol)
        score = 0
        feasible = False
        for mapping in mapping_candidates:
            for context_digit in _available_digits(mapping):
                context_mapping = _assign_digit_copy(mapping, context_symbol, context_digit)
                if context_mapping is None:
                    continue
                coeffs = _univariate_coefficients(_substitute_polynomial(polynomial, context_mapping), solve_symbol)
                if coeffs is None:
                    score += 100
                    continue
                feasible = True
                score += _univariate_candidate_score(coeffs, context_mapping, solve_symbol)
        if feasible:
            plans.append((solve_symbol, context_symbol, score))
    return tuple(plans)


def _append_mul_univariate_rows(
    *,
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping: dict[str, int],
    solve_symbol: str,
    row_prefix: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> int:
    """ctx 固定後の単変数多項式を解き、trace row と候補を追加する。"""

    del symbol_order
    coeffs = _univariate_coefficients(_substitute_polynomial(polynomial, mapping), solve_symbol)
    if coeffs is None:
        rows.append((*row_prefix, "NA", "NA", "quadratic"))
        return 1
    roots, discriminant, status = _solve_univariate_digit_roots(coeffs, mapping, solve_symbol)
    if not roots:
        rows.append((*row_prefix, discriminant, "NA", status))
        return 1
    trials = 0
    for root in roots:
        candidate = _assign_digit_copy(mapping, solve_symbol, root)
        if candidate is None:
            rows.append((*row_prefix, discriminant, str(root), "used"))
            trials += 1
            continue
        next_mapping, result = _finalize_mul_candidate(normalized, candidate)
        rows.append((*row_prefix, discriminant, str(root), result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
        trials += 1
        if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
            break
    return trials


def _univariate_coefficients(
    polynomial: dict[tuple[str, ...], int],
    symbol: str,
) -> tuple[int, int, int] | None:
    """単変数二次以下なら A,B,C を返す。"""

    quadratic = 0
    linear = 0
    constant = 0
    for term, coefficient in polynomial.items():
        other_symbols = [item for item in term if item != symbol]
        if other_symbols:
            return None
        degree = len(term)
        if degree == 0:
            constant += coefficient
        elif degree == 1:
            linear += coefficient
        elif degree == 2:
            quadratic += coefficient
        else:
            return None
    return quadratic, linear, constant


def _solve_univariate_digit_roots(
    coeffs: tuple[int, int, int],
    mapping: dict[str, int],
    symbol: str,
) -> tuple[tuple[int, ...], str, str]:
    """A*x^2+B*x+C=0 の digit 解を返す。"""

    quadratic, linear, constant = coeffs
    if quadratic == 0:
        if linear == 0:
            if constant != 0:
                return (), "NA", "mismatch"
            roots = tuple(
                value for value in _available_digits(mapping) if _assign_digit_copy(mapping, symbol, value) is not None
            )
            return roots, "NA", "keep" if roots else "used"
        if (-constant) % linear != 0:
            return (), "NA", "frac"
        value = (-constant) // linear
        if value < 0 or value > 9:
            return (), "NA", "range"
        if value in _used_digit_values(mapping):
            return (value,), "NA", "used"
        return (value,), "NA", "keep"
    discriminant = linear * linear - 4 * quadratic * constant
    if discriminant < 0:
        return (), str(discriminant), "range"
    root_discriminant = isqrt(discriminant)
    if root_discriminant * root_discriminant != discriminant:
        return (), str(discriminant), "square"
    denominator = 2 * quadratic
    roots: list[int] = []
    frac = False
    range_reject = False
    for sign in (1, -1):
        numerator = -linear + sign * root_discriminant
        if denominator == 0 or numerator % denominator != 0:
            frac = True
            continue
        value = numerator // denominator
        if value < 0 or value > 9:
            range_reject = True
            continue
        if value not in roots:
            roots.append(value)
    if roots:
        return tuple(sorted(roots, reverse=True)), str(discriminant), "keep"
    return (), str(discriminant), "frac" if frac else "range" if range_reject else "mismatch"


def _univariate_candidate_score(
    coeffs: tuple[int, int, int],
    mapping: dict[str, int],
    symbol: str,
) -> int:
    """単変数 fallback の ctx choice を選ぶための軽い score を返す。"""

    roots, _discriminant, status = _solve_univariate_digit_roots(coeffs, mapping, symbol)
    if roots:
        return len(roots)
    if status in {"range", "square", "frac"}:
        return 1
    return 3


def _symbol_occurs_in_polynomial(polynomial: dict[tuple[str, ...], int], symbol: str) -> bool:
    """多項式に symbol が残っているかを返す。"""

    return any(symbol in term for term in polynomial)


def _polynomial_degree(polynomial: dict[tuple[str, ...], int]) -> int:
    """多項式の次数を返す。"""

    return max((len(term) for term in polynomial), default=0)


def _mul_univariate_choose_note(solve_symbol: str, context_symbol: str | None) -> str:
    """単変数 fallback の選択行を返す。"""

    if context_symbol is None:
        return f"Choose solve {solve_symbol}, ctx -."
    return f"Choose solve {solve_symbol}, ctx {context_symbol}."


def _mul_polynomial_coefficients(normalized: NormalizedEq) -> dict[tuple[str, ...], int]:
    """掛け算 equation を多項式 residual として作る。"""

    polynomial: dict[tuple[str, ...], int] = {}
    left = _number_coefficients(normalized.left, 1)
    right = _number_coefficients(normalized.right, 1)
    for left_symbol, left_coeff in left.items():
        for right_symbol, right_coeff in right.items():
            _poly_add_term(polynomial, (left_symbol, right_symbol), left_coeff * right_coeff)
    for symbol, coefficient in _number_coefficients(normalized.target, -1).items():
        _poly_add_term(polynomial, (symbol,), coefficient)
    if _rule_supports_offset(normalized.rule_name):
        _poly_add_term(polynomial, (_offset_key(normalized.eq.op),), 1)
    return polynomial


def _poly_add_term(
    polynomial: dict[tuple[str, ...], int],
    symbols: tuple[str, ...],
    coefficient: int,
) -> None:
    """digit を係数へ畳み込み、多項式の項を足す。"""

    term_symbols: list[str] = []
    folded_coefficient = coefficient
    for symbol in symbols:
        if symbol.isdigit():
            folded_coefficient *= int(symbol)
        else:
            term_symbols.append(symbol)
    if folded_coefficient == 0:
        return
    key = tuple(sorted(term_symbols))
    value = polynomial.get(key, 0) + folded_coefficient
    if value:
        polynomial[key] = value
    elif key in polynomial:
        del polynomial[key]


def _substitute_polynomial(
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
) -> dict[tuple[str, ...], int]:
    """既知 mapping を多項式へ代入する。"""

    reduced: dict[tuple[str, ...], int] = {}
    for term, coefficient in polynomial.items():
        folded_coefficient = coefficient
        remaining_symbols: list[str] = []
        for symbol in term:
            if symbol in mapping:
                folded_coefficient *= mapping[symbol]
            elif symbol.isdigit():
                folded_coefficient *= int(symbol)
            else:
                remaining_symbols.append(symbol)
        _poly_add_term(reduced, tuple(remaining_symbols), folded_coefficient)
    return reduced


def _polynomial_linear_state(
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    symbol_order: tuple[str, ...],
) -> LinearState | None:
    """多項式が線形まで落ちていれば LinearState に変換する。"""

    reduced = _substitute_polynomial(polynomial, mapping)
    coeff: dict[str, int] = {}
    constant = 0
    for term, coefficient in reduced.items():
        if not term:
            constant += coefficient
            continue
        if len(term) > 1:
            return None
        symbol = term[0]
        coeff[symbol] = coeff.get(symbol, 0) + coefficient
    coeff = {symbol: coefficient for symbol, coefficient in coeff.items() if coefficient != 0}
    ordered = tuple(symbol for symbol in symbol_order if symbol in coeff)
    extras = tuple(symbol for symbol in coeff if symbol not in ordered)
    return LinearState(coeff=coeff, target=-constant, unknown=(*ordered, *extras))


def _mul_split_scores(
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping: dict[str, int],
) -> tuple[SplitScore, ...]:
    """2 変数 solve に落とせる掛け算 split の score を返す。"""

    unknown = tuple(symbol for symbol in symbol_order if symbol not in mapping)
    if len(unknown) < 2:
        return ()
    domains = _linear_domains(unknown, mapping)
    scores: list[SplitScore] = []
    for solve_symbols in itertools.combinations(unknown, 2):
        score = _mul_split_score(polynomial, unknown, domains, mapping, solve_symbols)
        if score is not None:
            scores.append(score)
    return tuple(scores)


def _mul_split_score(
    polynomial: dict[tuple[str, ...], int],
    unknown: tuple[str, ...],
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    solve_symbols: tuple[str, str],
) -> SplitScore | None:
    """1 つの掛け算 split の visible row 近似 score を計算する。"""

    solve_set = set(solve_symbols)
    reduced = _substitute_polynomial(polynomial, mapping)
    if any(sum(1 for symbol in term if symbol in solve_set) >= 2 for term in reduced):
        return None
    context_symbols = tuple(symbol for symbol in unknown if symbol not in solve_set)
    used = _used_digit_values(mapping)
    if any(not _domain_values(domains[symbol], used) for symbol in unknown):
        return None
    solve_terms = tuple(
        (term, coefficient) for term, coefficient in reduced.items() if any(symbol in solve_set for symbol in term)
    )
    context_terms = tuple(
        (term, coefficient)
        for term, coefficient in reduced.items()
        if not any(symbol in solve_set for symbol in term) and term
    )
    solve_gcd = _poly_items_gcd(solve_terms)
    context_gcd = _poly_items_gcd(context_terms)
    q = gcd(solve_gcd, context_gcd)
    eff = max(1, solve_gcd // q) if solve_gcd else 1
    context_span = _polynomial_terms_span(context_terms, domains, used)
    solve_span = _polynomial_terms_span(solve_terms, domains, used)
    base = _permutation_count(len(_available_digits(mapping)), len(context_symbols))
    score = _split_score(base, solve_span, context_span, eff)
    return SplitScore(
        solve_symbols=solve_symbols,
        context_symbols=context_symbols,
        solve_items=tuple((symbol, 1) for symbol in solve_symbols),
        context_items=tuple((symbol, 1) for symbol in context_symbols),
        solve_gcd=solve_gcd,
        q=q,
        eff=eff,
        context_span=context_span,
        solve_span=solve_span,
        base=base,
        score=score,
    )


def _permutation_count(domain_size: int, count: int) -> int:
    """domain_size 個から all-different で count 個選ぶ上限を返す。"""

    result = 1
    for offset in range(count):
        result *= max(0, domain_size - offset)
    return result


def _poly_items_gcd(items: tuple[tuple[tuple[str, ...], int], ...]) -> int:
    """多項式項の係数 gcd を返す。"""

    value = 0
    for _term, coefficient in items:
        value = gcd(value, abs(coefficient))
    return value


def _polynomial_terms_span(
    items: tuple[tuple[tuple[str, ...], int], ...],
    domains: dict[str, tuple[int, ...]],
    used: set[int],
) -> int:
    """多項式側の粗い span を返す。"""

    total = 0
    for term, coefficient in items:
        lo, hi = _polynomial_term_range(term, coefficient, domains, used)
        total += hi - lo
    return total


def _polynomial_term_range(
    term: tuple[str, ...],
    coefficient: int,
    domains: dict[str, tuple[int, ...]],
    used: set[int],
) -> tuple[int, int]:
    """多項式 1 項の取りうる範囲を返す。"""

    if not term:
        return coefficient, coefficient
    unique_symbols = tuple(dict.fromkeys(term))
    value_lists = tuple(_domain_values(domains[symbol], used) for symbol in unique_symbols)
    if any(not values for values in value_lists):
        return 0, 0
    values: list[int] = []
    for digits in itertools.product(*value_lists):
        assignment = dict(zip(unique_symbols, digits, strict=True))
        value = coefficient
        for symbol in term:
            value *= assignment[symbol]
        values.append(value)
    return min(values), max(values)


def _format_mul_split_score_notes(scores: tuple[SplitScore, ...], *, row_context: bool = False) -> tuple[str, ...]:
    """掛け算 split score の計算過程を trace notes にする。"""

    if not scores:
        return ()
    notes = (
        (
            f"s=ceil{TRACE_OPEN_PAREN}ctx_cost*cap{TRACE_OPEN_PAREN}"
            f"{TRACE_OPEN_PAREN}pair_span+1{TRACE_CLOSE_PAREN}{TRACE_DIV}"
            f"{TRACE_OPEN_PAREN}ctx_span+1{TRACE_CLOSE_PAREN}{TRACE_CLOSE_PAREN}"
            f"{TRACE_DIV}eff{TRACE_CLOSE_PAREN}"
        ),
        "solve ctx eff ctx_span pair_span s",
    )
    rows = tuple(
        f"{_split_solve_label(score)} {_mul_context_score_label(score, row_context)} "
        f"{score.eff} {score.context_span} {score.solve_span} {score.score}"
        for score in sorted(scores, key=lambda score: (_split_solve_label(score), _split_context_label(score)))
    )
    return (*notes, *rows)


def _mul_context_score_label(score: SplitScore, row_context: bool) -> str:
    """mul split score の ctx label を trace 用に返す。"""

    context_label = _split_context_label(score)
    if context_label:
        return context_label
    return "rows" if row_context else "-"


def _split_solve_label(score: SplitScore) -> str:
    """split score の solve symbol を短い label にする。"""

    return "".join(score.solve_symbols)


def _mul_reduce_notes(
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    scores: tuple[SplitScore, ...],
    selected: SplitScore,
    *,
    row_context: bool = False,
) -> tuple[str, ...]:
    """掛け算 reducer の trace notes を返す。"""

    selected_context_label = _split_context_label(selected)
    choose_line = (
        f"Choose solve {_split_solve_label(selected)}, ctx {selected_context_label}."
        if selected_context_label
        else f"Choose solve {_split_solve_label(selected)}; existing rows supply ctx."
        if row_context
        else f"Choose solve {_split_solve_label(selected)}, ctx -."
    )
    notes: list[str] = [
        *_mul_derivation_notes(normalized, polynomial, mapping),
        "split score",
        *_format_mul_split_score_notes(scores, row_context=row_context),
        choose_line,
        *_selected_mul_pair_trace_notes(polynomial, _mapping_without_offset(normalized, mapping), selected),
    ]
    if len(selected.context_symbols) == 2:
        notes.extend(("context order:", f"fix {selected.context_symbols[0]}, solve {selected.context_symbols[1]}"))
    elif len(selected.context_symbols) > 2:
        fixed = ",".join(selected.context_symbols[:-1])
        notes.extend(("context order:", f"fix {fixed}, try {selected.context_symbols[-1]}"))
    if selected.context_symbols:
        notes.append("context candidates")
    notes.append("For existing context rows:" if row_context else "For kept context rows:")
    return tuple(notes)


def _selected_mul_pair_trace_notes(
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    selected: SplitScore,
) -> tuple[str, ...]:
    """選ばれた mul split の ctx 代入後の線形化を trace notes にする。"""

    coefficient_polys, context_poly = _mul_selected_component_polys(polynomial, mapping, selected)
    lhs_terms = _mul_lhs_terms_for_selected(coefficient_polys, selected)
    if not lhs_terms:
        return ()
    pair_expr = _mul_linearized_lhs_expr(lhs_terms)
    ctx_expr = _polynomial_expr(context_poly)
    rhs_expr = _polynomial_expr(_negate_polynomial(context_poly))
    return (
        f"ctx={ctx_expr}",
        f"pair={pair_expr}",
        "ctx+pair=0",
        "pair range:",
        f"min/max of {pair_expr} after each ctx row",
        "context condition:",
        "-ctx in pair range",
        f"{_mul_pair_gcd_expr(coefficient_polys, selected)} divides -ctx",
        "For each context row:",
        f"{pair_expr}={rhs_expr}",
        *_mul_pair_formula_notes(coefficient_polys, context_poly, selected),
    )


def _mul_derivation_notes(
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
) -> tuple[str, ...]:
    """mul の展開式と、可能なら gcd 簡約後の式を返す。"""

    display_mapping = _mapping_without_offset(normalized, mapping)
    reduced = _substitute_polynomial(polynomial, display_mapping)
    notes = [
        f"expr={normalized.text}",
        f"expr={_linear_substitution_equation(normalized, display_mapping, include_offset=True)}",
        f"expr={_polynomial_equation_expr(reduced)}",
    ]
    common = _poly_items_gcd(tuple(reduced.items()))
    if common > 1:
        notes.append(f"expr={_polynomial_equation_expr(_divide_polynomial(reduced, common))}")
    return tuple(notes)


def _divide_polynomial(
    polynomial: dict[tuple[str, ...], int],
    divisor: int,
) -> dict[tuple[str, ...], int]:
    """多項式の全係数を divisor で割る。"""

    return {term: coefficient // divisor for term, coefficient in polynomial.items()}


def _mul_selected_component_polys(
    polynomial: dict[tuple[str, ...], int],
    mapping: dict[str, int],
    selected: SplitScore,
) -> tuple[dict[str, dict[tuple[str, ...], int]], dict[tuple[str, ...], int]]:
    """選択した solve pair の係数多項式と ctx 側多項式を分離する。"""

    reduced = _substitute_polynomial(polynomial, mapping)
    solve_set = set(selected.solve_symbols)
    coefficient_polys = {symbol: {} for symbol in selected.solve_symbols}
    context_poly: dict[tuple[str, ...], int] = {}
    for term, coefficient in reduced.items():
        solve_symbols_in_term = tuple(symbol for symbol in term if symbol in solve_set)
        if not solve_symbols_in_term:
            _poly_add_term(context_poly, term, coefficient)
            continue
        if len(solve_symbols_in_term) != 1:
            continue
        solve_symbol = solve_symbols_in_term[0]
        remaining = list(term)
        remaining.remove(solve_symbol)
        _poly_add_term(coefficient_polys[solve_symbol], tuple(remaining), coefficient)
    first_coeff_expr = _polynomial_expr(coefficient_polys[selected.solve_symbols[0]])
    if first_coeff_expr.startswith("-"):
        coefficient_polys = {
            symbol: _negate_polynomial(coefficient_poly) for symbol, coefficient_poly in coefficient_polys.items()
        }
        context_poly = _negate_polynomial(context_poly)
    return coefficient_polys, context_poly


def _mul_lhs_terms_for_selected(
    coefficient_polys: dict[str, dict[tuple[str, ...], int]],
    selected: SplitScore,
) -> tuple[tuple[str, dict[tuple[str, ...], int]], ...]:
    """選択した solve pair の左辺項を順序付きで返す。"""

    return tuple((symbol, coefficient_polys[symbol]) for symbol in selected.solve_symbols if coefficient_polys[symbol])


def _mul_pair_gcd_expr(
    coefficient_polys: dict[str, dict[tuple[str, ...], int]],
    selected: SplitScore,
) -> str:
    """ctx 依存係数を含む pair gcd 条件を trace 用に返す。"""

    coeff_exprs = tuple(
        _abs_gcd_arg_expr(_polynomial_expr(coefficient_polys[symbol]))
        for symbol in selected.solve_symbols
        if coefficient_polys[symbol]
    )
    return f"gcd({','.join(coeff_exprs)})"


def _abs_gcd_arg_expr(expression: str) -> str:
    """gcd 表示用に係数式を絶対値表記へ変換する。"""

    if expression.startswith("-") and "+" not in expression[1:] and "-" not in expression[1:]:
        return expression[1:]
    if expression.isdigit():
        return expression
    return f"|{expression}|"


def _mul_pair_formula_notes(
    coefficient_polys: dict[str, dict[tuple[str, ...], int]],
    context_poly: dict[tuple[str, ...], int],
    selected: SplitScore,
) -> tuple[str, ...]:
    """ctx 行ごとの solve pair の解き方を trace 用に返す。"""

    first, second = selected.solve_symbols
    first_coeff = _polynomial_expr(coefficient_polys[first])
    second_coeff = _polynomial_expr(coefficient_polys[second])
    rhs_expr = _polynomial_expr(_negate_polynomial(context_poly))
    first_term = _factor_times_symbol_expr(first_coeff, first)
    numerator = _subtract_expr(rhs_expr, first_term)
    notes = [
        f"Use {first} first:",
        f"{second}={_parenthesize_expr(numerator)}{TRACE_DIV}{second_coeff}",
        f"0{TRACE_LE}{second}{TRACE_LE}9",
    ]
    if second_coeff not in {"1", "-1"}:
        divisor_expr = _positive_divisor_expr(second_coeff)
        notes.append(f"{numerator} divisible by {divisor_expr}")
    return tuple(notes)


def _positive_divisor_expr(expression: str) -> str:
    """割り切り条件の除数を正の表記にそろえる。"""

    if expression.startswith("-") and expression[1:].isdigit():
        return expression[1:]
    return expression


def _negate_polynomial(polynomial: dict[tuple[str, ...], int]) -> dict[tuple[str, ...], int]:
    """多項式の符号を反転する。"""

    return {term: -coefficient for term, coefficient in polynomial.items()}


def _mul_linearized_lhs_expr(
    terms: tuple[tuple[str, dict[tuple[str, ...], int]], ...],
) -> str:
    """ctx 依存係数つきの solve 側式を trace 用に返す。"""

    expression = "0"
    for symbol, coefficient_poly in terms:
        term_expr = _factor_times_symbol_expr(_polynomial_expr(coefficient_poly), symbol)
        expression = _add_expr(expression, term_expr)
    return expression


def _factor_times_symbol_expr(factor_expr: str, symbol: str) -> str:
    """係数式と symbol の積を短く表示する。"""

    if factor_expr == "1":
        return symbol
    if factor_expr == "-1":
        return f"-{symbol}"
    if "+" in factor_expr or "-" in factor_expr[1:]:
        return f"{_parenthesize_expr(factor_expr)}{symbol}"
    return f"{factor_expr}{symbol}"


def _polynomial_equation_expr(polynomial: dict[tuple[str, ...], int]) -> str:
    """多項式 residual を trace 用の式にする。"""

    return f"{_polynomial_expr(polynomial)}=0"


def _polynomial_expr(polynomial: dict[tuple[str, ...], int]) -> str:
    """多項式を 100ac+10bd のような短い文字列にする。"""

    if not polynomial:
        return "0"
    parts: list[str] = []
    for term, coefficient in sorted(polynomial.items(), key=lambda item: (-len(item[0]), item[0], item[1])):
        if coefficient == 0:
            continue
        sign = "-" if coefficient < 0 else "+"
        magnitude = abs(coefficient)
        symbol_text = "".join(_display_symbol(symbol) for symbol in term)
        if not symbol_text:
            body = str(magnitude)
        elif magnitude == 1:
            body = symbol_text
        else:
            body = f"{magnitude}{symbol_text}"
        if not parts:
            parts.append(f"-{body}" if sign == "-" else body)
        else:
            parts.append(f"{sign}{body}")
    return "".join(parts) if parts else "0"


def _append_mul_context_rows(
    *,
    normalized: NormalizedEq,
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    context_mapping: dict[str, int],
    prefix_symbols: tuple[str, ...],
    context_symbols: tuple[str, ...],
    pair_order: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> int:
    """1 つの ctx 行と、その下の solve pair 行を追加する。"""

    row_prefix = tuple(str(context_mapping.get(symbol, "NA")) for symbol in (*prefix_symbols, *context_symbols))
    state = _polynomial_linear_state(polynomial, context_mapping, symbol_order)
    if state is None:
        rows.append((*row_prefix, *("NA" for _symbol in pair_order), "quadratic"))
        return 1
    unknown = tuple(symbol for symbol in pair_order if symbol in state.coeff)
    extra_unknown = tuple(symbol for symbol in state.unknown if symbol not in pair_order)
    if extra_unknown:
        rows.append((*row_prefix, *("NA" for _symbol in pair_order), "extra"))
        return 1
    if not unknown:
        if context_symbols:
            rows.append((*row_prefix, *("NA" for _symbol in pair_order), "context"))
        next_mapping, result = _finalize_mul_candidate(normalized, context_mapping)
        rows.append((*row_prefix, *("NA" for _symbol in pair_order), result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
        return 1
    if len(unknown) == 1:
        return _append_mul_single_unknown_row(
            normalized,
            context_mapping,
            state,
            unknown[0],
            pair_order,
            row_prefix,
            rows,
            candidates,
            show_context_row=bool(context_symbols),
        )
    if len(unknown) == 2:
        return _append_mul_pair_rows(
            normalized,
            context_mapping,
            state,
            pair_order,
            row_prefix,
            rows,
            candidates,
            show_context_row=bool(context_symbols),
        )
    rows.append((*row_prefix, *("NA" for _symbol in pair_order), "extra"))
    return 1


def _mul_context_entries(
    *,
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping: dict[str, int],
    prefix_symbols: tuple[str, ...],
    context_symbols: tuple[str, ...],
    pair_order: tuple[str, ...],
) -> tuple[tuple[dict[str, int] | None, tuple[str, ...]], ...]:
    """mul の ctx 候補を、pair 側 range/gcd に進めるものだけ生成する。"""

    context_unknown = tuple(symbol for symbol in context_symbols if symbol not in mapping)
    if len(context_symbols) != 2 or len(context_unknown) != 2:
        entries: list[tuple[dict[str, int] | None, tuple[str, ...]]] = []
        for context_values in itertools.permutations(_available_digits(mapping), len(context_unknown)):
            context_mapping = dict(mapping)
            if not _assign_many(context_mapping, context_unknown, context_values):
                continue
            entries.append((context_mapping, ()))
        return tuple(entries)

    fixed, solved = context_symbols
    domains = _linear_domains(context_symbols, mapping)
    used_digits = _used_digit_values(mapping)
    entries = []
    for fixed_value in _domain_values(domains[fixed], used_digits):
        fixed_mapping = dict(mapping)
        fixed_mapping[fixed] = fixed_value
        solved_values: list[int] = []
        rejected_reasons: list[str] = []
        for solved_value in _domain_values(domains[solved], used_digits | {fixed_value}):
            context_mapping = dict(fixed_mapping)
            context_mapping[solved] = solved_value
            status = _mul_context_pair_status(polynomial, symbol_order, context_mapping, pair_order)
            if status == "context":
                solved_values.append(solved_value)
            else:
                rejected_reasons.append(status)
        if solved_values:
            for solved_value in solved_values:
                context_mapping = dict(fixed_mapping)
                context_mapping[solved] = solved_value
                entries.append((context_mapping, ()))
            continue
        reason = "gcd" if "gcd" in rejected_reasons else "range"
        row_prefix = tuple(
            str(fixed_mapping.get(symbol, "NA")) if symbol != solved else "NA"
            for symbol in (*prefix_symbols, *context_symbols)
        )
        entries.append((None, (*row_prefix, *("NA" for _symbol in pair_order), reason)))
    return tuple(entries)


def _mul_context_pair_status(
    polynomial: dict[tuple[str, ...], int],
    symbol_order: tuple[str, ...],
    mapping: dict[str, int],
    pair_order: tuple[str, ...],
) -> str:
    """ctx を代入した後、pair 側へ進めるかを軽く判定する。"""

    state = _polynomial_linear_state(polynomial, mapping, symbol_order)
    if state is None:
        return "quadratic"
    unknown = tuple(symbol for symbol in pair_order if symbol in state.coeff)
    extra_unknown = tuple(symbol for symbol in state.unknown if symbol not in pair_order)
    if extra_unknown:
        return "extra"
    if not unknown:
        return "context"
    if len(unknown) == 1:
        return _mul_single_unknown_status(state, mapping, unknown[0])
    if len(unknown) == 2:
        x, y = pair_order
        kx = state.coeff.get(x, 0)
        ky = state.coeff.get(y, 0)
        if kx == 0 or ky == 0:
            return _mul_single_unknown_status(state, mapping, x if kx != 0 else y)
        domains = _linear_domains(pair_order, mapping)
        pair = _solve_two_var_with_order(kx, x, ky, y, state.target, domains, _used_digit_values(mapping), (x, y))
        if pair.rows:
            return "context"
        return "gcd" if pair.note == "pair_gcd_reject" else "range"
    return "extra"


def _mul_single_unknown_status(state: LinearState, mapping: dict[str, int], symbol: str) -> str:
    """mul ctx 後に unknown が1個だけ残る場合の軽量判定を返す。"""

    divisor = state.coeff[symbol]
    if divisor == 0 or state.target % divisor != 0:
        return "frac"
    value = state.target // divisor
    if value < 0 or value > 9:
        return "range"
    if value in _used_digit_values(mapping):
        return "used"
    return "context"


def _append_mul_single_unknown_row(
    normalized: NormalizedEq,
    mapping: dict[str, int],
    state: LinearState,
    symbol: str,
    pair_order: tuple[str, ...],
    row_prefix: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
    *,
    show_context_row: bool = False,
) -> int:
    """掛け算 split 後に未知 1 個だけ残った場合を exact solve する。"""

    divisor = state.coeff[symbol]
    if divisor == 0 or state.target % divisor != 0:
        rows.append((*row_prefix, *_mul_pair_values(pair_order, {symbol: "NA"}), "frac"))
        return 1
    value = state.target // divisor
    if value < 0 or value > 9:
        rows.append((*row_prefix, *_mul_pair_values(pair_order, {symbol: str(value)}), "range"))
        return 1
    if value in _used_digit_values(mapping):
        rows.append((*row_prefix, *_mul_pair_values(pair_order, {symbol: str(value)}), "used"))
        return 1
    candidate = dict(mapping)
    candidate[symbol] = value
    next_mapping, result = _finalize_mul_candidate(normalized, candidate)
    if show_context_row:
        rows.append((*row_prefix, *_mul_pair_values(pair_order, {symbol: "NA"}), "context"))
    rows.append((*row_prefix, *_mul_pair_values(pair_order, {symbol: str(value)}), result))
    if next_mapping is not None:
        _append_unique_mapping(candidates, next_mapping)
    return 1


def _append_mul_pair_rows(
    normalized: NormalizedEq,
    mapping: dict[str, int],
    state: LinearState,
    pair_order: tuple[str, ...],
    row_prefix: tuple[str, ...],
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
    *,
    show_context_row: bool = False,
) -> int:
    """掛け算 split 後の 2 変数線形式を合同式で処理する。"""

    x, y = pair_order
    kx = state.coeff.get(x, 0)
    ky = state.coeff.get(y, 0)
    if kx == 0 or ky == 0:
        symbol = x if kx != 0 else y
        return _append_mul_single_unknown_row(
            normalized,
            mapping,
            state,
            symbol,
            pair_order,
            row_prefix,
            rows,
            candidates,
            show_context_row=show_context_row,
        )
    domains = _linear_domains(pair_order, mapping)
    pair = _solve_two_var_with_order(kx, x, ky, y, state.target, domains, _used_digit_values(mapping), (x, y))
    if not pair.rows:
        status = "gcd" if pair.note == "pair_gcd_reject" else "range"
        rows.append((*row_prefix, *("NA" for _symbol in pair_order), status))
        return 1
    if show_context_row:
        rows.append((*row_prefix, *("NA" for _symbol in pair_order), "context"))
    trials = 0
    for first_text, second_text, status in pair.rows:
        trials += 1
        pair_values = {pair.first: first_text, pair.second: second_text}
        if status != "pair":
            rows.append((*row_prefix, *_mul_pair_values(pair_order, pair_values), status))
            continue
        candidate = dict(mapping)
        candidate[pair.first] = int(first_text)
        candidate[pair.second] = int(second_text)
        next_mapping, result = _finalize_mul_candidate(normalized, candidate)
        row_mapping = next_mapping if next_mapping is not None else candidate
        row_pair_values = {symbol: str(row_mapping.get(symbol, pair_values.get(symbol, "NA"))) for symbol in pair_order}
        rows.append((*row_prefix, *_mul_pair_values(pair_order, row_pair_values), result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
        if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
            break
    return trials


def _mul_pair_values(pair_order: tuple[str, ...], values: dict[str, str]) -> tuple[str, ...]:
    """pair_order に合わせた表示値を返す。"""

    return tuple(values.get(symbol, "NA") for symbol in pair_order)


def _finalize_mul_candidate(
    normalized: NormalizedEq,
    candidate: dict[str, int],
) -> tuple[dict[str, int] | None, str]:
    """掛け算候補を実際の RHS 照合まで進める。"""

    value_text = _render_arithmetic_value(normalized, candidate)
    next_mapping, result = _match_digits_with_reason(normalized.target, value_text, candidate)
    if result == "match":
        result = "keep"
    return next_mapping, result


def _reduce_linear_budgeted_many(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    *,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
) -> ReduceResult:
    """複数候補 mapping に同じ線形 equation を適用する。"""

    _validate_linear_strategy(linear_strategy)
    coeff = _linear_coefficients(normalized)
    case = _select_linear_reducer_case(normalized, coeff, mapping_candidates)
    if linear_strategy == LINEAR_STRATEGY_EXHAUSTIVE_U4:
        raw_unknowns_by_mapping = _raw_exhaustive_unknowns_by_mapping(normalized, mapping_candidates)
        effective_unknowns_by_mapping = tuple(
            _ordered_linear_unknowns(normalized, _linear_state_for_normalized(normalized, coeff, mapping))
            for mapping in mapping_candidates
        )
        row_unknowns = tuple(
            _linear_state_for_normalized(normalized, coeff, mapping).unknown for mapping in mapping_candidates
        )
        if (
            effective_unknowns_by_mapping
            and all(unknowns == effective_unknowns_by_mapping[0] for unknowns in effective_unknowns_by_mapping)
            and row_unknowns
            and all(unknowns == row_unknowns[0] for unknowns in row_unknowns)
            and 1 <= len(effective_unknowns_by_mapping[0]) <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN
            and all(len(unknowns) <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN for unknowns in raw_unknowns_by_mapping)
        ):
            return _reduce_linear_budgeted_many_exhaustive_upto4(
                normalized,
                coeff,
                mapping_candidates,
                effective_unknowns_by_mapping[0],
            )
    if case == LINEAR_CASE_MANY_M1:
        return _reduce_linear_budgeted_many_m1(normalized, coeff, mapping_candidates)
    if case == LINEAR_CASE_MANY_M2 and (
        pair_result := _reduce_linear_budgeted_many_m2(normalized, coeff, mapping_candidates)
    ):
        return pair_result

    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    local_symbols = _canonical_linear_trace_symbols(normalized, mapping_candidates, prefix_symbols)
    row_symbols = (*prefix_symbols, *local_symbols)
    header = (*row_symbols, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    notes = _linear_many_derivation_notes(normalized, mapping_candidates)
    for mapping in mapping_candidates:
        result = _reduce_linear_budgeted(normalized, mapping, linear_strategy=linear_strategy)
        for row in result.rows:
            rows.append(_canonical_linear_trace_row(normalized, mapping, result.header, row, row_symbols))
        trials += result.trials
        for candidate in result.candidates:
            _append_unique_mapping(candidates, candidate)
            if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
                return _make_reduce_result(candidates, trials, header, rows, notes=notes)
        if trials >= TRIAL_BUDGET_PER_EQUATION:
            return _make_reduce_result(candidates, trials, header, rows, notes=notes)
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _select_linear_reducer_case(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping_candidates: tuple[dict[str, int], ...],
) -> str:
    """add/sub 線形式 reducer の分岐を名前つき case として選ぶ。"""

    if not mapping_candidates:
        return LINEAR_CASE_EMPTY
    if len(mapping_candidates) > 1:
        row_unknowns = tuple(
            _linear_state_for_normalized(normalized, coeff, mapping).unknown for mapping in mapping_candidates
        )
        if (
            row_unknowns
            and all(len(unknowns) == 1 for unknowns in row_unknowns)
            and all(unknowns == row_unknowns[0] for unknowns in row_unknowns)
        ):
            return LINEAR_CASE_MANY_M1
        if (
            row_unknowns
            and all(len(unknowns) == 2 for unknowns in row_unknowns)
            and all(unknowns == row_unknowns[0] for unknowns in row_unknowns)
        ):
            return LINEAR_CASE_MANY_M2
        return LINEAR_CASE_MANY_ROWWISE

    single_cases = {
        0: LINEAR_CASE_SINGLE_M0,
        1: LINEAR_CASE_SINGLE_M1,
        2: LINEAR_CASE_SINGLE_M2,
        3: LINEAR_CASE_SINGLE_M3,
        4: LINEAR_CASE_SINGLE_M4,
        5: LINEAR_CASE_SINGLE_M5,
    }
    m = len(_linear_state_for_normalized(normalized, coeff, mapping_candidates[0]).unknown)
    return single_cases.get(m, LINEAR_CASE_SINGLE_HIGH_M)


def _reduce_linear_budgeted_many_m1(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping_candidates: tuple[dict[str, int], ...],
) -> ReduceResult:
    """半確定 row ごとに unknown=1 になる線形式を exact solve する。"""

    symbol = _linear_state_for_normalized(normalized, coeff, mapping_candidates[0]).unknown[0]
    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    header = (*prefix_symbols, symbol, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    notes = (
        *_linear_many_derivation_notes(normalized, mapping_candidates),
        "",
        f"Use {symbol}:",
        *_many_m1_formula_notes(normalized, coeff, mapping_candidates, symbol),
    )
    for mapping in mapping_candidates:
        state = _linear_state_for_normalized(normalized, coeff, mapping)
        divisor = state.coeff[symbol]
        row_prefix = tuple(str(mapping.get(prefix, "NA")) for prefix in prefix_symbols)
        trials += 1
        if state.target % divisor != 0:
            rows.append((*row_prefix, "NA", "frac"))
            continue
        value = state.target // divisor
        if value < 0 or value > 9:
            rows.append((*row_prefix, str(value), "range"))
            continue
        if value in _used_digit_values(mapping):
            rows.append((*row_prefix, str(value), "used"))
            continue
        candidate = dict(mapping)
        candidate[symbol] = value
        next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
        rows.append((*row_prefix, str(value), result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
            if _linear_plan_done(candidates, trials):
                return _make_reduce_result(candidates, trials, header, rows, notes=notes)
        if _linear_plan_done(candidates, trials):
            return _make_reduce_result(candidates, trials, header, rows, notes=notes)
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _many_m1_formula_notes(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping_candidates: tuple[dict[str, int], ...],
    symbol: str,
) -> tuple[str, ...]:
    """半確定 row の m=1 exact solve を式として表示する。"""

    common_mapping = _common_fixed_mapping(mapping_candidates)
    state = _linear_state_for_normalized(normalized, coeff, common_mapping)
    prefix_items = tuple(
        (prefix, state.coeff[prefix])
        for prefix in _varying_mapping_symbols(mapping_candidates)
        if prefix in state.coeff
    )
    numerator = _expr_from_terms(tuple((prefix, -coefficient) for prefix, coefficient in prefix_items), state.target)
    divisor = state.coeff[symbol]
    if divisor == 1:
        return (f"{symbol}={numerator}",)
    return (f"{symbol}={_parenthesize_expr(numerator)}{TRACE_DIV}{divisor}",)


def _reduce_linear_budgeted_many_m2(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping_candidates: tuple[dict[str, int], ...],
) -> ReduceResult | None:
    """半確定 row ごとに unknown=2 になる線形式を、prefix 列つきで reduce する。"""

    row_unknowns = tuple(
        _linear_state_for_normalized(normalized, coeff, mapping).unknown for mapping in mapping_candidates
    )
    if not row_unknowns or any(len(unknowns) != 2 for unknowns in row_unknowns):
        return None
    if any(unknowns != row_unknowns[0] for unknowns in row_unknowns):
        return None

    first, second = _trace_pair_order_for_m2(row_unknowns[0], coeff)
    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    header = (*prefix_symbols, first, second, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    notes = (
        *_linear_many_derivation_notes(normalized, mapping_candidates),
        "",
        *_many_m2_formula_notes(normalized, coeff, mapping_candidates, prefix_symbols, first, second),
    )
    for mapping in mapping_candidates:
        state = _linear_state_for_normalized(normalized, coeff, mapping)
        row_prefix = tuple(str(mapping.get(symbol, "NA")) for symbol in prefix_symbols)
        visible_rows = _visible_two_var_rows(
            first=first,
            first_coeff=state.coeff[first],
            second=second,
            second_coeff=state.coeff[second],
            target=state.target,
            used=_used_digit_values(mapping),
        )
        for first_text, second_text, status in visible_rows:
            trials += 1
            if status != "pair":
                rows.append((*row_prefix, first_text, second_text, status))
                continue
            candidate = dict(mapping)
            candidate[first] = int(first_text)
            candidate[second] = int(second_text)
            next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
            rows.append((*row_prefix, first_text, second_text, result))
            if next_mapping is not None:
                _append_unique_mapping(candidates, next_mapping)
                if _linear_plan_done(candidates, trials):
                    return _make_reduce_result(candidates, trials, header, rows, notes=notes)
        if _linear_plan_done(candidates, trials):
            return _make_reduce_result(candidates, trials, header, rows, notes=notes)
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _trace_pair_order_for_m2(unknowns: tuple[str, str], coeff: dict[str, int]) -> tuple[str, str]:
    """trace で先に見る変数と exact solve する変数を決める。"""

    x, y = unknowns
    if abs(coeff[y]) == 1:
        return x, y
    if abs(coeff[x]) == 1:
        return y, x
    return x, y


def _many_m2_formula_notes(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping_candidates: tuple[dict[str, int], ...],
    prefix_symbols: tuple[str, ...],
    first: str,
    second: str,
) -> tuple[str, ...]:
    """半確定 row の m=2 scan と計算式を trace 用に返す。"""

    common_mapping = _common_fixed_mapping(mapping_candidates)
    return _linear_m2_scan_formula_notes(normalized, coeff, common_mapping, prefix_symbols, first, second)


def _linear_m2_scan_formula_notes(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    common_mapping: dict[str, int],
    prefix_symbols: tuple[str, ...],
    first: str,
    second: str,
) -> tuple[str, ...]:
    """m=2 reducer の scan 方向と、相手 digit の計算式を返す。"""

    include_offset = _rule_supports_offset(normalized.rule_name)
    display_mapping = _mapping_without_offset(normalized, common_mapping)
    state = (
        _linear_state(coeff, display_mapping)
        if include_offset
        else _linear_state_for_normalized(normalized, coeff, common_mapping)
    )
    context_items: list[tuple[str, int]] = []
    for symbol in prefix_symbols:
        if _is_offset_key(symbol) or symbol in {first, second}:
            continue
        coefficient = state.coeff.get(symbol)
        if coefficient:
            context_items.append((symbol, coefficient))
    if include_offset:
        context_items.append((_offset_key(normalized.eq.op), 1))
    rhs_expr = _expr_from_terms(tuple((symbol, -coefficient) for symbol, coefficient in context_items), state.target)
    first_coeff = state.coeff[first]
    second_coeff = state.coeff[second]
    numerator = _subtract_expr(rhs_expr, _term_expr_for_formula(first_coeff, first))
    if second_coeff == 1:
        second_expr = numerator
    else:
        second_expr = f"{_parenthesize_expr(numerator)}{TRACE_DIV}{second_coeff}"
    return (
        f"Scan {first}; compute {second}.",
        f"{_terms_expr(((first, first_coeff), (second, second_coeff)))}={rhs_expr}",
        f"{second}={second_expr}",
    )


def _visible_two_var_rows(
    *,
    first: str,
    first_coeff: int,
    second: str,
    second_coeff: int,
    target: int,
    used: set[int],
) -> tuple[tuple[str, str, str], ...]:
    """m=2 の visible rows を、使用済み digit で落ちる行も含めて返す。"""

    common = gcd(abs(first_coeff), abs(second_coeff))
    if target % common != 0:
        return (("NA", "NA", "frac"),)
    first_coeff //= common
    second_coeff //= common
    target //= common
    rows: list[tuple[str, str, str]] = []
    for first_value in DIGIT_ORDER_DESC:
        numerator = target - first_coeff * first_value
        if numerator % second_coeff != 0:
            rows.append((str(first_value), "NA", "frac"))
            continue
        second_value = numerator // second_coeff
        if second_value < 0 or second_value > 9:
            rows.append((str(first_value), str(second_value), "range"))
            continue
        if first_value in used or second_value in used or second_value == first_value:
            rows.append((str(first_value), str(second_value), "used"))
        else:
            rows.append((str(first_value), str(second_value), "pair"))
    return tuple(rows)


def _linear_many_derivation_notes(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> tuple[str, ...]:
    """複数候補 mapping に共通する既知 digit だけを使って線形式を trace に出す。"""

    common_mapping = _common_fixed_mapping(mapping_candidates)
    coeff = _linear_coefficients(normalized)
    state = _linear_state_for_normalized(normalized, coeff, common_mapping)
    display_mapping = _mapping_without_offset(normalized, common_mapping)
    include_offset = _rule_supports_offset(normalized.rule_name)
    display_state = _linear_state(coeff, display_mapping) if include_offset else state
    notes: list[str] = [
        f"expr={normalized.text}",
        f"expr={_linear_substitution_equation(normalized, display_mapping, include_offset=include_offset)}",
        f"expr={_linear_state_equation(display_state, include_offset=include_offset)}",
    ]
    common = _state_gcd(state.coeff.values(), state.target)
    if state.coeff and not include_offset and common > 1 and state.target % common == 0:
        divided = LinearState(
            coeff={symbol: coefficient // common for symbol, coefficient in state.coeff.items()},
            target=state.target // common,
            unknown=state.unknown,
        )
        notes.append(f"expr={_linear_state_equation(divided)}")
    return tuple(notes)


def _common_fixed_mapping(mapping_candidates: tuple[dict[str, int], ...]) -> dict[str, int]:
    """全候補で同じ値を持つ digit 割当だけを返す。"""

    if not mapping_candidates:
        return {}
    symbols = sorted({symbol for mapping in mapping_candidates for symbol in mapping}, key=_full_row_symbol_sort_key)
    common: dict[str, int] = {}
    for symbol in symbols:
        values = {mapping.get(symbol) for mapping in mapping_candidates}
        if len(values) == 1:
            value = next(iter(values))
            if value is not None:
                common[symbol] = value
    return common


def _canonical_linear_trace_symbols(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
    prefix_symbols: tuple[str, ...],
) -> tuple[str, ...]:
    """複数 mapping の線形 trace に出す local symbol を固定順で返す。"""

    common_symbols = (
        set.intersection(*(set(mapping) for mapping in mapping_candidates)) if mapping_candidates else set()
    )
    expression_symbols = _unique_non_digit_symbols([*normalized.left, *normalized.right, *normalized.target])
    return tuple(
        sorted(symbol for symbol in expression_symbols if symbol not in common_symbols and symbol not in prefix_symbols)
    )


def _canonical_linear_trace_row(
    normalized: NormalizedEq,
    base_mapping: dict[str, int],
    source_header: tuple[str, ...],
    source_row: tuple[str, ...],
    row_symbols: tuple[str, ...],
) -> tuple[str, ...]:
    """内部 reducer の行を canonical trace row に変換する。"""

    display_values: dict[str, int] = dict(base_mapping)
    assigned_values: list[int] = []
    for symbol, value_text in zip(source_header[:-1], source_row[:-1], strict=False):
        if value_text == "NA":
            continue
        try:
            value = int(value_text)
        except ValueError:
            continue
        display_values[symbol] = value
        assigned_values.append(value)
    result = source_row[-1] if source_row else "mismatch"
    if result == "used" and any(value < 0 or value > 9 for value in assigned_values):
        result = "range"
    values = tuple(str(display_values.get(symbol, "NA")) for symbol in row_symbols)
    return (*values, result)


def _trace_digits(text: str, display_values: dict[str, int]) -> str | None:
    """trace 表示用に 0..9 の digit 列だけを返す。"""

    digits: list[str] = []
    for symbol in text:
        if symbol.isdigit():
            digits.append(symbol)
            continue
        value = display_values.get(symbol)
        if value is None or value < 0 or value > 9:
            return None
        digits.append(str(value))
    return "".join(digits)


def _reduce_linear_budgeted(
    normalized: NormalizedEq,
    mappings: dict[str, int] | tuple[dict[str, int], ...],
    *,
    linear_strategy: str = LINEAR_STRATEGY_BUDGETED,
) -> ReduceResult:
    """足し算・引き算 equation を未知数の個数に応じて reduce する。"""

    _validate_linear_strategy(linear_strategy)
    mapping_candidates = _as_mapping_tuple(mappings)
    if not mapping_candidates:
        return ReduceResult(mapping=None, trials=0, header=(), rows=())
    coeff = _linear_coefficients(normalized)
    case = _select_linear_reducer_case(normalized, coeff, mapping_candidates)
    if len(mapping_candidates) > 1:
        return _reduce_linear_budgeted_many(normalized, mapping_candidates, linear_strategy=linear_strategy)
    mapping = mapping_candidates[0]
    state = _linear_state_for_normalized(normalized, coeff, mapping)
    effective_unknowns = _ordered_linear_unknowns(normalized, state)
    if (
        linear_strategy == LINEAR_STRATEGY_EXHAUSTIVE_U4
        and 1 <= len(effective_unknowns) <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN
        and len(_raw_exhaustive_unknowns_by_mapping(normalized, (mapping,))[0]) <= EXHAUSTIVE_LINEAR_MAX_UNKNOWN
    ):
        return _reduce_linear_exhaustive_upto4(normalized, coeff, mapping, state, effective_unknowns)
    if case == LINEAR_CASE_SINGLE_M0:
        return _reduce_linear_without_unknowns(
            normalized,
            coeff,
            mapping,
        )
    if case == LINEAR_CASE_SINGLE_M1:
        return _reduce_linear_m1(normalized, coeff, mapping, state)
    if case == LINEAR_CASE_SINGLE_M2:
        return _reduce_linear_m2(normalized, coeff, mapping, state)
    if case == LINEAR_CASE_SINGLE_M3:
        return _reduce_linear_m3(normalized, coeff, mapping, state)
    if case == LINEAR_CASE_SINGLE_M4:
        return _reduce_linear_m4(normalized, coeff, mapping, state)
    if case == LINEAR_CASE_SINGLE_M5:
        return _reduce_linear_m5(normalized, coeff, mapping, state)

    solved_symbol = state.unknown[0]
    rest_symbols = list(state.unknown[1:])
    return _reduce_linear_with_unknowns(
        normalized=normalized,
        coeff=coeff,
        mapping=mapping,
        const=-state.target,
        solved_symbol=solved_symbol,
        rest_symbols=rest_symbols,
    )


def _reduce_linear_budgeted_many_exhaustive_upto4(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping_candidates: tuple[dict[str, int], ...],
    full_unknowns: tuple[str, ...],
) -> ReduceResult:
    """複数候補 mapping に unknown<=4 の全列挙 reducer を適用する。"""

    prefix_symbols = _varying_mapping_symbols(mapping_candidates)
    reference_state = _linear_state_for_normalized(normalized, coeff, mapping_candidates[0])
    formula_state = _linear_state_for_normalized(normalized, coeff, _common_fixed_mapping(mapping_candidates))
    solved_symbol = _select_exhaustive_solved_symbol(
        reference_state,
        full_unknowns,
        preserve_assignment_order=len(full_unknowns) <= EXHAUSTIVE_ASSIGNMENT_MAX_UNKNOWN,
    )
    rest_symbols = tuple(symbol for symbol in full_unknowns if symbol != solved_symbol)
    display_symbols = _exhaustive_display_symbols(full_unknowns, solved_symbol)
    local_header = _compact_symbol_header(display_symbols)
    header = (*prefix_symbols, local_header, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    truncated = False
    notes = (
        *_linear_many_derivation_notes(normalized, mapping_candidates),
        "",
        f"fix {_compact_symbol_header(rest_symbols) if rest_symbols else '-'}, solve {solved_symbol}",
        *_exhaustive_solve_formula_notes(
            _formula_state_with_variable_offset(normalized, formula_state, prefix_symbols),
            solved_symbol,
            tuple(symbol for symbol in (*prefix_symbols, *rest_symbols) if symbol != solved_symbol),
        ),
    )
    for mapping in mapping_candidates:
        state = _linear_state_for_normalized(normalized, coeff, mapping)
        row_prefix = tuple(str(mapping.get(prefix, "NA")) for prefix in prefix_symbols)
        mapping_rows, mapping_candidates_out, mapping_trials, mapping_truncated = _exhaustive_linear_rows_for_mapping(
            normalized=normalized,
            coeff=coeff,
            mapping=mapping,
            state=state,
            display_symbols=display_symbols,
            solved_symbol=solved_symbol,
        )
        rows.extend((*row_prefix, row_text, status) for row_text, status in mapping_rows)
        trials += mapping_trials
        truncated = truncated or mapping_truncated
        for candidate in mapping_candidates_out:
            _append_unique_mapping(candidates, candidate)
    return _make_reduce_result(candidates, trials, header, rows, notes=notes, truncated=truncated, full_rows=True)


def _formula_state_with_variable_offset(
    normalized: NormalizedEq,
    state: LinearState,
    prefix_symbols: tuple[str, ...],
) -> LinearState:
    """offset が候補ごとに変わる場合は solve 式の変数として残す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return state
    key = _offset_key(normalized.eq.op)
    if key not in prefix_symbols or key in state.coeff:
        return state
    return LinearState(
        coeff={**state.coeff, key: 1},
        target=state.target,
        unknown=(*state.unknown, key),
    )


def _reduce_linear_exhaustive_upto4(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    full_unknowns: tuple[str, ...],
) -> ReduceResult:
    """unknown<=4 の線形式を、1 変数 solve と残り全列挙で reduce する。"""

    solved_symbol = _select_exhaustive_solved_symbol(
        state,
        full_unknowns,
        preserve_assignment_order=len(full_unknowns) <= EXHAUSTIVE_ASSIGNMENT_MAX_UNKNOWN,
    )
    rest_symbols = tuple(symbol for symbol in full_unknowns if symbol != solved_symbol)
    display_symbols = _exhaustive_display_symbols(full_unknowns, solved_symbol)
    rows, candidates, trials, truncated = _exhaustive_linear_rows_for_mapping(
        normalized=normalized,
        coeff=coeff,
        mapping=mapping,
        state=state,
        display_symbols=display_symbols,
        solved_symbol=solved_symbol,
    )
    notes = (
        *_linear_derivation_notes(normalized, mapping, state),
        "",
        f"fix {_compact_symbol_header(rest_symbols) if rest_symbols else '-'}, solve {solved_symbol}",
        *_exhaustive_solve_formula_notes(state, solved_symbol, rest_symbols),
    )
    return _make_reduce_result(
        candidates,
        trials,
        (_compact_symbol_header(display_symbols), "result"),
        rows,
        notes=notes,
        truncated=truncated,
        full_rows=True,
    )


def _exhaustive_display_symbols(unknowns: tuple[str, ...], solved_symbol: str) -> tuple[str, ...]:
    """full-row 表では solve 対象を result の直前に置く。"""

    return (
        *sorted((symbol for symbol in unknowns if symbol != solved_symbol), key=_full_row_symbol_sort_key),
        solved_symbol,
    )


def _full_row_symbol_sort_key(symbol: str) -> tuple[int, str]:
    """full-row 表の symbol を、offset 表示に近い順で安定化する。"""

    if _is_offset_key(symbol):
        offset_operator = symbol.removeprefix(OFFSET_KEY_PREFIX)
        offset_order = {"+": "u", "*": "v"}.get(offset_operator, offset_operator)
        return (0, offset_order)
    if symbol == "u":
        return (1, symbol)
    if symbol == "v":
        return (2, symbol)
    return (3, symbol)


def _exhaustive_linear_rows_for_mapping(
    *,
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    display_symbols: tuple[str, ...],
    solved_symbol: str,
) -> tuple[list[tuple[str, str]], list[dict[str, int]], int, bool]:
    """1 mapping 分の full-scan row と候補を返す。"""

    rest_symbols = tuple(symbol for symbol in display_symbols if symbol != solved_symbol)
    rows: list[tuple[str, str]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for rest_values in itertools.permutations(_available_digits_for_full_rows(mapping), len(rest_symbols)):
        candidate = dict(mapping)
        if not _assign_many(candidate, list(rest_symbols), rest_values):
            continue
        trials += 1
        solved_text, status, next_mapping = _solve_exhaustive_linear_row(
            normalized=normalized,
            coeff=coeff,
            state=state,
            candidate=candidate,
            solved_symbol=solved_symbol,
        )
        rows.append((_exhaustive_row_text(candidate, display_symbols, solved_symbol, solved_text), status))
        if next_mapping is None:
            continue
        _append_unique_mapping(candidates, next_mapping)
    return rows, candidates, trials, False


def _solve_exhaustive_linear_row(
    *,
    normalized: NormalizedEq,
    coeff: dict[str, int],
    state: LinearState,
    candidate: dict[str, int],
    solved_symbol: str,
) -> tuple[str, str, dict[str, int] | None]:
    """full-scan row 1 件の solve 結果を返す。"""

    divisor = state.coeff[solved_symbol]
    rest_total = sum(
        coefficient * candidate[symbol]
        for symbol, coefficient in state.coeff.items()
        if symbol != solved_symbol and symbol in candidate
    )
    numerator = state.target - rest_total
    if numerator % divisor != 0:
        return "N", FULL_ROW_STATUS_FRAC, None
    solved_value = numerator // divisor
    if solved_value < 0 or solved_value > 9:
        return "N", FULL_ROW_STATUS_RANGE, None
    if solved_value in _used_digit_values(candidate):
        return str(solved_value), FULL_ROW_STATUS_USED, None
    rule_candidate = dict(candidate)
    rule_candidate[solved_symbol] = solved_value
    next_mapping, _result = _finalize_linear_candidate(normalized, coeff, rule_candidate)
    if next_mapping is None:
        return str(solved_value), FULL_ROW_STATUS_MISMATCH, None
    return str(solved_value), FULL_ROW_STATUS_KEEP, next_mapping


def _exhaustive_row_text(
    mapping: dict[str, int],
    display_symbols: tuple[str, ...],
    solved_symbol: str,
    solved_text: str,
) -> str:
    """full-scan table の compact row 文字列を返す。"""

    values: list[str] = []
    for symbol in display_symbols:
        if symbol == solved_symbol:
            values.append(solved_text)
        else:
            values.append(str(mapping.get(symbol, "N")))
    return "".join(values)


def _ordered_linear_unknowns(normalized: NormalizedEq, state: LinearState) -> tuple[str, ...]:
    """式に出る順序で線形式の未知 symbol を返す。"""

    unknown_set = set(state.unknown)
    return tuple(
        symbol
        for symbol in _unique_non_digit_symbols([*normalized.left, *normalized.right, *normalized.target])
        if symbol in unknown_set
    )


def _select_exhaustive_solved_symbol(
    state: LinearState,
    unknowns: tuple[str, ...],
    *,
    preserve_assignment_order: bool = False,
) -> str:
    """full-scan で exact solve する変数を選ぶ。"""

    solvable_unknowns = tuple(symbol for symbol in unknowns if symbol in state.coeff)
    if preserve_assignment_order:
        return solvable_unknowns[-1]
    order = {symbol: index for index, symbol in enumerate(unknowns)}
    return min(
        solvable_unknowns,
        key=lambda symbol: (
            abs(state.coeff[symbol]) != 1,
            abs(state.coeff[symbol]),
            order[symbol],
        ),
    )


def _exhaustive_solve_formula_notes(
    state: LinearState,
    solved_symbol: str,
    rest_symbols: tuple[str, ...],
) -> tuple[str, ...]:
    """full-scan row の solve 式を trace note として返す。"""

    divisor = state.coeff[solved_symbol]
    effective_rest_symbols = tuple(symbol for symbol in rest_symbols if symbol in state.coeff)
    numerator = _expr_from_terms(
        tuple((symbol, -state.coeff[symbol]) for symbol in effective_rest_symbols),
        state.target,
    )
    if divisor == 1:
        return (f"{solved_symbol}={numerator}",)
    return (f"{solved_symbol}={_parenthesize_expr(numerator)}{TRACE_DIV}{divisor}",)


def _compact_symbol_header(symbols: tuple[str, ...]) -> str:
    """複数の 1 文字 symbol を 1 header にまとめる。"""

    return "".join(_display_symbol(symbol) for symbol in symbols)


def _linear_state_for_normalized(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
) -> LinearState:
    """normalized equation の offset を反映して線形式 state を作る。"""

    return _linear_state(coeff, mapping, offset=_offset_for_mapping(normalized, mapping))


def _linear_state(coeff: dict[str, int], mapping: dict[str, int], *, offset: int = 0) -> LinearState:
    """既知 digit を代入し、未知変数だけの線形式へ正規化する。"""

    reduced: dict[str, int] = {}
    target = -offset
    for symbol, coefficient in coeff.items():
        if symbol in mapping:
            target -= coefficient * mapping[symbol]
        elif symbol.isdigit():
            target -= coefficient * int(symbol)
        else:
            reduced[symbol] = reduced.get(symbol, 0) + coefficient
    reduced = {symbol: coefficient for symbol, coefficient in reduced.items() if coefficient != 0}
    unknown = tuple(sorted(reduced, key=lambda symbol: (-abs(reduced[symbol]), symbol)))
    return LinearState(coeff=reduced, target=target, unknown=unknown)


def _state_gcd(coefficients: Iterable[int], target: int) -> int:
    """線形式全体で割れる最大公約数を返す。"""

    value = abs(target)
    for coefficient in coefficients:
        value = gcd(value, abs(coefficient))
    return value


def _reduce_linear_m1(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
) -> ReduceResult:
    """m=1 の線形式を割り算だけで reduce する。"""

    symbol = state.unknown[0]
    divisor = state.coeff[symbol]
    header = (symbol, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    notes = (
        "m=1 algebra",
        f"expr={normalized.text}",
        f"expr={_linear_substitution_equation(normalized, _mapping_without_offset(normalized, mapping), include_offset=_rule_supports_offset(normalized.rule_name))}",
        f"expr={_linear_m1_equation(normalized, coeff, mapping, symbol, divisor, state.target)}",
    )
    if state.target % divisor != 0:
        return _make_reduce_result(candidates, 1, header, [("NA", "frac")], notes=notes)
    value = state.target // divisor
    if value < 0 or value > 9:
        return _make_reduce_result(candidates, 1, header, [(str(value), "range")], notes=notes)
    if value in _used_digit_values(mapping):
        return _make_reduce_result(candidates, 1, header, [(str(value), "used")], notes=notes)
    candidate = dict(mapping)
    candidate[symbol] = value
    next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
    rows.append((str(value), result))
    if next_mapping is not None:
        _append_unique_mapping(candidates, next_mapping)
    return _make_reduce_result(candidates, 1, header, rows, notes=notes)


def _linear_substitution_equation(
    normalized: NormalizedEq,
    mapping: dict[str, int],
    *,
    include_offset: bool = False,
) -> str:
    """既知 digit を代入した 2 桁 operand の式を trace 用に返す。"""

    left = _linear_operand_expr(normalized.left, mapping)
    right = _linear_operand_expr(normalized.right, mapping)
    target = _linear_target_expr(normalized.target, mapping)
    offset = "+o" if include_offset and _rule_supports_offset(normalized.rule_name) else ""
    return f"{left}{normalized.op}{right}{offset}={target}"


def _linear_m1_equation(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    symbol: str,
    divisor: int,
    target: int,
) -> str:
    """m=1 の整理式を offset 有無に合わせて返す。"""

    if not _rule_supports_offset(normalized.rule_name):
        return _linear_single_unknown_equation(symbol, divisor, target)
    display_mapping = _mapping_without_offset(normalized, mapping)
    generic_state = _linear_state(coeff, display_mapping)
    return _linear_state_equation(generic_state, include_offset=True)


def _linear_operand_expr(text: str, mapping: dict[str, int]) -> str:
    """2 桁 operand を 10a+b の形で表示する。"""

    if (value := _number_value(text, mapping)) is not None:
        return str(value)
    terms: list[str] = []
    for index, symbol in enumerate(text):
        coefficient = 10 if index == 0 and len(text) == 2 else 1
        terms.append(_linear_term_expr(coefficient, symbol, mapping))
    expression = "+".join(terms)
    return f"{TRACE_OPEN_PAREN}{expression}{TRACE_CLOSE_PAREN}" if "+" in expression else expression


def _linear_target_expr(text: str, mapping: dict[str, int]) -> str:
    """target 側を既知 digit なら数値、未知を含むなら桁式で表示する。"""

    if (value := _number_value(text, mapping)) is not None:
        return str(value)
    terms: list[str] = []
    length = len(text)
    for index, symbol in enumerate(text):
        coefficient = 10 ** (length - index - 1)
        terms.append(_linear_term_expr(coefficient, symbol, mapping))
    return "+".join(terms)


def _linear_term_expr(coefficient: int, symbol: str, mapping: dict[str, int]) -> str:
    """1 桁ぶんの項を trace 用に返す。"""

    if symbol.isdigit():
        return str(coefficient * int(symbol))
    if symbol in mapping:
        return str(coefficient * mapping[symbol])
    if coefficient == 1:
        return symbol
    return f"{coefficient}{symbol}"


def _linear_single_unknown_equation(symbol: str, coefficient: int, target: int) -> str:
    """未知 1 個に整理した線形式を trace 用に返す。"""

    left = symbol if coefficient == 1 else f"{coefficient}{symbol}"
    return f"{left}={target}"


def _reduce_linear_m2(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
) -> ReduceResult:
    """m=2 の線形式を片方 scan、片方 exact solve で reduce する。"""

    first, second = _trace_pair_order_for_m2(state.unknown, state.coeff)
    header = (first, second, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    visible_rows = _visible_two_var_rows(
        first=first,
        first_coeff=state.coeff[first],
        second=second,
        second_coeff=state.coeff[second],
        target=state.target,
        used=_used_digit_values(mapping),
    )
    for first_text, second_text, status in visible_rows:
        trials += 1
        if status != "pair":
            rows.append((first_text, second_text, status))
            continue
        candidate = dict(mapping)
        candidate[first] = int(first_text)
        candidate[second] = int(second_text)
        next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
        rows.append((first_text, second_text, result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
            if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
                break
    notes = (
        *_linear_derivation_notes(normalized, mapping, state),
        "",
        *_linear_m2_scan_formula_notes(normalized, coeff, mapping, (), first, second),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _reduce_linear_m3(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
) -> ReduceResult:
    """m=3 の線形式を context 1 変数と m=2 合同式へ分けて reduce する。"""

    if not _gcd_divides(state.coeff.values(), state.target):
        return _make_reduce_result([], 0, ("result",), [("gcd",)], notes=("m=3 gcd_reject",))
    domains = _linear_domains(state.unknown, mapping)
    items = [(symbol, state.coeff[symbol]) for symbol in state.unknown]
    scores = tuple(_m3_split_score(items, domains, mapping, context_index) for context_index in range(3))
    if not scores:
        return _make_reduce_result([], 0, ("result",), [("no_plan",)], notes=("m=3 no_plan",))
    selected = min(scores, key=lambda score: (score.score, _split_context_label(score)))
    context_index = next(
        index for index, (symbol, _coefficient) in enumerate(items) if symbol == selected.context_symbols[0]
    )
    return _reduce_linear_m3_plan(
        normalized,
        coeff,
        mapping,
        state,
        domains,
        items,
        context_index,
        scores,
        selected,
    )


def _reduce_linear_m3_plan(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    items: list[tuple[str, int]],
    context_index: int,
    scores: tuple[SplitScore, ...],
    selected_score: SplitScore,
) -> ReduceResult:
    """m=3 の context 1 本を評価する。"""

    context, context_coeff = items[context_index]
    (x, kx), (y, ky) = [item for index, item in enumerate(items) if index != context_index]
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    pair_order: tuple[str, str] | None = None
    for context_value in _domain_values(domains[context], _used_digit_values(mapping)):
        prepared = _prepare_m3_context(state, domains, mapping, context_coeff, context_value, x, kx, y, ky)
        if prepared is None:
            continue
        target, used_context = prepared
        rows.append((str(context_value), "NA", "NA", "context"))
        trials += 1
        if pair_order is None:
            pair = _solve_two_var(kx, x, ky, y, target, domains, used_context)
            pair_order = (pair.first, pair.second)
        else:
            pair = _solve_two_var_with_order(kx, x, ky, y, target, domains, used_context, pair_order)
        added_trials = _append_m3_pair_rows(
            normalized,
            coeff,
            mapping,
            context,
            context_value,
            pair,
            rows,
            candidates,
        )
        trials += added_trials
        if _linear_plan_done(candidates, trials):
            break
    if pair_order is None:
        pair_order = (x, y)
    header = (context, pair_order[0], pair_order[1], "result")
    notes = (
        *_linear_derivation_notes(normalized, mapping, state),
        "split score",
        *_format_split_score_notes(scores),
        f"Choose ctx {_split_context_label(selected_score)}.",
        f"ctx={_terms_expr(_display_items_for_expr(_context_items_for_notes(normalized, selected_score)))}",
        f"pair={_terms_expr(_display_items_for_expr(selected_score.solve_items))}",
        f"ctx+pair={state.target}",
        *_selected_split_range_notes(selected_score, domains, mapping, state),
        *_selected_split_congruence_notes(normalized, selected_score, state),
        "context candidates",
        *_selected_pair_trace_notes(normalized, selected_score, pair_order, state),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _m3_split_score(
    items: list[tuple[str, int]],
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    context_index: int,
) -> SplitScore:
    """m=3 の context 1 変数 split score を計算する。"""

    context_item = items[context_index]
    solve_items = tuple(item for index, item in enumerate(items) if index != context_index)
    context_items = (context_item,)
    solve_gcd = _items_gcd(solve_items)
    q = gcd(solve_gcd, abs(context_item[1]))
    eff = max(1, solve_gcd // q)
    used = _used_digit_values(mapping)
    context_span = _items_span(context_items, domains, used)
    solve_span = _items_span(solve_items, domains, used)
    base = len(_domain_values(domains[context_item[0]], used))
    score = _split_score(base, solve_span, context_span, eff)
    return SplitScore(
        solve_symbols=tuple(symbol for symbol, _coefficient in solve_items),
        context_symbols=(context_item[0],),
        solve_items=solve_items,
        context_items=context_items,
        solve_gcd=solve_gcd,
        q=q,
        eff=eff,
        context_span=context_span,
        solve_span=solve_span,
        base=base,
        score=score,
    )


def _linear_state_equation(state: LinearState, *, include_offset: bool = False) -> str:
    """線形式 state を trace 用の Σcoeff=target 表現にする。"""

    symbols = state.unknown
    if max((abs(coefficient) for coefficient in state.coeff.values()), default=0) < 100:
        positives = sorted(
            (symbol for symbol in state.unknown if state.coeff[symbol] > 0),
            key=lambda symbol: (-abs(state.coeff[symbol]), symbol),
        )
        negatives = sorted(
            (symbol for symbol in state.unknown if state.coeff[symbol] < 0),
            key=lambda symbol: (-abs(state.coeff[symbol]), symbol),
        )
        symbols = tuple([*positives, *negatives])
    items = tuple((symbol, state.coeff[symbol]) for symbol in symbols)
    if include_offset:
        items = (*items, ("o", 1))
    return f"{_terms_expr(items)}={state.target}"


def _linear_derivation_notes(
    normalized: NormalizedEq,
    mapping: dict[str, int],
    state: LinearState,
) -> tuple[str, ...]:
    """線形式 reducer の導出を rule view -> 桁展開 -> 整理後で返す。"""

    include_offset = _rule_supports_offset(normalized.rule_name)
    display_mapping = _mapping_without_offset(normalized, mapping)
    display_state = _linear_state(_linear_coefficients(normalized), display_mapping) if include_offset else state
    expanded = _linear_substitution_equation(normalized, {}, include_offset=include_offset)
    substituted = _linear_substitution_equation(normalized, display_mapping, include_offset=include_offset)
    notes = [f"expr={normalized.text}"]
    if display_mapping and substituted != expanded:
        notes.append(f"expr={substituted}")
    else:
        notes.append(f"expr={expanded}")
    notes.append(f"expr={_linear_state_equation(display_state, include_offset=include_offset)}")
    common = _state_gcd(state.coeff.values(), state.target)
    if state.coeff and not include_offset and common > 1 and state.target % common == 0:
        divided = LinearState(
            coeff={symbol: coefficient // common for symbol, coefficient in state.coeff.items()},
            target=state.target // common,
            unknown=state.unknown,
        )
        notes.append(f"expr={_linear_state_equation(divided)}")
    return tuple(notes)


def _format_split_score_notes(scores: tuple[SplitScore, ...]) -> tuple[str, ...]:
    """split score の計算過程を trace notes にする。"""

    if not scores:
        return ()
    base = scores[0].base
    notes = [
        (
            f"s=ceil{TRACE_OPEN_PAREN}{base}*cap{TRACE_OPEN_PAREN}"
            f"{TRACE_OPEN_PAREN}pair_span+1{TRACE_CLOSE_PAREN}{TRACE_DIV}"
            f"{TRACE_OPEN_PAREN}ctx_span+1{TRACE_CLOSE_PAREN}{TRACE_CLOSE_PAREN}"
            f"{TRACE_DIV}eff{TRACE_CLOSE_PAREN}"
        ),
        "ctx eff ctx_span pair_span s",
    ]
    for score in sorted(scores, key=_split_context_label):
        notes.append(f"{_split_context_label(score)} {score.eff} {score.context_span} {score.solve_span} {score.score}")
    return tuple(notes)


def _split_context_label(score: SplitScore) -> str:
    """split score の context symbol を短い label にする。"""

    if len(score.context_symbols) <= 2:
        return "".join(sorted(score.context_symbols))
    return "".join(score.context_symbols)


def _context_items_for_notes(normalized: NormalizedEq, score: SplitScore) -> tuple[tuple[str, int], ...]:
    """trace 用の ctx 項に offset を追加する。"""

    if not _rule_supports_offset(normalized.rule_name):
        return score.context_items
    return (*score.context_items, ("o", 1))


def _items_range(
    items: tuple[tuple[str, int], ...],
    domains: dict[str, tuple[int, ...]],
    used: set[int],
) -> tuple[int, int]:
    """係数つき digit 式の粗い最小値と最大値を返す。"""

    lo = 0
    hi = 0
    for symbol, coefficient in items:
        values = _domain_values(domains[symbol], used)
        if not values:
            continue
        term_lo, term_hi = _term_range(coefficient, values)
        lo += term_lo
        hi += term_hi
    return lo, hi


def _selected_split_range_notes(
    score: SplitScore,
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    state: LinearState,
) -> tuple[str, ...]:
    """選ばれた split の pair range と、それに対応する ctx range を返す。"""

    used = _used_digit_values(mapping)
    b_min, b_max = _items_range(score.solve_items, domains, used)
    a_min = state.target - b_max
    a_max = state.target - b_min
    b_expr = _terms_expr(_display_items_for_expr(score.solve_items))
    return (
        "pair range:",
        f"{b_min}{TRACE_LE}{b_expr}{TRACE_LE}{b_max}",
        "ctx range:",
        f"{a_min}{TRACE_LE}ctx{TRACE_LE}{a_max}",
    )


def _selected_split_congruence_notes(
    normalized: NormalizedEq,
    score: SplitScore,
    state: LinearState,
) -> tuple[str, ...]:
    """solve 側 gcd から context 側に出る合同条件を返す。"""

    if score.solve_gcd <= 1:
        return ()
    context_expr = _context_congruence_expr(_context_items_for_notes(normalized, score))
    target_mod = state.target % score.solve_gcd
    return (
        f"gcd({_coeff_list_expr(score.solve_items)})={score.solve_gcd}",
        f"ctx≡{target_mod} mod{score.solve_gcd}",
        f"{context_expr}≡{target_mod} mod{score.solve_gcd}",
    )


def _context_congruence_expr(items: tuple[tuple[str, int], ...]) -> str:
    """ctx の合同式表示を、単項の負符号だけ短くする。"""

    if len(items) == 1 and items[0][1] < 0:
        symbol, coefficient = items[0]
        return _terms_expr(((symbol, -coefficient),))
    return _terms_expr(_display_items_for_expr(items))


def _selected_pair_trace_notes(
    normalized: NormalizedEq,
    score: SplitScore,
    pair_order: tuple[str, str],
    state: LinearState,
) -> tuple[str, ...]:
    """context 行ごとの 2 変数 reducer を trace 用に説明する。"""

    first, second = pair_order
    coeff_by_symbol = {symbol: coefficient for symbol, coefficient in score.solve_items}
    divisor = score.solve_gcd
    first_coeff = coeff_by_symbol[first] // divisor
    second_coeff = coeff_by_symbol[second] // divisor
    rhs_expr = _rhs_without_context_expr(state.target, _context_items_for_notes(normalized, score))
    solve_expr = _terms_expr(_display_items_for_expr(score.solve_items))
    divided_items = tuple((symbol, coefficient // divisor) for symbol, coefficient in score.solve_items)
    divided_expr = _terms_expr(_display_items_for_expr(divided_items))
    rhs_div_expr = _divide_expr(rhs_expr, divisor)
    notes = [
        "For each context row:",
        f"{solve_expr}={rhs_expr}",
    ]
    if divisor > 1:
        notes.append(f"{divided_expr}={rhs_div_expr}")
    notes.append(f"Use {first} first:")
    notes.extend(_pair_order_formula_notes(first, first_coeff, second, second_coeff, rhs_expr, rhs_div_expr))
    return tuple(notes)


def _terms_expr(items: tuple[tuple[str, int], ...]) -> str:
    """係数つき symbol 列を 12a-10c のように表示する。"""

    parts: list[str] = []
    for symbol, coefficient in items:
        if coefficient == 0:
            continue
        sign = "-" if coefficient < 0 else "+"
        magnitude = abs(coefficient)
        display_symbol = _display_symbol(symbol)
        body = display_symbol if magnitude == 1 else f"{magnitude}{display_symbol}"
        if not parts:
            parts.append(f"-{body}" if sign == "-" else body)
        else:
            parts.append(f"{sign}{body}")
    return "".join(parts) if parts else "0"


def _display_items_for_expr(items: tuple[tuple[str, int], ...]) -> tuple[tuple[str, int], ...]:
    """trace 式で読みやすいように、大きい係数から項を並べる。"""

    return tuple(sorted(items, key=lambda item: (-abs(item[1]), item[0])))


def _expr_from_terms(items: tuple[tuple[str, int], ...], constant: int = 0) -> str:
    """定数つきの係数式を短い trace 表現にする。"""

    parts: list[str] = []
    if constant:
        parts.append(str(constant))
    for symbol, coefficient in items:
        if coefficient == 0:
            continue
        sign = "-" if coefficient < 0 else "+"
        magnitude = abs(coefficient)
        display_symbol = _display_symbol(symbol)
        body = display_symbol if magnitude == 1 else f"{magnitude}{display_symbol}"
        if not parts:
            parts.append(f"-{body}" if sign == "-" else body)
        else:
            parts.append(f"{sign}{body}")
    return "".join(parts) if parts else "0"


def _rhs_without_context_expr(target: int, context_items: tuple[tuple[str, int], ...]) -> str:
    """ctx+pair=target から pair=target-ctx の右辺を作る。"""

    rhs_items = tuple((symbol, -coefficient) for symbol, coefficient in context_items)
    return _expr_from_terms(_display_items_for_expr(rhs_items), target)


def _divide_expr(expression: str, divisor: int) -> str:
    """trace 用に式/divisor を短く表示する。"""

    if divisor == 1:
        return expression
    if expression == "0":
        return "0"
    return f"{_wrap_dividend_expr(expression)}{TRACE_DIV}{divisor}"


def _wrap_dividend_expr(expression: str) -> str:
    """複数項を割るときに分子のまとまりを保つ。"""

    if "+" not in expression and "-" not in expression[1:] and TRACE_DIV not in expression:
        return expression
    return _parenthesize_expr(expression)


def _parenthesize_expr(expression: str) -> str:
    """trace 用の構文括弧で式を囲む。"""

    return f"{TRACE_OPEN_PAREN}{expression}{TRACE_CLOSE_PAREN}"


def _term_expr_for_formula(coefficient: int, symbol: str) -> str:
    """式変形用の単項を返す。"""

    if coefficient == 1:
        return symbol
    if coefficient == -1:
        return f"-{symbol}"
    return f"{coefficient}{symbol}"


def _negate_expr(expression: str) -> str:
    """単純な係数式を符号反転する。"""

    if expression == "0":
        return "0"
    if TRACE_OPEN_PAREN in expression or TRACE_DIV in expression:
        return expression[1:] if expression.startswith("-") else f"-{expression}"
    if "+" not in expression and "-" not in expression[1:]:
        return expression[1:] if expression.startswith("-") else f"-{expression}"
    if expression.startswith("-") and "+" not in expression[1:] and "-" not in expression[1:]:
        return expression[1:]
    result: list[str] = []
    if not expression.startswith("-"):
        result.append("-")
    for index, char in enumerate(expression):
        if char == "+":
            result.append("-")
        elif char == "-":
            result.append("+" if index else "")
        else:
            result.append(char)
    return "".join(result)


def _subtract_expr(left: str, right: str) -> str:
    """left-right を trace 用の短い文字列にする。"""

    if right == "0":
        return left
    negated = _negate_expr(right)
    if left == "0":
        return negated
    if negated.startswith("-"):
        return left + negated
    return f"{left}+{negated}"


def _add_expr(left: str, right: str) -> str:
    """left+right を trace 用の短い文字列にする。"""

    if left == "0":
        return right
    if right == "0":
        return left
    if right.startswith("-"):
        return left + right
    return f"{left}+{right}"


def _mul_expr_text(factor: int, expression: str) -> str:
    """小さい整数倍の式を trace 用に簡約する。"""

    if factor == 1:
        return expression
    if TRACE_DIV in expression:
        numerator, denominator = expression.rsplit(TRACE_DIV, 1)
        if denominator.isdigit() and int(denominator) == factor:
            return numerator
    if expression == "0":
        return "0"
    return f"{factor}*{expression}"


def _pair_order_formula_notes(
    first: str,
    first_coeff: int,
    second: str,
    second_coeff: int,
    rhs_expr: str,
    rhs_div_expr: str,
) -> tuple[str, ...]:
    """2 変数 reducer の residue または直接代入式を返す。"""

    first_term = _term_expr_for_formula(first_coeff, first)
    if abs(second_coeff) == 1:
        if second_coeff == -1:
            second_expr = _subtract_expr(first_term, rhs_div_expr)
            lower = rhs_div_expr
            upper = _add_expr(rhs_div_expr, "9")
            return (
                f"{second}={second_expr}",
                f"{lower}{TRACE_LE}{first_term}{TRACE_LE}{upper}",
            )
        second_expr = _subtract_expr(rhs_div_expr, first_term)
        lower = _subtract_expr(rhs_div_expr, "9")
        upper = rhs_div_expr
        return (
            f"{second}={second_expr}",
            f"{lower}{TRACE_LE}{first_term}{TRACE_LE}{upper}",
        )

    modulus = abs(second_coeff)
    inverse = pow(first_coeff % modulus, -1, modulus)
    residue_expr = _mul_expr_text(inverse, rhs_div_expr)
    numerator = _subtract_expr(rhs_div_expr, first_term)
    return (
        f"{first}≡{residue_expr} mod{modulus}",
        f"{second}={_parenthesize_expr(numerator)}{TRACE_DIV}{second_coeff}",
    )


def _coeff_list_expr(items: tuple[tuple[str, int], ...]) -> str:
    """gcd 表示用に係数絶対値を comma 区切りにする。"""

    return ",".join(str(abs(coefficient)) for _symbol, coefficient in items)


def _items_gcd(items: tuple[tuple[str, int], ...]) -> int:
    """係数列の gcd を返す。"""

    value = 0
    for _symbol, coefficient in items:
        value = gcd(value, abs(coefficient))
    return value


def _items_span(
    items: tuple[tuple[str, int], ...],
    domains: dict[str, tuple[int, ...]],
    used: set[int],
) -> int:
    """係数つき digit 式の粗い span を返す。"""

    total = 0
    for symbol, coefficient in items:
        values = _domain_values(domains[symbol], used)
        if not values:
            continue
        total += abs(coefficient) * (max(values) - min(values))
    return total


def _split_score(base: int, solve_span: int, context_span: int, eff: int) -> int:
    """context 列挙量の近似 score を返す。"""

    ratio = min(1.0, (solve_span + 1) / (context_span + 1))
    return ceil(base * ratio / max(1, eff))


def _prepare_m3_context(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    context_coeff: int,
    context_value: int,
    x: str,
    kx: int,
    y: str,
    ky: int,
) -> tuple[int, set[int]] | None:
    """m=3 の context digit が pair 側へ進めるかを判定する。"""

    used_context = _used_digit_values(mapping) | {context_value}
    target = state.target - context_coeff * context_value
    dom_x = _domain_values(domains[x], used_context)
    dom_y = _domain_values(domains[y], used_context)
    if not dom_x or not dom_y:
        return None
    lo, hi = _pair_range(kx, dom_x, ky, dom_y)
    if target < lo or target > hi:
        return None
    if target % gcd(abs(kx), abs(ky)) != 0:
        return None
    return target, used_context


def _append_m3_pair_rows(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    context: str,
    context_value: int,
    pair: PairPlan,
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> int:
    """m=3 の pair rows を trace 行と候補へ追加する。"""

    trials = 0
    for first_text, second_text, status in pair.rows:
        trials += 1
        if status != "pair":
            rows.append((str(context_value), first_text, second_text, status))
            continue
        candidate = dict(mapping)
        candidate[context] = context_value
        candidate[pair.first] = int(first_text)
        candidate[pair.second] = int(second_text)
        next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
        rows.append((str(candidate[context]), str(candidate[pair.first]), str(candidate[pair.second]), result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
        if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
            break
    return trials


def _reduce_linear_m4(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
) -> ReduceResult:
    """m=4 の線形式を context pair と m=2 合同式へ分けて reduce する。"""

    if not _gcd_divides(state.coeff.values(), state.target):
        return _make_reduce_result([], 0, ("result",), [("gcd",)], notes=("m=4 gcd_reject",))
    domains = _linear_domains(state.unknown, mapping)
    items = [(symbol, state.coeff[symbol]) for symbol in state.unknown]
    symbol_order = {symbol: index for index, symbol in enumerate(coeff)}
    ordered_indices = tuple(
        index
        for index, _item in sorted(enumerate(items), key=lambda item: symbol_order.get(item[1][0], len(symbol_order)))
    )
    scores = tuple(
        score
        for context_indices in itertools.combinations(ordered_indices, 2)
        if (score := _m4_split_score(items, domains, mapping, context_indices, symbol_order)) is not None
    )
    if not scores:
        return _make_reduce_result([], 0, ("result",), [("no_plan",)], notes=("m=4 no_plan",))
    selected = min(scores, key=lambda score: (score.score, _split_context_label(score)))
    context_indices = tuple(
        next(index for index, (symbol, _coefficient) in enumerate(items) if symbol == context_symbol)
        for context_symbol in selected.context_symbols
    )
    plan = _reduce_linear_m4_plan(
        normalized,
        coeff,
        mapping,
        state,
        domains,
        items,
        context_indices,
        scores,
        selected,
    )
    if plan is None:
        return _make_reduce_result([], 0, ("result",), [("no_plan",)], notes=("m=4 no_plan",))
    return plan


def _reduce_linear_m4_plan(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    items: list[tuple[str, int]],
    context_indices: tuple[int, int],
    scores: tuple[SplitScore, ...],
    selected_score: SplitScore,
) -> ReduceResult | None:
    """m=4 の context pair 1 通りを評価する。"""

    metadata = _m4_split_metadata(state, domains, mapping, items, context_indices)
    if metadata is None:
        return None
    u, ku, v, kv, x, kx, y, ky, a_min, a_max, pair_gcd = metadata
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    pair_order: tuple[str, str] | None = None
    used_digits = _used_digit_values(mapping)
    for u_value in _domain_values(domains[u], used_digits):
        v_values = _m4_context_v_candidates(state, domains, used_digits, u_value, ku, v, kv, a_min, a_max, pair_gcd)
        added_trials, pair_order = _append_m4_context_rows(
            normalized,
            coeff,
            mapping,
            state,
            domains,
            (u, ku, v, kv, x, kx, y, ky),
            u_value,
            v_values,
            pair_order,
            rows,
            candidates,
        )
        trials += added_trials
        if _linear_plan_done(candidates, trials):
            break
    if pair_order is None:
        pair_order = (x, y)
    header = (u, v, pair_order[0], pair_order[1], "result")
    notes = (
        *_linear_derivation_notes(normalized, mapping, state),
        "split score",
        *_format_split_score_notes(scores),
        f"Choose ctx {_split_context_label(selected_score)}.",
        f"ctx={_terms_expr(_display_items_for_expr(_context_items_for_notes(normalized, selected_score)))}",
        f"pair={_terms_expr(_display_items_for_expr(selected_score.solve_items))}",
        f"ctx+pair={state.target}",
        *_selected_split_range_notes(selected_score, domains, mapping, state),
        *_selected_split_congruence_notes(normalized, selected_score, state),
        "context order:",
        f"fix {u}, solve {v}",
        "context candidates",
        *_selected_pair_trace_notes(normalized, selected_score, pair_order, state),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _m4_split_score(
    items: list[tuple[str, int]],
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    context_indices: tuple[int, int],
    symbol_order: dict[str, int],
) -> SplitScore | None:
    """m=4 の context pair split score を計算する。"""

    solve_indices = [index for index in range(4) if index not in context_indices]
    context_items = tuple(
        sorted(
            (items[index] for index in context_indices), key=lambda item: symbol_order.get(item[0], len(symbol_order))
        )
    )
    solve_items = tuple(
        sorted((items[index] for index in solve_indices), key=lambda item: symbol_order.get(item[0], len(symbol_order)))
    )
    used = _used_digit_values(mapping)
    if any(not _domain_values(domains[symbol], used) for symbol, _coefficient in (*context_items, *solve_items)):
        return None
    solve_gcd = _items_gcd(solve_items)
    q = gcd(solve_gcd, *[abs(coefficient) for _symbol, coefficient in context_items])
    eff = max(1, solve_gcd // q)
    context_span = _items_span(context_items, domains, used)
    solve_span = _items_span(solve_items, domains, used)
    context_domains = [_domain_values(domains[symbol], used) for symbol, _coefficient in context_items]
    base = len(context_domains[0]) * max(0, len(context_domains[1]) - 1)
    score = _split_score(base, solve_span, context_span, eff)
    return SplitScore(
        solve_symbols=tuple(symbol for symbol, _coefficient in solve_items),
        context_symbols=tuple(symbol for symbol, _coefficient in context_items),
        solve_items=solve_items,
        context_items=context_items,
        solve_gcd=solve_gcd,
        q=q,
        eff=eff,
        context_span=context_span,
        solve_span=solve_span,
        base=base,
        score=score,
    )


def _m4_split_metadata(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    items: list[tuple[str, int]],
    context_indices: tuple[int, int],
) -> tuple[str, int, str, int, str, int, str, int, int, int, int] | None:
    """m=4 split の範囲と gcd 情報を作る。"""

    solve_indices = [index for index in range(4) if index not in context_indices]
    u, ku = items[context_indices[0]]
    v, kv = items[context_indices[1]]
    x, kx = items[solve_indices[0]]
    y, ky = items[solve_indices[1]]
    used_digits = _used_digit_values(mapping)
    dom_x = _domain_values(domains[x], used_digits)
    dom_y = _domain_values(domains[y], used_digits)
    if not dom_x or not dom_y:
        return None
    b_min, b_max = _pair_range(kx, dom_x, ky, dom_y)
    a_min = state.target - b_max
    a_max = state.target - b_min
    pair_gcd = gcd(abs(kx), abs(ky))
    return u, ku, v, kv, x, kx, y, ky, a_min, a_max, pair_gcd


def _m4_context_v_values(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    used_digits: set[int],
    u_value: int,
    ku: int,
    v: str,
    kv: int,
    a_min: int,
    a_max: int,
    pair_gcd: int,
) -> tuple[int, ...]:
    """m=4 の u 固定後に interval と congruence から v を出す。"""

    used_u = used_digits | {u_value}
    lower = a_min - ku * u_value
    upper = a_max - ku * u_value
    residue_target = state.target - ku * u_value
    return _solve_single_var_interval_congruence(
        kv,
        lower,
        upper,
        residue_target,
        pair_gcd,
        domains[v],
        used_u,
    )


def _m4_context_v_candidates(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    used_digits: set[int],
    u_value: int,
    ku: int,
    v: str,
    kv: int,
    a_min: int,
    a_max: int,
    pair_gcd: int,
) -> tuple[tuple[int | None, str], ...]:
    """m=4 の context 候補を、落ちた理由も含めて返す。"""

    kept = _m4_context_v_values(state, domains, used_digits, u_value, ku, v, kv, a_min, a_max, pair_gcd)
    if kept:
        return tuple((value, "context") for value in kept)

    lower = a_min - ku * u_value
    upper = a_max - ku * u_value
    residue_target = state.target - ku * u_value
    raw_values = _solve_single_var_interval_congruence(
        kv,
        lower,
        upper,
        residue_target,
        pair_gcd,
        domains[v],
        used_digits,
    )
    if raw_values:
        return ((raw_values[0], "used"),)
    return ((None, "range"),)


def _append_m4_context_rows(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    split: tuple[str, int, str, int, str, int, str, int],
    u_value: int,
    v_values: tuple[tuple[int | None, str], ...],
    pair_order: tuple[str, str] | None,
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> tuple[int, tuple[str, str] | None]:
    """m=4 の context rows と pair rows を追加する。"""

    u, ku, v, kv, x, kx, y, ky = split
    trials = 0
    for v_value, context_status in v_values:
        trials += 1
        if v_value is None:
            rows.append((str(u_value), "NA", "NA", "NA", context_status))
            continue
        if context_status != "context":
            rows.append((str(u_value), str(v_value), "NA", "NA", context_status))
            continue
        rows.append((str(u_value), str(v_value), "NA", "NA", "context"))
        used_context = _used_digit_values(mapping) | {u_value, v_value}
        target = state.target - ku * u_value - kv * v_value
        if pair_order is None:
            pair = _solve_two_var(kx, x, ky, y, target, domains, used_context)
            pair_order = (pair.first, pair.second)
        else:
            pair = _solve_two_var_with_order(kx, x, ky, y, target, domains, used_context, pair_order)
        trials += _append_m4_pair_rows(normalized, coeff, mapping, split, u_value, v_value, pair, rows, candidates)
        if _linear_plan_done(candidates, trials):
            break
    return trials, pair_order


def _append_m4_pair_rows(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    split: tuple[str, int, str, int, str, int, str, int],
    u_value: int,
    v_value: int,
    pair: PairPlan,
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> int:
    """m=4 の pair rows を trace 行と候補へ追加する。"""

    u, _ku, v, _kv, _x, _kx, _y, _ky = split
    trials = 0
    for first_text, second_text, status in pair.rows:
        trials += 1
        if status != "pair":
            rows.append((str(u_value), str(v_value), first_text, second_text, status))
            continue
        candidate = dict(mapping)
        candidate[u] = u_value
        candidate[v] = v_value
        candidate[pair.first] = int(first_text)
        candidate[pair.second] = int(second_text)
        next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
        rows.append(
            (str(candidate[u]), str(candidate[v]), str(candidate[pair.first]), str(candidate[pair.second]), result)
        )
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
        if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
            break
    return trials


def _reduce_linear_m5(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
) -> ReduceResult:
    """m=5 の線形式を context 3 変数と m=2 合同式へ分けて reduce する。"""

    if not _gcd_divides(state.coeff.values(), state.target):
        return _make_reduce_result([], 0, ("result",), [("gcd",)], notes=("m=5 gcd_reject",))
    domains = _linear_domains(state.unknown, mapping)
    items = [(symbol, state.coeff[symbol]) for symbol in state.unknown]
    symbol_order = {symbol: index for index, symbol in enumerate(coeff)}
    ordered_indices = tuple(
        index
        for index, _item in sorted(enumerate(items), key=lambda item: symbol_order.get(item[1][0], len(symbol_order)))
    )
    scores = tuple(
        score
        for context_indices in itertools.combinations(ordered_indices, 3)
        for solved_context_index in context_indices
        if (score := _m5_split_score(items, domains, mapping, context_indices, solved_context_index, symbol_order))
        is not None
    )
    if not scores:
        return _make_reduce_result([], 0, ("result",), [("no_plan",)], notes=("m=5 no_plan",))
    selected = min(scores, key=lambda score: (score.score, _split_context_label(score)))
    context_indices = tuple(
        next(index for index, (symbol, _coefficient) in enumerate(items) if symbol == context_symbol)
        for context_symbol in selected.context_symbols
    )
    plan = _reduce_linear_m5_plan(
        normalized,
        coeff,
        mapping,
        state,
        domains,
        items,
        context_indices,
        scores,
        selected,
    )
    if plan is None:
        return _make_reduce_result([], 0, ("result",), [("no_plan",)], notes=("m=5 no_plan",))
    return plan


def _reduce_linear_m5_plan(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    items: list[tuple[str, int]],
    context_indices: tuple[int, int, int],
    scores: tuple[SplitScore, ...],
    selected_score: SplitScore,
) -> ReduceResult | None:
    """m=5 の context 3 変数 split 1 通りを評価する。"""

    metadata = _m5_split_metadata(state, domains, mapping, items, context_indices)
    if metadata is None:
        return None
    u, ku, v, kv, w, kw, x, kx, y, ky, a_min, a_max, pair_gcd = metadata
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    pair_order: tuple[str, str] | None = None
    used_digits = _used_digit_values(mapping)
    for u_value in _domain_values(domains[u], used_digits):
        for v_value in _domain_values(domains[v], used_digits | {u_value}):
            w_values = _m5_context_w_candidates(
                state,
                domains,
                used_digits,
                u_value,
                ku,
                v_value,
                kv,
                w,
                kw,
                a_min,
                a_max,
                pair_gcd,
            )
            added_trials, pair_order = _append_m5_context_rows(
                normalized,
                coeff,
                mapping,
                state,
                domains,
                (u, ku, v, kv, w, kw, x, kx, y, ky),
                u_value,
                v_value,
                w_values,
                pair_order,
                rows,
                candidates,
            )
            trials += added_trials
            if _linear_plan_done(candidates, trials):
                break
        if _linear_plan_done(candidates, trials):
            break
    if pair_order is None:
        pair_order = (x, y)
    header = (u, v, w, pair_order[0], pair_order[1], "result")
    notes = (
        *_linear_derivation_notes(normalized, mapping, state),
        "split score",
        *_format_split_score_notes(scores),
        f"Choose ctx {_split_context_label(selected_score)}.",
        f"ctx={_terms_expr(_display_items_for_expr(_context_items_for_notes(normalized, selected_score)))}",
        f"pair={_terms_expr(_display_items_for_expr(selected_score.solve_items))}",
        f"ctx+pair={state.target}",
        *_selected_split_range_notes(selected_score, domains, mapping, state),
        *_selected_split_congruence_notes(normalized, selected_score, state),
        "context order:",
        f"fix {u},{v}, solve {w}",
        "context candidates",
        *_selected_pair_trace_notes(normalized, selected_score, pair_order, state),
    )
    return _make_reduce_result(candidates, trials, header, rows, notes=notes)


def _m5_split_score(
    items: list[tuple[str, int]],
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    context_indices: tuple[int, int, int],
    solved_context_index: int,
    symbol_order: dict[str, int],
) -> SplitScore | None:
    """m=5 の context triple split score を計算する。"""

    context_set = set(context_indices)
    solve_indices = [index for index in range(5) if index not in context_set]
    fixed_context_indices = [index for index in context_indices if index != solved_context_index]
    fixed_context_items = tuple(
        sorted(
            (items[index] for index in fixed_context_indices),
            key=lambda item: symbol_order.get(item[0], len(symbol_order)),
        )
    )
    solved_context_item = items[solved_context_index]
    context_items = (*fixed_context_items, solved_context_item)
    solve_items = tuple(
        sorted((items[index] for index in solve_indices), key=lambda item: symbol_order.get(item[0], len(symbol_order)))
    )
    used = _used_digit_values(mapping)
    if any(not _domain_values(domains[symbol], used) for symbol, _coefficient in (*context_items, *solve_items)):
        return None
    solve_gcd = _items_gcd(solve_items)
    q = gcd(solve_gcd, abs(solved_context_item[1]))
    eff = max(1, solve_gcd // q)
    context_span = _items_span(fixed_context_items, domains, used)
    solve_span = _items_span(solve_items, domains, used)
    context_domains = [_domain_values(domains[symbol], used) for symbol, _coefficient in fixed_context_items]
    base = len(context_domains[0]) * max(0, len(context_domains[1]) - 1)
    score = _split_score(base, solve_span, context_span, eff)
    return SplitScore(
        solve_symbols=tuple(symbol for symbol, _coefficient in solve_items),
        context_symbols=tuple(symbol for symbol, _coefficient in context_items),
        solve_items=solve_items,
        context_items=context_items,
        solve_gcd=solve_gcd,
        q=q,
        eff=eff,
        context_span=context_span,
        solve_span=solve_span,
        base=base,
        score=score,
    )


def _m5_split_metadata(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    mapping: dict[str, int],
    items: list[tuple[str, int]],
    context_indices: tuple[int, int, int],
) -> tuple[str, int, str, int, str, int, str, int, str, int, int, int, int] | None:
    """m=5 split の範囲と gcd 情報を作る。"""

    solve_indices = [index for index in range(5) if index not in set(context_indices)]
    u, ku = items[context_indices[0]]
    v, kv = items[context_indices[1]]
    w, kw = items[context_indices[2]]
    x, kx = items[solve_indices[0]]
    y, ky = items[solve_indices[1]]
    used_digits = _used_digit_values(mapping)
    dom_x = _domain_values(domains[x], used_digits)
    dom_y = _domain_values(domains[y], used_digits)
    if not dom_x or not dom_y:
        return None
    b_min, b_max = _pair_range(kx, dom_x, ky, dom_y)
    a_min = state.target - b_max
    a_max = state.target - b_min
    pair_gcd = gcd(abs(kx), abs(ky))
    return u, ku, v, kv, w, kw, x, kx, y, ky, a_min, a_max, pair_gcd


def _m5_context_w_values(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    used_digits: set[int],
    u_value: int,
    ku: int,
    v_value: int,
    kv: int,
    w: str,
    kw: int,
    a_min: int,
    a_max: int,
    pair_gcd: int,
) -> tuple[int, ...]:
    """m=5 の u,v 固定後に interval と congruence から w を出す。"""

    used_context = used_digits | {u_value, v_value}
    lower = a_min - ku * u_value - kv * v_value
    upper = a_max - ku * u_value - kv * v_value
    residue_target = state.target - ku * u_value - kv * v_value
    return _solve_single_var_interval_congruence(
        kw,
        lower,
        upper,
        residue_target,
        pair_gcd,
        domains[w],
        used_context,
    )


def _m5_context_w_candidates(
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    used_digits: set[int],
    u_value: int,
    ku: int,
    v_value: int,
    kv: int,
    w: str,
    kw: int,
    a_min: int,
    a_max: int,
    pair_gcd: int,
) -> tuple[tuple[int | None, str], ...]:
    """m=5 の context 候補を、落ちた理由も含めて返す。"""

    kept = _m5_context_w_values(state, domains, used_digits, u_value, ku, v_value, kv, w, kw, a_min, a_max, pair_gcd)
    if kept:
        return tuple((value, "context") for value in kept)

    lower = a_min - ku * u_value - kv * v_value
    upper = a_max - ku * u_value - kv * v_value
    residue_target = state.target - ku * u_value - kv * v_value
    raw_values = _solve_single_var_interval_congruence(
        kw,
        lower,
        upper,
        residue_target,
        pair_gcd,
        domains[w],
        used_digits,
    )
    if raw_values:
        return ((raw_values[0], "used"),)
    return ((None, "range"),)


def _append_m5_context_rows(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    state: LinearState,
    domains: dict[str, tuple[int, ...]],
    split: tuple[str, int, str, int, str, int, str, int, str, int],
    u_value: int,
    v_value: int,
    w_values: tuple[tuple[int | None, str], ...],
    pair_order: tuple[str, str] | None,
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> tuple[int, tuple[str, str] | None]:
    """m=5 の context rows と pair rows を追加する。"""

    u, ku, v, kv, w, kw, x, kx, y, ky = split
    trials = 0
    for w_value, context_status in w_values:
        trials += 1
        if w_value is None:
            rows.append((str(u_value), str(v_value), "NA", "NA", "NA", context_status))
            continue
        if context_status != "context":
            rows.append((str(u_value), str(v_value), str(w_value), "NA", "NA", context_status))
            continue
        rows.append((str(u_value), str(v_value), str(w_value), "NA", "NA", "context"))
        used_context = _used_digit_values(mapping) | {u_value, v_value, w_value}
        target = state.target - ku * u_value - kv * v_value - kw * w_value
        if pair_order is None:
            pair = _solve_two_var(kx, x, ky, y, target, domains, used_context)
            pair_order = (pair.first, pair.second)
        else:
            pair = _solve_two_var_with_order(kx, x, ky, y, target, domains, used_context, pair_order)
        trials += _append_m5_pair_rows(
            normalized,
            coeff,
            mapping,
            split,
            u_value,
            v_value,
            w_value,
            pair,
            rows,
            candidates,
        )
        if _linear_plan_done(candidates, trials):
            break
    return trials, pair_order


def _append_m5_pair_rows(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    split: tuple[str, int, str, int, str, int, str, int, str, int],
    u_value: int,
    v_value: int,
    w_value: int,
    pair: PairPlan,
    rows: list[tuple[str, ...]],
    candidates: list[dict[str, int]],
) -> int:
    """m=5 の pair rows を trace 行と候補へ追加する。"""

    u, _ku, v, _kv, w, _kw, _x, _kx, _y, _ky = split
    trials = 0
    for first_text, second_text, status in pair.rows:
        trials += 1
        if status != "pair":
            rows.append((str(u_value), str(v_value), str(w_value), first_text, second_text, status))
            continue
        candidate = dict(mapping)
        candidate[u] = u_value
        candidate[v] = v_value
        candidate[w] = w_value
        candidate[pair.first] = int(first_text)
        candidate[pair.second] = int(second_text)
        next_mapping, result = _finalize_linear_candidate(normalized, coeff, candidate)
        rows.append(
            (
                str(candidate[u]),
                str(candidate[v]),
                str(candidate[w]),
                str(candidate[pair.first]),
                str(candidate[pair.second]),
                result,
            )
        )
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
        if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
            break
    return trials


def _pair_row_values_for_header(
    x: str,
    y: str,
    pair: PairPlan,
    first_text: str,
    second_text: str,
) -> tuple[str, str]:
    """PairPlan の first/second 行を、表示 header の x/y 順へ戻す。"""

    values: dict[str, str] = {}
    if first_text != "NA":
        values[pair.first] = first_text
    if second_text != "NA":
        values[pair.second] = second_text
    return values.get(x, "NA"), values.get(y, "NA")


def _linear_plan_done(candidates: list[dict[str, int]], trials: int) -> bool:
    """1 equation の reduce を止める条件を返す。"""

    return len(candidates) >= KEEP_LIMIT_PER_EQUATION or trials >= TRIAL_BUDGET_PER_EQUATION


def _reduce_linear_without_unknowns(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
) -> ReduceResult:
    """未割当の非ゼロ係数 symbol がない線形式を検査する。"""

    state = _linear_state_for_normalized(normalized, coeff, mapping)
    notes = _linear_derivation_notes(normalized, mapping, state)
    value_text = _render_arithmetic_value(normalized, mapping)
    next_mapping = _match_linear_candidate(normalized, coeff, mapping, value_text)
    result = "keep" if next_mapping is not None else "mismatch"
    rows = ((result,),)
    if next_mapping is not None:
        return ReduceResult(
            mapping=next_mapping,
            trials=1,
            header=("result",),
            rows=rows,
            candidates=(next_mapping,),
            notes=notes,
            full_rows=True,
        )
    return ReduceResult(mapping=None, trials=1, header=("result",), rows=rows, notes=notes, full_rows=True)


def _reduce_linear_with_unknowns(
    *,
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    const: int,
    solved_symbol: str,
    rest_symbols: list[str],
) -> ReduceResult:
    """1 変数を exact solve しながら線形式を reduce する。"""

    header = (*rest_symbols, solved_symbol, "result")
    rows: list[tuple[str, ...]] = []
    candidates: list[dict[str, int]] = []
    trials = 0
    for rest_values in itertools.permutations(_available_digits(mapping), len(rest_symbols)):
        candidate = dict(mapping)
        if not _assign_many(candidate, rest_symbols, rest_values):
            continue
        trials += 1
        partial = const + sum(coeff[symbol] * candidate[symbol] for symbol in rest_symbols)
        divisor = coeff[solved_symbol]
        need = -partial
        if divisor == 0 or need % divisor != 0:
            rows.append((*_row_values(candidate, rest_symbols), "NA", "frac"))
            if trials >= TRIAL_BUDGET_PER_EQUATION:
                return _make_reduce_result(candidates, trials, header, rows)
            continue
        solved_value = need // divisor
        if solved_value < 0 or solved_value > 9:
            rows.append((*_row_values(candidate, rest_symbols), str(solved_value), "range"))
            if trials >= TRIAL_BUDGET_PER_EQUATION:
                return _make_reduce_result(candidates, trials, header, rows)
            continue
        if solved_value in candidate.values():
            rows.append((*_row_values(candidate, rest_symbols), str(solved_value), "used"))
            if trials >= TRIAL_BUDGET_PER_EQUATION:
                return _make_reduce_result(candidates, trials, header, rows)
            continue
        rule_candidate = dict(candidate)
        rule_candidate[solved_symbol] = solved_value
        value_text = _render_arithmetic_value(normalized, rule_candidate)
        next_mapping = _match_linear_candidate(normalized, coeff, rule_candidate, value_text)
        result = "keep" if next_mapping is not None else "mismatch"
        rows.append((*_row_values(rule_candidate, rest_symbols), str(solved_value), result))
        if next_mapping is not None:
            _append_unique_mapping(candidates, next_mapping)
            if len(candidates) >= KEEP_LIMIT_PER_EQUATION:
                return _make_reduce_result(candidates, trials, header, rows)
        if trials >= TRIAL_BUDGET_PER_EQUATION:
            return _make_reduce_result(candidates, trials, header, rows)
    return _make_reduce_result(candidates, trials, header, rows)


def _linear_domains(symbols: tuple[str, ...], mapping: dict[str, int]) -> dict[str, tuple[int, ...]]:
    """各未知 symbol の digit domain を返す。"""

    available = _available_digits(mapping)
    return {symbol: available for symbol in symbols}


def _domain_values(domain: tuple[int, ...], used: set[int]) -> tuple[int, ...]:
    """domain から使用済み digit を除いた値を降順で返す。"""

    return tuple(value for value in domain if value not in used)


def _gcd_divides(coefficients: object, target: int) -> bool:
    """係数全体の gcd が target を割るかを返す。"""

    value = 0
    for coefficient in coefficients:
        value = gcd(value, abs(coefficient))
    return value == 0 or target % value == 0


def _term_range(coefficient: int, domain: tuple[int, ...]) -> tuple[int, int]:
    """1 項の取りうる範囲を返す。"""

    if coefficient >= 0:
        return coefficient * min(domain), coefficient * max(domain)
    return coefficient * max(domain), coefficient * min(domain)


def _pair_range(
    coeff_x: int,
    domain_x: tuple[int, ...],
    coeff_y: int,
    domain_y: tuple[int, ...],
) -> tuple[int, int]:
    """2 項の取りうる範囲を返す。"""

    lo_x, hi_x = _term_range(coeff_x, domain_x)
    lo_y, hi_y = _term_range(coeff_y, domain_y)
    return lo_x + lo_y, hi_x + hi_y


def _solve_two_var(
    coeff_x: int,
    x: str,
    coeff_y: int,
    y: str,
    target: int,
    domains: dict[str, tuple[int, ...]],
    used: set[int],
) -> PairPlan:
    """2 変数線形式を gcd と合同式で reduce する。"""

    common = gcd(abs(coeff_x), abs(coeff_y))
    if target % common != 0:
        return PairPlan(first=x, second=y, rows=(), trials=0, note="pair_gcd_reject")
    coeff_x //= common
    coeff_y //= common
    target //= common
    plans = (
        _two_var_direction(x, coeff_x, y, coeff_y, target, domains, used),
        _two_var_direction(y, coeff_y, x, coeff_x, target, domains, used),
    )
    coeff_by_symbol = {x: coeff_x, y: coeff_y}
    return min(
        plans,
        key=lambda plan: (
            plan.trials,
            0 if abs(coeff_by_symbol[plan.second]) == 1 else 1,
            -_pair_keep_count(plan.rows),
            plan.first,
            plan.second,
        ),
    )


def _solve_two_var_with_order(
    coeff_x: int,
    x: str,
    coeff_y: int,
    y: str,
    target: int,
    domains: dict[str, tuple[int, ...]],
    used: set[int],
    pair_order: tuple[str, str],
) -> PairPlan:
    """指定した first/second 順で 2 変数線形式を解く。"""

    coeff_by_symbol = {x: coeff_x, y: coeff_y}
    first, second = pair_order
    common = gcd(abs(coeff_by_symbol[first]), abs(coeff_by_symbol[second]))
    if target % common != 0:
        return PairPlan(first=first, second=second, rows=(), trials=0, note="pair_gcd_reject")
    return _two_var_direction(
        first,
        coeff_by_symbol[first] // common,
        second,
        coeff_by_symbol[second] // common,
        target // common,
        domains,
        used,
    )


def _two_var_direction(
    first: str,
    coeff_first: int,
    second: str,
    coeff_second: int,
    target: int,
    domains: dict[str, tuple[int, ...]],
    used: set[int],
) -> PairPlan:
    """片側の変数を residue で列挙してもう片側を決める。"""

    mod = abs(coeff_second)
    if mod == 1:
        first_values = tuple(
            value for value in domains[first] if 0 <= (target - coeff_first * value) // coeff_second <= 9
        )
        residue_note = "residue=any"
    else:
        inverse = pow(coeff_first % mod, -1, mod)
        residue = (target * inverse) % mod
        first_values = tuple(value for value in _domain_values(domains[first], used) if value % mod == residue)
        residue_note = f"residue={residue} mod {mod}"
    rows: list[tuple[str, str, str]] = []
    for first_value in first_values:
        numerator = target - coeff_first * first_value
        if numerator % coeff_second != 0:
            rows.append((str(first_value), "NA", "frac"))
            continue
        second_value = numerator // coeff_second
        if second_value < 0 or second_value > 9:
            rows.append((str(first_value), str(second_value), "range"))
            continue
        if (
            first_value in used
            or second_value not in domains[second]
            or second_value in used
            or second_value == first_value
        ):
            rows.append((str(first_value), str(second_value), "used"))
            continue
        rows.append((str(first_value), str(second_value), "pair"))
    return PairPlan(
        first=first,
        second=second,
        rows=tuple(rows),
        trials=len(rows),
        note=f"pair={first},{second} {residue_note}",
    )


def _pair_keep_count(rows: tuple[tuple[str, str, str], ...]) -> int:
    """2 変数 reducer の有効行数を返す。"""

    return sum(1 for row in rows if row[-1] == "pair")


def _solve_single_var_interval_congruence(
    coefficient: int,
    lower: int,
    upper: int,
    residue_target: int,
    mod_g: int,
    domain: tuple[int, ...],
    used: set[int],
) -> tuple[int, ...]:
    """L <= k*v <= U と k*v == R mod g を満たす digit を返す。"""

    if coefficient > 0:
        lo = _ceil_div(lower, coefficient)
        hi = _floor_div(upper, coefficient)
    else:
        lo = _ceil_div(upper, coefficient)
        hi = _floor_div(lower, coefficient)
    lo = max(lo, 0)
    hi = min(hi, 9)
    if lo > hi:
        return ()

    base_values = tuple(value for value in _domain_values(domain, used) if lo <= value <= hi)
    if mod_g == 1:
        return base_values
    common = gcd(abs(coefficient), mod_g)
    if residue_target % common != 0:
        return ()
    reduced_coeff = coefficient // common
    reduced_target = residue_target // common
    reduced_mod = mod_g // common
    if reduced_mod == 1:
        return base_values
    inverse = pow(reduced_coeff % reduced_mod, -1, reduced_mod)
    residue = (reduced_target * inverse) % reduced_mod
    return tuple(value for value in base_values if value % reduced_mod == residue)


def _ceil_div(numerator: int, denominator: int) -> int:
    """整数の ceil division。"""

    return -((-numerator) // denominator)


def _floor_div(numerator: int, denominator: int) -> int:
    """整数の floor division。"""

    return numerator // denominator


def _finalize_linear_candidate(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    candidate: dict[str, int],
) -> tuple[dict[str, int] | None, str]:
    """線形式の候補を normalized RHS まで検査する。"""

    value_text = _render_arithmetic_value(normalized, candidate)
    next_mapping = _match_linear_candidate(normalized, coeff, candidate, value_text)
    return next_mapping, "keep" if next_mapping is not None else "mismatch"


def _match_linear_candidate(
    normalized: NormalizedEq,
    coeff: dict[str, int],
    mapping: dict[str, int],
    value_text: str | None,
) -> dict[str, int] | None:
    """線形式が満たされる candidate mapping を返す。"""

    if value_text is not None:
        return _match_digits(normalized.target, value_text, mapping)
    state = _linear_state_for_normalized(normalized, coeff, mapping)
    if not state.coeff and state.target == 0:
        return dict(mapping)
    return None


def _linear_coefficients(normalized: NormalizedEq) -> dict[str, int]:
    """normalized equation を sum(coeff[symbol] * digit)=0 に変換する。"""

    coeff: dict[str, int] = {}
    for symbol, coefficient in _number_coefficients(normalized.left, 1).items():
        coeff[symbol] = coeff.get(symbol, 0) + coefficient
    right_sign = 1 if normalized.op == "+" else -1
    for symbol, coefficient in _number_coefficients(normalized.right, right_sign).items():
        coeff[symbol] = coeff.get(symbol, 0) + coefficient
    for symbol, coefficient in _number_coefficients(normalized.target, -1).items():
        coeff[symbol] = coeff.get(symbol, 0) + coefficient
    return {symbol: coefficient for symbol, coefficient in coeff.items() if coefficient != 0}


def _linear_residual(coeff: dict[str, int], mapping: dict[str, int]) -> int | None:
    """現在の mapping で線形式の残差を計算する。"""

    total = 0
    for symbol, coefficient in coeff.items():
        if symbol.isdigit():
            total += coefficient * int(symbol)
            continue
        if symbol not in mapping:
            return None
        total += coefficient * mapping[symbol]
    return total


def _number_coefficients(text: str, sign: int) -> dict[str, int]:
    """数字列 text の各 symbol 係数を返す。"""

    coeff: dict[str, int] = {}
    for power, symbol in enumerate(reversed(text)):
        coeff[symbol] = coeff.get(symbol, 0) + sign * (10**power)
    return coeff


def _render_arithmetic_value(normalized: NormalizedEq, mapping: dict[str, int]) -> str | None:
    """normalized equation の左辺 value を文字列化する。"""

    left_value = _number_value(normalized.left, mapping)
    right_value = _number_value(normalized.right, mapping)
    if left_value is None or right_value is None:
        return None
    offset = _offset_for_mapping(normalized, mapping)
    if normalized.op == "+":
        return str(left_value + right_value + offset)
    if normalized.op == "-":
        if _is_absdiff_rule(normalized.rule_name):
            return str(abs(left_value - right_value))
        value = left_value - right_value
        return str(value) if value >= 0 else None
    if normalized.op == "*":
        return str(left_value * right_value + offset)
    if normalized.op == "%":
        smaller = min(left_value, right_value)
        if smaller == 0:
            return None
        return str(max(left_value, right_value) % smaller)
    return None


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


def _match_digits(target: str, digits: str | None, mapping: dict[str, int]) -> dict[str, int] | None:
    """target symbol 列を digits に合わせて mapping を更新する。"""

    candidate, _reason = _match_digits_with_reason(target, digits, mapping)
    return candidate


def _match_digits_with_reason(
    target: str,
    digits: str | None,
    mapping: dict[str, int],
) -> tuple[dict[str, int] | None, str]:
    """target symbol 列と digits の照合結果と、trace 用の理由を返す。"""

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
        if digit in _used_digit_values(candidate):
            return None, "used"
        candidate[symbol] = digit
    return candidate, "match"


def _eval_arithmetic_query(
    query: Eq,
    mapping: dict[str, int],
    rule_by_operator: dict[str, str] | None = None,
) -> QueryEvaluation:
    """query を fixed arithmetic rule で評価する。"""

    normalized = _normalize_arithmetic_equation(query, rule_by_operator)
    if normalized is None:
        return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
    left_value = _number_value(normalized.left, mapping)
    right_value = _number_value(normalized.right, mapping)
    if left_value is None or right_value is None:
        return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
    if _is_maxmodmin_rule(normalized.rule_name):
        return _eval_maxmodmin_query(normalized, mapping, left_value, right_value)
    if normalized.op in {"*", "+"}:
        return _eval_add_mul_query(normalized, mapping)
    if _is_absdiff_rule(normalized.rule_name):
        return _eval_absdiff_query(query, normalized, mapping, left_value, right_value)
    if normalized.op == "-":
        value = left_value - right_value
        value_text = str(abs(value))
        answer_digits = value_text[::-1] if _rule_outputs_reversed(normalized.rule_name) else value_text
        encoded = _encode_query_digits(answer_digits, mapping, value_text=value_text)
        if encoded.prediction is None:
            return encoded
        if value < 0:
            if normalized.rule_name == SUB_RULE_SUFFIX:
                return QueryEvaluation(
                    prediction=encoded.prediction + query.op,
                    value_text=value_text,
                    answer_digits=answer_digits,
                )
            return QueryEvaluation(
                prediction=query.op + encoded.prediction,
                value_text=value_text,
                answer_digits=answer_digits,
            )
        return encoded
    return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)


def _eval_unique_arithmetic_query_candidates(
    query: Eq,
    mappings: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str] | None = None,
) -> tuple[QueryEvaluation | None, dict[str, int] | None]:
    """候補 mapping 群の query prediction が一意なら返す。"""

    predictions: dict[str, tuple[QueryEvaluation, dict[str, int]]] = {}
    for mapping in mappings:
        evaluation = _eval_arithmetic_query(query, mapping, rule_by_operator)
        if evaluation.prediction is None:
            continue
        predictions.setdefault(evaluation.prediction, (evaluation, mapping))
    if len(predictions) != 1:
        return None, None
    return next(iter(predictions.values()))


def _eval_first_arithmetic_query_candidate(
    query: Eq,
    mappings: tuple[dict[str, int], ...],
    rule_by_operator: dict[str, str] | None = None,
) -> tuple[QueryEvaluation | None, dict[str, int] | None]:
    """候補 mapping 群から最初に query prediction を作れるものを返す。"""

    for mapping in mappings:
        for query_mapping in _query_operand_completion_candidates(query, mapping, rule_by_operator):
            evaluation = _eval_arithmetic_query(query, query_mapping, rule_by_operator)
            if evaluation.prediction is not None:
                return evaluation, query_mapping
    return None, None


def _query_operand_completion_candidates(
    query: Eq,
    mapping: dict[str, int],
    rule_by_operator: dict[str, str] | None,
) -> tuple[dict[str, int], ...]:
    """query operand の未割当 symbol だけを未使用 digit で小さく試す。"""

    normalized = _normalize_arithmetic_equation(query, rule_by_operator)
    if normalized is None:
        return (mapping,)
    missing_symbols = _missing_operand_symbols(normalized, mapping)
    if not missing_symbols:
        return (mapping,)
    available_digits = _available_digits(mapping)
    if len(missing_symbols) > len(available_digits):
        return ()
    candidates: list[dict[str, int]] = []
    for values in itertools.permutations(available_digits, len(missing_symbols)):
        updated = dict(mapping)
        if not _assign_many(updated, missing_symbols, values):
            continue
        candidates.append(updated)
    return tuple(candidates)


def _query_operand_completion_detail(
    query: Eq,
    before_mappings: tuple[dict[str, int], ...],
    completed_mapping: dict[str, int] | None,
    rule_by_operator: dict[str, str] | None,
) -> str | None:
    """query operand completion で追加した assignment を診断 log にする。"""

    if completed_mapping is None:
        return None
    normalized = _normalize_arithmetic_equation(query, rule_by_operator)
    if normalized is None:
        return None
    for before_mapping in before_mappings:
        if any(completed_mapping.get(symbol) != value for symbol, value in before_mapping.items()):
            continue
        assignment_parts = [
            f"{symbol}={completed_mapping[symbol]}"
            for symbol in _missing_operand_symbols(normalized, before_mapping)
            if symbol in completed_mapping
        ]
        if assignment_parts:
            return "assignments=" + ",".join(dict.fromkeys(assignment_parts))
    return None


def _eval_add_mul_query(normalized: NormalizedEq, mapping: dict[str, int]) -> QueryEvaluation:
    """add/mul 系 query を offset 込みで評価する。"""

    value_text = _render_arithmetic_value(normalized, mapping)
    if value_text is None or not value_text.isdigit():
        return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
    answer_digits = value_text[::-1] if _rule_outputs_reversed(normalized.rule_name) else value_text
    return _encode_query_digits(answer_digits, mapping, value_text=value_text)


def _eval_absdiff_query(
    query: Eq,
    normalized: NormalizedEq,
    mapping: dict[str, int],
    left_value: int,
    right_value: int,
) -> QueryEvaluation:
    """absdiff 系 query を marker 位置を保って評価する。"""

    value = abs(left_value - right_value)
    value_text = str(value)
    answer_digits = value_text[::-1] if _rule_outputs_reversed(normalized.rule_name) else value_text
    encoded = _encode_query_digits(answer_digits, mapping, value_text=value_text)
    if encoded.prediction is None:
        return encoded
    if value != 0 and _rule_can_emit_prefix_sign(normalized.rule_name):
        return QueryEvaluation(
            prediction=query.op + encoded.prediction,
            value_text=value_text,
            answer_digits=answer_digits,
        )
    if value != 0 and _rule_can_emit_suffix_sign(normalized.rule_name):
        return QueryEvaluation(
            prediction=encoded.prediction + query.op,
            value_text=value_text,
            answer_digits=answer_digits,
        )
    return encoded


def _eval_maxmodmin_query(
    normalized: NormalizedEq,
    mapping: dict[str, int],
    left_value: int,
    right_value: int,
) -> QueryEvaluation:
    """maxmodmin 系 query を評価する。"""

    smaller = min(left_value, right_value)
    if smaller == 0:
        return QueryEvaluation(prediction=None, value_text=None, answer_digits=None)
    value_text = str(max(left_value, right_value) % smaller)
    answer_digits = value_text[::-1] if _rule_outputs_reversed(normalized.rule_name) else value_text
    return _encode_query_digits(answer_digits, mapping, value_text=value_text)


def _is_absdiff_rule(rule_name: str) -> bool:
    """rule 名が absdiff 系かを返す。"""

    return rule_name in {
        RULE_ABSDIFF,
        RULE_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF,
        RULE_FLIP_ABSDIFF_PREFIX,
        RULE_FLIP_ABSDIFF_SUFFIX,
    }


def _is_maxmodmin_rule(rule_name: str) -> bool:
    """rule 名が maxmodmin 系かを返す。"""

    return rule_name in {RULE_MAXMODMIN, RULE_FLIP_MAXMODMIN}


def _rule_outputs_reversed(rule_name: str) -> bool:
    """rule の出力 digit が反転形式かを返す。"""

    spec = ARITHMETIC_RULE_SPECS.get(rule_name)
    if spec is not None:
        return spec.outputs_reversed
    return rule_name.startswith("flip_")


def _encode_query_digits(answer_digits: str, mapping: dict[str, int], *, value_text: str) -> QueryEvaluation:
    """数字列を現在の inverse mapping で symbol へ戻す。"""

    inverse = {digit: symbol for symbol, digit in mapping.items() if not _is_offset_key(symbol)}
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


def _ordered_unknown_symbols(symbols: list[str], mapping: dict[str, int]) -> list[str]:
    """symbols から未割当のものを順序保持で返す。"""

    unknown: list[str] = []
    for symbol in symbols:
        if symbol.isdigit() or symbol in mapping or symbol in unknown:
            continue
        unknown.append(symbol)
    return unknown


def _available_digits(mapping: dict[str, int]) -> tuple[int, ...]:
    """未使用 digit を降順で返す。"""

    used = _used_digit_values(mapping)
    return tuple(digit for digit in DIGIT_ORDER_DESC if digit not in used)


def _available_digits_for_full_rows(mapping: dict[str, int]) -> tuple[int, ...]:
    """full-row trace の列挙では未使用 digit を昇順で返す。"""

    used = _used_digit_values(mapping)
    return tuple(digit for digit in range(10) if digit not in used)


def _assign_many(mapping: dict[str, int], symbols: list[str], values: tuple[int, ...]) -> bool:
    """複数 symbol へ digit を割り当てる。"""

    for symbol, value in zip(symbols, values, strict=True):
        if symbol in mapping and mapping[symbol] != value:
            return False
        if symbol not in mapping and value in _used_digit_values(mapping):
            return False
        mapping[symbol] = value
    return True


def _row_values(mapping: dict[str, int], symbols: list[str]) -> tuple[str, ...]:
    """table row 用に symbol の digit を取り出す。"""

    return tuple(str(mapping[symbol]) for symbol in symbols)


def _as_mapping_tuple(mappings: dict[str, int] | tuple[dict[str, int], ...]) -> tuple[dict[str, int], ...]:
    """単一 mapping と候補 mapping 群を同じ形で扱う。"""

    if isinstance(mappings, dict):
        return (mappings,)
    return mappings


def _append_unique_mapping(candidates: list[dict[str, int]], mapping: dict[str, int]) -> None:
    """同じ割り当てを重複させず候補へ追加する。"""

    key = _mapping_key(mapping)
    if any(_mapping_key(candidate) == key for candidate in candidates):
        return
    candidates.append(mapping)


def _mapping_key(mapping: dict[str, int]) -> tuple[tuple[str, int], ...]:
    """mapping の重複判定用 key を作る。"""

    return tuple(sorted(mapping.items()))


def _varying_mapping_symbols(mapping_candidates: tuple[dict[str, int], ...]) -> tuple[str, ...]:
    """複数 mapping を区別するために必要な symbol だけを返す。"""

    if len(mapping_candidates) <= 1:
        return ()
    symbols = tuple(
        sorted(
            dict.fromkeys(symbol for mapping in mapping_candidates for symbol in mapping),
            key=_full_row_symbol_sort_key,
        )
    )
    varying: list[str] = []
    for symbol in symbols:
        values = {mapping.get(symbol) for mapping in mapping_candidates}
        if len(values) > 1:
            varying.append(symbol)
    return tuple(varying)


def _make_reduce_result(
    candidates: list[dict[str, int]],
    trials: int,
    header: tuple[str, ...],
    rows: list[tuple[str, ...]],
    *,
    notes: tuple[str, ...] = (),
    truncated: bool | None = None,
    full_rows: bool = False,
) -> ReduceResult:
    """候補リストから ReduceResult を作る。"""

    candidate_tuple = tuple(candidates)
    if truncated is None:
        truncated = len(candidate_tuple) >= KEEP_LIMIT_PER_EQUATION or trials >= TRIAL_BUDGET_PER_EQUATION
    return ReduceResult(
        mapping=candidate_tuple[0] if candidate_tuple else None,
        candidates=candidate_tuple,
        trials=trials,
        header=header,
        rows=tuple(rows),
        notes=notes,
        truncated=truncated,
        full_rows=full_rows and not truncated,
    )


def _fit_row_to_header(row: tuple[str, ...], header: tuple[str, ...]) -> tuple[str, ...]:
    """集約 trace 用に row の列数を header に合わせる。"""

    if len(row) == len(header):
        return row
    if len(row) < len(header):
        return (*row, *("NA" for _ in range(len(header) - len(row))))
    return (*row[: len(header) - 1], " ".join(row[len(header) - 1 :]))


def _active_rule_count_for_mode(
    op: str,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    *,
    rule_by_operator: dict[str, str] | None = None,
    rejected_rules_by_operator: dict[str, dict[str, str]] | None = None,
) -> int:
    """mode を反映した active rule 数を返す。"""

    return len(
        _active_supported_rules_for_operator(
            op,
            rule_domain_by_operator,
            selected_mode,
            rule_by_operator=rule_by_operator or {},
            rejected_rules_by_operator=rejected_rules_by_operator or {},
        )
    )


def _active_supported_rules_for_operator(
    op: str,
    rule_domain_by_operator: dict[str, tuple[str, ...]],
    selected_mode: str | None,
    *,
    rule_by_operator: dict[str, str],
    rejected_rules_by_operator: dict[str, dict[str, str]] | None = None,
) -> tuple[str, ...]:
    """trace と pivot count で使う実際の試行対象 rule を返す。"""

    rejections = rejected_rules_by_operator or {}
    fixed_rule = rule_by_operator.get(op)
    if fixed_rule is not None:
        if fixed_rule not in SUPPORTED_ARITHMETIC_RULES:
            return ()
        if (
            _rule_rejection_reason(
                operator=op,
                rule_name=fixed_rule,
                selected_mode=selected_mode,
                rule_by_operator=rule_by_operator,
                rejected_rules_by_operator=rejections,
                rule_domain_by_operator=rule_domain_by_operator,
            )
            is not None
        ):
            return ()
        return (fixed_rule,)

    active: list[str] = []
    for rule_name in rule_domain_by_operator.get(op, ()):
        if rule_name not in SUPPORTED_ARITHMETIC_RULES:
            continue
        if (
            _rule_rejection_reason(
                operator=op,
                rule_name=rule_name,
                selected_mode=selected_mode,
                rule_by_operator=rule_by_operator,
                rejected_rules_by_operator=rejections,
                rule_domain_by_operator=rule_domain_by_operator,
            )
            is None
        ):
            active.append(rule_name)
    return tuple(active)


def _equation_unknown_weight(
    normalized: NormalizedEq,
    mapping_candidates: tuple[dict[str, int], ...],
) -> float:
    """fixed は 0、varying は軽く、未割当は 1 として未知重みを数える。"""

    symbols = _unique_non_digit_symbols([*normalized.left, *normalized.right, *normalized.target])
    return _symbol_unknown_weight(symbols, mapping_candidates)


def _symbol_unknown_weight(
    symbols: list[str],
    mapping_candidates: tuple[dict[str, int], ...],
) -> float:
    """symbol 列に対し、fixed 0、varying 0.1、未割当 1 の重みを返す。"""

    if not mapping_candidates:
        return float(len(symbols))
    weight = 0.0
    for symbol in symbols:
        values = {mapping.get(symbol) for mapping in mapping_candidates}
        if values == {None}:
            weight += 1.0
        elif len(values) == 1 and None not in values:
            continue
        else:
            weight += VARYING_SYMBOL_WEIGHT
    return weight


def _operator_pivot_prior(op: str, query_op: str | None = None) -> float:
    """見た目と query operator から pivot 優先補正を返す。"""

    return PIVOT_OPERATOR_PRIOR if op in PIVOT_PRIOR_OPERATORS or op == query_op else 0.0


def _pivot_score(unknown_weight: float, op: str, query_op: str | None = None) -> float:
    """pivot 選択用の score を返す。小さいほど先に試す。"""

    return unknown_weight - _operator_pivot_prior(op, query_op)


def _unique_non_digit_symbols(symbols: list[str]) -> list[str]:
    """順序を保って非 digit symbol を重複なしで返す。"""

    result: list[str] = []
    for symbol in symbols:
        if symbol.isdigit() or symbol in result:
            continue
        result.append(symbol)
    return result


__all__ = [
    "SearchLogEntry",
    "SymbolicReducerSolveResult",
    "solve_equation_transformation_symbolic_reducer",
    "solve_equation_transformation_symbolic_reducer_catalog_pivot",
    "solve_equation_transformation_symbolic_reducer_catalog_pivot_result",
    "solve_equation_transformation_symbolic_reducer_details",
    "solve_equation_transformation_symbolic_reducer_result",
]
