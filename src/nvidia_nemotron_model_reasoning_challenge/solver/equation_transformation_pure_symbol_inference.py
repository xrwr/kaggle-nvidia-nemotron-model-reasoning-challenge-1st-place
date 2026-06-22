from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import perm
from time import perf_counter

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    RULE_SPECS as NUMERIC24_RULE_SPECS,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_dsl import (
    evaluate_numeric_dsl_combo,
)

QUERY_PREFIX = "Now, determine the result for:"
ALL_DIGIT_MASK = (1 << 10) - 1
SymbolId = str | int


@dataclass(frozen=True)
class EncodedObservationRow:
    """pure symbol 問題の 1 行ぶんの符号化結果を表す。"""

    operator_id: str
    lhs_symbol_ids: tuple[str, ...]
    rhs_symbol_ids: tuple[str, ...]
    output_symbol_ids: tuple[str, ...]
    is_query: bool
    is_answer_observed: bool


@dataclass(frozen=True)
class EncodedPureSymbolProblem:
    """pure symbol 問題全体の符号化結果を表す。"""

    rows: tuple[EncodedObservationRow, ...]
    answer_symbol_ids: tuple[str, ...]
    symbol_role_flags: dict[str, tuple[str, ...]]
    operator_symbols: tuple[str, ...]
    digit_symbol_ids: tuple[str, ...]


@dataclass(frozen=True)
class DigitMaskConstraint:
    """1 つの symbol に対する候補 digit 集合を表す。"""

    symbol_id: SymbolId
    digit_mask: int


@dataclass(frozen=True)
class EqualConstraint:
    """2 つの symbol を等しいとみなす制約を表す。"""

    left_symbol_id: SymbolId
    right_symbol_id: SymbolId


@dataclass(frozen=True)
class NotEqualConstraint:
    """2 つの symbol を等しくないとみなす制約を表す。"""

    left_symbol_id: SymbolId
    right_symbol_id: SymbolId


@dataclass(frozen=True)
class MapEdgeConstraint:
    """symbol どうしの写像辺を表す。"""

    table_id: str
    source_symbol_id: SymbolId
    target_symbol_id: SymbolId


@dataclass(frozen=True)
class PureSymbolRuleSlot:
    """pure symbol rule の 1 スロットを表す。"""

    kind: str
    source_index: int | None = None
    table_id: str | None = None
    literal_symbol: str | None = None


@dataclass(frozen=True)
class PureSymbolRuleSpec:
    """pure symbol 用 numeric24 rule の定義を表す。"""

    name: str
    legacy_solution_key: str
    support_size: int

    @property
    def parse_name(self) -> str:
        """numeric24 parse 名を返す。"""

        return self.legacy_solution_key.split("|", 2)[0]

    @property
    def operation_name(self) -> str:
        """numeric24 operation 名を返す。"""

        return self.legacy_solution_key.split("|", 2)[1]

    @property
    def format_name(self) -> str:
        """numeric24 format 名を返す。"""

        return self.legacy_solution_key.split("|", 2)[2]


@dataclass(frozen=True)
class OperatorRuleEmissionResult:
    """operator に対する rule emission の結果を表す。"""

    rule_name: str
    is_feasible: bool
    rejection_reason: str | None
    constraint_primitives: tuple[object, ...]
    local_assignments: tuple[tuple[tuple[str, int], ...], ...] = ()
    matched_row_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class OperatorInferenceResult:
    """operator ごとの feasible rule 集計を表す。"""

    operator_id: str
    feasible_rule_names: tuple[str, ...]
    rejected_rule_reasons: dict[str, str]


@dataclass(frozen=True)
class PureSymbolInferenceResult:
    """pure symbol prompt 全体の exact inference 結果を表す。"""

    operator_results: tuple[OperatorInferenceResult, ...]
    is_satisfiable: bool
    satisfying_rule_combinations_count: int
    chosen_rule_by_operator: dict[str, str]
    example_assignment: dict[str, int]
    assignment_count_for_chosen_rules: int
    assignment_is_ambiguous: bool
    local_unsat_operators: tuple[str, ...]
    global_unsat_reason: str | None
    symbol_digit_masks: dict[SymbolId, int]
    equality_groups: tuple[tuple[SymbolId, ...], ...]

    @property
    def unsat_reason(self) -> str | None:
        """互換用途の unsat reason を返す。"""

        return self.global_unsat_reason


@dataclass(frozen=True)
class PureSymbolInferenceDatasetAnalysis:
    """pure symbol rule inference の dataset-level 集計を表す。"""

    summary: dict[str, int | float]
    results_frame: pd.DataFrame
    operator_rule_support_frame: pd.DataFrame


@dataclass(frozen=True)
class ExactRuleSearchResult:
    """完全探索の集計結果を表す。"""

    satisfying_rule_combinations_count: int
    first_satisfying_assignment: tuple[tuple[str, int], ...] | None
    chosen_rule_by_operator: tuple[tuple[str, str], ...]
    assignment_count_for_chosen_rules: int


def _copy(slot_index: int) -> PureSymbolRuleSlot:
    """入力位置をそのまま写す copy スロットを作る。"""

    return PureSymbolRuleSlot(kind="copy", source_index=slot_index)


def _map(slot_index: int, table_id: str) -> PureSymbolRuleSlot:
    """入力位置を写像表経由で出力する map スロットを作る。"""

    return PureSymbolRuleSlot(kind="map", source_index=slot_index, table_id=table_id)


PURE_SYMBOL_RULE_SPECS: tuple[PureSymbolRuleSpec, ...] = tuple(
    PureSymbolRuleSpec(
        name=rule_spec.name,
        legacy_solution_key=rule_spec.legacy_solution_key,
        support_size=rule_spec.support_size,
    )
    for rule_spec in NUMERIC24_RULE_SPECS
)

PURE_SYMBOL_RULE_SPECS_BY_NAME: dict[str, PureSymbolRuleSpec] = {
    rule_spec.name: rule_spec for rule_spec in PURE_SYMBOL_RULE_SPECS
}


@dataclass(frozen=True)
class ConstraintState:
    """将来の exact search に向けた制約状態を表す。"""

    is_consistent: bool
    _parent: dict[SymbolId, SymbolId]
    _component_masks: dict[SymbolId, int]
    _not_equal_neighbors: dict[SymbolId, frozenset[SymbolId]]
    _map_tables: dict[str, dict[SymbolId, SymbolId]]

    @classmethod
    def from_masks(cls, masks: dict[SymbolId, set[int]]) -> ConstraintState:
        """symbol ごとの候補集合から制約状態を作る。"""

        parent = {symbol: symbol for symbol in masks}
        component_masks = {
            symbol: _digits_to_bitmask(mask)
            for symbol, mask in masks.items()
        }
        is_consistent = all(mask != 0 for mask in component_masks.values())
        return cls(
            is_consistent=is_consistent,
            _parent=parent,
            _component_masks=component_masks,
            _not_equal_neighbors={symbol: frozenset() for symbol in masks},
            _map_tables={},
        )

    @classmethod
    def for_symbol_count(cls, symbol_count: int) -> ConstraintState:
        """連番 symbol に対する全 digit 許容状態を作る。"""

        return cls(
            is_consistent=True,
            _parent={symbol_id: symbol_id for symbol_id in range(symbol_count)},
            _component_masks={symbol_id: ALL_DIGIT_MASK for symbol_id in range(symbol_count)},
            _not_equal_neighbors={symbol_id: frozenset() for symbol_id in range(symbol_count)},
            _map_tables={},
        )

    @property
    def masks(self) -> dict[SymbolId, set[int]]:
        """テストから読める形で候補集合を返す。"""

        return {
            symbol: _bitmask_to_digits(self.mask_of(symbol))
            for symbol in self._parent
        }

    def mask_of(self, symbol_id: SymbolId) -> int:
        """指定 symbol の現在の digit mask を返す。"""

        root = self._root_of(symbol_id)
        return self._component_masks[root]

    def set_mask(self, symbol_id: SymbolId, digit_mask: int) -> ConstraintState:
        """指定 symbol に digit mask 制約を適用する。"""

        return self.apply_digit_mask(symbol_id, digit_mask)

    def apply_digit_mask(self, symbol_id: SymbolId, digit_mask: int) -> ConstraintState:
        """指定 symbol の候補 digit をさらに絞り込む。"""

        if not self.is_consistent:
            return self
        root = self._root_of(symbol_id)
        merged_mask = self._component_masks[root] & digit_mask
        if merged_mask == 0:
            return self._inconsistent_copy()
        state = self._replace_component_mask(root, merged_mask)
        return state._propagate_not_equal_constraints()

    def apply_equal(self, left: SymbolId, right: SymbolId) -> ConstraintState:
        """2 つの symbol の候補集合を共通部分へそろえる。"""

        if not self.is_consistent:
            return self
        left_root = self._root_of(left)
        right_root = self._root_of(right)
        if left_root == right_root:
            return self

        merged_mask = self._component_masks[left_root] & self._component_masks[right_root]
        if merged_mask == 0:
            return self._inconsistent_copy()

        parent = dict(self._parent)
        component_masks = dict(self._component_masks)
        parent[right_root] = left_root
        component_masks[left_root] = merged_mask
        component_masks.pop(right_root, None)
        normalized_neighbors = self._normalize_not_equal_neighbors(
            parent=parent,
            component_masks=component_masks,
        )
        if normalized_neighbors is None:
            return self._inconsistent_copy()
        state = self._replace(
            parent=parent,
            component_masks=component_masks,
            not_equal_neighbors=normalized_neighbors,
        )
        return state._propagate_not_equal_constraints()._normalize_map_tables()

    def apply_not_equal(self, left: SymbolId, right: SymbolId) -> ConstraintState:
        """2 つの symbol を等しくないとみなして singleton を伝播する。"""

        if not self.is_consistent:
            return self
        left_root = self._root_of(left)
        right_root = self._root_of(right)
        if left_root == right_root:
            return self._inconsistent_copy()

        mutable_neighbors = {
            root: set(neighbors)
            for root, neighbors in self._not_equal_neighbors.items()
        }
        mutable_neighbors.setdefault(left_root, set()).add(right_root)
        mutable_neighbors.setdefault(right_root, set()).add(left_root)
        state = self._replace(not_equal_neighbors=_freeze_neighbor_sets(mutable_neighbors))
        return state._propagate_not_equal_constraints()

    def apply_map_edge(
        self,
        table_id: str,
        source_symbol_id: SymbolId,
        target_symbol_id: SymbolId,
    ) -> ConstraintState:
        """同じ table 内で source から target への写像一貫性を課す。"""

        if not self.is_consistent:
            return self

        source_root = self._root_of(source_symbol_id)
        target_root = self._root_of(target_symbol_id)
        map_tables = {
            current_table_id: dict(table)
            for current_table_id, table in self._map_tables.items()
        }
        table = map_tables.setdefault(table_id, {})
        existing_target = table.get(source_root)
        if existing_target is None:
            table[source_root] = target_root
            return self._replace(map_tables=map_tables)._normalize_map_tables()

        if existing_target == target_root:
            return self

        return self._inconsistent_copy()

    def _replace_component_mask(self, root: SymbolId, mask: int) -> ConstraintState:
        """指定 root の候補集合だけを更新する。"""

        component_masks = dict(self._component_masks)
        component_masks[root] = mask
        return self._replace(component_masks=component_masks)

    def _replace(
        self,
        *,
        parent: dict[SymbolId, SymbolId] | None = None,
        component_masks: dict[SymbolId, int] | None = None,
        not_equal_neighbors: dict[SymbolId, frozenset[SymbolId]] | None = None,
        map_tables: dict[str, dict[SymbolId, SymbolId]] | None = None,
    ) -> ConstraintState:
        """内部表現を差し替えた新しい state を返す。"""

        return ConstraintState(
            is_consistent=self.is_consistent,
            _parent=self._parent if parent is None else parent,
            _component_masks=self._component_masks if component_masks is None else component_masks,
            _not_equal_neighbors=self._not_equal_neighbors if not_equal_neighbors is None else not_equal_neighbors,
            _map_tables=self._map_tables if map_tables is None else map_tables,
        )

    def _inconsistent_copy(
        self,
        *,
        component_masks: dict[SymbolId, int] | None = None,
    ) -> ConstraintState:
        """不整合状態のコピーを返す。"""

        return ConstraintState(
            is_consistent=False,
            _parent=dict(self._parent),
            _component_masks=dict(self._component_masks if component_masks is None else component_masks),
            _not_equal_neighbors=dict(self._not_equal_neighbors),
            _map_tables={
                table_id: dict(table)
                for table_id, table in self._map_tables.items()
            },
        )

    def _root_of(self, symbol_id: SymbolId) -> SymbolId:
        """存在確認つきで symbol の root を返す。"""

        if symbol_id not in self._parent:
            raise KeyError("ConstraintState に存在しない symbol です。")
        return _find_root(self._parent, symbol_id)

    def _normalize_not_equal_neighbors(
        self,
        *,
        parent: dict[SymbolId, SymbolId],
        component_masks: dict[SymbolId, int],
    ) -> dict[SymbolId, frozenset[SymbolId]] | None:
        """union 後の root に合わせて not-equal 辺を張り直す。"""

        normalized: dict[SymbolId, set[SymbolId]] = {
            root: set() for root in component_masks
        }
        for old_root, neighbors in self._not_equal_neighbors.items():
            if old_root not in self._parent:
                continue
            new_root = _find_root(parent, old_root)
            if new_root not in component_masks:
                continue
            for old_neighbor in neighbors:
                if old_neighbor not in self._parent:
                    continue
                new_neighbor = _find_root(parent, old_neighbor)
                if new_neighbor not in component_masks:
                    continue
                if new_root == new_neighbor:
                    return None
                normalized[new_root].add(new_neighbor)
                normalized[new_neighbor].add(new_root)
        return _freeze_neighbor_sets(normalized)

    def _propagate_not_equal_constraints(self) -> ConstraintState:
        """singleton な候補から not-equal 辺へ digit 除去を伝播する。"""

        if not self.is_consistent:
            return self

        component_masks = dict(self._component_masks)
        while True:
            changed = False
            for root, neighbors in self._not_equal_neighbors.items():
                propagation_result = self._propagate_not_equal_from_root(
                    root=root,
                    neighbors=neighbors,
                    component_masks=component_masks,
                )
                if propagation_result is None:
                    return self._inconsistent_copy(component_masks=component_masks)
                root_changed = propagation_result
                changed = changed or root_changed
            if not changed:
                break
        return self._replace(component_masks=component_masks)

    def _propagate_not_equal_from_root(
        self,
        *,
        root: SymbolId,
        neighbors: frozenset[SymbolId],
        component_masks: dict[SymbolId, int],
    ) -> bool | None:
        """1 つの root から not-equal 伝播を 1 回だけ進める。"""

        if root not in component_masks:
            return False
        root_mask = component_masks[root]
        if not _is_singleton_mask(root_mask):
            return False

        changed = False
        for neighbor in neighbors:
            if neighbor not in component_masks:
                continue
            if neighbor == root:
                return None
            filtered_mask = component_masks[neighbor] & ~root_mask
            if filtered_mask == 0:
                return None
            if filtered_mask == component_masks[neighbor]:
                continue
            component_masks[neighbor] = filtered_mask
            changed = True
        return changed

    def _normalize_map_tables(self) -> ConstraintState:
        """root 統合後の写像表を正規化し、必要な target 等値制約を適用する。"""

        if not self.is_consistent or not self._map_tables:
            return self

        normalized_tables: dict[str, dict[SymbolId, SymbolId]] = {}
        for table_id, table in self._map_tables.items():
            normalized_table: dict[SymbolId, SymbolId] = {}
            for source_symbol_id, target_symbol_id in table.items():
                source_root = self._root_of(source_symbol_id)
                target_root = self._root_of(target_symbol_id)
                existing_target = normalized_table.get(source_root)
                if existing_target is None:
                    normalized_table[source_root] = target_root
                    continue
                if existing_target != target_root:
                    return self._inconsistent_copy()
            normalized_tables[table_id] = normalized_table

        return self._replace(map_tables=normalized_tables)


def _to_symbol_ids(text: str) -> tuple[str, ...]:
    """文字列を 1 文字単位の symbol id 列へ変換する。"""

    return tuple(text)


def _digits_to_bitmask(digits: set[int]) -> int:
    """digit 集合を bitmask に変換する。"""

    mask = 0
    for digit in digits:
        if digit < 0 or digit > 9:
            raise ValueError("digit は 0 から 9 の範囲である必要があります。")
        mask |= 1 << digit
    return mask


def _bitmask_to_digits(mask: int) -> set[int]:
    """bitmask を digit 集合へ戻す。"""

    digits: set[int] = set()
    for digit in range(10):
        if mask & (1 << digit):
            digits.add(digit)
    return digits


def _find_root(parent: dict[SymbolId, SymbolId], symbol: SymbolId) -> SymbolId:
    """union-find の root を返す。"""

    current = symbol
    while parent[current] != current:
        current = parent[current]
    return current


def _freeze_neighbor_sets(
    neighbors: dict[SymbolId, set[SymbolId]],
) -> dict[SymbolId, frozenset[SymbolId]]:
    """可変の隣接集合を frozenset 化する。"""

    return {
        root: frozenset(values)
        for root, values in neighbors.items()
    }


def _is_singleton_mask(mask: int) -> bool:
    """bitmask が 1 要素だけを表すか返す。"""

    return mask != 0 and mask & (mask - 1) == 0


def _unique_symbols(symbols: tuple[str, ...]) -> tuple[str, ...]:
    """順序を保って重複を除いた symbol 列を返す。"""

    seen: set[str] = set()
    unique_symbols: list[str] = []
    for symbol in symbols:
        if symbol in seen:
            continue
        seen.add(symbol)
        unique_symbols.append(symbol)
    return tuple(unique_symbols)


def _split_observation_lhs(lhs: str) -> tuple[tuple[str, str], str, tuple[str, str]]:
    """観測行の lhs を `ab?cd` 形式として分解する。"""

    if len(lhs) != 5:
        raise ValueError("pure symbol prompt の lhs は 5 文字である必要があります。")
    return (lhs[0], lhs[1]), lhs[2], (lhs[3], lhs[4])


def _parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str]:
    """prompt から例題と query を取り出す。"""

    examples: list[tuple[str, str]] = []
    query: str | None = None

    for line in prompt.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(QUERY_PREFIX):
            query = stripped.removeprefix(QUERY_PREFIX).strip()
            continue
        if " = " not in stripped:
            continue
        lhs, rhs = stripped.split(" = ", 1)
        examples.append((lhs.strip(), rhs.strip()))

    if query is None:
        raise ValueError("pure symbol prompt から query を取り出せませんでした。")
    return examples, query


def encode_pure_symbol_prompt(prompt: str, answer: str) -> EncodedPureSymbolProblem:
    """pure symbol prompt を行単位の symbol id 列へ符号化する。"""

    examples, query = _parse_prompt(prompt)
    answer_symbol_ids = _to_symbol_ids(answer)
    if len(query) != 5:
        raise ValueError("pure symbol prompt の query は 5 文字である必要があります。")
    if not answer_symbol_ids:
        raise ValueError("pure symbol prompt の answer は 1 文字以上である必要があります。")

    operator_symbols = _collect_operator_symbols(examples, query)
    _validate_pure_symbol_numeric24_compatibility(
        examples=examples,
        query=query,
        answer=answer,
        operator_symbols=operator_symbols,
    )

    encoded_rows: list[EncodedObservationRow] = []
    observed_prompt_symbols: set[str] = set(query)
    for lhs, rhs in examples:
        lhs_symbol_ids, operator_id, rhs_symbol_ids = _split_observation_lhs(lhs)
        output_symbol_ids = _to_symbol_ids(rhs)
        observed_prompt_symbols.update(lhs)
        observed_prompt_symbols.update(output_symbol_ids)
        encoded_rows.append(
            EncodedObservationRow(
                operator_id=operator_id,
                lhs_symbol_ids=lhs_symbol_ids,
                rhs_symbol_ids=rhs_symbol_ids,
                output_symbol_ids=output_symbol_ids,
                is_query=False,
                is_answer_observed=True,
            )
        )

    query_lhs_symbol_ids, query_operator_id, query_rhs_symbol_ids = _split_observation_lhs(query)
    encoded_rows.append(
        EncodedObservationRow(
            operator_id=query_operator_id,
            lhs_symbol_ids=query_lhs_symbol_ids,
            rhs_symbol_ids=query_rhs_symbol_ids,
            output_symbol_ids=answer_symbol_ids,
            is_query=True,
            is_answer_observed=True,
        )
    )

    symbol_role_flags: dict[str, tuple[str, ...]] = {
        "query": _unique_symbols(query_lhs_symbol_ids + (query_operator_id,) + query_rhs_symbol_ids),
        "answer_only": tuple(
            symbol for symbol in _unique_symbols(answer_symbol_ids) if symbol not in observed_prompt_symbols
        ),
    }

    return EncodedPureSymbolProblem(
        rows=tuple(encoded_rows),
        answer_symbol_ids=answer_symbol_ids,
        symbol_role_flags=symbol_role_flags,
        operator_symbols=tuple(sorted(operator_symbols)),
        digit_symbol_ids=_collect_digit_symbol_ids(
            rows=tuple(encoded_rows),
            operator_symbols=operator_symbols,
        ),
    )


def emit_operator_rule_constraints(
    problem: EncodedPureSymbolProblem,
    operator_id: str,
    rule_spec: PureSymbolRuleSpec,
) -> OperatorRuleEmissionResult:
    """operator 1 個に対して rule-local digit assignment を列挙する。"""

    matched_rows = [
        (row_index, row)
        for row_index, row in enumerate(problem.rows)
        if row.operator_id == operator_id
    ]
    if not matched_rows:
        return OperatorRuleEmissionResult(
            rule_name=rule_spec.name,
            is_feasible=False,
            rejection_reason=f"operator `{operator_id}` に対応する row がありません。",
            constraint_primitives=(),
            matched_row_indices=(),
        )

    symbolic_join_emission = _emit_symbolic_join_constraints(
        matched_rows=matched_rows,
        rule_spec=rule_spec,
    )
    if symbolic_join_emission is not None:
        return symbolic_join_emission

    local_assignments: tuple[tuple[tuple[str, int], ...], ...] = ((),)
    for row_index, row in matched_rows:
        next_assignments = _join_row_assignments(
            existing_assignments=local_assignments,
            row=row,
            rule_spec=rule_spec,
            operator_symbols=frozenset(problem.operator_symbols),
        )
        if not next_assignments:
            return OperatorRuleEmissionResult(
                rule_name=rule_spec.name,
                is_feasible=False,
                rejection_reason=(
                    f"rule `{rule_spec.name}` は row {row_index + 1} で numeric24 条件を満たしません。"
                ),
                constraint_primitives=(),
                matched_row_indices=tuple(index for index, _row in matched_rows),
            )
        local_assignments = next_assignments

    return OperatorRuleEmissionResult(
        rule_name=rule_spec.name,
        is_feasible=True,
        rejection_reason=None,
        constraint_primitives=local_assignments,
        local_assignments=local_assignments,
        matched_row_indices=tuple(index for index, _row in matched_rows),
    )


def _emit_symbolic_join_constraints(
    *,
    matched_rows: list[tuple[int, EncodedObservationRow]],
    rule_spec: PureSymbolRuleSpec,
) -> OperatorRuleEmissionResult | None:
    """join 系 rule を記号列一致だけで処理し、digit 列挙を避ける。"""

    if rule_spec.name not in {"join", "join_swap"}:
        return None

    for row_index, row in matched_rows:
        expected_output = _expected_symbolic_join_output(
            row=row,
            rule_name=rule_spec.name,
        )
        if row.output_symbol_ids != expected_output:
            return OperatorRuleEmissionResult(
                rule_name=rule_spec.name,
                is_feasible=False,
                rejection_reason=(
                    f"rule `{rule_spec.name}` は row {row_index + 1} で numeric24 条件を満たしません。"
                ),
                constraint_primitives=(),
                matched_row_indices=tuple(index for index, _row in matched_rows),
            )

    return OperatorRuleEmissionResult(
        rule_name=rule_spec.name,
        is_feasible=True,
        rejection_reason=None,
        constraint_primitives=(),
        local_assignments=((),),
        matched_row_indices=tuple(index for index, _row in matched_rows),
    )


def _expected_symbolic_join_output(
    *,
    row: EncodedObservationRow,
    rule_name: str,
) -> tuple[str, ...]:
    """join 系 rule が要求する出力 symbol 列を返す。"""

    if rule_name == "join":
        return row.lhs_symbol_ids + row.rhs_symbol_ids
    if rule_name == "join_swap":
        return row.rhs_symbol_ids + row.lhs_symbol_ids
    raise ValueError(f"unsupported symbolic join rule: {rule_name}")


def _collect_operator_symbols(
    examples: list[tuple[str, str]],
    query: str,
) -> set[str]:
    """prompt で中心記号として使われる演算子記号集合を返す。"""

    operator_symbols = {lhs[2] for lhs, _rhs in examples}
    operator_symbols.add(query[2])
    return operator_symbols


def _uses_operator_symbol_outside_center(
    expression: str,
    operator_symbols: set[str],
) -> bool:
    """3 文字目以外に operator 記号が混ざっているかを返す。"""

    return any(
        char in operator_symbols
        for index, char in enumerate(expression)
        if index != 2
    )


def _validate_pure_symbol_numeric24_compatibility(
    *,
    examples: list[tuple[str, str]],
    query: str,
    answer: str,
    operator_symbols: set[str],
) -> None:
    """numeric24 直解器が扱える pure symbol かを検証する。"""

    if _uses_operator_symbol_outside_center(query, operator_symbols):
        raise ValueError("pure symbol prompt の query に operator 記号が中心以外で現れています。")

    for lhs, rhs in examples:
        if _uses_operator_symbol_outside_center(lhs, operator_symbols):
            raise ValueError("pure symbol prompt の lhs に operator 記号が中心以外で現れています。")
        if any(char in operator_symbols and char != lhs[2] for char in rhs):
            raise ValueError("pure symbol prompt の example rhs に他 operator の記号が現れています。")

    if any(char in operator_symbols and char != query[2] for char in answer):
        raise ValueError("pure symbol prompt の answer に他 operator の記号が現れています。")


def _collect_digit_symbol_ids(
    *,
    rows: tuple[EncodedObservationRow, ...],
    operator_symbols: set[str],
) -> tuple[str, ...]:
    """digit 割当対象の記号 id を順序つきで返す。"""

    ordered_symbols: list[str] = []
    seen_symbols: set[str] = set()
    for row in rows:
        for symbol_id in row.lhs_symbol_ids + row.rhs_symbol_ids + row.output_symbol_ids:
            if symbol_id in operator_symbols or symbol_id in seen_symbols:
                continue
            seen_symbols.add(symbol_id)
            ordered_symbols.append(symbol_id)
    if len(ordered_symbols) > 10:
        raise ValueError("pure symbol prompt の digit 記号数が 10 を超えています。")
    return tuple(ordered_symbols)


def _normalize_digit_assignment(mapping: dict[str, int]) -> tuple[tuple[str, int], ...]:
    """digit assignment を hashable な正規形へ変換する。"""

    return tuple(sorted(mapping.items()))


def _merge_digit_assignments(
    left: tuple[tuple[str, int], ...],
    right: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...] | None:
    """2 つの partial digit assignment を矛盾なく結合する。"""

    merged = dict(left)
    used_digits = set(merged.values())
    for symbol_id, digit in right:
        existing_digit = merged.get(symbol_id)
        if existing_digit is not None:
            if existing_digit != digit:
                return None
            continue
        if digit in used_digits:
            return None
        merged[symbol_id] = digit
        used_digits.add(digit)
    return _normalize_digit_assignment(merged)


def _join_assignment_sets(
    left_assignments: tuple[tuple[tuple[str, int], ...], ...],
    right_assignments: tuple[tuple[tuple[str, int], ...], ...],
) -> tuple[tuple[tuple[str, int], ...], ...]:
    """2 つの assignment 集合の natural join を返す。"""

    joined_assignments: set[tuple[tuple[str, int], ...]] = set()
    for left in left_assignments:
        for right in right_assignments:
            merged = _merge_digit_assignments(left, right)
            if merged is not None:
                joined_assignments.add(merged)
    return tuple(sorted(joined_assignments))


def _build_numeric_expression(
    row: EncodedObservationRow,
    assignment: dict[str, int],
) -> str:
    """row と digit assignment から concrete な numeric expression を組み立てる。"""

    return (
        f"{assignment[row.lhs_symbol_ids[0]]}"
        f"{assignment[row.lhs_symbol_ids[1]]}"
        f"{row.operator_id}"
        f"{assignment[row.rhs_symbol_ids[0]]}"
        f"{assignment[row.rhs_symbol_ids[1]]}"
    )


def _row_input_digit_symbols(row: EncodedObservationRow) -> tuple[str, ...]:
    """row の入力側で digit 割当対象になる記号を順序つきで返す。"""

    return _unique_symbols(row.lhs_symbol_ids + row.rhs_symbol_ids)


def _enumerate_row_assignments(
    *,
    partial_assignment: tuple[tuple[str, int], ...],
    row: EncodedObservationRow,
    rule_spec: PureSymbolRuleSpec,
    operator_symbols: frozenset[str],
) -> tuple[tuple[tuple[str, int], ...], ...]:
    """1 行ぶんで rule と整合する partial assignment 拡張を返す。"""

    base_assignment = dict(partial_assignment)
    used_digits = set(base_assignment.values())
    row_input_symbols = _row_input_digit_symbols(row)
    unassigned_input_symbols = tuple(
        symbol_id
        for symbol_id in row_input_symbols
        if symbol_id not in base_assignment
    )
    available_digits = tuple(
        digit for digit in range(10)
        if digit not in used_digits
    )

    consistent_assignments: set[tuple[tuple[str, int], ...]] = set()
    for assigned_digits in permutations(available_digits, len(unassigned_input_symbols)):
        candidate_assignment = dict(base_assignment)
        for symbol_id, digit in zip(unassigned_input_symbols, assigned_digits, strict=True):
            candidate_assignment[symbol_id] = digit

        predicted_output = evaluate_numeric_dsl_combo(
            _build_numeric_expression(row, candidate_assignment),
            parse_name=rule_spec.parse_name,
            operation_name=rule_spec.operation_name,
            format_name=rule_spec.format_name,
        )
        if predicted_output is None or len(predicted_output) != len(row.output_symbol_ids):
            continue

        output_assignment = _extend_assignment_with_predicted_output(
            assignment=candidate_assignment,
            observed_output=row.output_symbol_ids,
            predicted_output=predicted_output,
            operator_symbols=operator_symbols,
        )
        if output_assignment is not None:
            consistent_assignments.add(_normalize_digit_assignment(output_assignment))

    return tuple(sorted(consistent_assignments))


def _join_row_assignments(
    *,
    existing_assignments: tuple[tuple[tuple[str, int], ...], ...],
    row: EncodedObservationRow,
    rule_spec: PureSymbolRuleSpec,
    operator_symbols: frozenset[str],
) -> tuple[tuple[tuple[str, int], ...], ...]:
    """既存 assignment 集合へ 1 行ぶんの制約を join する。"""

    joined_assignments: set[tuple[tuple[str, int], ...]] = set()
    for partial_assignment in existing_assignments:
        joined_assignments.update(
            _enumerate_row_assignments(
                partial_assignment=partial_assignment,
                row=row,
                rule_spec=rule_spec,
                operator_symbols=operator_symbols,
            )
        )
    return tuple(sorted(joined_assignments))


def _extend_assignment_with_predicted_output(
    *,
    assignment: dict[str, int],
    observed_output: tuple[str, ...],
    predicted_output: str,
    operator_symbols: frozenset[str],
) -> dict[str, int] | None:
    """予測出力を観測出力へ突き合わせて assignment を拡張する。"""

    output_assignment = dict(assignment)
    output_used_digits = set(output_assignment.values())
    for actual_symbol_id, predicted_char in zip(observed_output, predicted_output, strict=True):
        if actual_symbol_id in operator_symbols:
            if predicted_char != actual_symbol_id:
                return None
            continue
        if not predicted_char.isdigit():
            return None
        predicted_digit = int(predicted_char)
        existing_digit = output_assignment.get(actual_symbol_id)
        if existing_digit is not None:
            if existing_digit != predicted_digit:
                return None
            continue
        if predicted_digit in output_used_digits:
            return None
        output_assignment[actual_symbol_id] = predicted_digit
        output_used_digits.add(predicted_digit)
    return output_assignment


def infer_pure_symbol_rules(problem: EncodedPureSymbolProblem) -> PureSymbolInferenceResult:
    """符号化済み pure symbol 問題に対して exact rule inference を行う。"""

    operator_ids = tuple(dict.fromkeys(row.operator_id for row in problem.rows))
    operator_results, feasible_emissions_by_operator = _enumerate_operator_rule_emissions(
        problem=problem,
        operator_ids=operator_ids,
    )
    local_unsat_operators = tuple(
        result.operator_id
        for result in operator_results
        if not result.feasible_rule_names
    )
    if local_unsat_operators:
        return PureSymbolInferenceResult(
            operator_results=operator_results,
            is_satisfiable=False,
            satisfying_rule_combinations_count=0,
            chosen_rule_by_operator={},
            example_assignment={},
            assignment_count_for_chosen_rules=0,
            assignment_is_ambiguous=False,
            local_unsat_operators=local_unsat_operators,
            global_unsat_reason="local feasible rule が 0 個の operator があります。",
            symbol_digit_masks={},
            equality_groups=(),
        )
    ordered_operator_ids = tuple(
        sorted(
            operator_ids,
            key=lambda operator_id: (
                len(feasible_emissions_by_operator[operator_id]),
                sum(
                    len(emission.local_assignments)
                    for emission in feasible_emissions_by_operator[operator_id]
                ),
                operator_id,
            ),
        )
    )
    search_result = _search_exact_rule_combinations(
        problem=problem,
        feasible_emissions_by_operator=feasible_emissions_by_operator,
        ordered_operator_ids=ordered_operator_ids,
        operator_index=0,
        possible_assignments=((),),
    )
    if search_result.first_satisfying_assignment is None:
        return PureSymbolInferenceResult(
            operator_results=operator_results,
            is_satisfiable=False,
            satisfying_rule_combinations_count=0,
            chosen_rule_by_operator={},
            example_assignment={},
            assignment_count_for_chosen_rules=0,
            assignment_is_ambiguous=False,
            local_unsat_operators=(),
            global_unsat_reason="global digit assignment と整合する rule 組合せがありませんでした。",
            symbol_digit_masks={},
            equality_groups=(),
        )
    completed_assignment = _complete_assignment_for_unbound_symbols(
        problem=problem,
        assignment=search_result.first_satisfying_assignment,
    )

    return PureSymbolInferenceResult(
        operator_results=operator_results,
        is_satisfiable=True,
        satisfying_rule_combinations_count=search_result.satisfying_rule_combinations_count,
        chosen_rule_by_operator=dict(search_result.chosen_rule_by_operator),
        example_assignment=_assignment_to_mapping(completed_assignment),
        assignment_count_for_chosen_rules=search_result.assignment_count_for_chosen_rules,
        assignment_is_ambiguous=search_result.assignment_count_for_chosen_rules > 1,
        local_unsat_operators=(),
        global_unsat_reason=None,
        symbol_digit_masks=_assignment_to_digit_masks(problem, completed_assignment),
        equality_groups=_assignment_to_equality_groups(completed_assignment),
    )


def _enumerate_operator_rule_emissions(
    *,
    problem: EncodedPureSymbolProblem,
    operator_ids: tuple[str, ...],
) -> tuple[tuple[OperatorInferenceResult, ...], dict[str, tuple[OperatorRuleEmissionResult, ...]]]:
    """operator ごとの feasible / rejected rule を列挙する。"""

    operator_results: list[OperatorInferenceResult] = []
    feasible_emissions_by_operator: dict[str, tuple[OperatorRuleEmissionResult, ...]] = {}
    for operator_id in operator_ids:
        feasible_emissions: list[OperatorRuleEmissionResult] = []
        rejected_rule_reasons: dict[str, str] = {}
        feasible_rule_names: list[str] = []
        for rule_spec in PURE_SYMBOL_RULE_SPECS:
            emission = emit_operator_rule_constraints(
                problem=problem,
                operator_id=operator_id,
                rule_spec=rule_spec,
            )
            if emission.is_feasible:
                feasible_emissions.append(emission)
                feasible_rule_names.append(rule_spec.name)
            elif emission.rejection_reason is not None:
                rejected_rule_reasons[rule_spec.name] = emission.rejection_reason
        feasible_emissions_by_operator[operator_id] = tuple(feasible_emissions)
        operator_results.append(
            OperatorInferenceResult(
                operator_id=operator_id,
                feasible_rule_names=tuple(feasible_rule_names),
                rejected_rule_reasons=rejected_rule_reasons,
            )
        )
    return tuple(operator_results), feasible_emissions_by_operator


def _search_exact_rule_combinations(
    *,
    problem: EncodedPureSymbolProblem,
    feasible_emissions_by_operator: dict[str, tuple[OperatorRuleEmissionResult, ...]],
    ordered_operator_ids: tuple[str, ...],
    operator_index: int,
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...],
    chosen_rule_by_operator: tuple[tuple[str, str], ...] = (),
) -> ExactRuleSearchResult:
    """rule 組合せを完全探索し、整合する digit assignment がある枝だけ数える。"""

    if operator_index >= len(ordered_operator_ids):
        if not possible_assignments:
            return ExactRuleSearchResult(
                satisfying_rule_combinations_count=0,
                first_satisfying_assignment=None,
                chosen_rule_by_operator=(),
                assignment_count_for_chosen_rules=0,
            )
        return ExactRuleSearchResult(
            satisfying_rule_combinations_count=1,
            first_satisfying_assignment=possible_assignments[0],
            chosen_rule_by_operator=tuple(sorted(chosen_rule_by_operator)),
            assignment_count_for_chosen_rules=_count_completed_assignments(
                problem=problem,
                possible_assignments=possible_assignments,
            ),
        )

    operator_id = ordered_operator_ids[operator_index]
    satisfying_count = 0
    first_satisfying_assignment: tuple[tuple[str, int], ...] | None = None
    first_chosen_rule_by_operator: tuple[tuple[str, str], ...] = ()
    first_assignment_count_for_chosen_rules = 0
    for emission in feasible_emissions_by_operator[operator_id]:
        next_assignments = _join_assignment_sets(
            possible_assignments,
            emission.local_assignments,
        )
        if not next_assignments:
            continue
        branch_result = _search_exact_rule_combinations(
            problem=problem,
            feasible_emissions_by_operator=feasible_emissions_by_operator,
            ordered_operator_ids=ordered_operator_ids,
            operator_index=operator_index + 1,
            possible_assignments=next_assignments,
            chosen_rule_by_operator=chosen_rule_by_operator + ((operator_id, emission.rule_name),),
        )
        satisfying_count += branch_result.satisfying_rule_combinations_count
        if (
            first_satisfying_assignment is None
            and branch_result.first_satisfying_assignment is not None
        ):
            first_satisfying_assignment = branch_result.first_satisfying_assignment
            first_chosen_rule_by_operator = branch_result.chosen_rule_by_operator
            first_assignment_count_for_chosen_rules = branch_result.assignment_count_for_chosen_rules

    return ExactRuleSearchResult(
        satisfying_rule_combinations_count=satisfying_count,
        first_satisfying_assignment=first_satisfying_assignment,
        chosen_rule_by_operator=first_chosen_rule_by_operator,
        assignment_count_for_chosen_rules=first_assignment_count_for_chosen_rules,
    )


def _assignment_to_digit_masks(
    problem: EncodedPureSymbolProblem,
    assignment: tuple[tuple[str, int], ...],
) -> dict[SymbolId, int]:
    """satisfying assignment を symbol_digit_masks 形式へ変換する。"""

    assigned_digit_by_symbol = dict(assignment)
    digit_masks: dict[SymbolId, int] = {}
    for symbol_id in problem.digit_symbol_ids:
        digit = assigned_digit_by_symbol.get(symbol_id)
        digit_masks[symbol_id] = ALL_DIGIT_MASK if digit is None else (1 << digit)
    return digit_masks


def _assignment_to_equality_groups(
    assignment: tuple[tuple[str, int], ...],
) -> tuple[tuple[SymbolId, ...], ...]:
    """satisfying assignment を digit 等値類へ変換する。"""

    groups_by_digit: dict[int, list[SymbolId]] = {}
    for symbol_id, digit in assignment:
        groups_by_digit.setdefault(digit, []).append(symbol_id)
    return tuple(
        tuple(sorted(group, key=str))
        for _digit, group in sorted(groups_by_digit.items())
    )


def _assignment_to_mapping(
    assignment: tuple[tuple[str, int], ...],
) -> dict[str, int]:
    """assignment を JSON 向けの symbol -> digit 辞書へ変換する。"""

    return {symbol_id: digit for symbol_id, digit in assignment}


def _complete_assignment_for_unbound_symbols(
    *,
    problem: EncodedPureSymbolProblem,
    assignment: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...]:
    """未割当の symbol に残り digit を順に振って具体 assignment を完成させる。"""

    assigned_digit_by_symbol = dict(assignment)
    used_digits = set(assigned_digit_by_symbol.values())
    completed_pairs = list(assignment)
    next_unused_digits = (
        digit for digit in range(10)
        if digit not in used_digits
    )
    for symbol_id in problem.digit_symbol_ids:
        if symbol_id in assigned_digit_by_symbol:
            continue
        digit = next(next_unused_digits)
        completed_pairs.append((symbol_id, digit))
    return tuple(sorted(completed_pairs))


def _count_completed_assignments(
    *,
    problem: EncodedPureSymbolProblem,
    possible_assignments: tuple[tuple[tuple[str, int], ...], ...],
) -> int:
    """部分割当集合から完成済み assignment の総数を数える。"""

    total_symbol_count = len(problem.digit_symbol_ids)
    completed_assignment_count = 0
    for partial_assignment in possible_assignments:
        assigned_symbol_count = len(partial_assignment)
        unbound_symbol_count = total_symbol_count - assigned_symbol_count
        available_digit_count = 10 - assigned_symbol_count
        completed_assignment_count += perm(available_digit_count, unbound_symbol_count)
    return completed_assignment_count


def _build_initial_constraint_state(problem: EncodedPureSymbolProblem) -> ConstraintState:
    """symbol ごとに 0-9 全許容の初期制約状態を作る。"""

    symbol_ids = _problem_symbol_ids(problem)
    return ConstraintState.from_masks(
        {symbol_id: set(range(10)) for symbol_id in symbol_ids}
    )


def _problem_symbol_ids(problem: EncodedPureSymbolProblem) -> tuple[str, ...]:
    """問題に含まれる非演算子 symbol id を順序つきで集める。"""

    ordered_symbols: list[str] = []
    seen_symbols: set[str] = set()
    for row in problem.rows:
        for symbol_id in row.lhs_symbol_ids + row.rhs_symbol_ids + row.output_symbol_ids:
            if symbol_id in seen_symbols:
                continue
            seen_symbols.add(symbol_id)
            ordered_symbols.append(symbol_id)
    return tuple(ordered_symbols)


def _search_exact_global_states(
    *,
    state: ConstraintState,
    feasible_emissions_by_operator: dict[str, tuple[OperatorRuleEmissionResult, ...]],
    ordered_operator_ids: tuple[str, ...],
    operator_index: int,
) -> tuple[int, ConstraintState | None]:
    """operator rule の組合せを完全探索して satisfiable な数を数える。"""

    if operator_index >= len(ordered_operator_ids):
        return 1, state

    operator_id = ordered_operator_ids[operator_index]
    satisfying_count = 0
    first_satisfying_state: ConstraintState | None = None
    for emission in feasible_emissions_by_operator[operator_id]:
        next_state = _apply_constraint_primitives(state, emission.constraint_primitives)
        if not next_state.is_consistent:
            continue
        branch_count, branch_state = _search_exact_global_states(
            state=next_state,
            feasible_emissions_by_operator=feasible_emissions_by_operator,
            ordered_operator_ids=ordered_operator_ids,
            operator_index=operator_index + 1,
        )
        satisfying_count += branch_count
        if first_satisfying_state is None and branch_state is not None:
            first_satisfying_state = branch_state

    return satisfying_count, first_satisfying_state


def _apply_constraint_primitives(
    state: ConstraintState,
    constraint_primitives: tuple[DigitMaskConstraint | EqualConstraint | NotEqualConstraint | MapEdgeConstraint, ...],
) -> ConstraintState:
    """constraint primitive 列を順に適用する。"""

    next_state = state
    for primitive in constraint_primitives:
        if isinstance(primitive, DigitMaskConstraint):
            next_state = next_state.apply_digit_mask(primitive.symbol_id, primitive.digit_mask)
        elif isinstance(primitive, EqualConstraint):
            next_state = next_state.apply_equal(primitive.left_symbol_id, primitive.right_symbol_id)
        elif isinstance(primitive, NotEqualConstraint):
            next_state = next_state.apply_not_equal(primitive.left_symbol_id, primitive.right_symbol_id)
        elif isinstance(primitive, MapEdgeConstraint):
            next_state = next_state.apply_map_edge(
                primitive.table_id,
                primitive.source_symbol_id,
                primitive.target_symbol_id,
            )
        else:
            raise TypeError(f"unsupported constraint primitive: {type(primitive)!r}")
        if not next_state.is_consistent:
            return next_state
    return next_state


def _symbol_digit_masks(state: ConstraintState) -> dict[SymbolId, int]:
    """各 symbol の現在 digit mask を返す。"""

    return {
        symbol_id: state.mask_of(symbol_id)
        for symbol_id in state._parent
    }


def _equality_groups(state: ConstraintState) -> tuple[tuple[SymbolId, ...], ...]:
    """現在の union-find 等値類を返す。"""

    groups: dict[SymbolId, list[SymbolId]] = {}
    for symbol_id in state._parent:
        root = state._root_of(symbol_id)
        groups.setdefault(root, []).append(symbol_id)
    return tuple(
        tuple(sorted(group, key=str))
        for _root, group in sorted(groups.items(), key=lambda item: str(item[0]))
    )


def analyze_pure_symbol_rule_problem_frame(
    problem_frame: pd.DataFrame,
) -> PureSymbolInferenceDatasetAnalysis:
    """problem frame 全体に pure symbol rule inference を適用して集計する。"""

    result_records: list[dict[str, object]] = []
    operator_rule_support_records: list[dict[str, object]] = []
    for row in problem_frame.itertuples(index=False):
        prompt = getattr(row, "prompt", "")
        answer = getattr(row, "answer", "")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        parsed = _parse_prompt(prompt)
        if parsed is None:
            continue
        examples, query = parsed
        if not examples or len(query) != 5 or any(len(lhs) != 5 for lhs, _ in examples):
            continue
        if examples[0][0].isdigit():
            continue

        started_at = perf_counter()
        row_id = str(getattr(row, "id", len(result_records)))
        try:
            encoded_problem = encode_pure_symbol_prompt(prompt, answer=answer)
            inference_result = infer_pure_symbol_rules(encoded_problem)
        except ValueError as error:
            elapsed_seconds = perf_counter() - started_at
            result_records.append(
                {
                    "id": row_id,
                    "is_satisfiable": False,
                    "coverage_status": "unsupported_prompt",
                    "elapsed_seconds": elapsed_seconds,
                    "satisfying_rule_combinations_count": 0,
                    "chosen_rule_by_operator": None,
                    "example_assignment": None,
                    "assignment_count_for_chosen_rules": 0,
                    "assignment_is_ambiguous": False,
                    "global_unsat_reason": str(error),
                    "local_unsat_operator_count": 0,
                    "operator_count": 0,
                }
            )
            continue

        elapsed_seconds = perf_counter() - started_at
        coverage_status = "global_covered" if inference_result.is_satisfiable else "uncovered"
        result_records.append(
            {
                "id": row_id,
                "is_satisfiable": inference_result.is_satisfiable,
                "coverage_status": coverage_status,
                "elapsed_seconds": elapsed_seconds,
                "satisfying_rule_combinations_count": inference_result.satisfying_rule_combinations_count,
                "chosen_rule_by_operator": (
                    inference_result.chosen_rule_by_operator if inference_result.is_satisfiable else None
                ),
                "example_assignment": (
                    inference_result.example_assignment if inference_result.is_satisfiable else None
                ),
                "assignment_count_for_chosen_rules": inference_result.assignment_count_for_chosen_rules,
                "assignment_is_ambiguous": inference_result.assignment_is_ambiguous,
                "global_unsat_reason": inference_result.global_unsat_reason,
                "local_unsat_operator_count": len(inference_result.local_unsat_operators),
                "operator_count": len(inference_result.operator_results),
            }
        )
        for operator_result in inference_result.operator_results:
            for feasible_rule_name in operator_result.feasible_rule_names:
                operator_rule_support_records.append(
                    {
                        "id": row_id,
                        "operator_id": operator_result.operator_id,
                        "rule_name": feasible_rule_name,
                    }
                )

    results_frame = pd.DataFrame(result_records)
    operator_rule_support_frame = pd.DataFrame(operator_rule_support_records)
    prompt_count = int(len(results_frame))
    global_covered_count = int(
        results_frame["is_satisfiable"].sum()
    ) if not results_frame.empty else 0
    uncovered_count = prompt_count - global_covered_count
    unsupported_count = int(
        (results_frame["coverage_status"] == "unsupported_prompt").sum()
    ) if not results_frame.empty else 0
    supported_count = prompt_count - unsupported_count
    supported_unsat_count = supported_count - global_covered_count
    elapsed_summary = _summarize_elapsed_seconds(results_frame)
    summary = {
        "prompt_count": prompt_count,
        "supported_count": supported_count,
        "global_covered_count": global_covered_count,
        "supported_unsat_count": supported_unsat_count,
        "uncovered_count": uncovered_count,
        "unsupported_count": unsupported_count,
        **elapsed_summary,
    }
    return PureSymbolInferenceDatasetAnalysis(
        summary=summary,
        results_frame=results_frame,
        operator_rule_support_frame=operator_rule_support_frame,
    )


def _summarize_elapsed_seconds(results_frame: pd.DataFrame) -> dict[str, float]:
    """results frame から elapsed_seconds の summary を組み立てる。"""

    if results_frame.empty or "elapsed_seconds" not in results_frame.columns:
        return {
            "elapsed_seconds_total": 0.0,
            "elapsed_seconds_mean": 0.0,
            "elapsed_seconds_median": 0.0,
            "elapsed_seconds_max": 0.0,
            "elapsed_seconds_p95": 0.0,
        }

    elapsed = results_frame["elapsed_seconds"].astype(float)
    return {
        "elapsed_seconds_total": float(elapsed.sum()),
        "elapsed_seconds_mean": float(elapsed.mean()),
        "elapsed_seconds_median": float(elapsed.median()),
        "elapsed_seconds_max": float(elapsed.max()),
        "elapsed_seconds_p95": float(elapsed.quantile(0.95)),
    }


__all__ = [
    "analyze_pure_symbol_rule_problem_frame",
    "ConstraintState",
    "DigitMaskConstraint",
    "EncodedObservationRow",
    "EncodedPureSymbolProblem",
    "EqualConstraint",
    "infer_pure_symbol_rules",
    "MapEdgeConstraint",
    "NotEqualConstraint",
    "OperatorRuleEmissionResult",
    "OperatorInferenceResult",
    "PureSymbolInferenceDatasetAnalysis",
    "PureSymbolInferenceResult",
    "PURE_SYMBOL_RULE_SPECS",
    "PURE_SYMBOL_RULE_SPECS_BY_NAME",
    "PureSymbolRuleSlot",
    "PureSymbolRuleSpec",
    "encode_pure_symbol_prompt",
    "emit_operator_rule_constraints",
]
