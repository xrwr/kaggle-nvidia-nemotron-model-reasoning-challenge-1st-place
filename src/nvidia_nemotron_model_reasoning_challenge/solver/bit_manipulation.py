from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from itertools import combinations, combinations_with_replacement, product

MASK_8BIT = 0xFF
TRUTH_TABLE_MASK = (1 << 256) - 1
BIT_EXAMPLE_PATTERN = re.compile(r"([01]{8})\s*->\s*([01]{8})")
BIT_QUERY_PATTERN = re.compile(r"Now, determine the output for:\s*([01]{8})")
BIT_ROTATE_RIGHT_REPR_PATTERN = re.compile(r"\bror([1-7])\(")


@dataclass(frozen=True)
class BitManipulationSolveResult:
    prediction: str | None
    expr_repr: str | None
    status: str
    cost: int | None
    search_depth_used: int
    num_examples: int
    num_candidate_programs: int


@dataclass(frozen=True)
class _PerBitGateRule:
    repr: str
    example_bits: tuple[int, ...]
    query_bit: int
    family_rank: int


@dataclass(frozen=True)
class _PerBitGateSolveResult:
    prediction: str
    expr_repr: str
    cost: int
    bit_rules: tuple[_PerBitGateRule, ...]


@dataclass(frozen=True)
class _SharedNode:
    expr: str
    bitplanes: tuple[int, ...]
    layer_rank: int
    node_count: int
    family: str

    @property
    def cost_key(self) -> tuple[int, int]:
        return (self.layer_rank, self.node_count)

    @property
    def cost(self) -> int:
        return self.layer_rank * 1_000_000 + self.node_count * 1_000


@dataclass(frozen=True)
class _ProblemMatch:
    expr_repr: str
    query_value: int
    cost_key: tuple[int, int]
    cost: int
    search_depth_used: int


@dataclass(frozen=True)
class _BitExpression:
    repr: str
    values: tuple[int, ...]
    query_value: int
    depth: int
    node_count: int
    operator_names: frozenset[str]
    shift_amounts: frozenset[int]

    @property
    def priority(self) -> tuple[int, int, int, int, str]:
        return (
            self.depth,
            self.node_count,
            len(self.operator_names),
            len(self.shift_amounts),
            self.repr,
        )

    @property
    def cost(self) -> int:
        return (
            self.depth * 1_000_000
            + self.node_count * 10_000
            + len(self.operator_names) * 100
            + len(self.shift_amounts)
        )


def solve_bit_manipulation(prompt: str) -> str | None:
    """DSL ベースの探索で bit manipulation puzzle を解く。"""

    result = solve_bit_manipulation_details(prompt)
    return result.prediction


def solve_bit_manipulation_details(prompt: str) -> BitManipulationSolveResult:
    """shared-expression 探索で bit manipulation puzzle の結果を返す。"""

    parsed = parse_bit_manipulation_prompt(prompt)
    if parsed is None:
        return BitManipulationSolveResult(
            prediction=None,
            expr_repr=None,
            status="no_candidate",
            cost=None,
            search_depth_used=0,
            num_examples=0,
            num_candidate_programs=0,
        )

    examples, query_input = parsed
    target_values = tuple(output_value for _, output_value in examples)
    example_inputs = tuple(input_value for input_value, _ in examples)

    nonconst_matches = _collect_matching_nonconst_candidates(
        example_inputs=example_inputs,
        target_values=target_values,
        query_input=query_input,
    )
    nonconst_status, selected_nonconst = _classify_match_set(nonconst_matches)
    if selected_nonconst is not None:
        return BitManipulationSolveResult(
            prediction=format(selected_nonconst.query_value, "08b"),
            expr_repr=selected_nonconst.expr_repr,
            status="solved_unique",
            cost=selected_nonconst.cost,
            search_depth_used=selected_nonconst.search_depth_used,
            num_examples=len(examples),
            num_candidate_programs=len(nonconst_matches),
        )
    if nonconst_status == "ambiguous":
        return BitManipulationSolveResult(
            prediction=None,
            expr_repr=None,
            status="ambiguous",
            cost=None,
            search_depth_used=min(match.search_depth_used for match in nonconst_matches),
            num_examples=len(examples),
            num_candidate_programs=len(nonconst_matches),
        )

    const_matches = _collect_const_matches(
        base_nodes=_iter_nonconst_candidate_nodes(),
        example_inputs=example_inputs,
        target_values=target_values,
        query_input=query_input,
    )
    const_status, selected_const = _classify_match_set(const_matches)
    if selected_const is not None:
        return BitManipulationSolveResult(
            prediction=format(selected_const.query_value, "08b"),
            expr_repr=selected_const.expr_repr,
            status="solved_unique",
            cost=selected_const.cost,
            search_depth_used=selected_const.search_depth_used,
            num_examples=len(examples),
            num_candidate_programs=len(const_matches),
        )
    if const_status == "ambiguous":
        return BitManipulationSolveResult(
            prediction=None,
            expr_repr=None,
            status="ambiguous",
            cost=None,
            search_depth_used=min(match.search_depth_used for match in const_matches),
            num_examples=len(examples),
            num_candidate_programs=len(const_matches),
        )

    return BitManipulationSolveResult(
        prediction=None,
        expr_repr=None,
        status="no_match",
        cost=None,
        search_depth_used=4,
        num_examples=len(examples),
        num_candidate_programs=0,
    )


def _build_bit_manipulation_result(
    expression: _BitExpression,
    num_examples: int,
) -> BitManipulationSolveResult:
    """採用した 1 本の候補から返却用の結果を組み立てる。"""

    return BitManipulationSolveResult(
        prediction=format(expression.query_value, "08b"),
        expr_repr=format_bit_expression_repr(expression.repr),
        status="solved_unique",
        cost=expression.cost,
        search_depth_used=expression.depth,
        num_examples=num_examples,
        num_candidate_programs=1,
    )


def format_bit_expression_repr(expr_repr: str) -> str:
    """回転表記を左回転 `rol` へ正規化した表示名を返す。"""

    def _replace(match: re.Match[str]) -> str:
        shift_amount = int(match.group(1))
        return f"rol{8 - shift_amount}("

    return BIT_ROTATE_RIGHT_REPR_PATTERN.sub(_replace, expr_repr)


def _collect_matching_nonconst_candidates(
    *,
    example_inputs: tuple[int, ...],
    target_values: tuple[int, ...],
    query_input: int,
) -> list[_ProblemMatch]:
    """定数なし候補のうち例題全一致したものを集める。"""

    matches: list[_ProblemMatch] = []
    for node in _iter_nonconst_candidate_nodes():
        if _node_values_for_inputs(node, example_inputs) != target_values:
            continue
        matches.append(
            _ProblemMatch(
                expr_repr=node.expr,
                query_value=_node_value_at_input(node, query_input),
                cost_key=node.cost_key,
                cost=node.cost,
                search_depth_used=node.layer_rank,
            )
        )
    return matches


def _collect_const_matches(
    *,
    base_nodes: tuple[_SharedNode, ...],
    example_inputs: tuple[int, ...],
    target_values: tuple[int, ...],
    query_input: int,
) -> list[_ProblemMatch]:
    """各 base 候補に対して problem-local な const wrap を試す。"""

    matches: list[_ProblemMatch] = []
    inference_specs = (
        (
            "xor",
            _infer_xor_mask,
            lambda expr, mask: f"xor({expr}, const({format(mask, '08b')}))",
            4,
        ),
        (
            "and",
            _infer_and_mask,
            lambda expr, mask: f"and({expr}, const({format(mask, '08b')}))",
            4,
        ),
        (
            "or",
            _infer_or_mask,
            lambda expr, mask: f"or({expr}, const({format(mask, '08b')}))",
            4,
        ),
        (
            "not_xor",
            _infer_xor_mask,
            lambda expr, mask: f"not(xor({expr}, const({format(mask, '08b')})))",
            5,
        ),
        (
            "not_and",
            _infer_and_mask,
            lambda expr, mask: f"not(and({expr}, const({format(mask, '08b')})))",
            5,
        ),
        (
            "not_or",
            _infer_or_mask,
            lambda expr, mask: f"not(or({expr}, const({format(mask, '08b')})))",
            5,
        ),
    )
    for node in base_nodes:
        base_values = _node_values_for_inputs(node, example_inputs)
        query_value = _node_value_at_input(node, query_input)
        for family_name, infer_mask, repr_builder, layer_rank in inference_specs:
            mask_value = infer_mask(
                base_values=base_values,
                target_values=target_values,
                query_value=query_value,
            )
            if mask_value is None:
                continue
            if family_name == "xor":
                prediction = query_value ^ mask_value
            elif family_name == "and":
                prediction = query_value & mask_value
            elif family_name == "or":
                prediction = query_value | mask_value
            elif family_name == "not_xor":
                prediction = _not_bits(query_value ^ mask_value)
            elif family_name == "not_and":
                prediction = _not_bits(query_value & mask_value)
            else:
                prediction = _not_bits(query_value | mask_value)
            matches.append(
                _ProblemMatch(
                    expr_repr=repr_builder(node.expr, mask_value),
                    query_value=prediction,
                    cost_key=(layer_rank, node.node_count + 1),
                    cost=layer_rank * 1_000_000 + (node.node_count + 1) * 1_000,
                    search_depth_used=layer_rank,
                )
            )
    return matches


def _classify_match_set(matches: list[_ProblemMatch]) -> tuple[str, _ProblemMatch | None]:
    """一致候補集合を `solved_unique / ambiguous / no_match` に分類する。"""

    if not matches:
        return "no_match", None
    best_cost_key = min(match.cost_key for match in matches)
    best_matches = [match for match in matches if match.cost_key == best_cost_key]
    query_values = {match.query_value for match in best_matches}
    if len(query_values) != 1:
        return "ambiguous", None
    return "solved_unique", min(best_matches, key=lambda match: match.expr_repr)


def _select_consensus_match(matches: list[_ProblemMatch]) -> _ProblemMatch | None:
    """後方互換のため、unique な代表候補だけを返す。"""

    _, selected_match = _classify_match_set(matches)
    return selected_match


def _iter_nonconst_candidate_nodes() -> tuple[_SharedNode, ...]:
    """default solver が探索する定数なし候補を順に返す。"""

    return (
        _build_shared_source_bank()
        + _build_shared_binary_core_bank()
        + _build_shared_ternary_core_bank()
        + _build_shared_wrap_bank()
    )


@cache
def _build_shared_source_bank() -> tuple[_SharedNode, ...]:
    """source bank を semantic dedup 付きで構築する。"""

    registry: dict[tuple[int, ...], _SharedNode] = {}
    _register_shared_node(
        registry,
        _SharedNode(
            expr="x",
            bitplanes=_bitplanes_from_unary_function(lambda value: value),
            layer_rank=1,
            node_count=1,
            family="source",
        ),
    )
    _register_shared_node(
        registry,
        _SharedNode(
            expr="not(x)",
            bitplanes=_bitplanes_from_unary_function(_not_bits),
            layer_rank=1,
            node_count=1,
            family="source",
        ),
    )
    for shift_amount in range(1, 8):
        for expr, func in (
            (f"shl{shift_amount}(x)", lambda value, k=shift_amount: _shift_left(value, k)),
            (f"shr{shift_amount}(x)", lambda value, k=shift_amount: _shift_right(value, k)),
            (f"rol{shift_amount}(x)", lambda value, k=shift_amount: _rotate_left(value, k)),
        ):
            node = _SharedNode(
                expr=expr,
                bitplanes=_bitplanes_from_unary_function(func),
                layer_rank=1,
                node_count=1,
                family="source",
            )
            _register_shared_node(registry, node)
            _register_shared_node(
                registry,
                _SharedNode(
                    expr=f"not({expr})",
                    bitplanes=_apply_not_bitplanes(node.bitplanes),
                    layer_rank=1,
                    node_count=1,
                    family="source",
                ),
            )
    return tuple(sorted(registry.values(), key=lambda node: (node.cost_key, node.expr)))


@cache
def _build_shared_binary_core_bank() -> tuple[_SharedNode, ...]:
    """source-only binary core を構築する。"""

    registry: dict[tuple[int, ...], _SharedNode] = {}
    source_nodes = _build_shared_source_bank()
    for left_index, left_node in enumerate(source_nodes):
        for right_node in source_nodes[left_index + 1 :]:
            for operator_name, operator in _shared_binary_specs():
                _register_shared_node(
                    registry,
                    _SharedNode(
                        expr=f"{operator_name}({left_node.expr}, {right_node.expr})",
                        bitplanes=operator(left_node.bitplanes, right_node.bitplanes),
                        layer_rank=2,
                        node_count=left_node.node_count + right_node.node_count + 1,
                        family="binary_core",
                    ),
                )
    return tuple(sorted(registry.values(), key=lambda node: (node.cost_key, node.expr)))


@cache
def _build_shared_ternary_core_bank() -> tuple[_SharedNode, ...]:
    """source-only ternary core を構築する。"""

    registry: dict[tuple[int, ...], _SharedNode] = {}
    source_nodes = _build_shared_source_bank()

    for first_node, second_node, third_node in combinations(source_nodes, 3):
        for operator_name, operator in _shared_symmetric_ternary_specs():
            _register_shared_node(
                registry,
                _SharedNode(
                    expr=f"{operator_name}({first_node.expr}, {second_node.expr}, {third_node.expr})",
                    bitplanes=operator(first_node.bitplanes, second_node.bitplanes, third_node.bitplanes),
                    layer_rank=2,
                    node_count=first_node.node_count + second_node.node_count + third_node.node_count + 1,
                    family="ternary_core",
                ),
            )

    source_count = len(source_nodes)
    for first_index in range(source_count):
        first_node = source_nodes[first_index]
        for second_index in range(source_count):
            if second_index == first_index:
                continue
            second_node = source_nodes[second_index]
            for third_index in range(source_count):
                if third_index == first_index or third_index == second_index:
                    continue
                third_node = source_nodes[third_index]
                for operator_name, operator in _shared_ordered_ternary_specs():
                    _register_shared_node(
                        registry,
                        _SharedNode(
                            expr=f"{operator_name}({first_node.expr}, {second_node.expr}, {third_node.expr})",
                            bitplanes=operator(first_node.bitplanes, second_node.bitplanes, third_node.bitplanes),
                            layer_rank=2,
                            node_count=first_node.node_count + second_node.node_count + third_node.node_count + 1,
                            family="ternary_core",
                        ),
                    )
    return tuple(sorted(registry.values(), key=lambda node: (node.cost_key, node.expr)))


@cache
def _build_shared_wrap_bank() -> tuple[_SharedNode, ...]:
    """`not(core)` と `bin(source, binary_core)` 系の shallow wrap を構築する。"""

    registry: dict[tuple[int, ...], _SharedNode] = {}
    source_nodes = _build_shared_source_bank()
    binary_nodes = _build_shared_binary_core_bank()
    binary_wrap_input_nodes: list[_SharedNode] = []

    for node in binary_nodes:
        negated_node = _SharedNode(
            expr=f"not({node.expr})",
            bitplanes=_apply_not_bitplanes(node.bitplanes),
            layer_rank=3,
            node_count=node.node_count + 1,
            family="wrap",
        )
        _register_shared_node(registry, negated_node)
        binary_wrap_input_nodes.append(node)
        binary_wrap_input_nodes.append(negated_node)

    for source_node in source_nodes:
        for core_node in binary_wrap_input_nodes:
            for operator_name, operator in _shared_binary_specs():
                _register_shared_node(
                    registry,
                    _SharedNode(
                        expr=f"{operator_name}({source_node.expr}, {core_node.expr})",
                        bitplanes=operator(source_node.bitplanes, core_node.bitplanes),
                        layer_rank=3,
                        node_count=source_node.node_count + core_node.node_count + 1,
                        family="wrap",
                    ),
                )
    return tuple(sorted(registry.values(), key=lambda node: (node.cost_key, node.expr)))


def _register_shared_node(
    registry: dict[tuple[int, ...], _SharedNode],
    node: _SharedNode,
) -> None:
    """同じ semantic table では最小 cost の node だけを残す。"""

    current = registry.get(node.bitplanes)
    if current is None or node.cost_key < current.cost_key or (
        node.cost_key == current.cost_key and node.expr < current.expr
    ):
        registry[node.bitplanes] = node


def _bitplanes_from_unary_function(function: callable) -> tuple[int, ...]:
    """整数 unary 関数を 8 本の bitplane に変換する。"""

    bitplanes = [0] * 8
    for input_value in range(256):
        output_value = function(input_value)
        input_mask = 1 << input_value
        for bit_index in range(8):
            if output_value & (1 << (7 - bit_index)):
                bitplanes[bit_index] |= input_mask
    return tuple(bitplanes)


def _apply_not_bitplanes(bitplanes: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(TRUTH_TABLE_MASK ^ plane for plane in bitplanes)


def _shared_binary_specs() -> tuple[tuple[str, callable], ...]:
    return (
        ("xor", lambda left, right: tuple(left_plane ^ right_plane for left_plane, right_plane in zip(left, right, strict=True))),
        ("and", lambda left, right: tuple(left_plane & right_plane for left_plane, right_plane in zip(left, right, strict=True))),
        ("or", lambda left, right: tuple(left_plane | right_plane for left_plane, right_plane in zip(left, right, strict=True))),
    )


def _shared_symmetric_ternary_specs() -> tuple[tuple[str, callable], ...]:
    return (
        (
            "maj",
            lambda first, second, third: tuple(
                (first_plane & second_plane) | (first_plane & third_plane) | (second_plane & third_plane)
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
        (
            "par3",
            lambda first, second, third: tuple(
                first_plane ^ second_plane ^ third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
    )


def _shared_ordered_ternary_specs() -> tuple[tuple[str, callable], ...]:
    def _choice(
        selector: tuple[int, ...],
        when_true: tuple[int, ...],
        when_false: tuple[int, ...],
    ) -> tuple[int, ...]:
        return tuple(
            (selector_plane & true_plane) | ((TRUTH_TABLE_MASK ^ selector_plane) & false_plane)
            for selector_plane, true_plane, false_plane in zip(selector, when_true, when_false, strict=True)
        )

    def _select_nand_xnor(
        selector: tuple[int, ...],
        first: tuple[int, ...],
        second: tuple[int, ...],
    ) -> tuple[int, ...]:
        return tuple(
            (selector_plane & (TRUTH_TABLE_MASK ^ (first_plane & second_plane)))
            | ((TRUTH_TABLE_MASK ^ selector_plane) & (TRUTH_TABLE_MASK ^ (first_plane ^ second_plane)))
            for selector_plane, first_plane, second_plane in zip(selector, first, second, strict=True)
        )

    return (
        ("ch", _choice),
        ("sel_nand_xnor", _select_nand_xnor),
        (
            "ao",
            lambda first, second, third: tuple(
                (first_plane & second_plane) | third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
        (
            "oa",
            lambda first, second, third: tuple(
                (first_plane | second_plane) & third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
        (
            "ax",
            lambda first, second, third: tuple(
                (first_plane & second_plane) ^ third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
        (
            "ox",
            lambda first, second, third: tuple(
                (first_plane | second_plane) ^ third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
        (
            "xa",
            lambda first, second, third: tuple(
                (first_plane ^ second_plane) & third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
        (
            "xo",
            lambda first, second, third: tuple(
                (first_plane ^ second_plane) | third_plane
                for first_plane, second_plane, third_plane in zip(first, second, third, strict=True)
            ),
        ),
    )


def _node_values_for_inputs(
    node: _SharedNode,
    inputs: tuple[int, ...],
) -> tuple[int, ...]:
    return tuple(_node_value_at_input(node, input_value) for input_value in inputs)


def _node_value_at_input(node: _SharedNode, input_value: int) -> int:
    input_mask = 1 << input_value
    output_value = 0
    for plane in node.bitplanes:
        output_value = (output_value << 1) | int((plane & input_mask) > 0)
    return output_value


def _solve_per_bit_gate_fallback(
    examples: list[tuple[int, int]],
    query_input: int,
) -> _PerBitGateSolveResult | None:
    """各 output bit を独立な boolean gate として復元する fallback。"""

    input_columns, target_columns, query_bits = _extract_example_bit_columns(
        examples,
        query_input,
    )
    selected_rules: list[_PerBitGateRule] = []
    prediction_bits: list[int] = []

    for target_column in target_columns:
        rule = _find_first_matching_per_bit_gate(
            target_bits=target_column,
            input_columns=input_columns,
            query_bits=query_bits,
        )
        if rule is None:
            return None
        selected_rules.append(rule)
        prediction_bits.append(rule.query_bit)

    prediction_value = 0
    for bit_value in prediction_bits:
        prediction_value = (prediction_value << 1) | bit_value

    expr_repr = _format_per_bit_gate_expr(selected_rules)
    cost = 6_000_000 + sum(rule.family_rank for rule in selected_rules)
    return _PerBitGateSolveResult(
        prediction=format(prediction_value, "08b"),
        expr_repr=expr_repr,
        cost=cost,
        bit_rules=tuple(selected_rules),
    )


def _extract_example_bit_columns(
    examples: list[tuple[int, int]],
    query_input: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """例題と query を bit position ごとの列に変換する。"""

    input_columns = tuple(
        tuple((input_value >> (7 - bit_index)) & 1 for input_value, _ in examples)
        for bit_index in range(8)
    )
    target_columns = tuple(
        tuple((output_value >> (7 - bit_index)) & 1 for _, output_value in examples)
        for bit_index in range(8)
    )
    query_bits = tuple((query_input >> (7 - bit_index)) & 1 for bit_index in range(8))
    return input_columns, target_columns, query_bits


def _find_first_matching_per_bit_gate(
    *,
    target_bits: tuple[int, ...],
    input_columns: tuple[tuple[int, ...], ...],
    query_bits: tuple[int, ...],
) -> _PerBitGateRule | None:
    """固定順で列挙した per-bit gate 候補から最初の一致を返す。"""

    for candidate in _iter_per_bit_gate_candidates(
        input_columns=input_columns,
        query_bits=query_bits,
    ):
        if candidate.example_bits == target_bits:
            return candidate
    return None


def _iter_per_bit_gate_candidates(
    *,
    input_columns: tuple[tuple[int, ...], ...],
    query_bits: tuple[int, ...],
):
    """per-bit fallback の候補 rule を探索順どおりに列挙する。"""

    example_count = len(input_columns[0])

    yield _PerBitGateRule(
        repr="const0",
        example_bits=(0,) * example_count,
        query_bit=0,
        family_rank=0,
    )
    yield _PerBitGateRule(
        repr="const1",
        example_bits=(1,) * example_count,
        query_bit=1,
        family_rank=0,
    )

    for bit_index in range(8):
        yield _PerBitGateRule(
            repr=f"b{bit_index}",
            example_bits=input_columns[bit_index],
            query_bit=query_bits[bit_index],
            family_rank=1,
        )

    for bit_index in range(8):
        yield _PerBitGateRule(
            repr=f"not(b{bit_index})",
            example_bits=tuple(1 - bit_value for bit_value in input_columns[bit_index]),
            query_bit=1 - query_bits[bit_index],
            family_rank=2,
        )

    symmetric_binary_specs = ("and", "or", "xor", "xnor", "nand", "nor")
    for gate_name in symmetric_binary_specs:
        for input_indices in combinations_with_replacement(range(8), 2):
            yield _build_per_bit_gate_rule(
                gate_name=gate_name,
                input_indices=input_indices,
                input_columns=input_columns,
                query_bits=query_bits,
                family_rank=3,
            )

    asymmetric_binary_specs = ("andn", "andn_rev", "orn", "orn_rev")
    for gate_name in asymmetric_binary_specs:
        for input_indices in product(range(8), repeat=2):
            yield _build_per_bit_gate_rule(
                gate_name=gate_name,
                input_indices=input_indices,
                input_columns=input_columns,
                query_bits=query_bits,
                family_rank=3,
            )

    symmetric_ternary_specs = ("maj", "par3")
    for gate_name in symmetric_ternary_specs:
        for input_indices in combinations_with_replacement(range(8), 3):
            yield _build_per_bit_gate_rule(
                gate_name=gate_name,
                input_indices=input_indices,
                input_columns=input_columns,
                query_bits=query_bits,
                family_rank=4,
            )

    ordered_ternary_specs = ("cho", "ao", "oa", "ax", "ox", "xa", "xo")
    for gate_name in ordered_ternary_specs:
        for input_indices in product(range(8), repeat=3):
            yield _build_per_bit_gate_rule(
                gate_name=gate_name,
                input_indices=input_indices,
                input_columns=input_columns,
                query_bits=query_bits,
                family_rank=4,
            )

    ordered_quaternary_specs = ("aoa", "oao", "par4", "xx", "axa")
    for gate_name in ordered_quaternary_specs:
        for input_indices in product(range(8), repeat=4):
            yield _build_per_bit_gate_rule(
                gate_name=gate_name,
                input_indices=input_indices,
                input_columns=input_columns,
                query_bits=query_bits,
                family_rank=5,
            )


def _build_per_bit_gate_rule(
    *,
    gate_name: str,
    input_indices: tuple[int, ...],
    input_columns: tuple[tuple[int, ...], ...],
    query_bits: tuple[int, ...],
    family_rank: int,
) -> _PerBitGateRule:
    """指定 gate と入力 bit index から per-bit rule 候補を組み立てる。"""

    example_count = len(input_columns[0])
    example_bits = tuple(
        _evaluate_per_bit_gate(
            gate_name,
            tuple(input_columns[input_index][example_index] for input_index in input_indices),
        )
        for example_index in range(example_count)
    )
    query_bit = _evaluate_per_bit_gate(
        gate_name,
        tuple(query_bits[input_index] for input_index in input_indices),
    )
    args_text = ", ".join(f"b{input_index}" for input_index in input_indices)
    return _PerBitGateRule(
        repr=f"{gate_name}({args_text})",
        example_bits=example_bits,
        query_bit=query_bit,
        family_rank=family_rank,
    )


def _evaluate_per_bit_gate(
    gate_name: str,
    inputs: tuple[int, ...],
) -> int:
    """1 bit 入力列に対して gate を評価する。"""

    if gate_name == "xnor":
        first, second = inputs
        return 1 - (first ^ second)
    if gate_name == "andn":
        first, second = inputs
        return first & (1 - second)
    if gate_name == "andn_rev":
        first, second = inputs
        return (1 - first) & second
    if gate_name == "orn":
        first, second = inputs
        return first | (1 - second)
    if gate_name == "orn_rev":
        first, second = inputs
        return (1 - first) | second
    if gate_name == "and":
        first, second = inputs
        return first & second
    if gate_name == "or":
        first, second = inputs
        return first | second
    if gate_name == "xor":
        first, second = inputs
        return first ^ second
    if gate_name == "nand":
        first, second = inputs
        return 1 - (first & second)
    if gate_name == "nor":
        first, second = inputs
        return 1 - (first | second)
    if gate_name == "maj":
        first, second, third = inputs
        return 1 if (first + second + third) >= 2 else 0
    if gate_name == "cho":
        selector, when_true, when_false = inputs
        return when_true if selector else when_false
    if gate_name == "par3":
        first, second, third = inputs
        return first ^ second ^ third
    if gate_name == "ao":
        first, second, third = inputs
        return (first & second) | third
    if gate_name == "oa":
        first, second, third = inputs
        return (first | second) & third
    if gate_name == "ax":
        first, second, third = inputs
        return (first & second) ^ third
    if gate_name == "ox":
        first, second, third = inputs
        return (first | second) ^ third
    if gate_name == "xa":
        first, second, third = inputs
        return (first ^ second) & third
    if gate_name == "xo":
        first, second, third = inputs
        return (first ^ second) | third
    if gate_name == "aoa":
        first, second, third, fourth = inputs
        return ((first & second) | third) & fourth
    if gate_name == "oao":
        first, second, third, fourth = inputs
        return ((first | second) & third) | fourth
    if gate_name == "par4":
        first, second, third, fourth = inputs
        return first ^ second ^ third ^ fourth
    if gate_name == "xx":
        first, second, third, fourth = inputs
        return (first ^ second) ^ (third ^ fourth)
    if gate_name == "axa":
        first, second, third, fourth = inputs
        return ((first & second) ^ third) & fourth
    raise ValueError(f"未知の per-bit gate です: {gate_name}")


def _format_per_bit_gate_expr(bit_rules: list[_PerBitGateRule]) -> str:
    """8 output bit に採用した gate 列を 1 本の表示名へまとめる。"""

    assignments = [
        f"o{bit_index}={rule.repr}"
        for bit_index, rule in enumerate(bit_rules)
    ]
    return f"per_bit({', '.join(assignments)})"


def parse_bit_manipulation_prompt(prompt: str) -> tuple[list[tuple[int, int]], int] | None:
    """prompt から 8-bit 例題列と query 入力を抽出する。"""

    example_pairs = [
        (int(input_bits, 2), int(output_bits, 2))
        for input_bits, output_bits in BIT_EXAMPLE_PATTERN.findall(prompt)
    ]
    query_match = BIT_QUERY_PATTERN.search(prompt)
    if not example_pairs or query_match is None:
        return None
    return example_pairs, int(query_match.group(1), 2)


def _build_unary_pool(
    examples: list[tuple[int, int]],
    query_input: int,
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """葉 `x` と、その浅い unary 合成候補を構築する。"""

    primitive_pool = _build_primitive_pool(examples, query_input)
    return _build_unary_pool_from_primitive(primitive_pool)


def _build_unary_pool_from_primitive(
    primitive_pool: dict[tuple[tuple[int, ...], int], _BitExpression],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """primitive unary を基点に unary 合成候補を構築する。"""

    pool = dict(primitive_pool)
    primitive_candidates = list(primitive_pool.values())

    for expression in primitive_candidates:
        if expression.repr == "not(x)":
            continue
        negated_expression = _apply_unary(
            operator_name="not",
            shift_amount=None,
            operator=_not_bits,
            child=expression,
        )
        _register_expression(pool, negated_expression)
    return pool


def _build_primitive_pool(
    examples: list[tuple[int, int]],
    query_input: int,
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """`x` と primitive unary だけからなる基底候補を構築する。"""

    example_inputs = [input_value for input_value, _ in examples]
    pool: dict[tuple[tuple[int, ...], int], _BitExpression] = {}
    x_expression = _BitExpression(
        repr="x",
        values=tuple(example_inputs),
        query_value=query_input,
        depth=1,
        node_count=1,
        operator_names=frozenset(),
        shift_amounts=frozenset(),
    )
    _register_expression(pool, x_expression)

    for operator_name, shift_amount, operator in _primitive_unary_specs():
        expression = _apply_unary(
            operator_name=operator_name,
            shift_amount=shift_amount,
            operator=operator,
            child=x_expression,
        )
        _register_expression(pool, expression)
    return pool


def _build_composite_pool(
    base_expressions: list[_BitExpression],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """binary / ternary root を持つ候補式を構築する。"""

    pool = _build_binary_pool(base_expressions)
    for expression in _build_ternary_pool(base_expressions).values():
        _register_expression(pool, expression)
    return pool


def _build_binary_pool(
    base_expressions: list[_BitExpression],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """binary root を持つ候補式を構築する。"""

    pool: dict[tuple[tuple[int, ...], int], _BitExpression] = {}
    ordered_base = sorted(base_expressions, key=lambda expression: expression.priority)

    for left_index, left_expression in enumerate(ordered_base):
        for right_expression in ordered_base[left_index:]:
            for operator_name, operator in _binary_specs():
                expression = _apply_binary(
                    operator_name=operator_name,
                    operator=operator,
                    left=left_expression,
                    right=right_expression,
                )
                _register_expression(pool, expression)
    return pool


def _build_ternary_pool(
    base_expressions: list[_BitExpression],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """ternary root を持つ候補式を構築する。"""

    pool: dict[tuple[tuple[int, ...], int], _BitExpression] = {}
    ordered_base = sorted(base_expressions, key=lambda expression: expression.priority)

    for first_expression, second_expression, third_expression in combinations_with_replacement(ordered_base, 3):
        majority_expression = _apply_ternary(
            operator_name="maj",
            operator=_majority_bits,
            first=first_expression,
            second=second_expression,
            third=third_expression,
        )
        _register_expression(pool, majority_expression)

    for first_expression, second_expression, third_expression in product(ordered_base, repeat=3):
        choice_expression = _apply_ternary(
            operator_name="ch",
            operator=_choice_bits,
            first=first_expression,
            second=second_expression,
            third=third_expression,
        )
        _register_expression(pool, choice_expression)
    return pool


def _build_public_fallback_pool(
    examples: list[tuple[int, int]],
    query_input: int,
    target_values: tuple[int, ...],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """公開 kernel 由来の定数付き fallback 候補を構築する。"""

    depth1_pool = _build_public_depth1_pool(examples, query_input, target_values)
    pool = dict(depth1_pool)
    for expression in _build_public_depth2_pool(list(depth1_pool.values())).values():
        _register_expression(pool, expression)
    return pool


def _build_public_depth1_pool(
    examples: list[tuple[int, int]],
    query_input: int,
    target_values: tuple[int, ...],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """公開 kernel に近い定数付き depth-1 候補を構築する。"""

    primitive_pool = _build_primitive_pool(examples, query_input)
    pool = dict(primitive_pool)

    constant_expression = _constant_expression_from_targets(target_values)
    if constant_expression is not None:
        _register_expression(pool, constant_expression)

    for expression in primitive_pool.values():
        for candidate in _build_constant_family_expressions(
            base_expression=expression,
            target_values=target_values,
        ):
            _register_expression(pool, candidate)
    return pool


def _build_public_depth2_pool(
    depth1_expressions: list[_BitExpression],
) -> dict[tuple[tuple[int, ...], int], _BitExpression]:
    """公開 kernel fallback 用の depth-2 unary / binary 候補を構築する。"""

    pool: dict[tuple[tuple[int, ...], int], _BitExpression] = {}
    ordered_depth1 = sorted(
        depth1_expressions,
        key=lambda expression: expression.priority,
    )

    for expression in ordered_depth1:
        for operator_name, shift_amount, operator in _primitive_unary_specs():
            candidate = _apply_unary(
                operator_name=operator_name,
                shift_amount=shift_amount,
                operator=operator,
                child=expression,
            )
            _register_expression(pool, candidate)

    for left_index, left_expression in enumerate(ordered_depth1):
        for right_expression in ordered_depth1[left_index:]:
            for operator_name, operator in _public_binary_specs():
                candidate = _apply_binary(
                    operator_name=operator_name,
                    operator=operator,
                    left=left_expression,
                    right=right_expression,
                )
                _register_expression(pool, candidate)
    return pool


def _build_constant_family_expressions(
    base_expression: _BitExpression,
    target_values: tuple[int, ...],
) -> list[_BitExpression]:
    """例題から一意に推定できる定数付き family 候補を返す。"""

    candidates: list[_BitExpression] = []
    inference_specs = [
        ("xor", _infer_xor_mask, lambda left_value, right_value: left_value ^ right_value),
        ("and", _infer_and_mask, lambda left_value, right_value: left_value & right_value),
        ("or", _infer_or_mask, lambda left_value, right_value: left_value | right_value),
        (
            "nand",
            _infer_nand_mask,
            lambda left_value, right_value: _not_bits(left_value & right_value),
        ),
        (
            "nor",
            _infer_nor_mask,
            lambda left_value, right_value: _not_bits(left_value | right_value),
        ),
    ]
    for operator_name, infer_mask, operator in inference_specs:
        mask_value = infer_mask(
            base_values=base_expression.values,
            target_values=target_values,
            query_value=base_expression.query_value,
        )
        if mask_value is None:
            continue
        constant_expression = _constant_expression(
            value=mask_value,
            example_count=len(target_values),
        )
        candidates.append(
            _apply_binary(
                operator_name=operator_name,
                operator=operator,
                left=base_expression,
                right=constant_expression,
            )
        )
    return candidates


@cache
def _primitive_unary_specs() -> tuple[tuple[str, int | None, callable], ...]:
    """探索に使う primitive unary 演算仕様を返す。"""

    specs: list[tuple[str, int | None, callable]] = [("not", None, _not_bits)]
    for shift_amount in range(1, 8):
        if shift_amount <= 3:
            specs.append(("rol", shift_amount, _rotate_left))
        if shift_amount <= 4:
            specs.append(("ror", shift_amount, _rotate_right))
        specs.extend(
            [
                ("shl", shift_amount, _shift_left),
                ("shr", shift_amount, _shift_right),
            ]
        )
    return tuple(specs)


@cache
def _binary_specs() -> tuple[tuple[str, callable], ...]:
    """探索に使う binary 演算仕様を返す。"""

    return (
        ("xor", lambda left_value, right_value: left_value ^ right_value),
        ("and", lambda left_value, right_value: left_value & right_value),
        ("or", lambda left_value, right_value: left_value | right_value),
    )


@cache
def _public_binary_specs() -> tuple[tuple[str, callable], ...]:
    """公開 kernel fallback で使う binary 演算仕様を返す。"""

    return _binary_specs() + (
        ("nand", lambda left_value, right_value: _not_bits(left_value & right_value)),
        ("nor", lambda left_value, right_value: _not_bits(left_value | right_value)),
    )


def _apply_unary(
    operator_name: str,
    shift_amount: int | None,
    operator: callable,
    child: _BitExpression,
) -> _BitExpression:
    """unary 演算を child へ適用した式を作る。"""

    if shift_amount is None:
        values = tuple(operator(value) for value in child.values)
        query_value = operator(child.query_value)
        repr_text = f"{operator_name}({child.repr})"
        shift_amounts = child.shift_amounts
    else:
        values = tuple(operator(value, shift_amount) for value in child.values)
        query_value = operator(child.query_value, shift_amount)
        repr_text = f"{operator_name}{shift_amount}({child.repr})"
        shift_amounts = child.shift_amounts | {shift_amount}

    return _BitExpression(
        repr=repr_text,
        values=values,
        query_value=query_value,
        depth=child.depth + 1,
        node_count=child.node_count + 1,
        operator_names=child.operator_names | {operator_name},
        shift_amounts=shift_amounts,
    )


def _apply_binary(
    operator_name: str,
    operator: callable,
    left: _BitExpression,
    right: _BitExpression,
) -> _BitExpression:
    """binary 演算を 2 つの child へ適用した式を作る。"""

    return _BitExpression(
        repr=f"{operator_name}({left.repr}, {right.repr})",
        values=tuple(operator(left_value, right_value) for left_value, right_value in zip(left.values, right.values, strict=True)),
        query_value=operator(left.query_value, right.query_value),
        depth=max(left.depth, right.depth) + 1,
        node_count=left.node_count + right.node_count + 1,
        operator_names=left.operator_names | right.operator_names | {operator_name},
        shift_amounts=left.shift_amounts | right.shift_amounts,
    )


def _apply_ternary(
    operator_name: str,
    operator: callable,
    first: _BitExpression,
    second: _BitExpression,
    third: _BitExpression,
) -> _BitExpression:
    """ternary 演算を 3 つの child へ適用した式を作る。"""

    return _BitExpression(
        repr=f"{operator_name}({first.repr}, {second.repr}, {third.repr})",
        values=tuple(
            operator(first_value, second_value, third_value)
            for first_value, second_value, third_value in zip(
                first.values,
                second.values,
                third.values,
                strict=True,
            )
        ),
        query_value=operator(first.query_value, second.query_value, third.query_value),
        depth=max(first.depth, second.depth, third.depth) + 1,
        node_count=first.node_count + second.node_count + third.node_count + 1,
        operator_names=first.operator_names | second.operator_names | third.operator_names | {operator_name},
        shift_amounts=first.shift_amounts | second.shift_amounts | third.shift_amounts,
    )


def _register_expression(
    pool: dict[tuple[tuple[int, ...], int], _BitExpression],
    expression: _BitExpression,
) -> None:
    """同じ観測列と query 出力を持つ候補では、より単純な式だけを残す。"""

    key = (expression.values, expression.query_value)
    current = pool.get(key)
    if current is None or expression.priority < current.priority:
        pool[key] = expression


def _find_first_matching_expression(
    pool: dict[tuple[tuple[int, ...], int], _BitExpression],
    target_values: tuple[int, ...],
) -> _BitExpression | None:
    """pool の生成順に沿って、最初に target に一致した候補式を返す。"""

    for expression in pool.values():
        if expression.values == target_values:
            return expression
    return None


def _constant_expression_from_targets(
    target_values: tuple[int, ...],
) -> _BitExpression | None:
    """全例で一定出力なら、その定数式を返す。"""

    if len(set(target_values)) != 1:
        return None
    return _constant_expression(
        value=target_values[0],
        example_count=len(target_values),
    )


def _constant_expression(value: int, example_count: int) -> _BitExpression:
    """8-bit 定数式を作る。"""

    return _BitExpression(
        repr=f"const({format(value, '08b')})",
        values=(value,) * example_count,
        query_value=value,
        depth=1,
        node_count=1,
        operator_names=frozenset({"const"}),
        shift_amounts=frozenset(),
    )


def _infer_xor_mask(
    base_values: tuple[int, ...],
    target_values: tuple[int, ...],
    query_value: int,
) -> int | None:
    """`xor(base, const)` の mask を一意に推定する。"""

    del query_value
    mask_values = {
        base_value ^ target_value
        for base_value, target_value in zip(base_values, target_values, strict=True)
    }
    if len(mask_values) != 1:
        return None
    return next(iter(mask_values))


def _infer_and_mask(
    base_values: tuple[int, ...],
    target_values: tuple[int, ...],
    query_value: int,
) -> int | None:
    """`and(base, const)` の mask を query 出力まで一意に定める。"""

    return _infer_mask_with_query_stability(
        base_values=base_values,
        target_values=target_values,
        query_value=query_value,
        witness_value=1,
    )


def _infer_or_mask(
    base_values: tuple[int, ...],
    target_values: tuple[int, ...],
    query_value: int,
) -> int | None:
    """`or(base, const)` の mask を query 出力まで一意に定める。"""

    return _infer_mask_with_query_stability(
        base_values=base_values,
        target_values=target_values,
        query_value=query_value,
        witness_value=0,
    )


def _infer_nand_mask(
    base_values: tuple[int, ...],
    target_values: tuple[int, ...],
    query_value: int,
) -> int | None:
    """`nand(base, const)` の mask を query 出力まで一意に定める。"""

    complemented_targets = tuple(
        _not_bits(target_value)
        for target_value in target_values
    )
    return _infer_and_mask(
        base_values=base_values,
        target_values=complemented_targets,
        query_value=query_value,
    )


def _infer_nor_mask(
    base_values: tuple[int, ...],
    target_values: tuple[int, ...],
    query_value: int,
) -> int | None:
    """`nor(base, const)` の mask を query 出力まで一意に定める。"""

    complemented_targets = tuple(
        _not_bits(target_value)
        for target_value in target_values
    )
    return _infer_or_mask(
        base_values=base_values,
        target_values=complemented_targets,
        query_value=query_value,
    )


def _infer_mask_with_query_stability(
    base_values: tuple[int, ...],
    target_values: tuple[int, ...],
    query_value: int,
    witness_value: int,
) -> int | None:
    """矛盾がなく、query 出力が一意に定まるときだけ canonical mask を返す。"""

    mask_value = 0
    require_witness = witness_value == 1
    for bit_index in range(8):
        bit_mask = 1 << bit_index
        seen_one = False
        seen_zero = False
        for base_value, target_value in zip(base_values, target_values, strict=True):
            base_bit = int((base_value & bit_mask) > 0)
            target_bit = int((target_value & bit_mask) > 0)
            has_witness = base_bit == witness_value
            if not has_witness:
                if target_bit != base_bit:
                    return None
                continue
            if target_bit == 1:
                seen_one = True
            else:
                seen_zero = True
        if seen_one and seen_zero:
            return None
        if seen_one:
            mask_value |= bit_mask
            continue
        if seen_zero:
            continue
        query_has_witness = (query_value & bit_mask) > 0
        if query_has_witness == require_witness:
            return None
    return mask_value


def _not_bits(value: int) -> int:
    return (~value) & MASK_8BIT


def _rotate_left(value: int, shift_amount: int) -> int:
    return ((value << shift_amount) | (value >> (8 - shift_amount))) & MASK_8BIT


def _rotate_right(value: int, shift_amount: int) -> int:
    return ((value >> shift_amount) | (value << (8 - shift_amount))) & MASK_8BIT


def _shift_left(value: int, shift_amount: int) -> int:
    return (value << shift_amount) & MASK_8BIT


def _shift_right(value: int, shift_amount: int) -> int:
    return value >> shift_amount


def _majority_bits(first: int, second: int, third: int) -> int:
    return (first & second) | (first & third) | (second & third)


def _choice_bits(first: int, second: int, third: int) -> int:
    return (first & second) | (_not_bits(first) & third)


__all__ = [
    "BitManipulationSolveResult",
    "format_bit_expression_repr",
    "parse_bit_manipulation_prompt",
    "solve_bit_manipulation",
    "solve_bit_manipulation_details",
]
