from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import cache, lru_cache
from itertools import permutations, product
from pathlib import Path

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_pure_symbol_inference import (
    ConstraintState,
    DigitMaskConstraint,
    EncodedObservationRow,
    EncodedPureSymbolProblem,
    EqualConstraint,
    analyze_pure_symbol_rule_problem_frame,
    infer_pure_symbol_rules,
    MapEdgeConstraint,
    NotEqualConstraint,
    encode_pure_symbol_prompt,
    emit_operator_rule_constraints,
    OperatorRuleEmissionResult,
    OperatorInferenceResult,
    PureSymbolInferenceDatasetAnalysis,
    PureSymbolInferenceResult,
    PURE_SYMBOL_RULE_SPECS,
    PURE_SYMBOL_RULE_SPECS_BY_NAME,
    PureSymbolRuleSlot,
    PureSymbolRuleSpec,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import solve_numeric_24_prompt

QUERY_PREFIX = "Now, determine the result for:"
NUMERIC_EXPRESSION_PATTERN = re.compile(r"^\d{2}[^\d]\d{2}$")
INTEGER_OUTPUT_PATTERN = re.compile(r"^-?\d+$")
LOCAL_TRAIN_RELATIVE_PATH = Path("data/nvidia-nemotron-model-reasoning-challenge/train.csv")
SIMILAR_RETRIEVAL_MAX_MISMATCHES = 1
NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT = 6
MAX_MOD_MIN_SAFE_OPERATORS = frozenset({"!", "$", ")", "/", ":", "<", "@", "\\", "]"})
REV_MAX_MOD_REV_MIN_SAFE_OPERATORS = frozenset({"*", "-"})
PURE_SYMBOL_NUMERIC24_MAX_ASSIGNMENTS = 200_000
PURE_SYMBOL_JOIN_RULE_NAMES = frozenset({"join", "join_swap"})
PURE_SYMBOL_JOIN_RULE_ORDER = ("join", "join_swap")
PURE_SYMBOL_JOIN_REASONING_LABELS = {
    "join": "concatenation",
    "join_swap": "reverse concatenation",
}


@dataclass(frozen=True)
class Slot:
    """出力 1 文字をどう作るかを表す。"""

    kind: str
    source_index: int | None = None
    constant: str | None = None


@dataclass(frozen=True)
class Template:
    """pure symbol 用の短い変換テンプレート。"""

    slots: tuple[Slot, ...]

    def score_key(self) -> tuple[int, int, int, tuple[tuple[str, int, str], ...]]:
        """単純な候補を優先するための比較キーを返す。"""

        source_indices = [slot.source_index for slot in self.slots if slot.source_index is not None]
        mapped_count = sum(slot.kind == "mapped" for slot in self.slots)
        constant_count = sum(slot.kind == "constant" for slot in self.slots)
        reorder_penalty = int(source_indices != sorted(source_indices))
        complexity = mapped_count * 2 + constant_count * 3 + reorder_penalty
        descriptor = tuple(
            (
                slot.kind,
                -1 if slot.source_index is None else slot.source_index,
                "" if slot.constant is None else slot.constant,
            )
            for slot in self.slots
        )
        return (complexity, mapped_count, constant_count, descriptor)


@dataclass(frozen=True)
class SimilarRetrievalCandidate:
    """類似 retrieval 用の canonical family 候補。"""

    flat_key: tuple[str, ...]
    answer_tokens: tuple[str, ...]


@dataclass(frozen=True)
class NumericOperands:
    """numeric expression の左右オペランドを保持する。"""

    left_text: str
    right_text: str
    left_value: int
    right_value: int


@dataclass(frozen=True)
class NumericExample:
    """numeric equation transformation の 1 例題を表す。"""

    operator: str
    operands: NumericOperands
    output: str


@dataclass(frozen=True)
class NumericOperation:
    """numeric equation transformation の候補演算を表す。"""

    name: str
    cost: int
    apply: Callable[[NumericOperands], str | None]


class NumericTransform(str, Enum):
    """numeric sub spec で使う文字列変換を表す。"""

    ID = "id"
    REV = "rev"


class NumericSubCore(str, Enum):
    """sub 系 rule の数値 core を表す。"""

    SIGNED_SUB = "signed_sub"
    NEG_ABS_SUB = "neg_abs_sub"


class NumericNegativeRender(str, Enum):
    """負値を最終文字列へ変換する方法を表す。"""

    MINUS_PREFIX_OUTSIDE_REV = "minus_prefix_outside_rev"
    OP_PREFIX_OUTSIDE_REV = "op_prefix_outside_rev"
    OP_INSIDE_REV = "op_inside_rev"


@dataclass(frozen=True)
class NumericSubSpec:
    """sub 系 numeric rule の canonical spec を表す。"""

    name: str
    cost: int
    core: NumericSubCore
    lhs_in: NumericTransform = NumericTransform.ID
    rhs_in: NumericTransform = NumericTransform.ID
    mag_out: NumericTransform = NumericTransform.ID
    zfill: int = 0
    negative_render: NumericNegativeRender = NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV


@dataclass(frozen=True)
class EquationTransformationSolveDetails:
    """equation transformation solver の予測と trace 行を保持する。"""

    prediction: str | None
    trace_lines: tuple[str, ...]


@dataclass(frozen=True)
class PureSymbolNumeric24Example:
    """pure symbol から numeric24 へ写す 1 例題を表す。"""

    expression: str
    output: str
    operator: str


@dataclass(frozen=True)
class PureSymbolNumeric24Problem:
    """pure symbol numeric24 bridge の探索入力をまとめる。"""

    examples: tuple[PureSymbolNumeric24Example, ...]
    query: str
    ordered_digit_symbols: tuple[str, ...]
    direct_prediction: str | None = None


@dataclass(frozen=True)
class PureSymbolNumeric24BridgeResult:
    """pure symbol numeric24 bridge の成功結果を保持する。"""

    prediction: str
    trace_lines: tuple[str, ...]


def _parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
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

    if not examples or query is None:
        return None
    return examples, query


def _example_first_character_is_digit(examples: list[tuple[str, str]]) -> bool:
    """最初の例題 lhs の 1 文字目で numeric family かを判定する。"""

    if not examples:
        return False
    first_lhs = examples[0][0]
    if not first_lhs:
        return False
    return first_lhs[0].isdigit()


def _is_pure_symbol_problem(examples: list[tuple[str, str]], query: str) -> bool:
    """numeric expression ではなく pure symbol だけを対象にする。"""

    lhs_values = [lhs for lhs, _ in examples]
    if not all(len(lhs) == 5 for lhs in lhs_values):
        return False
    if len(query) != 5:
        return False
    return not _example_first_character_is_digit(examples)


def _is_numeric_problem(examples: list[tuple[str, str]], query: str) -> bool:
    """最初の例題 lhs の 1 文字目が数字なら numeric branch とみなす。"""

    if len(query) != 5:
        return False
    lhs_values = [lhs for lhs, _ in examples]
    if not all(len(lhs) == 5 for lhs in lhs_values):
        return False
    return _example_first_character_is_digit(examples)


def _parse_numeric_expression(expression: str) -> tuple[str, NumericOperands]:
    """`ab?cd` 形式の式を operator とオペランドへ分解する。"""

    left_text = expression[:2]
    right_text = expression[3:]
    return (
        expression[2],
        NumericOperands(
            left_text=left_text,
            right_text=right_text,
            left_value=int(left_text),
            right_value=int(right_text),
        ),
    )


def _format_signed_integer(value: int, *, minimum_digits: int = 1) -> str:
    """符号付き整数を、必要なら正数側だけ 0 埋めして返す。"""

    if value < 0:
        return f"-{abs(value):0{minimum_digits}d}"
    return f"{value:0{minimum_digits}d}"


def _apply_numeric_transform(text: str, transform: NumericTransform) -> str:
    """指定 transform を 2 桁文字列へ適用する。"""

    if transform is NumericTransform.REV:
        return text[::-1]
    return text


def _numeric_sub_input_value(text: str, transform: NumericTransform) -> int:
    """sub spec 用に入力文字列を変換して整数化する。"""

    return int(_apply_numeric_transform(text, transform))


def _compute_numeric_sub_raw_value(spec: NumericSubSpec, operands: NumericOperands) -> int:
    """sub spec の core に従って生の整数値を計算する。"""

    left_value = _numeric_sub_input_value(operands.left_text, spec.lhs_in)
    right_value = _numeric_sub_input_value(operands.right_text, spec.rhs_in)
    if spec.core is NumericSubCore.SIGNED_SUB:
        return left_value - right_value
    return -abs(left_value - right_value)


def _render_numeric_sub_negative(
    spec: NumericSubSpec,
    *,
    digits: str,
    operator: str | None,
) -> str | None:
    """sub spec の負値を最終文字列へ変換する。"""

    if spec.negative_render is NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV:
        return f"-{digits}"
    if operator is None:
        return None
    if spec.negative_render is NumericNegativeRender.OP_PREFIX_OUTSIDE_REV:
        return f"{operator}{digits}"
    return f"{digits}{operator}"


def _apply_numeric_sub_spec(
    spec: NumericSubSpec,
    operands: NumericOperands,
    *,
    operator: str | None = None,
) -> str | None:
    """canonical sub spec を評価して最終出力文字列を返す。"""

    raw_value = _compute_numeric_sub_raw_value(spec, operands)
    digits = str(abs(raw_value))
    if spec.zfill > 0:
        digits = digits.zfill(spec.zfill)
    digits = _apply_numeric_transform(digits, spec.mag_out)
    if raw_value >= 0:
        return digits
    return _render_numeric_sub_negative(spec, digits=digits, operator=operator)


def _build_numeric_sub_operation(
    spec: NumericSubSpec,
    *,
    operator: str | None = None,
) -> NumericOperation:
    """sub spec から NumericOperation を構築する。"""

    return NumericOperation(
        name=spec.name,
        cost=spec.cost,
        apply=lambda operands, sub_spec=spec, query_operator=operator: _apply_numeric_sub_spec(
            sub_spec,
            operands,
            operator=query_operator,
        ),
    )


def _reverse_operand_value(text: str) -> int:
    """2 桁文字列を反転して整数として読む。"""

    return int(text[::-1])


def _reverse_result_output(value: int) -> str | None:
    """非負整数結果を反転した文字列へ変換する。"""

    if value < 0:
        return None
    return str(value)[::-1]


def _reverse_operand_add_output(operands: NumericOperands) -> str:
    """各オペランドを反転して加算した結果を返す。"""

    return str(
        _reverse_operand_value(operands.left_text)
        + _reverse_operand_value(operands.right_text)
    )


def _reverse_operand_add_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して加算し、結果も反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        + _reverse_operand_value(operands.right_text)
    )


def _reverse_operand_add_plus_one_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して加算し、1 を足してから結果を反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        + _reverse_operand_value(operands.right_text)
        + 1
    )


def _reverse_operand_add_minus_one_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して加算し、1 を引いてから結果を反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        + _reverse_operand_value(operands.right_text)
        - 1
    )


def _reverse_operand_sub_output(operands: NumericOperands) -> str:
    """各オペランドを反転して減算した結果を返す。"""

    return str(
        _reverse_operand_value(operands.left_text)
        - _reverse_operand_value(operands.right_text)
    )


def _reverse_operand_sub_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して減算し、結果も反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        - _reverse_operand_value(operands.right_text)
    )


def _reverse_operand_abs_sub_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して差の絶対値を取り、結果も反転して返す。"""

    return _reverse_result_output(
        abs(
            _reverse_operand_value(operands.left_text)
            - _reverse_operand_value(operands.right_text)
        )
    )


def _reverse_operand_mul_output(operands: NumericOperands) -> str:
    """各オペランドを反転して乗算した結果を返す。"""

    return str(
        _reverse_operand_value(operands.left_text)
        * _reverse_operand_value(operands.right_text)
    )


def _reverse_operand_mul_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して乗算し、結果も反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        * _reverse_operand_value(operands.right_text)
    )


def _reverse_operand_mul_plus_one_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して乗算し、1 を足してから結果を反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        * _reverse_operand_value(operands.right_text)
        + 1
    )


def _reverse_operand_mul_minus_one_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して乗算し、1 を引いてから結果を反転して返す。"""

    return _reverse_result_output(
        _reverse_operand_value(operands.left_text)
        * _reverse_operand_value(operands.right_text)
        - 1
    )


def _reverse_operand_div_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して割り切れる除算をした結果を返す。"""

    left_value = _reverse_operand_value(operands.left_text)
    right_value = _reverse_operand_value(operands.right_text)
    if right_value == 0 or left_value % right_value != 0:
        return None
    return str(left_value // right_value)


def _reverse_operand_div_reversed_output(operands: NumericOperands) -> str | None:
    """各オペランドを反転して除算し、結果も反転して返す。"""

    left_value = _reverse_operand_value(operands.left_text)
    right_value = _reverse_operand_value(operands.right_text)
    if right_value == 0 or left_value % right_value != 0:
        return None
    return _reverse_result_output(left_value // right_value)


def _max_mod_min_output(operands: NumericOperands) -> str | None:
    """大きい方を小さい方で割った余りを返す。"""

    min_value = min(operands.left_value, operands.right_value)
    if min_value == 0:
        return None
    return str(max(operands.left_value, operands.right_value) % min_value)


def _reverse_max_mod_reverse_min_reversed_output(operands: NumericOperands) -> str | None:
    """大きい方と小さい方を反転して mod を取り、結果も反転して返す。"""

    if operands.left_value >= operands.right_value:
        max_text = operands.left_text
        min_text = operands.right_text
    else:
        max_text = operands.right_text
        min_text = operands.left_text
    max_value = _reverse_operand_value(max_text)
    min_value = _reverse_operand_value(min_text)
    if min_value == 0:
        return None
    return _reverse_result_output(max_value % min_value)


def _digitwise_add_with_carry_output(operands: NumericOperands) -> str:
    """左から順に加算し、各桁の下 1 桁と最後の carry を連結する。"""

    carry = 0
    output: list[str] = []
    for left_digit, right_digit in zip(operands.left_text, operands.right_text, strict=True):
        total = int(left_digit) + int(right_digit) + carry
        output.append(str(total % 10))
        carry = total // 10
    if carry:
        output.append(str(carry))
    return "".join(output)


def _digitwise_sub_with_borrow_output(operands: NumericOperands) -> str:
    """左から順に減算し、必要なら borrow を伝播させて連結する。"""

    borrow = 0
    output: list[str] = []
    for left_digit, right_digit in zip(operands.left_text, operands.right_text, strict=True):
        total = int(left_digit) - int(right_digit) - borrow
        if total < 0:
            total += 10
            borrow = 1
        else:
            borrow = 0
        output.append(str(total))
    if borrow:
        output.append(str(borrow))
    return "".join(output)


def _digitwise_sum_chunk_concat_output(operands: NumericOperands) -> str:
    """各桁どうしの和を、そのまま左から文字列連結する。"""

    return "".join(
        str(int(left_digit) + int(right_digit))
        for left_digit, right_digit in zip(operands.left_text, operands.right_text, strict=True)
    )


def _numeric_outputs_match(actual_output: str | None, expected_output: str) -> bool:
    """numeric 例題の出力を文字列として厳密比較する。"""

    return actual_output == expected_output


def _numeric_operation_priority_class(operation: NumericOperation) -> int:
    """numeric 候補の優先クラスを返す。"""

    explicit_priority = {
        "signed_sub_revin_revmag_minus_prefix": -2,
        "rev_add_rev_str": -1,
        "neg_abs_sub_revin_revmag_minus_prefix": -1,
        "neg_abs_sub_prefix_op": 0,
        "neg_abs_sub_revin_revmag_op_inside_rev": 0,
        "add_str": 0,
        "max_mod_min_str": 0,
        "rev_max_mod_rev_min_rev_str": 0,
        "sub_str": 1,
        "abs_sub_str": 2,
        "mul_str": 3,
        "rev_mul_rev_str": 101,
        "rev_sub_rev_str": 101,
    }
    if operation.name in explicit_priority:
        return explicit_priority[operation.name]
    return 100 + operation.cost


def _numeric_operation_sort_key(operation: NumericOperation) -> tuple[int, str]:
    """numeric 候補の探索順を決めるキーを返す。"""

    return (_numeric_operation_priority_class(operation), operation.name)


@lru_cache(maxsize=1)
def _numeric_operations() -> tuple[NumericOperation, ...]:
    """numeric prompt で試す候補プログラムを返す。"""

    piece_operations: tuple[NumericOperation, ...] = (
        NumericOperation(
            name="lhs",
            cost=0,
            apply=lambda operands: operands.left_text,
        ),
        NumericOperation(
            name="rhs",
            cost=0,
            apply=lambda operands: operands.right_text,
        ),
        NumericOperation(
            name="lhs_rev",
            cost=0,
            apply=lambda operands: operands.left_text[::-1],
        ),
        NumericOperation(
            name="rhs_rev",
            cost=0,
            apply=lambda operands: operands.right_text[::-1],
        ),
        NumericOperation(
            name="d1",
            cost=0,
            apply=lambda operands: operands.left_text[0],
        ),
        NumericOperation(
            name="d2",
            cost=0,
            apply=lambda operands: operands.left_text[1],
        ),
        NumericOperation(
            name="d4",
            cost=0,
            apply=lambda operands: operands.right_text[0],
        ),
        NumericOperation(
            name="d5",
            cost=0,
            apply=lambda operands: operands.right_text[1],
        ),
        NumericOperation(
            name="add_str",
            cost=0,
            apply=lambda operands: str(operands.left_value + operands.right_value),
        ),
        NumericOperation(
            name="add_plus_1_str",
            cost=5,
            apply=lambda operands: str(operands.left_value + operands.right_value + 1),
        ),
        NumericOperation(
            name="add_minus_1_str",
            cost=5,
            apply=lambda operands: str(operands.left_value + operands.right_value - 1),
        ),
        NumericOperation(
            name="digitwise_add_carry_str",
            cost=6,
            apply=_digitwise_add_with_carry_output,
        ),
        NumericOperation(
            name="rev_add_str",
            cost=7,
            apply=_reverse_operand_add_output,
        ),
        NumericOperation(
            name="rev_add_rev_str",
            cost=7,
            apply=_reverse_operand_add_reversed_output,
        ),
        NumericOperation(
            name="rev_add_rev_plus_1_str",
            cost=8,
            apply=_reverse_operand_add_plus_one_reversed_output,
        ),
        NumericOperation(
            name="rev_add_rev_minus_1_str",
            cost=8,
            apply=_reverse_operand_add_minus_one_reversed_output,
        ),
        NumericOperation(
            name="sub_str",
            cost=0,
            apply=lambda operands: str(operands.left_value - operands.right_value),
        ),
        NumericOperation(
            name="sub_plus_99_str",
            cost=7,
            apply=lambda operands: str(operands.left_value - operands.right_value + 99),
        ),
        NumericOperation(
            name="reverse_sub_str",
            cost=0,
            apply=lambda operands: str(operands.right_value - operands.left_value),
        ),
        NumericOperation(
            name="reverse_sub_minus_99_str",
            cost=7,
            apply=lambda operands: str(operands.right_value - operands.left_value - 99),
        ),
        NumericOperation(
            name="abs_sub_str",
            cost=0,
            apply=lambda operands: str(abs(operands.left_value - operands.right_value)),
        ),
        NumericOperation(
            name="abs_sub_minus_99_str",
            cost=7,
            apply=lambda operands: str(abs(operands.left_value - operands.right_value) - 99),
        ),
        NumericOperation(
            name="digitwise_sub_borrow_str",
            cost=6,
            apply=_digitwise_sub_with_borrow_output,
        ),
        NumericOperation(
            name="rev_sub_str",
            cost=7,
            apply=_reverse_operand_sub_output,
        ),
        NumericOperation(
            name="rev_sub_rev_str",
            cost=7,
            apply=_reverse_operand_sub_reversed_output,
        ),
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_revin_revmag_minus_prefix",
                cost=7,
                core=NumericSubCore.NEG_ABS_SUB,
                lhs_in=NumericTransform.REV,
                rhs_in=NumericTransform.REV,
                mag_out=NumericTransform.REV,
                negative_render=NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV,
            )
        ),
        NumericOperation(
            name="rev_abs_sub_rev_str",
            cost=8,
            apply=_reverse_operand_abs_sub_reversed_output,
        ),
        NumericOperation(
            name="mul_str",
            cost=1,
            apply=lambda operands: str(operands.left_value * operands.right_value),
        ),
        NumericOperation(
            name="mul_plus_1_str",
            cost=6,
            apply=lambda operands: str(operands.left_value * operands.right_value + 1),
        ),
        NumericOperation(
            name="mul_minus_1_str",
            cost=6,
            apply=lambda operands: str(operands.left_value * operands.right_value - 1),
        ),
        NumericOperation(
            name="rev_mul_str",
            cost=7,
            apply=_reverse_operand_mul_output,
        ),
        NumericOperation(
            name="rev_mul_rev_str",
            cost=7,
            apply=_reverse_operand_mul_reversed_output,
        ),
        NumericOperation(
            name="rev_mul_rev_plus_1_str",
            cost=8,
            apply=_reverse_operand_mul_plus_one_reversed_output,
        ),
        NumericOperation(
            name="rev_mul_rev_minus_1_str",
            cost=8,
            apply=_reverse_operand_mul_minus_one_reversed_output,
        ),
        NumericOperation(
            name="div_str",
            cost=1,
            apply=lambda operands: (
                None
                if operands.right_value == 0 or operands.left_value % operands.right_value != 0
                else str(operands.left_value // operands.right_value)
            ),
        ),
        NumericOperation(
            name="reverse_div_str",
            cost=1,
            apply=lambda operands: (
                None
                if operands.left_value == 0 or operands.right_value % operands.left_value != 0
                else str(operands.right_value // operands.left_value)
            ),
        ),
        NumericOperation(
            name="rev_div_str",
            cost=7,
            apply=_reverse_operand_div_output,
        ),
        NumericOperation(
            name="rev_div_rev_str",
            cost=7,
            apply=_reverse_operand_div_reversed_output,
        ),
        NumericOperation(
            name="mod_str",
            cost=1,
            apply=lambda operands: (
                None
                if operands.right_value == 0
                else str(operands.left_value % operands.right_value)
            ),
        ),
        NumericOperation(
            name="reverse_mod_str",
            cost=1,
            apply=lambda operands: (
                None
                if operands.left_value == 0
                else str(operands.right_value % operands.left_value)
            ),
        ),
        NumericOperation(
            name="min_str",
            cost=2,
            apply=lambda operands: str(min(operands.left_value, operands.right_value)),
        ),
        NumericOperation(
            name="max_str",
            cost=2,
            apply=lambda operands: str(max(operands.left_value, operands.right_value)),
        ),
        NumericOperation(
            name="gcd_str",
            cost=2,
            apply=lambda operands: str(
                math.gcd(operands.left_value, operands.right_value),
            ),
        ),
        NumericOperation(
            name="lcm_str",
            cost=2,
            apply=lambda operands: str(
                0
                if operands.left_value == 0 or operands.right_value == 0
                else abs(operands.left_value * operands.right_value)
                // math.gcd(operands.left_value, operands.right_value),
            ),
        ),
        NumericOperation(
            name="digitwise_sum_chunk_concat_str",
            cost=7,
            apply=_digitwise_sum_chunk_concat_output,
        ),
        NumericOperation(
            name="add_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.left_value + operands.right_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="sub_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.left_value - operands.right_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="reverse_sub_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.right_value - operands.left_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="abs_sub_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                abs(operands.left_value - operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="mul_z2",
            cost=3,
            apply=lambda operands: _format_signed_integer(
                operands.left_value * operands.right_value,
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="min_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                min(operands.left_value, operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="max_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                max(operands.left_value, operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="gcd_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                math.gcd(operands.left_value, operands.right_value),
                minimum_digits=2,
            ),
        ),
        NumericOperation(
            name="lcm_z2",
            cost=4,
            apply=lambda operands: _format_signed_integer(
                (
                    0
                    if operands.left_value == 0 or operands.right_value == 0
                    else abs(operands.left_value * operands.right_value)
                    // math.gcd(operands.left_value, operands.right_value)
                ),
                minimum_digits=2,
            ),
        ),
    )

    block_reorder_operations: tuple[NumericOperation, ...] = (
        NumericOperation(
            name="lhs_rhs_concat_str",
            cost=1,
            apply=lambda operands: operands.left_text + operands.right_text,
        ),
        NumericOperation(
            name="rhs_lhs_concat_str",
            cost=1,
            apply=lambda operands: operands.right_text + operands.left_text,
        ),
        NumericOperation(
            name="lhs_rev_rhs_concat_str",
            cost=2,
            apply=lambda operands: operands.left_text[::-1] + operands.right_text,
        ),
        NumericOperation(
            name="rhs_lhs_rev_concat_str",
            cost=2,
            apply=lambda operands: operands.right_text + operands.left_text[::-1],
        ),
        NumericOperation(
            name="lhs_rhs_rev_concat_str",
            cost=2,
            apply=lambda operands: operands.left_text + operands.right_text[::-1],
        ),
        NumericOperation(
            name="rhs_rev_lhs_concat_str",
            cost=2,
            apply=lambda operands: operands.right_text[::-1] + operands.left_text,
        ),
    )

    operations = list(piece_operations)
    operations.extend(block_reorder_operations)
    for left_operation, right_operation in product(piece_operations, repeat=2):
        operations.append(
            NumericOperation(
                name=f"{left_operation.name}+{right_operation.name}",
                cost=left_operation.cost + right_operation.cost + 2,
                apply=lambda operands, left=left_operation, right=right_operation: (
                    None
                    if (left_value := left.apply(operands)) is None
                    or (right_value := right.apply(operands)) is None
                    else left_value + right_value
                ),
            ),
        )

    return tuple(sorted(operations, key=_numeric_operation_sort_key))


@lru_cache(maxsize=None)
def _numeric_operations_for_operator(operator: str) -> tuple[NumericOperation, ...]:
    """query operator 向けに prefix / suffix 付き候補も含めて返す。"""

    operations = [
        operation
        for operation in _numeric_operations()
        if operator == "-" or operation.name != "rev_abs_sub_rev_str"
    ]
    if operator in MAX_MOD_MIN_SAFE_OPERATORS:
        operations.append(
            NumericOperation(
                name="max_mod_min_str",
                cost=2,
                apply=_max_mod_min_output,
            )
        )
    if operator in REV_MAX_MOD_REV_MIN_SAFE_OPERATORS:
        operations.append(
            NumericOperation(
                name="rev_max_mod_rev_min_rev_str",
                cost=8,
                apply=_reverse_max_mod_reverse_min_reversed_output,
            )
        )
    operations.append(
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_prefix_op",
                cost=3,
                core=NumericSubCore.NEG_ABS_SUB,
                negative_render=NumericNegativeRender.OP_PREFIX_OUTSIDE_REV,
            ),
            operator=operator,
        )
    )
    operations.append(
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_prefix_op_z2",
                cost=5,
                core=NumericSubCore.NEG_ABS_SUB,
                zfill=2,
                negative_render=NumericNegativeRender.OP_PREFIX_OUTSIDE_REV,
            ),
            operator=operator,
        )
    )
    operations.append(
        _build_numeric_sub_operation(
            NumericSubSpec(
                name="neg_abs_sub_revin_revmag_op_inside_rev",
                cost=5,
                core=NumericSubCore.NEG_ABS_SUB,
                lhs_in=NumericTransform.REV,
                rhs_in=NumericTransform.REV,
                mag_out=NumericTransform.REV,
                negative_render=NumericNegativeRender.OP_INSIDE_REV,
            ),
            operator=operator,
        )
    )
    if operator == "-":
        operations.append(
            _build_numeric_sub_operation(
                NumericSubSpec(
                    name="signed_sub_revin_revmag_minus_prefix",
                    cost=7,
                    core=NumericSubCore.SIGNED_SUB,
                    lhs_in=NumericTransform.REV,
                    rhs_in=NumericTransform.REV,
                    mag_out=NumericTransform.REV,
                    negative_render=NumericNegativeRender.MINUS_PREFIX_OUTSIDE_REV,
                )
            )
        )
    return tuple(sorted(operations, key=_numeric_operation_sort_key))


def _build_numeric_examples(
    examples: list[tuple[str, str]],
    *,
    allow_non_integer_output: bool = False,
) -> list[NumericExample]:
    """例題行を numeric 用データ構造へ変換する。"""

    out: list[NumericExample] = []
    for lhs, rhs in examples:
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(lhs) is None:
            continue
        if not allow_non_integer_output and INTEGER_OUTPUT_PATTERN.fullmatch(rhs) is None:
            continue
        operator, operands = _parse_numeric_expression(lhs)
        out.append(NumericExample(operator=operator, operands=operands, output=rhs))
    return out


def _find_matching_numeric_operations(
    examples: list[NumericExample],
    *,
    query_operator: str | None = None,
) -> list[NumericOperation]:
    """同一 operator の例題に一致する numeric 演算候補を返す。"""

    if not examples:
        return []
    operator = query_operator if query_operator is not None else examples[0].operator
    return [
        operation
        for operation in _numeric_operations_for_operator(operator)
        if all(_numeric_outputs_match(operation.apply(example.operands), example.output) for example in examples)
    ]


def _solve_numeric_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    """query 演算子の数値例から一意な numeric 出力を復元する。"""

    if NUMERIC_EXPRESSION_PATTERN.fullmatch(query) is None:
        return None
    query_operator, query_operands = _parse_numeric_expression(query)
    query_examples = [
        example
        for example in _build_numeric_examples(examples, allow_non_integer_output=True)
        if example.operator == query_operator
    ]
    if not query_examples:
        return None

    query_matches = sorted(
        _find_matching_numeric_operations(query_examples, query_operator=query_operator),
        key=_numeric_operation_sort_key,
    )
    if not query_matches:
        return None

    best_priority_class = _numeric_operation_priority_class(query_matches[0])
    best_outputs = {
        output
        for operation in query_matches
        if _numeric_operation_priority_class(operation) == best_priority_class
        if (output := operation.apply(query_operands)) is not None
    }
    if len(best_outputs) != 1:
        return None
    return next(iter(best_outputs))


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


def _apply_pure_symbol_join_rule(expression: str, rule_name: str) -> str:
    """pure symbol の join 系 rule を式へ直接適用する。"""

    if rule_name == "join":
        return expression[:2] + expression[3:]
    if rule_name == "join_swap":
        return expression[3:] + expression[:2]
    raise ValueError(f"unsupported pure-symbol join rule: {rule_name}")


def _pure_symbol_join_rule_names(expression: str, output: str) -> frozenset[str]:
    """例題が join / join_swap のどちらに構文一致するかを返す。"""

    matched_rule_names: set[str] = set()
    for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER:
        if output == _apply_pure_symbol_join_rule(expression, rule_name):
            matched_rule_names.add(rule_name)
    return frozenset(matched_rule_names)


def _first_pure_symbol_join_failure(
    rule_name: str,
    examples: list[tuple[str, str]],
) -> tuple[int, str, str, str] | None:
    """join 系 rule の最初の不一致例を返す。"""

    for example_index, (expression, expected_output) in enumerate(examples, start=1):
        actual_output = _apply_pure_symbol_join_rule(expression, rule_name)
        if actual_output != expected_output:
            return example_index, expression, actual_output, expected_output
    return None


def _collect_pure_symbol_join_only_rule_candidates(
    examples: list[tuple[str, str]],
    query: str,
) -> list[tuple[str, str]]:
    """same-center example に一致する join-only 候補を返す。"""

    same_center_examples = _get_same_center_examples(examples, query)
    if not same_center_examples:
        return []

    candidates: list[tuple[str, str]] = []
    for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER:
        if _first_pure_symbol_join_failure(rule_name, same_center_examples) is not None:
            continue
        candidates.append((rule_name, _apply_pure_symbol_join_rule(query, rule_name)))
    return candidates


def _format_pure_symbol_reasoning_text(text: str) -> str:
    """Nemotron 参考 trace と同じ括弧付き表記へ整形する。"""

    return "".join(f"【{char}】" for char in text)


def _format_pure_symbol_reasoning_result(text: str) -> str:
    """最終候補の強調表記を返す。"""

    return f"【{{{text}}}】"


def _describe_pure_symbol_join_reasoning_label(
    expression: str,
    output: str,
) -> str:
    """例題 1 本から join-only の説明ラベルを返す。"""

    matched_rule_names = [
        rule_name
        for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER
        if rule_name in _pure_symbol_join_rule_names(expression, output)
    ]
    if not matched_rule_names:
        return "unknown"
    if len(matched_rule_names) == 1:
        return PURE_SYMBOL_JOIN_REASONING_LABELS[matched_rule_names[0]]
    return "concatenation and reverse concatenation"


def _build_pure_symbol_join_only_example_trace_lines(
    expression: str,
    output: str,
) -> tuple[str, ...]:
    """例題 1 本ぶんの Nemotron 風 trace を返す。"""

    join_output = _apply_pure_symbol_join_rule(expression, "join")
    join_swap_output = _apply_pure_symbol_join_rule(expression, "join_swap")
    reasoning_label = _describe_pure_symbol_join_reasoning_label(expression, output)
    return (
        f"【{expression}】 = 【{output}】",
        f"  input: {_format_pure_symbol_reasoning_text(expression)}",
        f"  left:{_format_pure_symbol_reasoning_text(expression[:2])}",
        f"  operator: 【{expression[2]}】",
        f"  right:{_format_pure_symbol_reasoning_text(expression[3:])}",
        f"  output: {_format_pure_symbol_reasoning_text(output)}",
        f"  concatenation: {_format_pure_symbol_reasoning_text(join_output)} {'match' if join_output == output else 'mismatch'}",
        f"  reverse concatenation: {_format_pure_symbol_reasoning_text(join_swap_output)} {'match' if join_swap_output == output else 'mismatch'}",
        f"  operator: 【{expression[2]}】{reasoning_label}",
    )


def _collect_pure_symbol_join_candidates_by_operator(
    examples: tuple[PureSymbolNumeric24Example, ...],
) -> dict[str, frozenset[str]]:
    """operator ごとに join 系として残る候補 rule を集約する。"""

    candidates_by_operator: dict[str, frozenset[str]] = {}
    for example in examples:
        local_candidates = _pure_symbol_join_rule_names(
            example.expression,
            example.output,
        )
        previous_candidates = candidates_by_operator.get(example.operator)
        if previous_candidates is None:
            candidates_by_operator[example.operator] = local_candidates
            continue
        candidates_by_operator[example.operator] = previous_candidates & local_candidates
    return candidates_by_operator


def _resolve_pure_symbol_join_query_prediction(
    query: str,
    join_rule_names: frozenset[str],
) -> PureSymbolNumeric24BridgeResult | None:
    """query operator が join 系なら直接答えを返す。"""

    if not join_rule_names:
        return None
    candidate_predictions = {
        _apply_pure_symbol_join_rule(query, rule_name)
        for rule_name in join_rule_names
    }
    if len(candidate_predictions) != 1:
        return None
    prediction = next(iter(candidate_predictions))
    if len(join_rule_names) == 1:
        resolved_rule_name = next(iter(join_rule_names))
        return PureSymbolNumeric24BridgeResult(
            prediction=prediction,
            trace_lines=(
                f"Attempt 1: Recognize operator '{query[2]}' as pure-symbol {resolved_rule_name} from the examples.",
                f"Attempt 2: Apply {resolved_rule_name} directly to {query} -> {prediction}.",
            ),
        )
    return PureSymbolNumeric24BridgeResult(
        prediction=prediction,
        trace_lines=(
            f"Attempt 1: Recognize operator '{query[2]}' as a pure-symbol join-family operator from the examples.",
            f"Attempt 2: Both join-family variants agree on {query} -> {prediction}, so return it directly.",
        ),
    )


def _collect_pure_symbol_numeric24_examples(
    examples: list[tuple[str, str]],
    *,
    operator_symbols: set[str],
) -> tuple[PureSymbolNumeric24Example, ...] | None:
    """例題行から bridge 用の例題情報を集める。"""

    parsed_examples: list[PureSymbolNumeric24Example] = []
    for lhs, rhs in examples:
        operator = lhs[2]
        if _uses_operator_symbol_outside_center(lhs, operator_symbols):
            return None
        if any(char in operator_symbols and char != operator for char in rhs):
            return None
        parsed_examples.append(
            PureSymbolNumeric24Example(
                expression=lhs,
                output=rhs,
                operator=operator,
            )
        )
    return tuple(parsed_examples)


def _build_pure_symbol_numeric24_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> PureSymbolNumeric24Problem | None:
    """pure symbol prompt を numeric24 bridge 用の探索問題へ落とす。"""

    operator_symbols = {lhs[2] for lhs, _ in examples}
    operator_symbols.add(query[2])
    if _uses_operator_symbol_outside_center(query, operator_symbols):
        return None
    collected = _collect_pure_symbol_numeric24_examples(
        examples,
        operator_symbols=operator_symbols,
    )
    if collected is None:
        return None
    parsed_examples = collected
    join_candidates_by_operator = _collect_pure_symbol_join_candidates_by_operator(
        parsed_examples,
    )
    query_join_rule_names = join_candidates_by_operator.get(query[2], frozenset())
    direct_result = _resolve_pure_symbol_join_query_prediction(
        query,
        query_join_rule_names,
    )
    if direct_result is not None:
        return PureSymbolNumeric24Problem(
            examples=(),
            query=query,
            ordered_digit_symbols=(),
            direct_prediction=direct_result.prediction,
        )
    if query_join_rule_names:
        return None

    numeric_examples = tuple(
        example
        for example in parsed_examples
        if not join_candidates_by_operator.get(example.operator, frozenset())
    )
    if not numeric_examples:
        return None

    symbol_counter: Counter[str] = Counter()
    for example in numeric_examples:
        for index, char in enumerate(example.expression):
            if index == 2:
                continue
            symbol_counter[char] += 2
        for char in example.output:
            if char not in operator_symbols:
                symbol_counter[char] += 1
    for index, char in enumerate(query):
        if index == 2:
            continue
        symbol_counter[char] += 3

    if not symbol_counter or len(symbol_counter) > 10:
        return None

    ordered_digit_symbols = tuple(
        symbol
        for symbol, _count in sorted(
            symbol_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )
    return PureSymbolNumeric24Problem(
        examples=numeric_examples,
        query=query,
        ordered_digit_symbols=ordered_digit_symbols,
    )


def _transform_pure_symbol_numeric24_text(
    text: str,
    symbol_to_digit: dict[str, str],
) -> str:
    """記号列を digit 割当に従って numeric24 用テキストへ変換する。"""

    return "".join(symbol_to_digit.get(char, char) for char in text)


def _build_pure_symbol_numeric24_prompt(
    problem: PureSymbolNumeric24Problem,
    symbol_to_digit: dict[str, str],
) -> str:
    """digit 割当から numeric24 solver 用 prompt を組み立てる。"""

    lines = [
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:",
    ]
    lines.extend(
        f"{_transform_pure_symbol_numeric24_text(example.expression, symbol_to_digit)} = "
        f"{_transform_pure_symbol_numeric24_text(example.output, symbol_to_digit)}"
        for example in problem.examples
    )
    lines.append(
        f"{QUERY_PREFIX} {_transform_pure_symbol_numeric24_text(problem.query, symbol_to_digit)}"
    )
    return "\n".join(lines)


def _decode_pure_symbol_numeric24_output(
    predicted_output: str,
    digit_to_symbol: dict[str, str],
) -> str | None:
    """numeric24 の出力を pure symbol 側の文字列へ戻す。"""

    decoded_chars: list[str] = []
    for char in predicted_output:
        if not char.isdigit():
            decoded_chars.append(char)
            continue
        mapped_symbol = digit_to_symbol.get(char)
        if mapped_symbol is None:
            return None
        decoded_chars.append(mapped_symbol)
    return "".join(decoded_chars)


def _solve_pure_symbol_numeric24_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> PureSymbolNumeric24BridgeResult | None:
    """pure symbol prompt を numeric24 bridge で一意に解けるなら返す。"""

    problem = _build_pure_symbol_numeric24_problem(examples, query)
    if problem is None:
        return None
    if problem.direct_prediction is not None:
        resolved_rule_names = _collect_pure_symbol_join_candidates_by_operator(
            _collect_pure_symbol_numeric24_examples(
                examples,
                operator_symbols={lhs[2] for lhs, _ in examples} | {query[2]},
            )
            or ()
        ).get(query[2], frozenset())
        return _resolve_pure_symbol_join_query_prediction(query, resolved_rule_names)
    if math.perm(10, len(problem.ordered_digit_symbols)) > PURE_SYMBOL_NUMERIC24_MAX_ASSIGNMENTS:
        return None

    predictions: set[str] = set()
    for assigned_digits in permutations("0123456789", len(problem.ordered_digit_symbols)):
        symbol_to_digit = dict(
            zip(problem.ordered_digit_symbols, assigned_digits, strict=True)
        )
        digit_to_symbol = {
            digit: symbol
            for symbol, digit in symbol_to_digit.items()
        }
        transformed_prompt = _build_pure_symbol_numeric24_prompt(
            problem,
            symbol_to_digit,
        )
        solve_result = solve_numeric_24_prompt(transformed_prompt)
        if solve_result is None:
            continue
        prediction = _decode_pure_symbol_numeric24_output(
            solve_result.query_output,
            digit_to_symbol,
        )
        if prediction is None:
            continue
        predictions.add(prediction)
    if len(predictions) != 1:
        return None
    prediction = next(iter(predictions))
    return PureSymbolNumeric24BridgeResult(
        prediction=prediction,
        trace_lines=(
            "Attempt 1: Try the pure-symbol numeric24 bridge. Exhaustive symbol-to-digit assignments over the non-join symbols all agreed on one query answer.",
            f"Attempt 2: Apply the bridged numeric24 rule set to {query} -> {prediction}.",
        ),
    )


def _iter_templates(output_length: int, constant_chars: list[str]) -> list[Template]:
    """出力長ごとのテンプレート候補を単純さ順に列挙する。"""

    templates: list[Template] = []

    for indices in product(range(5), repeat=output_length):
        for modes in product(("identity", "mapped"), repeat=output_length):
            slots = tuple(
                Slot(kind=mode, source_index=index)
                for index, mode in zip(indices, modes, strict=True)
            )
            templates.append(Template(slots=slots))

    for const_position in range(output_length):
        for constant in constant_chars:
            for indices in product(range(5), repeat=output_length - 1):
                for modes in product(("identity", "mapped"), repeat=output_length - 1):
                    slots: list[Slot] = []
                    source_offset = 0
                    for output_index in range(output_length):
                        if output_index == const_position:
                            slots.append(Slot(kind="constant", constant=constant))
                            continue
                        slots.append(
                            Slot(
                                kind=modes[source_offset],
                                source_index=indices[source_offset],
                            )
                        )
                        source_offset += 1
                    templates.append(Template(slots=tuple(slots)))

    return sorted(set(templates), key=Template.score_key)


def _get_same_center_examples(
    examples: list[tuple[str, str]],
    query: str,
) -> list[tuple[str, str]]:
    """query と同じ中心記号を持つ例題だけを返す。"""

    return [example for example in examples if example[0][2] == query[2]]


def _select_relevant_examples(
    examples: list[tuple[str, str]],
    query: str,
) -> list[tuple[str, str]]:
    """query と同じ中心記号を優先し、なければ全例題へ戻す。"""

    same_center_examples = _get_same_center_examples(examples, query)
    if same_center_examples:
        return same_center_examples
    return examples


def _build_canonical_family_key(
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[tuple[tuple[str, ...], ...], dict[str, str], int]:
    """中心記号サブ問題の canonical key と token 逆写像を作る。"""

    center = query[2]
    relevant_examples = _get_same_center_examples(examples, query)
    mapping: dict[str, str] = {}
    inverse: dict[str, str] = {}
    next_id = 0

    def canon(text: str) -> tuple[str, ...]:
        nonlocal next_id
        out: list[str] = []
        for char in text:
            if char not in mapping:
                token = f"S{next_id}"
                mapping[char] = token
                inverse[token] = char
                next_id += 1
            out.append(mapping[char])
        return tuple(out)

    key_parts: list[tuple[str, ...]] = [("CENTER",) + canon(center)]
    for lhs, rhs in relevant_examples:
        key_parts.append(("EX",) + canon(lhs) + ("=>",) + canon(rhs))
    key_parts.append(("Q",) + canon(query))
    return tuple(key_parts), inverse, len(relevant_examples)


def _build_full_prompt_canonical_key(
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[tuple[tuple[str, ...], ...], dict[str, str]]:
    """prompt 全体を対象にした canonical key を作る。"""

    mapping: dict[str, str] = {}
    inverse: dict[str, str] = {}
    next_id = 0

    def canon(text: str) -> tuple[str, ...]:
        nonlocal next_id
        out: list[str] = []
        for char in text:
            if char not in mapping:
                token = f"S{next_id}"
                mapping[char] = token
                inverse[token] = char
                next_id += 1
            out.append(mapping[char])
        return tuple(out)

    key_parts: list[tuple[str, ...]] = []
    for lhs, rhs in examples:
        key_parts.append(("EX",) + canon(lhs) + ("=>",) + canon(rhs))
    key_parts.append(("Q",) + canon(query))
    return tuple(key_parts), inverse


def _flatten_canonical_key(
    key: tuple[tuple[str, ...], ...],
) -> tuple[str, ...]:
    """canonical key を位置比較しやすい 1 次元列へ潰す。"""

    return tuple(item for part in key for item in part)


def _canonicalize_answer(answer: str, inverse: dict[str, str]) -> tuple[str, ...] | None:
    """実文字 answer を canonical token 列へ写す。"""

    forward = {char: token for token, char in inverse.items()}
    try:
        return tuple(forward[char] for char in answer)
    except KeyError:
        return None


def _instantiate_canonical_answer(
    answer_tokens: tuple[str, ...],
    inverse: dict[str, str],
) -> str | None:
    """canonical token 列を query 側の実文字列へ戻す。"""

    try:
        return "".join(inverse[token] for token in answer_tokens)
    except KeyError:
        return None


def _find_local_train_csv() -> Path | None:
    """ローカル train.csv を祖先ディレクトリから探す。"""

    for base in Path(__file__).resolve().parents:
        candidate = base / LOCAL_TRAIN_RELATIVE_PATH
        if candidate.exists():
            return candidate
    return None


@lru_cache(maxsize=1)
def _build_retrieval_index() -> dict[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    """local train から exact canonical family の majority answer を作る。"""

    train_path = _find_local_train_csv()
    if train_path is None:
        return {}

    counters: dict[tuple[tuple[str, ...], ...], Counter[tuple[str, ...]]] = defaultdict(Counter)
    with train_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            prompt = row.get("prompt")
            answer = row.get("answer")
            if prompt is None or answer is None:
                continue
            parsed = _parse_prompt(prompt)
            if parsed is None:
                continue
            examples, query = parsed
            if not _is_pure_symbol_problem(examples, query):
                continue
            key, inverse, _ = _build_canonical_family_key(examples, query)
            answer_tokens = _canonicalize_answer(answer, inverse)
            if answer_tokens is None:
                continue
            counters[key][answer_tokens] += 1

    index: dict[tuple[tuple[str, ...], ...], tuple[str, ...]] = {}
    for key, counter in counters.items():
        top = counter.most_common(2)
        best_tokens, best_count = top[0]
        if best_count < 2:
            continue
        if len(top) > 1 and top[1][1] == best_count:
            continue
        index[key] = best_tokens
    return index


@lru_cache(maxsize=1)
def _build_similar_retrieval_index() -> dict[str, list[SimilarRetrievalCandidate]]:
    """中心記号ごとの類似 retrieval 候補を構築する。"""

    train_path = _find_local_train_csv()
    if train_path is None:
        return {}

    grouped: dict[str, list[SimilarRetrievalCandidate]] = defaultdict(list)
    with train_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            prompt = row.get("prompt")
            answer = row.get("answer")
            if prompt is None or answer is None:
                continue
            parsed = _parse_prompt(prompt)
            if parsed is None:
                continue
            examples, query = parsed
            if not _is_pure_symbol_problem(examples, query):
                continue
            key, inverse = _build_full_prompt_canonical_key(examples, query)
            answer_tokens = _canonicalize_answer(answer, inverse)
            if answer_tokens is None:
                continue
            grouped[query[2]].append(
                SimilarRetrievalCandidate(
                    flat_key=_flatten_canonical_key(key),
                    answer_tokens=answer_tokens,
                )
            )
    return dict(grouped)


def _score_similar_retrieval_candidate(
    target_key: tuple[str, ...],
    candidate_key: tuple[str, ...],
) -> float:
    """同じ長さの flattened key 同士の位置一致率を返す。"""

    if len(target_key) != len(candidate_key):
        return -1.0
    matches = sum(
        target_item == candidate_item
        for target_item, candidate_item in zip(target_key, candidate_key, strict=True)
    )
    return matches / len(target_key)


def _meets_similar_retrieval_threshold(
    target_key: tuple[str, ...],
    score: float,
) -> bool:
    """許容ミスマッチ数以内の近傍だけを受け入れる。"""

    max_mismatches = SIMILAR_RETRIEVAL_MAX_MISMATCHES
    required_matches = len(target_key) - max_mismatches
    return score >= (required_matches / len(target_key))


def _lookup_retrieval_fallback(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    """exact canonical family hit があるときだけ retrieval fallback を返す。"""

    key, inverse, relevant_count = _build_canonical_family_key(examples, query)
    if relevant_count != 0:
        return None
    answer_tokens = _build_retrieval_index().get(key)
    if answer_tokens is None:
        return None
    return _instantiate_canonical_answer(answer_tokens, inverse)


def _lookup_similar_retrieval_fallback(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    """exact hit がないとき、高一致の近傍 family から答えを復元する。"""

    _, _, relevant_count = _build_canonical_family_key(examples, query)
    if relevant_count != 0:
        return None

    key, inverse = _build_full_prompt_canonical_key(examples, query)
    target_key = _flatten_canonical_key(key)
    best_score = -1.0
    best_output: str | None = None
    best_is_unique = False

    for candidate in _build_similar_retrieval_index().get(query[2], []):
        if candidate.flat_key == target_key:
            continue
        score = _score_similar_retrieval_candidate(target_key, candidate.flat_key)
        if not _meets_similar_retrieval_threshold(target_key, score):
            continue
        output = _instantiate_canonical_answer(candidate.answer_tokens, inverse)
        if output is None:
            continue
        if score > best_score:
            best_score = score
            best_output = output
            best_is_unique = True
            continue
        if score == best_score:
            best_is_unique = False

    if not best_is_unique:
        return None
    return best_output


def _fit_template(
    template: Template,
    examples: list[tuple[str, str]],
) -> list[dict[str, str]] | None:
    """例題全件と整合する写像制約を作る。"""

    mappings = [dict() for _ in range(5)]

    for lhs, rhs in examples:
        if len(rhs) != len(template.slots):
            return None
        for slot, output_char in zip(template.slots, rhs, strict=True):
            if slot.kind == "constant":
                if slot.constant != output_char:
                    return None
                continue
            assert slot.source_index is not None
            input_char = lhs[slot.source_index]
            if slot.kind == "identity":
                if input_char != output_char:
                    return None
                continue
            mapped_char = mappings[slot.source_index].get(input_char)
            if mapped_char is None:
                mappings[slot.source_index][input_char] = output_char
                continue
            if mapped_char != output_char:
                return None

    return mappings


def _apply_template(
    template: Template,
    mappings: list[dict[str, str]],
    query: str,
) -> str | None:
    """学習したテンプレートを query に適用する。"""

    output: list[str] = []
    for slot in template.slots:
        if slot.kind == "constant":
            assert slot.constant is not None
            output.append(slot.constant)
            continue
        assert slot.source_index is not None
        query_char = query[slot.source_index]
        if slot.kind == "identity":
            output.append(query_char)
            continue
        mapped_char = mappings[slot.source_index].get(query_char)
        if mapped_char is None:
            return None
        output.append(mapped_char)
    return "".join(output)


def _solve_pure_symbol_problem(
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    """既存の pure symbol solver 本体を実行する。"""

    numeric24_result = _solve_pure_symbol_numeric24_problem(examples, query)
    if numeric24_result is not None:
        return numeric24_result.prediction

    same_center_examples = _get_same_center_examples(examples, query)
    if not same_center_examples:
        retrieval_fallback = _lookup_retrieval_fallback(examples, query)
        if retrieval_fallback is not None:
            return retrieval_fallback

        similar_retrieval_fallback = _lookup_similar_retrieval_fallback(examples, query)
        if similar_retrieval_fallback is not None:
            return similar_retrieval_fallback

    relevant_examples = same_center_examples or examples
    output_lengths = sorted({len(rhs) for _, rhs in relevant_examples})
    constant_chars = sorted({char for _, rhs in relevant_examples for char in rhs})

    best_key: tuple[int, int, int, tuple[tuple[str, int, str], ...]] | None = None
    best_output: str | None = None

    for output_length in output_lengths:
        for template in _iter_templates(output_length=output_length, constant_chars=constant_chars):
            mappings = _fit_template(template, relevant_examples)
            if mappings is None:
                continue
            output = _apply_template(template, mappings, query)
            if output is None:
                continue
            key = template.score_key()
            if best_key is None or key < best_key:
                best_key = key
                best_output = output

    return best_output


def _format_template(template: Template) -> str:
    """template を人間が読める rewrite ルール表現へ整形する。"""

    if all(slot.kind == "identity" for slot in template.slots):
        positions: list[int] = []
        for slot in template.slots:
            assert slot.source_index is not None
            positions.append(slot.source_index + 1)
        if len(positions) == 1:
            return f"keep only input position {positions[0]}"
        if positions and len(set(positions)) == 1:
            repeat_count_text = {
                1: "once",
                2: "twice",
                3: "three times",
                4: "four times",
                5: "five times",
            }.get(len(positions), f"{len(positions)} times")
            return f"repeat input position {positions[0]} {repeat_count_text}"
        if positions == sorted(positions) and len(set(positions)) == len(positions):
            missing_positions = [position for position in range(1, 6) if position not in positions]
            if len(missing_positions) == 1:
                return (
                    f"drop input position {missing_positions[0]} and keep the other {len(positions)} characters in order"
                )
            return f"keep input positions {', '.join(str(position) for position in positions)} in order"
        return f"copy input positions {', '.join(str(position) for position in positions)} in order"

    parts: list[str] = []
    for slot in template.slots:
        if slot.kind == "constant":
            parts.append(f"write constant {slot.constant!r}")
            continue
        assert slot.source_index is not None
        source_position = slot.source_index + 1
        if slot.kind == "identity":
            parts.append(f"keep input position {source_position}")
            continue
        parts.append(f"rewrite input position {source_position} through a learned substitution")
    return "; ".join(parts)


def _describe_template_failure(
    template: Template,
    examples: list[tuple[str, str]],
    query: str,
) -> str | None:
    """template の最初の失敗理由を人間向けに返す。"""

    mappings = [dict() for _ in range(5)]
    for example_index, (lhs, rhs) in enumerate(examples, start=1):
        if len(rhs) != len(template.slots):
            return (
                f"Failed on example {example_index} because this rule emits {len(template.slots)} character"
                f"{'' if len(template.slots) == 1 else 's'}, but the example output has {len(rhs)} characters."
            )
        for output_position, (slot, output_char) in enumerate(zip(template.slots, rhs, strict=True), start=1):
            if slot.kind == "constant":
                assert slot.constant is not None
                if slot.constant != output_char:
                    return (
                        f"Failed on example {example_index} at output position {output_position} because this rule would insert "
                        f"{slot.constant}, but the example output has {output_char}."
                    )
                continue

            assert slot.source_index is not None
            input_char = lhs[slot.source_index]
            if slot.kind == "identity":
                if input_char != output_char:
                    return (
                        f"Failed on example {example_index} at output position {output_position} because that would copy {input_char}, "
                        f"but the example output has {output_char}."
                    )
                continue

            mapped_char = mappings[slot.source_index].get(input_char)
            if mapped_char is None:
                mappings[slot.source_index][input_char] = output_char
                continue
            if mapped_char != output_char:
                return (
                    f"Failed on example {example_index} at output position {output_position} because the learned mapping would produce "
                    f"{mapped_char}, but the example output has {output_char}."
                )

    for output_position, slot in enumerate(template.slots, start=1):
        if slot.kind != "mapped":
            continue
        assert slot.source_index is not None
        query_char = query[slot.source_index]
        if query_char not in mappings[slot.source_index]:
            return (
                f"Failed on the query at output position {output_position} because no learned mapping is available for "
                f"query character {query_char} from input position {slot.source_index + 1}."
            )
    return None


def _first_numeric_failure(
    operation: NumericOperation,
    examples: list[NumericExample],
) -> tuple[int, str, str] | None:
    """numeric 演算の最初の反例を返す。"""

    for example_index, example in enumerate(examples, start=1):
        actual_output = operation.apply(example.operands)
        if not _numeric_outputs_match(actual_output, example.output):
            expression = f"{example.operands.left_text}{example.operator}{example.operands.right_text}"
            return example_index, expression, "None" if actual_output is None else actual_output
    return None


def _lookup_similar_retrieval_fallback_details(
    examples: list[tuple[str, str]],
    query: str,
) -> tuple[str | None, str]:
    """similar retrieval の結果と説明文を返す。"""

    _, _, relevant_count = _build_canonical_family_key(examples, query)
    if relevant_count != 0:
        return None, "Failed because same-center examples were already available."

    key, inverse = _build_full_prompt_canonical_key(examples, query)
    target_key = _flatten_canonical_key(key)
    best_score = -1.0
    best_output: str | None = None
    best_is_unique = False

    for candidate in _build_similar_retrieval_index().get(query[2], []):
        if candidate.flat_key == target_key:
            continue
        score = _score_similar_retrieval_candidate(target_key, candidate.flat_key)
        if not _meets_similar_retrieval_threshold(target_key, score):
            continue
        output = _instantiate_canonical_answer(candidate.answer_tokens, inverse)
        if output is None:
            continue
        if score > best_score:
            best_score = score
            best_output = output
            best_is_unique = True
            continue
        if score == best_score:
            best_is_unique = False

    acceptance_threshold = (len(target_key) - SIMILAR_RETRIEVAL_MAX_MISMATCHES) / len(target_key)
    if best_output is None:
        return None, f"Failed because no nearby family reached the acceptance threshold of {acceptance_threshold:.2f}."
    if not best_is_unique:
        return None, f"Failed because the best nearby family score {best_score:.2f} was not unique."
    return best_output, f"This matched a nearby family with score {best_score:.2f}."


def _format_operation_name_sample(operations: list[NumericOperation]) -> str:
    """numeric rule 名の短いサンプル列を返す。"""

    sample_names = [operation.name for operation in operations[:3]]
    if len(sample_names) == 1:
        return sample_names[0]
    if len(sample_names) == 2:
        return f"{sample_names[0]} and {sample_names[1]}"
    return f"{sample_names[0]}, {sample_names[1]}, and {sample_names[2]}"


@cache
def solve_equation_transformation_pure_join_only_details(prompt: str) -> EquationTransformationSolveDetails:
    """pure symbol の join / join_swap だけを検証する詳細 solver。"""

    parsed = _parse_prompt(prompt)
    if parsed is None:
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=("Attempt 1: Parse the equation-transformation prompt. Failed to read valid examples and a query.",),
        )

    examples, query = parsed
    if not _is_pure_symbol_problem(examples, query):
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=(
                "We need to infer the transformation rule from the examples.",
                r"I will put my final answer inside \boxed{}.",
                "",
                "This prompt does not match a supported pure-symbol task for the join-only solver.",
            ),
        )

    same_center_examples = _get_same_center_examples(examples, query)
    trace_lines: list[str] = [
        "We need to infer the transformation rule from the examples.",
        r"I will put my final answer inside \boxed{}.",
        "",
    ]
    for example_index, (expression, output) in enumerate(examples):
        trace_lines.extend(_build_pure_symbol_join_only_example_trace_lines(expression, output))
        if example_index != len(examples) - 1:
            trace_lines.append("")

    trace_lines.extend(
        [
            "",
            f"Question【{query}】",
            f"  input: {_format_pure_symbol_reasoning_text(query)}",
            f"  left:{_format_pure_symbol_reasoning_text(query[:2])}",
            f"  operator:【{query[2]}】",
            f"  right:{_format_pure_symbol_reasoning_text(query[3:])}",
            "",
        ]
    )
    if not same_center_examples:
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=tuple(
                [
                    *trace_lines,
                    "The question operator is not found in the examples.",
                    "This join-only solver returns no answer without same-center examples.",
                ]
            ),
        )

    matched_predictions: dict[str, str] = {}
    for rule_name in PURE_SYMBOL_JOIN_RULE_ORDER:
        failure = _first_pure_symbol_join_failure(rule_name, same_center_examples)
        if failure is not None:
            continue
        matched_predictions[rule_name] = _apply_pure_symbol_join_rule(query, rule_name)

    if not matched_predictions:
        trace_lines.extend(
            [
                f"The question operator is 【{query[2]}】, which is unknown.",
                "This join-only solver returns no answer for unknown operators.",
            ]
        )
        return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))

    unique_predictions = set(matched_predictions.values())
    if len(unique_predictions) != 1:
        trace_lines.extend(
            [
                f"The question operator is 【{query[2]}】, which is compatible with both concatenation and reverse concatenation.",
                "The join-only variants disagree on the query output, so this solver returns no answer.",
            ]
        )
        return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))

    prediction = next(iter(unique_predictions))
    if len(matched_predictions) == 1:
        resolved_rule_name = next(iter(matched_predictions))
        reasoning_label = PURE_SYMBOL_JOIN_REASONING_LABELS[resolved_rule_name]
        trace_lines.extend(
            [
                f"The question operator is 【{query[2]}】, which is {reasoning_label}.",
                "",
                f"  {reasoning_label}({_format_pure_symbol_reasoning_text(query[:2])}, {_format_pure_symbol_reasoning_text(query[3:])}) = {_format_pure_symbol_reasoning_text(prediction)}",
                f"  output: 【{prediction}】-> {_format_pure_symbol_reasoning_result(prediction)}",
            ]
        )
        return EquationTransformationSolveDetails(prediction=prediction, trace_lines=tuple(trace_lines))

    trace_lines.extend(
        [
            f"The question operator is 【{query[2]}】, which is compatible with both concatenation and reverse concatenation.",
            "",
            f"  concatenation({_format_pure_symbol_reasoning_text(query[:2])}, {_format_pure_symbol_reasoning_text(query[3:])}) = {_format_pure_symbol_reasoning_text(prediction)}",
            f"  reverse concatenation({_format_pure_symbol_reasoning_text(query[:2])}, {_format_pure_symbol_reasoning_text(query[3:])}) = {_format_pure_symbol_reasoning_text(prediction)}",
            f"  output: 【{prediction}】-> {_format_pure_symbol_reasoning_result(prediction)}",
        ]
    )
    return EquationTransformationSolveDetails(prediction=prediction, trace_lines=tuple(trace_lines))


@lru_cache(maxsize=None)
def solve_equation_transformation_details(prompt: str) -> EquationTransformationSolveDetails:
    """equation transformation solver の詳細 trace つき結果を返す。"""

    parsed = _parse_prompt(prompt)
    if parsed is None:
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=("Attempt 1: Parse the equation-transformation prompt. Failed to read valid examples and a query.",),
        )

    examples, query = parsed
    if _is_numeric_problem(examples, query):
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(query) is None:
            return EquationTransformationSolveDetails(
                prediction=None,
                trace_lines=(
                    f"Attempt 1: Select the numeric branch from example shape. Failed because query {query} is not a valid numeric expression.",
                ),
            )
        query_operator, query_operands = _parse_numeric_expression(query)
        query_examples = [
            example
            for example in _build_numeric_examples(examples, allow_non_integer_output=True)
            if example.operator == query_operator
        ]
        if not query_examples:
            return EquationTransformationSolveDetails(
                prediction=None,
                trace_lines=(
                    f"Attempt 1: Select the numeric branch for operator {query_operator}. Failed because no examples use this operator.",
                ),
            )

        trace_lines = [f"Attempt 1: Select the numeric branch for operator {query_operator}."]
        attempt_number = 2
        query_matches = sorted(
            _find_matching_numeric_operations(query_examples, query_operator=query_operator),
            key=_numeric_operation_sort_key,
        )
        operations = list(_numeric_operations_for_operator(query_operator))
        failed_operations: list[tuple[NumericOperation, tuple[int, str, str]]] = []
        for operation in operations:
            failure = _first_numeric_failure(operation, query_examples)
            if failure is None:
                explicit_failures = failed_operations[:NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT]
                omitted_failures = failed_operations[NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT:]
                for failed_operation, (example_index, expression, actual_output) in explicit_failures:
                    trace_lines.append(
                        f"Attempt {attempt_number}: Test {failed_operation.name}. Failed on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
                    )
                    attempt_number += 1
                if omitted_failures:
                    sample_text = _format_operation_name_sample(
                        [failed_operation for failed_operation, _ in omitted_failures]
                    )
                    first_omitted_operation, (example_index, expression, actual_output) = omitted_failures[0]
                    trace_lines.append(
                        f"Attempt {attempt_number}: Test {len(omitted_failures)} more numeric rules, starting with {sample_text}. "
                        f"First failure was {first_omitted_operation.name} on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
                    )
                    attempt_number += 1
                trace_lines.append(
                    f"Attempt {attempt_number}: Test {operation.name}. This matches all {len(query_examples)} examples."
                )
                attempt_number += 1
                best_priority_class = _numeric_operation_priority_class(query_matches[0])
                best_outputs = {
                    output
                    for candidate in query_matches
                    if _numeric_operation_priority_class(candidate) == best_priority_class
                    if (output := candidate.apply(query_operands)) is not None
                }
                if len(best_outputs) != 1:
                    trace_lines.append(
                        f"Attempt {attempt_number}: Highest-priority numeric rules disagreed on the query output: {', '.join(sorted(best_outputs))}."
                    )
                    return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))
                prediction = next(iter(best_outputs))
                trace_lines.append(
                    f"Attempt {attempt_number}: Apply {operation.name} to {query} -> {prediction}."
                )
                return EquationTransformationSolveDetails(prediction=prediction, trace_lines=tuple(trace_lines))

            failed_operations.append((operation, failure))

        explicit_failures = failed_operations[:NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT]
        omitted_failures = failed_operations[NUMERIC_TRACE_EXPLICIT_FAILURE_LIMIT:]
        for failed_operation, (example_index, expression, actual_output) in explicit_failures:
            trace_lines.append(
                f"Attempt {attempt_number}: Test {failed_operation.name}. Failed on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
            )
            attempt_number += 1
        if omitted_failures:
            sample_text = _format_operation_name_sample(
                [failed_operation for failed_operation, _ in omitted_failures]
            )
            first_omitted_operation, (example_index, expression, actual_output) = omitted_failures[0]
            trace_lines.append(
                f"Attempt {attempt_number}: Test {len(omitted_failures)} more numeric rules, starting with {sample_text}. "
                f"First failure was {first_omitted_operation.name} on example {example_index}: {expression} -> {actual_output}, expected {query_examples[example_index - 1].output}."
            )
        return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))

    if not _is_pure_symbol_problem(examples, query):
        return EquationTransformationSolveDetails(
            prediction=None,
            trace_lines=("Attempt 1: Parse the equation-transformation prompt. Failed because this prompt does not match a supported branch.",),
        )

    numeric24_result = _solve_pure_symbol_numeric24_problem(examples, query)
    if numeric24_result is not None:
        return EquationTransformationSolveDetails(
            prediction=numeric24_result.prediction,
            trace_lines=numeric24_result.trace_lines,
        )

    same_center_examples = _get_same_center_examples(examples, query)
    trace_lines: list[str] = []
    attempt_number = 1
    if same_center_examples:
        trace_lines.append(
            f"Attempt {attempt_number}: Focus on the {len(same_center_examples)} examples that use the same center symbol {query[2]!r}."
        )
        attempt_number += 1
        relevant_examples = same_center_examples
    else:
        trace_lines.append(
            f"Attempt {attempt_number}: No example uses the same center symbol as the query, so local rewrite inference is unavailable."
        )
        attempt_number += 1
        retrieval_fallback = _lookup_retrieval_fallback(examples, query)
        if retrieval_fallback is not None:
            trace_lines.append(
                f"Attempt {attempt_number}: Test exact canonical-family retrieval. This matched a local train family majority answer."
            )
            attempt_number += 1
            trace_lines.append(f"Attempt {attempt_number}: Apply the retrieved answer to {query} -> {retrieval_fallback}.")
            return EquationTransformationSolveDetails(prediction=retrieval_fallback, trace_lines=tuple(trace_lines))

        trace_lines.append(
            f"Attempt {attempt_number}: Test exact canonical-family retrieval. Failed because no exact family hit was found."
        )
        attempt_number += 1

        similar_retrieval_fallback, similar_reason = _lookup_similar_retrieval_fallback_details(examples, query)
        if similar_retrieval_fallback is not None:
            trace_lines.append(f"Attempt {attempt_number}: Test similar-family retrieval. {similar_reason}")
            attempt_number += 1
            trace_lines.append(f"Attempt {attempt_number}: Apply the retrieved answer to {query} -> {similar_retrieval_fallback}.")
            return EquationTransformationSolveDetails(prediction=similar_retrieval_fallback, trace_lines=tuple(trace_lines))

        trace_lines.append(f"Attempt {attempt_number}: Test similar-family retrieval. {similar_reason}")
        attempt_number += 1
        relevant_examples = examples

    output_lengths = sorted({len(rhs) for _, rhs in relevant_examples})
    constant_chars = sorted({char for _, rhs in relevant_examples for char in rhs})
    recorded_failure = False
    for output_length in output_lengths:
        for template in _iter_templates(output_length=output_length, constant_chars=constant_chars):
            failure_reason = _describe_template_failure(template, relevant_examples, query)
            if failure_reason is not None:
                if not recorded_failure:
                    trace_lines.append(
                        f"Attempt {attempt_number}: Try a simple rewrite rule: {_format_template(template)}. {failure_reason}"
                    )
                    attempt_number += 1
                    recorded_failure = True
                continue

            mappings = _fit_template(template, relevant_examples)
            assert mappings is not None
            output = _apply_template(template, mappings, query)
            assert output is not None
            trace_lines.append(
                f"Attempt {attempt_number}: Try a simple rewrite rule: {_format_template(template)}. This matches all {len(relevant_examples)} examples."
            )
            attempt_number += 1
            trace_lines.append(f"Attempt {attempt_number}: Apply that rewrite rule to {query} -> {output}.")
            return EquationTransformationSolveDetails(prediction=output, trace_lines=tuple(trace_lines))

    trace_lines.append("No tested retrieval rule or rewrite rule produced an answer.")
    return EquationTransformationSolveDetails(prediction=None, trace_lines=tuple(trace_lines))


def solve_equation_transformation(prompt: str) -> str | None:
    """equation transformation の pure symbol / numeric サブタイプを解く。"""

    return solve_equation_transformation_details(prompt).prediction


def solve_equation_transformation_pure_join_only(prompt: str) -> str | None:
    """pure symbol の join / join_swap だけを検証して解く。"""

    return solve_equation_transformation_pure_join_only_details(prompt).prediction


__all__ = [
    "ConstraintState",
    "DigitMaskConstraint",
    "EncodedObservationRow",
    "EncodedPureSymbolProblem",
    "EqualConstraint",
    "analyze_pure_symbol_rule_problem_frame",
    "infer_pure_symbol_rules",
    "MapEdgeConstraint",
    "NotEqualConstraint",
    "OperatorRuleEmissionResult",
    "OperatorInferenceResult",
    "PureSymbolInferenceDatasetAnalysis",
    "PureSymbolInferenceResult",
    "PURE_SYMBOL_RULE_SPECS",
    "PURE_SYMBOL_RULE_SPECS_BY_NAME",
    "encode_pure_symbol_prompt",
    "emit_operator_rule_constraints",
    "PureSymbolRuleSlot",
    "PureSymbolRuleSpec",
    "solve_equation_transformation",
    "solve_equation_transformation_details",
    "solve_equation_transformation_pure_join_only",
    "solve_equation_transformation_pure_join_only_details",
]
