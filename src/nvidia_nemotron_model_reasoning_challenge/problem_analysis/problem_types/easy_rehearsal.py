from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal
from typing import Any

from nvidia_nemotron_model_reasoning_challenge.solver.physics_gravity import (
    PHYSICS_EXAMPLE_PATTERN,
    PHYSICS_QUERY_PATTERN,
)
from nvidia_nemotron_model_reasoning_challenge.solver.roman_numeral import (
    ROMAN_QUERY_PATTERN,
)
from nvidia_nemotron_model_reasoning_challenge.solver.unit_conversion import (
    UNIT_EXAMPLE_PATTERN,
    UNIT_QUERY_PATTERN,
)

ROMAN_EXAMPLE_PATTERN_TEXT = r"(\d+) -> ([IVXLCDM]+)"
SUBTRACTIVE_ROMAN_SYMBOLS = ("IV", "IX", "XL", "XC", "CD", "CM")


def analyze_unit_conversion_problem(*, prompt: str, answer: str) -> dict[str, Any]:
    """unit_conversion の生成 prior 用統計を抽出する。"""

    examples = [(Decimal(input_text), Decimal(output_text)) for input_text, output_text in UNIT_EXAMPLE_PATTERN.findall(prompt)]
    query_match = UNIT_QUERY_PATTERN.search(prompt)
    if not examples or query_match is None:
        return _parse_error_record(answer=answer)

    query_value = Decimal(query_match.group(1))
    output_values = [output_value for _input_value, output_value in examples]
    factors = [output_value / input_value for input_value, output_value in examples]
    return {
        **_base_numeric_record(
            answer=answer,
            example_count=len(examples),
            query_value=query_value,
            example_inputs=[input_value for input_value, _output_value in examples],
            example_outputs=output_values,
        ),
        "example_input_decimal_places_json": _decimal_places_distribution_json(
            input_value for input_value, _output_value in examples
        ),
        "example_output_decimal_places_json": _decimal_places_distribution_json(output_values),
        "factor_min": _round_decimal(min(factors)),
        "factor_max": _round_decimal(max(factors)),
        "factor_mean": _round_decimal(sum(factors) / Decimal(len(factors))),
        "factor_median": _round_decimal(_median_decimal(factors)),
        "factor_spread": _round_decimal(max(factors) - min(factors)),
        "query_range_bucket": _bucket_decimal(query_value, boundaries=(Decimal("10"), Decimal("20"), Decimal("30"), Decimal("40"))),
    }


def analyze_physics_gravity_problem(*, prompt: str, answer: str) -> dict[str, Any]:
    """physics_gravity の生成 prior 用統計を抽出する。"""

    examples = [(Decimal(time_text), Decimal(distance_text)) for time_text, distance_text in PHYSICS_EXAMPLE_PATTERN.findall(prompt)]
    query_match = PHYSICS_QUERY_PATTERN.search(prompt)
    if not examples or query_match is None:
        return _parse_error_record(answer=answer)

    query_value = Decimal(query_match.group(1))
    distances = [distance for _time, distance in examples]
    k_values = [distance / (time * time) for time, distance in examples]
    g_values = [Decimal("2") * value for value in k_values]
    return {
        **_base_numeric_record(
            answer=answer,
            example_count=len(examples),
            query_value=query_value,
            example_inputs=[time for time, _distance in examples],
            example_outputs=distances,
        ),
        "example_time_decimal_places_json": _decimal_places_distribution_json(time for time, _distance in examples),
        "example_distance_decimal_places_json": _decimal_places_distribution_json(distances),
        "k_min": _round_decimal(min(k_values)),
        "k_max": _round_decimal(max(k_values)),
        "k_mean": _round_decimal(sum(k_values) / Decimal(len(k_values))),
        "k_median": _round_decimal(_median_decimal(k_values)),
        "k_spread": _round_decimal(max(k_values) - min(k_values)),
        "g_min": _round_decimal(min(g_values)),
        "g_max": _round_decimal(max(g_values)),
        "g_median": _round_decimal(_median_decimal(g_values)),
        "query_range_bucket": _bucket_decimal(query_value, boundaries=(Decimal("2"), Decimal("3"), Decimal("4"))),
    }


def analyze_numeral_system_problem(*, prompt: str, answer: str) -> dict[str, Any]:
    """numeral_system の生成 prior 用統計を抽出する。"""

    import re

    examples = [(int(number_text), numeral_text) for number_text, numeral_text in re.findall(ROMAN_EXAMPLE_PATTERN_TEXT, prompt)]
    query_match = ROMAN_QUERY_PATTERN.search(prompt)
    if not examples or query_match is None:
        return _parse_error_record(answer=answer)

    query_number = int(query_match.group(1))
    example_numbers = [number for number, _numeral in examples]
    example_outputs = [numeral for _number, numeral in examples]
    subtractive_symbols = [symbol for symbol in SUBTRACTIVE_ROMAN_SYMBOLS if symbol in answer]
    return {
        "parse_status": "ok",
        "example_count": len(examples),
        "query_value": str(query_number),
        "answer": answer,
        "answer_format": "roman",
        "answer_length": len(answer),
        "has_subtractive": bool(subtractive_symbols),
        "subtractive_symbols_json": json.dumps(subtractive_symbols, ensure_ascii=False),
        "example_has_subtractive_count": sum(
            1 for _number, numeral in examples if any(symbol in numeral for symbol in SUBTRACTIVE_ROMAN_SYMBOLS)
        ),
        "query_number_bucket": _bucket_integer(query_number),
        "ones_digit": query_number % 10,
        "tens_digit": (query_number // 10) % 10,
        "query_in_example_values": query_number in example_numbers,
        "answer_in_example_outputs": answer in example_outputs,
        "example_values_json": json.dumps(example_numbers, ensure_ascii=False),
        "example_outputs_json": json.dumps(example_outputs, ensure_ascii=False),
    }


def _base_numeric_record(
    *,
    answer: str,
    example_count: int,
    query_value: Decimal,
    example_inputs: list[Decimal],
    example_outputs: list[Decimal],
) -> dict[str, Any]:
    """numeric easy family に共通する record を組み立てる。"""

    return {
        "parse_status": "ok",
        "example_count": example_count,
        "query_value": _format_decimal(query_value),
        "answer": answer,
        "answer_decimal_places": _decimal_places(Decimal(answer)),
        "query_decimal_places": _decimal_places(query_value),
        "query_in_example_values": query_value in example_inputs,
        "answer_in_example_outputs": Decimal(answer) in example_outputs,
        "example_values_json": json.dumps([_format_decimal(value) for value in example_inputs], ensure_ascii=False),
        "example_outputs_json": json.dumps([_format_decimal(value) for value in example_outputs], ensure_ascii=False),
    }


def _parse_error_record(*, answer: str) -> dict[str, Any]:
    """parse 失敗時にも record_stats.csv の列を保つ。"""

    return {
        "parse_status": "parse_error",
        "example_count": 0,
        "query_value": "",
        "answer": answer,
    }


def _decimal_places(value: Decimal) -> int:
    """Decimal の小数桁数を返す。"""

    return max(0, -value.as_tuple().exponent)


def _decimal_places_distribution_json(values: Any) -> str:
    """小数桁数の分布を JSON 文字列で返す。"""

    counter = Counter(_decimal_places(value) for value in values)
    return json.dumps({str(key): counter[key] for key in sorted(counter)}, ensure_ascii=False)


def _median_decimal(values: list[Decimal]) -> Decimal:
    """Decimal list の中央値を返す。"""

    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / Decimal("2")


def _round_decimal(value: Decimal) -> float:
    """summary に載せやすい precision へ丸める。"""

    return float(round(value, 8))


def _format_decimal(value: Decimal) -> str:
    """Decimal を固定小数ではない通常表記へ戻す。"""

    return format(value, "f")


def _bucket_decimal(value: Decimal, *, boundaries: tuple[Decimal, ...]) -> str:
    """連続値を prior 用 bucket に落とす。"""

    previous = Decimal("0")
    for boundary in boundaries:
        if value < boundary:
            return f"{_format_decimal(previous)}_{_format_decimal(boundary)}"
        previous = boundary
    return f"{_format_decimal(previous)}_plus"


def _bucket_integer(value: int) -> str:
    """Roman numeral の query 数値を bucket 化する。"""

    if value <= 9:
        return "1_9"
    if value <= 39:
        return "10_39"
    if value <= 49:
        return "40_49"
    if value <= 89:
        return "50_89"
    if value <= 100:
        return "90_100"
    return "101_plus"


__all__ = [
    "analyze_numeral_system_problem",
    "analyze_physics_gravity_problem",
    "analyze_unit_conversion_problem",
]
