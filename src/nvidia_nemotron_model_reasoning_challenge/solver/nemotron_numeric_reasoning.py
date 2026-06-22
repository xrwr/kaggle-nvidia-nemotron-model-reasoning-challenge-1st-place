from __future__ import annotations

import re
from dataclasses import dataclass

from nvidia_nemotron_model_reasoning_challenge.solver.roman_numeral import ROMAN_QUERY_PATTERN, ROMAN_TABLE

NUMERAL_EXAMPLE_PATTERN = re.compile(r"^\s*(\d+)\s*->\s*([A-Z]+)\s*$")
UNIT_EXAMPLE_PATTERN = re.compile(r"([\d.]+)\s*m becomes\s*([\d.]+)")
UNIT_QUERY_PATTERN = re.compile(r"Now, convert the following measurement:\s*([\d.]+)\s*m")
PHYSICS_EXAMPLE_PATTERN = re.compile(r"For t\s*=\s*([\d.]+)s,\s*distance\s*=\s*([\d.]+)\s*m")
PHYSICS_QUERY_PATTERN = re.compile(r"Now, determine the falling distance for t\s*=\s*([\d.]+)s")


@dataclass(frozen=True, slots=True)
class NemotronNumeralReasoningDetails:
    """Nemotron 互換の numeral reasoning 情報。"""

    example_lines: tuple[str, ...]
    query_number: int
    prediction: str
    reference_table: tuple[RomanReferenceEntry, ...]
    decomposition_steps: tuple[RomanDecompositionStep, ...]
    pieces: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NemotronUnitConversionReasoningDetails:
    """Nemotron 互換の unit conversion reasoning 情報。"""

    examples: tuple[NemotronUnitConversionExample, ...]
    factor_values: tuple[str, ...]
    sorted_factor_values: tuple[str, ...]
    query_value_text: str
    median_factor_text: str
    median_factor_display: str
    query_multiplication_steps: tuple[NumericMultiplicationStep, ...]
    query_multiplication_result: str
    prediction: str


@dataclass(frozen=True, slots=True)
class NemotronGravityReasoningDetails:
    """Nemotron 互換の gravity reasoning 情報。"""

    examples: tuple[NemotronGravityExample, ...]
    k_values: tuple[str, ...]
    sorted_k_values: tuple[str, ...]
    query_time_text: str
    median_k_text: str
    median_k_display: str
    query_square_steps: tuple[NumericMultiplicationStep, ...]
    query_time_squared_text: str
    query_distance_steps: tuple[NumericMultiplicationStep, ...]
    query_distance_result: str
    prediction: str


@dataclass(frozen=True, slots=True)
class NumericDivisionStep:
    """Nemotron 数値 trace の割り算 1 ステップ。"""

    accumulator_text: str
    scale_text: str
    current_numerator: int
    denominator: int


@dataclass(frozen=True, slots=True)
class NumericMultiplicationStep:
    """Nemotron 数値 trace の掛け算 1 ステップ。"""

    left_text: str
    operator: str
    right_text: str
    result_text: str


@dataclass(frozen=True, slots=True)
class RomanReferenceEntry:
    """ローマ数字の参照表 1 行。"""

    value: int
    numeral: str


@dataclass(frozen=True, slots=True)
class RomanDecompositionStep:
    """ローマ数字への分解 1 ステップ。"""

    remaining: int
    value: int
    symbol: str
    remainder: int


@dataclass(frozen=True, slots=True)
class NemotronUnitConversionExample:
    """unit conversion の例 1 件ぶんの trace 情報。"""

    input_text: str
    output_text: str
    input_cast: str
    output_cast: str
    input_places: int
    output_places: int
    division_steps: tuple[NumericDivisionStep, ...]
    factor_text: str


@dataclass(frozen=True, slots=True)
class NemotronGravityExample:
    """gravity の例 1 件ぶんの trace 情報。"""

    time_text: str
    distance_text: str
    square_steps: tuple[NumericMultiplicationStep, ...]
    square_result_text: str
    show_square_result_line: bool
    time_squared_full_text: str
    distance_truncated: str
    distance_cast: str
    time_squared_cast: str
    division_steps: tuple[NumericDivisionStep, ...]
    k_text: str


def truncate_3dp(text: str) -> str:
    """小数点以下 3 桁までを打ち切って返す。"""

    if "." not in text:
        return text
    integer, frac = text.split(".")
    if len(frac) <= 3:
        return text
    return integer + "." + frac[:3]


def _decimal_places(text: str) -> int:
    if "." not in text:
        return 0
    return len(text.split(".")[1])


def _pad_decimal_places(text: str, places: int) -> str:
    if "." not in text:
        text = text + "."
    integer, frac = text.split(".")
    return integer + "." + frac.ljust(places, "0")


def cast_dp_pair(a_text: str, b_text: str) -> tuple[str, str, int, int]:
    """2 つの小数文字列を同じ桁数へそろえる。"""

    target_places = max(_decimal_places(a_text), _decimal_places(b_text))
    return (
        _pad_decimal_places(a_text, target_places),
        _pad_decimal_places(b_text, target_places),
        target_places,
        target_places,
    )


def _format_int_with_decimal_places(value: int, decimal_places: int) -> str:
    if decimal_places == 0:
        return str(value)
    text = str(value).zfill(decimal_places + 1)
    text = text[: len(text) - decimal_places] + "." + text[len(text) - decimal_places :]
    text = text.lstrip("0") or "0"
    if text.startswith("."):
        return "0" + text
    return text


def long_multiplication_steps(a_text: str, b_text: str) -> tuple[tuple[NumericMultiplicationStep, ...], str]:
    """Nemotron 互換の筆算風掛け算 step 群を返す。"""

    a_decimal_places = len(a_text.split(".")[1]) if "." in a_text else 0
    b_decimal_places = len(b_text.split(".")[1]) if "." in b_text else 0
    total_decimal_places = a_decimal_places + b_decimal_places

    a_int = int(a_text.replace(".", ""))
    b_int = int(b_text.replace(".", ""))

    steps: list[NumericMultiplicationStep] = []
    b_digits_text = str(abs(b_int))
    b_num_digits = len(b_digits_text)

    components: list[tuple[str, int, str]] = []
    for index in range(b_num_digits - 1, -1, -1):
        digit = int(b_digits_text[index])
        if digit == 0:
            continue
        component_scaled = digit * (10 ** (b_num_digits - 1 - index))
        component_text = _format_int_with_decimal_places(component_scaled, b_decimal_places)
        if b_decimal_places > 0:
            component_text = _pad_decimal_places(component_text, b_decimal_places)

        product_int = a_int * component_scaled
        product_text = _format_int_with_decimal_places(product_int, total_decimal_places)
        if total_decimal_places > 0:
            product_text = _pad_decimal_places(product_text, total_decimal_places)

        components.append((component_text, product_int, product_text))

    for component_text, _, product_text in components:
        steps.append(
            NumericMultiplicationStep(
                left_text=a_text,
                operator="*",
                right_text=component_text,
                result_text=product_text,
            )
        )

    if len(components) >= 2:
        running_total = components[0][1]
        for _, component_int, product_text in components[1:]:
            running_total_text = _format_int_with_decimal_places(running_total, total_decimal_places)
            if total_decimal_places > 0:
                running_total_text = _pad_decimal_places(running_total_text, total_decimal_places)
            running_total += component_int
            sum_text = _format_int_with_decimal_places(running_total, total_decimal_places)
            if total_decimal_places > 0:
                sum_text = _pad_decimal_places(sum_text, total_decimal_places)
            steps.append(
                NumericMultiplicationStep(
                    left_text=running_total_text,
                    operator="+",
                    right_text=product_text,
                    result_text=sum_text,
                )
            )

    total_int = a_int * b_int
    result_text = _format_int_with_decimal_places(total_int, total_decimal_places)
    return tuple(steps), result_text


def _truncate_multiplication_result_3dp(result_text: str) -> str:
    """掛け算結果を既存 trace 互換の 3 桁小数 prefix にする。"""

    normalized = result_text if "." in result_text else f"{result_text}.000"
    decimal_index = normalized.index(".")
    return normalized[: decimal_index + 4]


def long_multiplication_lines(a_text: str, b_text: str) -> tuple[list[str], str]:
    """Nemotron 互換の筆算風掛け算表示を返す。"""

    steps, result_text = long_multiplication_steps(a_text, b_text)
    return [f"{step.left_text} {step.operator} {step.right_text} = {step.result_text}" for step in steps], result_text


def long_division_steps(
    numerator_text: str,
    denominator_text: str,
    max_decimal_digits: int = 3,
) -> tuple[tuple[NumericDivisionStep, ...], str]:
    """Nemotron 互換の筆算風割り算 step 群を返す。"""

    numerator_decimal_places = len(numerator_text.split(".")[1]) if "." in numerator_text else 0
    denominator_decimal_places = len(denominator_text.split(".")[1]) if "." in denominator_text else 0
    max_decimal_places = max(numerator_decimal_places, denominator_decimal_places)

    numerator = int(round(float(numerator_text) * 10**max_decimal_places))
    denominator = int(round(float(denominator_text) * 10**max_decimal_places))

    steps: list[NumericDivisionStep] = []
    accumulator = 0
    decimal_digits = 0

    def format_accumulator() -> str:
        if decimal_digits == 0:
            return str(accumulator)
        text = str(accumulator).zfill(decimal_digits + 1)
        return text[:-decimal_digits] + "." + text[-decimal_digits:]

    def format_scale() -> str:
        if decimal_digits == 0:
            return "1"
        return "0." + "0" * (decimal_digits - 1) + "1"

    def append_step(current_numerator: int) -> None:
        steps.append(
            NumericDivisionStep(
                accumulator_text=format_accumulator(),
                scale_text=format_scale(),
                current_numerator=current_numerator,
                denominator=denominator,
            )
        )

    append_step(numerator)

    while decimal_digits <= max_decimal_digits:
        if numerator >= denominator:
            numerator -= denominator
            accumulator += 1
            append_step(numerator)
            continue
        decimal_digits += 1
        if decimal_digits > max_decimal_digits:
            break
        numerator *= 10
        accumulator *= 10
        append_step(numerator)

    if decimal_digits > max_decimal_digits:
        decimal_digits = max_decimal_digits
    return tuple(steps), format_accumulator()


def long_division_lines(
    numerator_text: str,
    denominator_text: str,
    max_decimal_digits: int = 3,
) -> tuple[list[str], str]:
    """Nemotron 互換の筆算風割り算表示を返す。"""

    steps, result_text = long_division_steps(
        numerator_text=numerator_text,
        denominator_text=denominator_text,
        max_decimal_digits=max_decimal_digits,
    )
    return [
        f"= {step.accumulator_text} + {step.scale_text} * {step.current_numerator} / {step.denominator}"
        for step in steps
    ], result_text


def _to_roman(number: int) -> str:
    pieces: list[str] = []
    remaining = number
    for value, symbol in ROMAN_TABLE:
        while remaining >= value:
            pieces.append(symbol)
            remaining -= value
    return "".join(pieces)


def build_nemotron_numeral_reasoning_details(prompt: str) -> NemotronNumeralReasoningDetails | None:
    """Nemotron 互換の numeral reasoning を組み立てる。"""

    query_match = ROMAN_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return None

    example_lines = [
        stripped_line
        for line in prompt.splitlines()
        if (stripped_line := line.strip()) and NUMERAL_EXAMPLE_PATTERN.fullmatch(stripped_line) is not None
    ]

    query_number = int(query_match.group(1))
    prediction = _to_roman(query_number)
    reference_table = tuple(RomanReferenceEntry(value=value, numeral=_to_roman(value)) for value in range(1, 101))
    remaining = query_number
    pieces: list[str] = []
    decomposition_steps: list[RomanDecompositionStep] = []
    for value, symbol in ROMAN_TABLE:
        while remaining >= value:
            decomposition_steps.append(
                RomanDecompositionStep(
                    remaining=remaining,
                    value=value,
                    symbol=symbol,
                    remainder=remaining - value,
                )
            )
            pieces.append(symbol)
            remaining -= value

    return NemotronNumeralReasoningDetails(
        example_lines=tuple(example_lines),
        query_number=query_number,
        prediction=prediction,
        reference_table=reference_table,
        decomposition_steps=tuple(decomposition_steps),
        pieces=tuple(pieces),
    )


def build_nemotron_unit_conversion_reasoning_details(
    prompt: str,
) -> NemotronUnitConversionReasoningDetails | None:
    """Nemotron 互換の unit conversion reasoning を組み立てる。"""

    example_matches = UNIT_EXAMPLE_PATTERN.findall(prompt)
    query_match = UNIT_QUERY_PATTERN.search(prompt)
    if not example_matches or query_match is None:
        return None

    examples: list[NemotronUnitConversionExample] = []
    factor_strings: list[str] = []
    for input_text, output_text in example_matches:
        if float(input_text) == 0:
            continue
        output_truncated = truncate_3dp(output_text)
        input_truncated = truncate_3dp(input_text)
        input_cast, output_cast, input_places, output_places = cast_dp_pair(input_truncated, output_truncated)
        division_steps, factor_text = long_division_steps(output_cast, input_cast)
        examples.append(
            NemotronUnitConversionExample(
                input_text=input_text,
                output_text=output_text,
                input_cast=input_cast,
                output_cast=output_cast,
                input_places=input_places,
                output_places=output_places,
                division_steps=division_steps,
                factor_text=factor_text,
            )
        )
        factor_strings.append(factor_text)

    if not factor_strings:
        return None

    factor_pairs = sorted((float(factor_text), factor_text) for factor_text in factor_strings)
    if len(factor_pairs) % 2 == 0 and len(factor_pairs) >= 2:
        _, median_factor_text = factor_pairs[len(factor_pairs) // 2 - 1]
    else:
        _, median_factor_text = factor_pairs[len(factor_pairs) // 2]

    query_value_text = query_match.group(1)
    median_factor_display = median_factor_text.rstrip("0").rstrip(".")
    multiplication_steps, multiplication_result = long_multiplication_steps(query_value_text, median_factor_display)
    prediction = _truncate_multiplication_result_3dp(multiplication_result)
    return NemotronUnitConversionReasoningDetails(
        examples=tuple(examples),
        factor_values=tuple(factor_strings),
        sorted_factor_values=tuple(factor_text for _, factor_text in factor_pairs),
        query_value_text=query_value_text,
        median_factor_text=median_factor_text,
        median_factor_display=median_factor_display,
        query_multiplication_steps=multiplication_steps,
        query_multiplication_result=multiplication_result,
        prediction=prediction,
    )


def build_nemotron_gravity_reasoning_details(prompt: str) -> NemotronGravityReasoningDetails | None:
    """Nemotron 互換の gravity reasoning を組み立てる。"""

    example_matches = PHYSICS_EXAMPLE_PATTERN.findall(prompt)
    query_match = PHYSICS_QUERY_PATTERN.search(prompt)
    if not example_matches or query_match is None:
        return None

    examples: list[NemotronGravityExample] = []
    k_strings: list[str] = []
    for time_text, distance_text in example_matches:
        if float(time_text) <= 0:
            continue
        time_squared = round(float(time_text) * float(time_text), 4)
        time_squared_full_text = str(time_squared)
        time_squared_truncated = truncate_3dp(time_squared_full_text)
        distance_truncated = truncate_3dp(distance_text)

        square_steps, square_result = long_multiplication_steps(time_text, time_text)
        distance_cast, time_squared_cast, _, _ = cast_dp_pair(distance_truncated, time_squared_truncated)
        division_steps, k_text = long_division_steps(distance_cast, time_squared_cast)
        examples.append(
            NemotronGravityExample(
                time_text=time_text,
                distance_text=distance_text,
                square_steps=square_steps,
                square_result_text=square_result,
                show_square_result_line=square_result != time_squared_full_text,
                time_squared_full_text=time_squared_full_text,
                distance_truncated=distance_truncated,
                distance_cast=distance_cast,
                time_squared_cast=time_squared_cast,
                division_steps=division_steps,
                k_text=k_text,
            )
        )
        k_strings.append(k_text)

    if not k_strings:
        return None

    k_pairs = sorted((float(k_text), k_text) for k_text in k_strings)
    if len(k_pairs) % 2 == 0 and len(k_pairs) >= 2:
        _, median_k_text = k_pairs[len(k_pairs) // 2 - 1]
    else:
        _, median_k_text = k_pairs[len(k_pairs) // 2]

    query_time_text = query_match.group(1)
    square_steps, time_squared_text = long_multiplication_steps(query_time_text, query_time_text)
    median_k_display = median_k_text.rstrip("0").rstrip(".")
    multiplication_steps, multiplication_result = long_multiplication_steps(median_k_display, time_squared_text)
    prediction = _truncate_multiplication_result_3dp(multiplication_result)
    return NemotronGravityReasoningDetails(
        examples=tuple(examples),
        k_values=tuple(k_strings),
        sorted_k_values=tuple(k_text for _, k_text in k_pairs),
        query_time_text=query_time_text,
        median_k_text=median_k_text,
        median_k_display=median_k_display,
        query_square_steps=square_steps,
        query_time_squared_text=time_squared_text,
        query_distance_steps=multiplication_steps,
        query_distance_result=multiplication_result,
        prediction=prediction,
    )
