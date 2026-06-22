from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

TWO_DECIMAL_PLACES = Decimal("0.01")
HALF_CENT = Decimal("0.005")

Observation = tuple[Decimal, Decimal]


@dataclass(frozen=True)
class NumericCandidate:
    answer: Decimal
    overlap: Decimal


def estimate_parameter(observations: list[Observation]) -> Decimal:
    """原点通過の最小二乗推定で係数を推定する。"""

    numerator = sum((factor * observed for factor, observed in observations), start=Decimal("0"))
    denominator = sum((factor * factor for factor, _ in observations), start=Decimal("0"))
    if denominator == 0:
        return Decimal("0")
    return numerator / denominator


def estimate_mean_parameter(observations: list[Observation]) -> Decimal:
    """各例題から逆算した係数の単純平均を返す。"""

    if not observations:
        return Decimal("0")
    return sum((observed / factor for factor, observed in observations), start=Decimal("0")) / Decimal(len(observations))


def infer_parameter_interval(observations: list[Observation]) -> tuple[Decimal, Decimal]:
    """小数第 2 位までの観測値と整合する係数の可行区間を返す。"""

    lower_bound = Decimal("-Infinity")
    upper_bound = Decimal("Infinity")
    for factor, observed in observations:
        current_lower = (observed - HALF_CENT) / factor
        current_upper = (observed + HALF_CENT) / factor
        lower_bound = max(lower_bound, current_lower)
        upper_bound = min(upper_bound, current_upper)
    return lower_bound, upper_bound


def select_consistent_prediction(
    observations: list[Observation],
    query_factor: Decimal,
    estimated_parameter: Decimal,
) -> Decimal:
    """推定値に最も近く、かつ例題と整合する 2 桁小数の候補を選ぶ。"""

    lower_bound, upper_bound = infer_parameter_interval(observations)
    if lower_bound > upper_bound:
        return estimated_parameter * query_factor

    projected_parameter = min(max(estimated_parameter, lower_bound), upper_bound)
    projected_answer = projected_parameter * query_factor
    candidates = enumerate_candidates(lower_bound, upper_bound, query_factor)
    if not candidates:
        return projected_answer

    return min(
        candidates,
        key=lambda candidate: (
            abs(candidate.answer - projected_answer),
            -candidate.overlap,
            abs(candidate.answer - ((lower_bound + upper_bound) / 2) * query_factor),
        ),
    ).answer


def enumerate_candidates(
    lower_bound: Decimal,
    upper_bound: Decimal,
    query_factor: Decimal,
) -> list[NumericCandidate]:
    """可行区間と交差する 2 桁小数の候補を列挙する。"""

    raw_lower = lower_bound * query_factor
    raw_upper = upper_bound * query_factor
    start_index = int(((raw_lower - HALF_CENT) / TWO_DECIMAL_PLACES).to_integral_value(rounding=ROUND_FLOOR))
    end_index = int(((raw_upper + HALF_CENT) / TWO_DECIMAL_PLACES).to_integral_value(rounding=ROUND_CEILING))

    candidates: list[NumericCandidate] = []
    for index in range(start_index, end_index + 1):
        answer = Decimal(index) * TWO_DECIMAL_PLACES
        candidate_lower = (answer - HALF_CENT) / query_factor
        candidate_upper = (answer + HALF_CENT) / query_factor
        overlap = min(upper_bound, candidate_upper) - max(lower_bound, candidate_lower)
        if overlap > 0:
            candidates.append(NumericCandidate(answer=answer, overlap=overlap))
    return candidates


def format_fixed_two_decimals(value: Decimal) -> str:
    """小数第 2 位固定の文字列へ整形する。"""

    return format(value.quantize(TWO_DECIMAL_PLACES), "f")


def format_physics_value(value: Decimal) -> str:
    """physics puzzle 用に末尾の 0 を落として整形する。"""

    text = format_fixed_two_decimals(value)
    if "." not in text:
        return text

    trimmed = text.rstrip("0").rstrip(".")
    if "." not in trimmed:
        return f"{trimmed}.0"
    return trimmed
