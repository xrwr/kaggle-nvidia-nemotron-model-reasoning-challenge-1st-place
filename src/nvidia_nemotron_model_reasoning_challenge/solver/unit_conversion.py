from __future__ import annotations

import re
from decimal import Decimal

from nvidia_nemotron_model_reasoning_challenge.solver.nemotron_numeric_reasoning import (
    NemotronUnitConversionReasoningDetails,
    build_nemotron_unit_conversion_reasoning_details,
)

UNIT_EXAMPLE_PATTERN = re.compile(r"([\d.]+)\s*m becomes\s*([\d.]+)")
UNIT_QUERY_PATTERN = re.compile(r"Now, convert the following measurement:\s*([\d.]+)\s*m")


def solve_unit_conversion(prompt: str) -> str | None:
    """秘密の単位変換 puzzle を解く。"""

    details = solve_unit_conversion_details(prompt)
    if details is None:
        return None
    return details.prediction


def solve_unit_conversion_details(prompt: str) -> NemotronUnitConversionReasoningDetails | None:
    """Nemotron 互換の unit conversion 詳細を返す。"""

    return build_nemotron_unit_conversion_reasoning_details(prompt)


def extract_unit_observations(prompt: str) -> list[tuple[Decimal, Decimal]]:
    """prompt から `(input_value, output_value)` の観測値を抽出する。"""

    return [
        (Decimal(input_text), Decimal(output_text))
        for input_text, output_text in UNIT_EXAMPLE_PATTERN.findall(prompt)
    ]
