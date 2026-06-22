from __future__ import annotations

import re
from decimal import Decimal

from nvidia_nemotron_model_reasoning_challenge.solver.nemotron_numeric_reasoning import (
    NemotronGravityReasoningDetails,
    build_nemotron_gravity_reasoning_details,
)

PHYSICS_EXAMPLE_PATTERN = re.compile(r"For t\s*=\s*([\d.]+)s,\s*distance\s*=\s*([\d.]+)\s*m")
PHYSICS_QUERY_PATTERN = re.compile(r"Now, determine the falling distance for t\s*=\s*([\d.]+)s")


def solve_physics_gravity(prompt: str) -> str | None:
    """重力定数 puzzle を解く。"""

    details = solve_physics_gravity_details(prompt)
    if details is None:
        return None
    return details.prediction


def solve_physics_gravity_details(prompt: str) -> NemotronGravityReasoningDetails | None:
    """Nemotron 互換の gravity 詳細を返す。"""

    return build_nemotron_gravity_reasoning_details(prompt)


def extract_physics_observations(prompt: str) -> list[tuple[Decimal, Decimal]]:
    """prompt から `(0.5 * t^2, distance)` の観測値を抽出する。"""

    return [
        (Decimal("0.5") * Decimal(time_text) * Decimal(time_text), Decimal(distance_text))
        for time_text, distance_text in PHYSICS_EXAMPLE_PATTERN.findall(prompt)
    ]
