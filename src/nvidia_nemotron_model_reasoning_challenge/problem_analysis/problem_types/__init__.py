from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .bit_manipulation import analyze_bit_manipulation_problem
from .easy_rehearsal import (
    analyze_numeral_system_problem,
    analyze_physics_gravity_problem,
    analyze_unit_conversion_problem,
)
from .equation_transformation import analyze_equation_transformation_problem
from .text_cipher import analyze_text_cipher_problem

ProblemTypeAnalyzer = Callable[..., dict[str, Any]]

PROBLEM_TYPE_ANALYZERS: dict[str, ProblemTypeAnalyzer] = {
    "bit_manipulation": analyze_bit_manipulation_problem,
    "equation_transformation": analyze_equation_transformation_problem,
    "numeral_system": analyze_numeral_system_problem,
    "physics_gravity": analyze_physics_gravity_problem,
    "text_cipher": analyze_text_cipher_problem,
    "unit_conversion": analyze_unit_conversion_problem,
}


def get_problem_type_analyzer(problem_type: str) -> ProblemTypeAnalyzer:
    """problem_type に対応する analyzer を返す。"""

    analyzer = PROBLEM_TYPE_ANALYZERS.get(problem_type)
    if analyzer is None:
        raise ValueError(f"未対応の problem_analysis problem_type です: {problem_type}")
    return analyzer


__all__ = [
    "PROBLEM_TYPE_ANALYZERS",
    "ProblemTypeAnalyzer",
    "analyze_bit_manipulation_problem",
    "analyze_equation_transformation_problem",
    "analyze_numeral_system_problem",
    "analyze_physics_gravity_problem",
    "analyze_text_cipher_problem",
    "analyze_unit_conversion_problem",
    "get_problem_type_analyzer",
]
