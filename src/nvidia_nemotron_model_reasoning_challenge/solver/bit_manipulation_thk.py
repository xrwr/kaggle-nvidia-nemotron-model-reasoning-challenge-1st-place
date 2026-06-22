from __future__ import annotations

from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_nemotron import (
    NemotronBitManipulationSolveResult,
    format_nemotron_rule_vector,
    parse_bit_manipulation_nemotron_prompt,
    solve_bit_manipulation_nemotron_compact_stage1_details,
    solve_bit_manipulation_nemotron_extended_details,
    solve_bit_manipulation_nemotron_original_details,
)

ThkBitManipulationSolveResult = NemotronBitManipulationSolveResult


def solve_bit_manipulation_thk(prompt: str) -> str | None:
    """Tong Hui Kang 由来の bit manipulation solver を実行する。"""

    return solve_bit_manipulation_thk_details(prompt).prediction


def solve_bit_manipulation_thk_details(prompt: str) -> ThkBitManipulationSolveResult:
    """Tong Hui Kang 由来 solver の詳細結果を返す。"""

    return solve_bit_manipulation_nemotron_original_details(prompt)


def solve_bit_manipulation_thk_extended(prompt: str) -> str | None:
    """THK 方針を保った拡張 bit manipulation solver を実行する。"""

    return solve_bit_manipulation_thk_extended_details(prompt).prediction


def solve_bit_manipulation_thk_extended_details(prompt: str) -> ThkBitManipulationSolveResult:
    """THK 拡張 solver の詳細結果を返す。"""

    return solve_bit_manipulation_nemotron_extended_details(prompt)


def solve_bit_manipulation_thk_compact_stage1(prompt: str) -> str | None:
    """Compact Stage 1 生成用の THK 拡張 solver を実行する。"""

    return solve_bit_manipulation_thk_compact_stage1_details(prompt).prediction


def solve_bit_manipulation_thk_compact_stage1_details(prompt: str) -> ThkBitManipulationSolveResult:
    """Compact Stage 1 生成用の THK 拡張 solver 詳細結果を返す。"""

    return solve_bit_manipulation_nemotron_compact_stage1_details(prompt)


def parse_bit_manipulation_thk_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    """THK solver 用に prompt から 8-bit 例題列と query を抽出する。"""

    return parse_bit_manipulation_nemotron_prompt(prompt)


def format_thk_rule_vector(rule_exprs: tuple[str, ...]) -> str:
    """選択済み THK rule vector を 1 本の表示名へ整形する。"""

    return format_nemotron_rule_vector(rule_exprs)


__all__ = [
    "ThkBitManipulationSolveResult",
    "format_thk_rule_vector",
    "parse_bit_manipulation_thk_prompt",
    "solve_bit_manipulation_thk",
    "solve_bit_manipulation_thk_compact_stage1",
    "solve_bit_manipulation_thk_compact_stage1_details",
    "solve_bit_manipulation_thk_details",
    "solve_bit_manipulation_thk_extended",
    "solve_bit_manipulation_thk_extended_details",
]
