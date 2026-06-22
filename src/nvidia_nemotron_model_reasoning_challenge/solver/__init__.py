from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from joblib import Parallel, delayed

from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    solve_bit_manipulation,
    solve_bit_manipulation_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation_thk import (
    solve_bit_manipulation_thk,
    solve_bit_manipulation_thk_details,
    solve_bit_manipulation_thk_extended,
    solve_bit_manipulation_thk_extended_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    solve_equation_transformation,
    solve_equation_transformation_pure_join_only,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    is_equation_transformation_numeric_prompt,
    solve_numeric_24_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_pure_symbol_small_row_residual import (
    solve_equation_transformation_pure_symbol_small_row_residual,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_symbolic_reducer import (
    solve_equation_transformation_symbolic_reducer,
    solve_equation_transformation_symbolic_reducer_catalog_pivot,
    solve_equation_transformation_symbolic_reducer_exhaustive_upto4,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_tuple_state_search import (
    solve_equation_transformation_tuple_state_search,
)
from nvidia_nemotron_model_reasoning_challenge.solver.physics_gravity import solve_physics_gravity
from nvidia_nemotron_model_reasoning_challenge.solver.roman_numeral import solve_roman_numeral
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import solve_text_cipher
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher_thk import (
    solve_text_cipher_thk,
    solve_text_cipher_thk_details,
)
from nvidia_nemotron_model_reasoning_challenge.solver.unit_conversion import solve_unit_conversion

RULE_DISPATCH_SOLVER_KEY = "rule_dispatch"
RULE_DISPATCH_NUMERIC24_SOLVER_KEY = "rule_dispatch_numeric24"
BIT_MANIPULATION_THK_SOLVER_KEY = "bit_manipulation_thk"
BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY = "bit_manipulation_thk_extended"
TEXT_CIPHER_THK_SOLVER_KEY = "text_cipher_thk"
EQUATION_TRANSFORMATION_NUMERIC24_SOLVER_KEY = "equation_transformation_numeric24"
EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY = "equation_transformation_pure_join_only"
EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_SOLVER_KEY = "equation_transformation_symbolic_reducer"
EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_CATALOG_PIVOT_SOLVER_KEY = (
    "equation_transformation_symbolic_reducer_catalog_pivot"
)
EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_EXHAUSTIVE_U4_SOLVER_KEY = (
    "equation_transformation_symbolic_reducer_exhaustive_upto4"
)
EQUATION_TRANSFORMATION_TUPLE_STATE_SEARCH_SOLVER_KEY = "equation_transformation_tuple_state_search"
EQUATION_TRANSFORMATION_PURE_SYMBOL_SMALL_ROW_RESIDUAL_SOLVER_KEY = (
    "equation_transformation_pure_symbol_small_row_residual"
)
DISPATCH_SOLVER_KEYS = {
    RULE_DISPATCH_SOLVER_KEY,
    RULE_DISPATCH_NUMERIC24_SOLVER_KEY,
}


@dataclass(frozen=True)
class SolverSpec:
    """solver 実装 1 個ぶんの registry 情報。"""

    problem_type: str
    solve: Callable[[str], str | None]
    trace_solver_key: str


def classify_puzzle(prompt: str) -> str:
    """prompt から puzzle 種別を推定する。"""

    prompt_lower = prompt.lower()
    if "bit manipulation" in prompt_lower or "8-bit binary" in prompt_lower:
        return "bit_manipulation"
    if "numeral system" in prompt_lower:
        return "numeral_system"
    if "encrypt" in prompt_lower:
        return "text_cipher"
    if "equation" in prompt_lower or "solve for" in prompt_lower:
        return "equation_transformation"
    if "unit conversion" in prompt_lower:
        return "unit_conversion"
    if "gravitational" in prompt_lower or "gravity" in prompt_lower:
        return "physics_gravity"
    return "other"


def solve_equation_transformation_numeric24(prompt: str) -> str | None:
    """equation transformation に numeric24 優先分岐を適用して解く。"""

    if is_equation_transformation_numeric_prompt(prompt):
        numeric24_result = solve_numeric_24_prompt(prompt)
        if numeric24_result is not None:
            return numeric24_result.query_output
    return solve_equation_transformation(prompt)


SOLVER_SPECS: dict[str, SolverSpec] = {
    "bit_manipulation": SolverSpec(
        problem_type="bit_manipulation",
        solve=solve_bit_manipulation,
        trace_solver_key="bit_manipulation",
    ),
    BIT_MANIPULATION_THK_SOLVER_KEY: SolverSpec(
        problem_type="bit_manipulation",
        solve=solve_bit_manipulation_thk,
        trace_solver_key=BIT_MANIPULATION_THK_SOLVER_KEY,
    ),
    BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY: SolverSpec(
        problem_type="bit_manipulation",
        solve=solve_bit_manipulation_thk_extended,
        trace_solver_key=BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY,
    ),
    "numeral_system": SolverSpec(
        problem_type="numeral_system",
        solve=solve_roman_numeral,
        trace_solver_key="numeral_system",
    ),
    "physics_gravity": SolverSpec(
        problem_type="physics_gravity",
        solve=solve_physics_gravity,
        trace_solver_key="physics_gravity",
    ),
    "equation_transformation": SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation,
        trace_solver_key="equation_transformation",
    ),
    EQUATION_TRANSFORMATION_NUMERIC24_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_numeric24,
        trace_solver_key=RULE_DISPATCH_NUMERIC24_SOLVER_KEY,
    ),
    EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_pure_join_only,
        trace_solver_key=EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY,
    ),
    EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_symbolic_reducer,
        trace_solver_key=EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_SOLVER_KEY,
    ),
    EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_CATALOG_PIVOT_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_symbolic_reducer_catalog_pivot,
        trace_solver_key=EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_CATALOG_PIVOT_SOLVER_KEY,
    ),
    EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_EXHAUSTIVE_U4_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_symbolic_reducer_exhaustive_upto4,
        trace_solver_key=EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_EXHAUSTIVE_U4_SOLVER_KEY,
    ),
    EQUATION_TRANSFORMATION_TUPLE_STATE_SEARCH_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_tuple_state_search,
        trace_solver_key=EQUATION_TRANSFORMATION_TUPLE_STATE_SEARCH_SOLVER_KEY,
    ),
    EQUATION_TRANSFORMATION_PURE_SYMBOL_SMALL_ROW_RESIDUAL_SOLVER_KEY: SolverSpec(
        problem_type="equation_transformation",
        solve=solve_equation_transformation_pure_symbol_small_row_residual,
        trace_solver_key=EQUATION_TRANSFORMATION_PURE_SYMBOL_SMALL_ROW_RESIDUAL_SOLVER_KEY,
    ),
    "text_cipher": SolverSpec(
        problem_type="text_cipher",
        solve=solve_text_cipher,
        trace_solver_key="text_cipher",
    ),
    TEXT_CIPHER_THK_SOLVER_KEY: SolverSpec(
        problem_type="text_cipher",
        solve=solve_text_cipher_thk,
        trace_solver_key=TEXT_CIPHER_THK_SOLVER_KEY,
    ),
    "unit_conversion": SolverSpec(
        problem_type="unit_conversion",
        solve=solve_unit_conversion,
        trace_solver_key="unit_conversion",
    ),
}

DEFAULT_PUZZLE_SOLVER_KEYS: dict[str, str] = {
    "bit_manipulation": "bit_manipulation",
    "numeral_system": "numeral_system",
    "physics_gravity": "physics_gravity",
    "equation_transformation": "equation_transformation",
    "text_cipher": "text_cipher",
    "unit_conversion": "unit_conversion",
}

RULE_SOLVERS: dict[str, Callable[[str], str | None]] = {
    puzzle_type: SOLVER_SPECS[solver_key].solve
    for puzzle_type, solver_key in DEFAULT_PUZZLE_SOLVER_KEYS.items()
}


def get_solver_spec(solver_key: str) -> SolverSpec | None:
    """solver key に対応する registry 情報を返す。"""

    return SOLVER_SPECS.get(solver_key)


def _validate_effective_solver_key(puzzle_type: str, effective_solver_key: str | None) -> str | None:
    """dispatch 解決後の solver key が puzzle type と整合するか確認する。"""

    if effective_solver_key is None:
        return None
    solver_spec = get_solver_spec(effective_solver_key)
    if solver_spec is None:
        raise ValueError(f"未知の solver_key です: {effective_solver_key}")
    if solver_spec.problem_type != puzzle_type:
        raise ValueError(
            f"solver_key `{effective_solver_key}` は puzzle_type `{puzzle_type}` に適用できません。"
        )
    return effective_solver_key


def resolve_solver_key_for_puzzle_type(
    puzzle_type: str,
    *,
    solver_key: str,
    dispatch_solver_keys: dict[str, str] | None = None,
) -> str | None:
    """puzzle type と backend 設定から実際に使う solver key を返す。"""

    normalized_dispatch_solver_keys = {} if dispatch_solver_keys is None else dict(dispatch_solver_keys)
    if solver_key == RULE_DISPATCH_SOLVER_KEY:
        return _validate_effective_solver_key(
            puzzle_type,
            normalized_dispatch_solver_keys.get(
                puzzle_type,
                DEFAULT_PUZZLE_SOLVER_KEYS.get(puzzle_type),
            ),
        )
    if solver_key == RULE_DISPATCH_NUMERIC24_SOLVER_KEY:
        return _validate_effective_solver_key(
            puzzle_type,
            normalized_dispatch_solver_keys.get(
                puzzle_type,
                EQUATION_TRANSFORMATION_NUMERIC24_SOLVER_KEY
                if puzzle_type == "equation_transformation"
                else DEFAULT_PUZZLE_SOLVER_KEYS.get(puzzle_type),
            ),
        )

    solver_spec = get_solver_spec(solver_key)
    if solver_spec is None:
        raise ValueError(f"未知の solver_key です: {solver_key}")
    if solver_spec.problem_type != puzzle_type:
        return None
    return solver_key


def resolve_solver_key_for_prompt(
    prompt: str,
    *,
    solver_key: str,
    dispatch_solver_keys: dict[str, str] | None = None,
) -> str | None:
    """prompt の puzzle type を見て実際の solver key を返す。"""

    puzzle_type = classify_puzzle(prompt)
    return resolve_solver_key_for_puzzle_type(
        puzzle_type,
        solver_key=solver_key,
        dispatch_solver_keys=dispatch_solver_keys,
    )


def resolve_trace_solver_key_for_prompt(
    prompt: str,
    *,
    solver_key: str,
    dispatch_solver_keys: dict[str, str] | None = None,
) -> str | None:
    """trace / rule scan に使う solver key を返す。"""

    effective_solver_key = resolve_solver_key_for_prompt(
        prompt,
        solver_key=solver_key,
        dispatch_solver_keys=dispatch_solver_keys,
    )
    if effective_solver_key is None and solver_key in DISPATCH_SOLVER_KEYS:
        return solver_key
    if effective_solver_key is None:
        return None
    solver_spec = get_solver_spec(effective_solver_key)
    if solver_spec is None:
        raise ValueError(f"未知の solver_key です: {effective_solver_key}")
    return solver_spec.trace_solver_key


def solve_prompt(prompt: str) -> str | None:
    """既知の puzzle なら対応する rule-based solver で解く。"""

    return solve_prompt_with_solver_key(prompt, solver_key=RULE_DISPATCH_SOLVER_KEY)


def solve_prompt_with_solver_key(
    prompt: str,
    *,
    solver_key: str,
    dispatch_solver_keys: dict[str, str] | None = None,
) -> str | None:
    """dispatch alias を含め、solver_key に応じて prompt を解く。"""

    effective_solver_key = resolve_solver_key_for_prompt(
        prompt,
        solver_key=solver_key,
        dispatch_solver_keys=dispatch_solver_keys,
    )
    if effective_solver_key is None:
        return None
    solver_spec = get_solver_spec(effective_solver_key)
    if solver_spec is None:
        raise ValueError(f"未知の solver_key です: {effective_solver_key}")
    return solver_spec.solve(prompt)


def solve_prompts(
    prompts: list[str],
    *,
    n_jobs: int = 1,
) -> list[str | None]:
    """複数 prompt を順番どおりに解く。"""

    if n_jobs == 0:
        raise ValueError("n_jobs=0 は指定できません。")
    if n_jobs == 1 or len(prompts) <= 1:
        return [solve_prompt(prompt) for prompt in prompts]
    return Parallel(n_jobs=n_jobs, prefer="processes", batch_size="auto")(
        delayed(solve_prompt)(prompt)
        for prompt in prompts
    )

__all__ = [
    "DEFAULT_PUZZLE_SOLVER_KEYS",
    "RULE_SOLVERS",
    "SOLVER_SPECS",
    "DISPATCH_SOLVER_KEYS",
    "classify_puzzle",
    "get_solver_spec",
    "RULE_DISPATCH_NUMERIC24_SOLVER_KEY",
    "RULE_DISPATCH_SOLVER_KEY",
    "BIT_MANIPULATION_THK_SOLVER_KEY",
    "BIT_MANIPULATION_THK_EXTENDED_SOLVER_KEY",
    "TEXT_CIPHER_THK_SOLVER_KEY",
    "resolve_solver_key_for_prompt",
    "resolve_solver_key_for_puzzle_type",
    "resolve_trace_solver_key_for_prompt",
    "solve_bit_manipulation",
    "solve_bit_manipulation_details",
    "solve_bit_manipulation_thk",
    "solve_bit_manipulation_thk_details",
    "solve_bit_manipulation_thk_extended",
    "solve_bit_manipulation_thk_extended_details",
    "solve_physics_gravity",
    "solve_prompt",
    "solve_prompt_with_solver_key",
    "solve_prompts",
    "solve_roman_numeral",
    "solve_equation_transformation",
    "solve_equation_transformation_pure_join_only",
    "solve_equation_transformation_numeric24",
    "solve_equation_transformation_symbolic_reducer",
    "solve_equation_transformation_symbolic_reducer_catalog_pivot",
    "solve_equation_transformation_symbolic_reducer_exhaustive_upto4",
    "solve_equation_transformation_tuple_state_search",
    "solve_equation_transformation_pure_symbol_small_row_residual",
    "solve_text_cipher",
    "solve_text_cipher_thk",
    "solve_text_cipher_thk_details",
    "solve_unit_conversion",
    "EQUATION_TRANSFORMATION_NUMERIC24_SOLVER_KEY",
    "EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_SOLVER_KEY",
    "EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_CATALOG_PIVOT_SOLVER_KEY",
    "EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_SOLVER_KEY",
    "EQUATION_TRANSFORMATION_SYMBOLIC_REDUCER_EXHAUSTIVE_U4_SOLVER_KEY",
    "EQUATION_TRANSFORMATION_TUPLE_STATE_SEARCH_SOLVER_KEY",
    "EQUATION_TRANSFORMATION_PURE_SYMBOL_SMALL_ROW_RESIDUAL_SOLVER_KEY",
]
