from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path

from jinja2 import Environment, StrictUndefined

N_BITS = 8
BIT_EXAMPLE_PATTERN = re.compile(r"([01]{8})\s*->\s*([01]{8})")
BIT_QUERY_PATTERN = re.compile(r"Now, determine the output for:\s*([01]{8})")

SYM_FAMILIES = ("XOR", "OR", "AND", "XNOR", "NOR", "NAND")
ASYM_FAMILIES = ("AND-NOT", "XOR-NOT", "OR-NOT")
PAIR_FAMILIES = SYM_FAMILIES + ASYM_FAMILIES
TERNARY_FAMILIES = ("MAJ", "CH", "AX", "XO", "AO", "SEL-NAND-XNOR")
UNARY_FAMILIES = ("I", "NOT")
CONSTANT_FAMILIES = ("0", "1")
DEFAULT_FAMILY = "DEFAULT"
ORIGINAL_SYM_FAMILIES = ("XOR", "OR", "AND")
ORIGINAL_TERNARY_FAMILIES: tuple[str, ...] = ()
ORIGINAL_SECTION_ORDER = (
    "Identity",
    "NOT",
    "Constant",
    "AND",
    "OR",
    "XOR",
    "AND-NOT",
    "OR-NOT",
    "XOR-NOT",
)
SECTION_ORDER = (
    *ORIGINAL_SECTION_ORDER,
    "NAND",
    "NOR",
    "XNOR",
    "MAJ",
    "CH",
    "AX",
    "XO",
    "AO",
    "SEL-NAND-XNOR",
)
COMPACT_STAGE1_TERNARY_FAMILIES = ("SEL-NAND-XNOR", "MAJ")
COMPACT_STAGE1_SECTION_ORDER = (
    *ORIGINAL_SECTION_ORDER,
    "NAND",
    "NOR",
    "XNOR",
    *COMPACT_STAGE1_TERNARY_FAMILIES,
)


@dataclass(frozen=True, slots=True)
class NemotronBitSolverProfile:
    section_order: tuple[str, ...]
    sym_families: tuple[str, ...]
    ternary_families: tuple[str, ...]
    use_ternary_middle_run: bool = False


ORIGINAL_THK_PROFILE = NemotronBitSolverProfile(
    section_order=ORIGINAL_SECTION_ORDER,
    sym_families=ORIGINAL_SYM_FAMILIES,
    ternary_families=ORIGINAL_TERNARY_FAMILIES,
)
EXTENDED_THK_PROFILE = NemotronBitSolverProfile(
    section_order=SECTION_ORDER,
    sym_families=SYM_FAMILIES,
    ternary_families=TERNARY_FAMILIES,
    use_ternary_middle_run=True,
)
COMPACT_STAGE1_THK_PROFILE = NemotronBitSolverProfile(
    section_order=COMPACT_STAGE1_SECTION_ORDER,
    sym_families=SYM_FAMILIES,
    ternary_families=COMPACT_STAGE1_TERNARY_FAMILIES,
    use_ternary_middle_run=True,
)
SECTION_TO_FAMILIES = {
    "Identity": ("I",),
    "NOT": ("NOT",),
    "Constant": ("0", "1"),
}
FAMILY_TO_SECTION: dict[str, str] = {}
for _section_name in SECTION_ORDER:
    for _family_name in SECTION_TO_FAMILIES.get(_section_name, (_section_name,)):
        FAMILY_TO_SECTION[_family_name] = _section_name

REPO_ROOT = Path(__file__).resolve().parents[3]
BIT_REASONING_TEMPLATE_PATH = REPO_ROOT / "configs/generate/templates/bit_manipulation/nemotron_reasoning_en_v1.j2"


@dataclass(frozen=True, slots=True)
class NemotronBitRuleCandidate:
    family: str
    primary: int | None
    secondary: int | None
    expr: str
    tertiary: int | None = None
    primary_stride: int | None = None
    secondary_stride: int | None = None
    tertiary_stride: int | None = None
    primary_offset: int | None = None
    secondary_offset: int | None = None
    tertiary_offset: int | None = None

    @property
    def is_default(self) -> bool:
        return self.family == DEFAULT_FAMILY


@dataclass(frozen=True, slots=True)
class NemotronBitRecord:
    label: str
    col: str
    hash_: str
    matches: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class NemotronBitManipulationSolveResult:
    prediction: str | None
    status: str
    selected_rule_exprs: tuple[str, ...]
    selected_rule_name: str | None
    reasoning_blocks: tuple[dict[str, object], ...]
    reasoning_lines: tuple[str, ...]
    reasoning_sections: tuple[tuple[str, ...], ...]


def solve_bit_manipulation_nemotron(prompt: str) -> str | None:
    """THK 由来の rule-vector solver を legacy 名で呼び出す。"""

    return solve_bit_manipulation_nemotron_details(prompt).prediction


def solve_bit_manipulation_nemotron_details(prompt: str) -> NemotronBitManipulationSolveResult:
    """THK 由来 solver の詳細結果を legacy 名で返す。"""

    return solve_bit_manipulation_nemotron_extended_details(prompt)


def solve_bit_manipulation_nemotron_extended_details(prompt: str) -> NemotronBitManipulationSolveResult:
    """THK 拡張 solver の詳細結果を返す。"""

    return _solve_bit_manipulation_nemotron_details(prompt, profile=EXTENDED_THK_PROFILE)


def solve_bit_manipulation_nemotron_compact_stage1_details(prompt: str) -> NemotronBitManipulationSolveResult:
    """Compact Stage 1 生成用に採用した THK 拡張 profile の詳細結果を返す。"""

    return _solve_bit_manipulation_nemotron_details(prompt, profile=COMPACT_STAGE1_THK_PROFILE)


def solve_bit_manipulation_nemotron_original_details(prompt: str) -> NemotronBitManipulationSolveResult:
    """オリジナル THK profile の詳細結果を返す。"""

    return _solve_bit_manipulation_nemotron_details(prompt, profile=ORIGINAL_THK_PROFILE)


def _solve_bit_manipulation_nemotron_details(
    prompt: str,
    *,
    profile: NemotronBitSolverProfile,
) -> NemotronBitManipulationSolveResult:
    """指定 profile で THK 由来 solver の詳細結果を返す。"""

    parsed = parse_bit_manipulation_nemotron_prompt(prompt)
    if parsed is None:
        reasoning_blocks = ({"kind": "parse_failure"},)
        reasoning_lines = _render_reasoning_lines(reasoning_blocks)
        return NemotronBitManipulationSolveResult(
            prediction=None,
            status="parse_failure",
            selected_rule_exprs=(),
            selected_rule_name=None,
            reasoning_blocks=reasoning_blocks,
            reasoning_lines=reasoning_lines,
            reasoning_sections=_group_reasoning_sections(reasoning_lines),
        )

    examples, question_bits = parsed
    reasoning_blocks, selected_rules = _build_reasoning_blocks_and_selection(
        examples=examples,
        question_bits=question_bits,
        profile=profile,
    )
    reasoning_lines = _render_reasoning_lines(reasoning_blocks)
    selected_rule_exprs = tuple(rule.expr for rule in selected_rules)
    if not selected_rules or all(rule.is_default for rule in selected_rules):
        return NemotronBitManipulationSolveResult(
            prediction=None,
            status="no_candidate",
            selected_rule_exprs=selected_rule_exprs,
            selected_rule_name=None,
            reasoning_blocks=reasoning_blocks,
            reasoning_lines=reasoning_lines,
            reasoning_sections=_group_reasoning_sections(reasoning_lines),
        )

    prediction = _apply_rule_vector(question_bits, list(selected_rules))
    return NemotronBitManipulationSolveResult(
        prediction=prediction,
        status="solved",
        selected_rule_exprs=selected_rule_exprs,
        selected_rule_name=format_nemotron_rule_vector(selected_rule_exprs),
        reasoning_blocks=reasoning_blocks,
        reasoning_lines=reasoning_lines,
        reasoning_sections=_group_reasoning_sections(reasoning_lines),
    )


def _render_reasoning_lines(reasoning_blocks: tuple[dict[str, object], ...]) -> tuple[str, ...]:
    """構造化 reasoning block を Jinja で描画した行列へ変換する。"""

    template_text = BIT_REASONING_TEMPLATE_PATH.read_text(encoding="utf-8")
    environment = Environment(
        undefined=StrictUndefined,
        extensions=["jinja2.ext.do"],
        trim_blocks=True,
        lstrip_blocks=True,
    )
    rendered = environment.from_string(template_text).render(reasoning_blocks=list(reasoning_blocks)).rstrip("\n")
    if not rendered:
        return ()
    return tuple(rendered.splitlines())


def parse_bit_manipulation_nemotron_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    """prompt から 8-bit 例題列と query を文字列のまま抽出する。"""

    example_pairs = [(input_bits, output_bits) for input_bits, output_bits in BIT_EXAMPLE_PATTERN.findall(prompt)]
    query_match = BIT_QUERY_PATTERN.search(prompt)
    if not example_pairs or query_match is None:
        return None
    return example_pairs, query_match.group(1)


def format_nemotron_rule_vector(rule_exprs: tuple[str, ...]) -> str:
    """選択済み rule vector を 1 本の表示名へ整形する。"""

    assignments = [f"o{index}={expr}" for index, expr in enumerate(rule_exprs)]
    return f"rule_vector({', '.join(assignments)})"


def _normalize_bits(value: str) -> str:
    bits = "".join(character for character in str(value) if character in {"0", "1"})
    if len(bits) != N_BITS:
        return ""
    return bits


def _column_bits(values: list[str], bit: int) -> str:
    return "".join(value[bit] for value in values)


def _bit_not(bit: str) -> str:
    return "1" if bit == "0" else "0"


def _invert(bits: str) -> str:
    return "".join(_bit_not(bit) for bit in bits)


def _column_hash(bits: str, total_examples: int) -> str:
    ones = bits.count("1")
    if ones == 0 or ones == total_examples:
        return "a"
    return format(ones, "x")


def _evaluate_binary(a: str, b: str, family: str) -> str:
    if family in ("AND", "AND-NOT"):
        return "1" if a == "1" and b == "1" else "0"
    if family == "NAND":
        return "0" if a == "1" and b == "1" else "1"
    if family in ("OR", "OR-NOT"):
        return "1" if a == "1" or b == "1" else "0"
    if family == "NOR":
        return "0" if a == "1" or b == "1" else "1"
    if family in ("XOR", "XOR-NOT"):
        return "1" if a != b else "0"
    if family == "XNOR":
        return "1" if a == b else "0"
    raise ValueError(f"Unsupported family {family}")


def _apply_family(a_bits: str, b_bits: str, family: str, *, invert_second: bool = False) -> str:
    effective_b_bits = _invert(b_bits) if invert_second else b_bits
    return "".join(
        _evaluate_binary(left_bit, right_bit, family)
        for left_bit, right_bit in zip(a_bits, effective_b_bits, strict=True)
    )


def _evaluate_ternary(a: str, b: str, c: str, family: str) -> str:
    if family == "MAJ":
        return "1" if (a, b, c).count("1") >= 2 else "0"
    if family == "CH":
        return b if a == "1" else c
    if family == "AO":
        and_value = "1" if b == "1" and c == "1" else "0"
        return "1" if a == "1" or and_value == "1" else "0"
    if family == "AX":
        and_value = "1" if b == "1" and c == "1" else "0"
        return "1" if a != and_value else "0"
    if family == "XO":
        return "1" if (a, b, c).count("1") % 2 == 1 else "0"
    if family == "SEL-NAND-XNOR":
        nand_value = "0" if b == "1" and c == "1" else "1"
        xnor_value = "1" if b == c else "0"
        return nand_value if a == "1" else xnor_value
    raise ValueError(f"Unsupported family {family}")


def _apply_ternary_family(a_bits: str, b_bits: str, c_bits: str, family: str) -> str:
    return "".join(
        _evaluate_ternary(first_bit, second_bit, third_bit, family)
        for first_bit, second_bit, third_bit in zip(a_bits, b_bits, c_bits, strict=True)
    )


def _canonical_ternary_indices(family: str, primary: int, secondary: int, tertiary: int) -> tuple[int, int, int]:
    """ternary family の意味を保つ範囲で index 順を正規化する。"""

    if family in ("MAJ", "XO"):
        return tuple(sorted((primary, secondary, tertiary)))
    if family in ("AO", "AX", "SEL-NAND-XNOR"):
        sorted_tail = tuple(sorted((secondary, tertiary)))
        return (primary, *sorted_tail)
    if family == "CH":
        return (primary, secondary, tertiary)
    raise ValueError(f"Unsupported family {family}")


def _ternary_index_triples(family: str) -> tuple[tuple[int, int, int], ...]:
    """対称性と重複縮退を除いた ternary index 候補を返す。"""

    if family in ("MAJ", "XO"):
        return tuple(combinations(range(N_BITS), 3))
    if family in ("AO", "AX", "SEL-NAND-XNOR"):
        return tuple(
            (primary, secondary, tertiary)
            for primary in range(N_BITS)
            for secondary in range(N_BITS)
            for tertiary in range(secondary + 1, N_BITS)
            if primary != secondary and primary != tertiary
        )
    if family == "CH":
        return tuple(
            (primary, secondary, tertiary)
            for primary in range(N_BITS)
            for secondary in range(N_BITS)
            for tertiary in range(N_BITS)
            if len({primary, secondary, tertiary}) == 3
        )
    raise ValueError(f"Unsupported family {family}")


def _ternary_ordered_representatives(candidate: NemotronBitRuleCandidate) -> tuple[tuple[int, int, int], ...]:
    """canonical ternary 候補から、selection 用の順序付き代表を復元する。"""

    if candidate.family not in TERNARY_FAMILIES:
        return ()
    assert candidate.primary is not None
    assert candidate.secondary is not None
    assert candidate.tertiary is not None
    indices = (candidate.primary, candidate.secondary, candidate.tertiary)
    if candidate.family in ("MAJ", "XO"):
        return tuple(dict.fromkeys(permutations(indices, 3)))
    if candidate.family in ("AO", "AX", "SEL-NAND-XNOR"):
        return (indices, (candidate.primary, candidate.tertiary, candidate.secondary))
    return (indices,)


def _step_ternary_states(
    current_states: tuple[tuple[int, int, int], ...],
    step: int,
) -> tuple[tuple[int, int, int], ...]:
    return tuple(tuple((index + step) % N_BITS for index in state) for state in current_states)


def _find_ternary_run_match(
    candidates: list[NemotronBitRuleCandidate],
    family: str,
    current_states: tuple[tuple[int, int, int], ...],
    *,
    step: int,
) -> tuple[NemotronBitRuleCandidate | None, tuple[tuple[int, int, int], ...], tuple[int, int, int] | None]:
    expected_states = _step_ternary_states(current_states, step)
    for expected_state in expected_states:
        found = _find_match(candidates, family, *expected_state)
        if found is not None:
            matched_states = tuple(
                state
                for state in expected_states
                if _canonical_ternary_indices(family, *state)
                == (found.primary, found.secondary, found.tertiary)
            )
            return found, matched_states, expected_state
    return None, (), expected_states[0] if expected_states else None


def _ternary_candidate_matches_ordered_pattern(
    candidate: NemotronBitRuleCandidate,
    expected_primary: int | None,
    expected_secondary: int | None,
    expected_tertiary: int | None,
) -> bool:
    """ordered representative の一部指定に ternary 候補が一致するか判定する。"""

    for primary, secondary, tertiary in _ternary_ordered_representatives(candidate):
        if (
            (expected_primary is None or primary == expected_primary)
            and (expected_secondary is None or secondary == expected_secondary)
            and (expected_tertiary is None or tertiary == expected_tertiary)
        ):
            return True
    return False


def _find_match(
    candidates: list[NemotronBitRuleCandidate],
    family: str,
    expected_primary: int | None,
    expected_secondary: int | None,
    expected_tertiary: int | None = None,
) -> NemotronBitRuleCandidate | None:
    if family in TERNARY_FAMILIES:
        if expected_primary is None or expected_secondary is None or expected_tertiary is None:
            return None
        expected_indices = _canonical_ternary_indices(
            family,
            expected_primary,
            expected_secondary,
            expected_tertiary,
        )
        for candidate in candidates:
            if candidate.family != family:
                continue
            candidate_indices = (candidate.primary, candidate.secondary, candidate.tertiary)
            if candidate_indices == expected_indices:
                return candidate
        return None

    for candidate in candidates:
        if candidate.family != family:
            continue
        if candidate.primary == expected_primary and (
            family not in PAIR_FAMILIES or candidate.secondary == expected_secondary
        ) and (
            family not in TERNARY_FAMILIES or (
                candidate.secondary == expected_secondary and candidate.tertiary == expected_tertiary
            )
        ):
            return candidate
    return None


def _exists_anywhere(
    all_matches: list[list[NemotronBitRuleCandidate]],
    family: str,
    expected_primary: int | None,
    expected_secondary: int | None,
    expected_tertiary: int | None = None,
) -> bool:
    return any(
        _find_match(bit_candidates, family, expected_primary, expected_secondary, expected_tertiary) is not None
        for bit_candidates in all_matches
    )


def _fail_suffix(
    all_matches: list[list[NemotronBitRuleCandidate]],
    family: str,
    expected_primary: int | None,
    expected_secondary: int | None,
    expected_tertiary: int | None = None,
) -> str:
    return (
        "y"
        if _exists_anywhere(all_matches, family, expected_primary, expected_secondary, expected_tertiary)
        else "x"
    )


def _find_all_left_runs(
    all_matches: list[list[NemotronBitRuleCandidate]],
) -> list[tuple[list[NemotronBitRuleCandidate], str | None]]:
    if not all_matches or not all_matches[0]:
        return []

    runs: list[tuple[list[NemotronBitRuleCandidate], str | None]] = []
    for start_candidate in all_matches[0]:
        family = start_candidate.family
        chain = [start_candidate]
        current_primary = start_candidate.primary
        current_secondary = start_candidate.secondary
        current_tertiary = start_candidate.tertiary
        current_ternary_states = _ternary_ordered_representatives(start_candidate)
        failed_next: str | None = None
        for bit_index in range(1, len(all_matches)):
            if family in TERNARY_FAMILIES:
                found, next_ternary_states, failed_state = _find_ternary_run_match(
                    all_matches[bit_index],
                    family,
                    current_ternary_states,
                    step=1,
                )
                expected_primary, expected_secondary, expected_tertiary = (
                    failed_state if failed_state is not None else (None, None, None)
                )
            else:
                expected_primary = (current_primary + 1) % N_BITS if current_primary is not None else None
                expected_secondary = (current_secondary + 1) % N_BITS if current_secondary is not None else None
                expected_tertiary = (current_tertiary + 1) % N_BITS if current_tertiary is not None else None
                found = _find_match(
                    all_matches[bit_index],
                    family,
                    expected_primary,
                    expected_secondary,
                    expected_tertiary,
                )
            if found is None:
                suffix = _fail_suffix(all_matches, family, expected_primary, expected_secondary, expected_tertiary)
                if (
                    expected_primary is not None
                    and expected_secondary is not None
                    and expected_tertiary is not None
                ):
                    failed_next = f"{expected_primary}{expected_secondary}{expected_tertiary}{suffix}"
                elif expected_primary is not None and expected_secondary is not None:
                    failed_next = f"{expected_primary}{expected_secondary}{suffix}"
                elif expected_primary is not None:
                    failed_next = f"{expected_primary}{suffix}"
                break
            chain.append(found)
            current_primary = expected_primary
            current_secondary = expected_secondary
            current_tertiary = expected_tertiary
            if family in TERNARY_FAMILIES:
                current_ternary_states = next_ternary_states
        runs.append((chain, failed_next))
    return runs


def _find_all_right_runs(
    all_matches: list[list[NemotronBitRuleCandidate]],
) -> list[tuple[list[NemotronBitRuleCandidate], str | None]]:
    if not all_matches or not all_matches[-1]:
        return []

    run_count = len(all_matches)
    runs: list[tuple[list[NemotronBitRuleCandidate], str | None]] = []
    for end_candidate in all_matches[-1]:
        family = end_candidate.family
        chain = [end_candidate]
        current_primary = end_candidate.primary
        current_secondary = end_candidate.secondary
        current_tertiary = end_candidate.tertiary
        current_ternary_states = _ternary_ordered_representatives(end_candidate)
        failed_next: str | None = None
        for offset in range(1, run_count):
            bit_index = run_count - 1 - offset
            if family in TERNARY_FAMILIES:
                found, next_ternary_states, failed_state = _find_ternary_run_match(
                    all_matches[bit_index],
                    family,
                    current_ternary_states,
                    step=-1,
                )
                expected_primary, expected_secondary, expected_tertiary = (
                    failed_state if failed_state is not None else (None, None, None)
                )
            else:
                expected_primary = (current_primary - 1) % N_BITS if current_primary is not None else None
                expected_secondary = (current_secondary - 1) % N_BITS if current_secondary is not None else None
                expected_tertiary = (current_tertiary - 1) % N_BITS if current_tertiary is not None else None
                found = _find_match(
                    all_matches[bit_index],
                    family,
                    expected_primary,
                    expected_secondary,
                    expected_tertiary,
                )
            if found is None:
                suffix = _fail_suffix(all_matches, family, expected_primary, expected_secondary, expected_tertiary)
                if (
                    expected_primary is not None
                    and expected_secondary is not None
                    and expected_tertiary is not None
                ):
                    failed_next = f"{expected_primary}{expected_secondary}{expected_tertiary}{suffix}"
                elif expected_primary is not None and expected_secondary is not None:
                    failed_next = f"{expected_primary}{expected_secondary}{suffix}"
                elif expected_primary is not None:
                    failed_next = f"{expected_primary}{suffix}"
                break
            chain.insert(0, found)
            current_primary = expected_primary
            current_secondary = expected_secondary
            current_tertiary = expected_tertiary
            if family in TERNARY_FAMILIES:
                current_ternary_states = next_ternary_states
        runs.append((chain, failed_next))
    return runs


def _find_best_middle_run(
    all_matches: list[list[NemotronBitRuleCandidate]],
) -> tuple[int, list[NemotronBitRuleCandidate]]:
    """左右端に接しない連番 core も含めて最長 run を返す。"""

    best_start = 0
    best_chain: list[NemotronBitRuleCandidate] = []
    for start_bit, bit_matches in enumerate(all_matches):
        for start_candidate in bit_matches:
            family = start_candidate.family
            chain = [start_candidate]
            current_primary = start_candidate.primary
            current_secondary = start_candidate.secondary
            current_tertiary = start_candidate.tertiary
            current_ternary_states = _ternary_ordered_representatives(start_candidate)
            for bit_index in range(start_bit + 1, len(all_matches)):
                if family in TERNARY_FAMILIES:
                    found, next_ternary_states, failed_state = _find_ternary_run_match(
                        all_matches[bit_index],
                        family,
                        current_ternary_states,
                        step=1,
                    )
                    expected_primary, expected_secondary, expected_tertiary = (
                        failed_state if failed_state is not None else (None, None, None)
                    )
                else:
                    expected_primary = (current_primary + 1) % N_BITS if current_primary is not None else None
                    expected_secondary = (current_secondary + 1) % N_BITS if current_secondary is not None else None
                    expected_tertiary = (current_tertiary + 1) % N_BITS if current_tertiary is not None else None
                    found = _find_match(
                        all_matches[bit_index],
                        family,
                        expected_primary,
                        expected_secondary,
                        expected_tertiary,
                    )
                if found is None:
                    break
                chain.append(found)
                current_primary = expected_primary
                current_secondary = expected_secondary
                current_tertiary = expected_tertiary
                if family in TERNARY_FAMILIES:
                    current_ternary_states = next_ternary_states

            if len(chain) > len(best_chain):
                best_start = start_bit
                best_chain = chain

    return best_start, best_chain


def _format_list(
    candidates: list[NemotronBitRuleCandidate],
    *,
    with_count: bool = False,
    failed: str | None = None,
) -> str:
    if not candidates:
        return "none"
    if with_count:
        parts: list[str] = []
        for index, candidate in enumerate(candidates):
            parts.append(candidate.expr if index == 0 else _compact_rule(candidate))
        return " ".join(parts) + f": {len(candidates)}"

    parts = [_compact_rule(candidate) for candidate in candidates]
    if failed is not None:
        parts.append(failed)
    return " ".join(parts)


def _lr_from_matches(
    all_matches: list[list[NemotronBitRuleCandidate]],
) -> tuple[list[str], str, list[str], str]:
    all_left_runs = _find_all_left_runs(all_matches)
    all_right_runs = _find_all_right_runs(all_matches)
    left_run = max(all_left_runs, key=lambda item: len(item[0])) if all_left_runs else ([], None)
    right_run = max(all_right_runs, key=lambda item: len(item[0])) if all_right_runs else ([], None)

    left_lines = (
        [_format_list(chain, failed=failed) for chain, failed in all_left_runs]
        if all_left_runs
        else ["none"]
    )
    left_best = _format_list(left_run[0], with_count=True)
    right_lines = (
        [_format_list(list(reversed(chain)), failed=failed) for chain, failed in all_right_runs]
        if all_right_runs
        else ["none"]
    )
    right_best = _format_list(list(reversed(right_run[0])), with_count=True)
    return left_lines, left_best, right_lines, right_best


def _compact_rule(candidate: NemotronBitRuleCandidate) -> str:
    if candidate.primary is not None and candidate.secondary is not None and candidate.tertiary is not None:
        return f"{candidate.primary}{candidate.secondary}{candidate.tertiary}"
    if candidate.primary is not None and candidate.secondary is not None:
        return f"{candidate.primary}{candidate.secondary}"
    if candidate.primary is not None:
        return str(candidate.primary)
    return candidate.family


def _evaluate_rule(bits: str, rule: NemotronBitRuleCandidate) -> str:
    if rule.family == DEFAULT_FAMILY:
        return "1"
    if rule.family == "0":
        return "0"
    if rule.family == "1":
        return "1"
    if rule.family == "I":
        assert rule.primary is not None
        return bits[rule.primary]
    if rule.family == "NOT":
        assert rule.primary is not None
        return _bit_not(bits[rule.primary])
    if rule.family in PAIR_FAMILIES:
        assert rule.primary is not None
        assert rule.secondary is not None
        left_value = bits[rule.primary]
        right_value = bits[rule.secondary]
        if "-NOT" in rule.family:
            right_value = _bit_not(right_value)
        return _evaluate_binary(left_value, right_value, rule.family)
    if rule.family in TERNARY_FAMILIES:
        assert rule.primary is not None
        assert rule.secondary is not None
        assert rule.tertiary is not None
        return _evaluate_ternary(bits[rule.primary], bits[rule.secondary], bits[rule.tertiary], rule.family)
    raise ValueError(f"Unknown family {rule.family}")


def _apply_rule_vector(question_bits: str, vector: list[NemotronBitRuleCandidate]) -> str:
    return "".join(_evaluate_rule(question_bits, rule) for rule in vector)


def _build_bit_examples_block(label: str, values: list[str]) -> dict[str, object]:
    """入出力 bit 列の section block を返す。"""

    return {
        "kind": "bit_examples",
        "label": label,
        "examples": [
            {
                "index": example_index,
                "bits": bits,
                "bit_rows": [{"bit_index": bit_index, "bit_value": bits[bit_index]} for bit_index in range(N_BITS)],
            }
            for example_index, bits in enumerate(values)
        ],
    }


def _build_record_groups(records: list[NemotronBitRecord]) -> list[list[dict[str, object]]]:
    """候補 record を diff 単位の group に分ける。"""

    groups: list[list[dict[str, object]]] = []
    current_group: list[dict[str, object]] = []
    previous_diff: int | None = None

    for record in records:
        if len(record.label) >= 2 and record.label[0].isdigit() and record.label[1].isdigit():
            current_diff = (int(record.label[1]) - int(record.label[0])) % N_BITS
            if previous_diff is not None and current_diff != previous_diff:
                groups.append(current_group)
                current_group = []
            previous_diff = current_diff

        current_group.append(
            {
                "label": record.label,
                "col": record.col,
                "hash": record.hash_,
                "matches": list(record.matches),
            }
        )

    if current_group:
        groups.append(current_group)
    return groups


def _build_family_section_block(
    name: str,
    records: list[NemotronBitRecord],
    per_bit_matches: list[list[NemotronBitRuleCandidate]],
) -> tuple[dict[str, object], str, str]:
    """1 つの family section を template block へ変換する。"""

    left_lines, left_best, right_lines, right_best = _lr_from_matches(per_bit_matches)
    return (
        {
            "kind": "family_section",
            "family_name": name,
            "record_groups": _build_record_groups(records),
            "matching_output_rows": [
                {
                    "output_index": output_index,
                    "candidates": [_compact_rule(candidate) for candidate in candidates],
                    "display_candidates": _display_candidate_tokens(name, candidates),
                }
                for output_index, candidates in enumerate(per_bit_matches)
            ],
            "left_lines": left_lines,
            "left_best": left_best,
            "right_lines": right_lines,
            "right_best": right_best,
        },
        left_best,
        right_best,
    )


def _display_candidate_tokens(
    section_name: str,
    candidates: list[NemotronBitRuleCandidate],
) -> list[str]:
    """trace 表示用に、対称演算子の逆順候補を 1 つに正規化する。"""

    tokens = [_compact_rule(candidate) for candidate in candidates]
    if section_name not in SYM_FAMILIES:
        return tokens

    display_tokens: list[str] = []
    seen_tokens: set[str] = set()
    for token in tokens:
        display_token = "".join(sorted(token)) if len(token) == 2 and token.isdigit() else token
        if display_token in seen_tokens:
            continue
        seen_tokens.add(display_token)
        display_tokens.append(display_token)
    return display_tokens


def _build_assignment_rows_block(
    title: str,
    rows: list[tuple[int, str]],
) -> dict[str, object]:
    """`index value` 形式の section block を返す。"""

    return {
        "kind": "assignment_rows",
        "title": title,
        "rows": [{"bit_index": bit_index, "display_value": display_value} for bit_index, display_value in rows],
    }


def _display_preferred_value(value: str) -> str:
    """preferred 行の表示値を整える。"""

    if value.startswith("?") and len(value) == 3 and value[1] != "?" and value[2] != "?":
        return f"{value} ?{value[2]}{value[1]}"
    return value


def _build_apply_output_row(
    question_bits: str,
    bit_index: int,
    rule: NemotronBitRuleCandidate,
) -> dict[str, object]:
    """apply section の 1 行分を返す。"""

    if rule.family == DEFAULT_FAMILY:
        return {"kind": "default", "bit_index": bit_index}
    if rule.family in CONSTANT_FAMILIES:
        return {
            "kind": "constant",
            "bit_index": bit_index,
            "expr": rule.expr,
            "constant_value": rule.family,
        }
    if rule.family == "I":
        assert rule.primary is not None
        return {
            "kind": "identity",
            "bit_index": bit_index,
            "expr": rule.expr,
            "value": question_bits[rule.primary],
        }
    if rule.family == "NOT":
        assert rule.primary is not None
        value = question_bits[rule.primary]
        return {
            "kind": "not",
            "bit_index": bit_index,
            "expr": rule.expr,
            "value": value,
            "negated_value": _bit_not(value),
        }

    assert rule.primary is not None
    assert rule.secondary is not None
    left_value = question_bits[rule.primary]
    right_value = question_bits[rule.secondary]
    result = _evaluate_rule(question_bits, rule)
    if rule.family in SYM_FAMILIES:
        return {
            "kind": "symmetric_binary",
            "bit_index": bit_index,
            "expr": rule.expr,
            "family": rule.family,
            "left_value": left_value,
            "right_value": right_value,
            "result": result,
        }

    if rule.family in TERNARY_FAMILIES:
        assert rule.tertiary is not None
        third_value = question_bits[rule.tertiary]
        return {
            "kind": "ternary",
            "bit_index": bit_index,
            "expr": rule.expr,
            "family": rule.family,
            "left_value": left_value,
            "middle_value": right_value,
            "right_value": third_value,
            "result": result,
        }

    return {
        "kind": "asymmetric_binary",
        "bit_index": bit_index,
        "expr": rule.expr,
        "base_family": rule.family.split("-")[0],
        "left_value": left_value,
        "right_value": right_value,
        "result": result,
    }


def _build_apply_block(
    question_bits: str,
    vector: list[NemotronBitRuleCandidate],
) -> dict[str, object]:
    """query 適用 section を返す。"""

    return {
        "kind": "apply",
        "question_bits": question_bits,
        "input_rows": [
            {"bit_index": bit_index, "bit_value": bit_value} for bit_index, bit_value in enumerate(question_bits)
        ],
        "output_rows": [
            _build_apply_output_row(question_bits, bit_index, rule) for bit_index, rule in enumerate(vector)
        ],
    }


def _build_reasoning_blocks_and_selection(  # noqa: C901
    *,
    examples: list[tuple[str, str]],
    question_bits: str,
    profile: NemotronBitSolverProfile = EXTENDED_THK_PROFILE,
) -> tuple[tuple[dict[str, object], ...], list[NemotronBitRuleCandidate]]:
    outputs = [_normalize_bits(output_bits) for _, output_bits in examples]
    inputs = [_normalize_bits(input_bits) for input_bits, _ in examples]
    normalized_question_bits = _normalize_bits(question_bits)
    if any(not bits for bits in outputs + inputs) or not normalized_question_bits:
        return (({"kind": "parse_failure"},), [])

    example_count = len(outputs)
    output_columns = [_column_bits(outputs, bit_index) for bit_index in range(N_BITS)]
    input_columns = [_column_bits(inputs, bit_index) for bit_index in range(N_BITS)]
    input_inverted = [_invert(column_bits) for column_bits in input_columns]

    section_order = profile.section_order
    sym_families = profile.sym_families
    ternary_families = profile.ternary_families
    pair_families = sym_families + ASYM_FAMILIES

    all_records: dict[str, list[NemotronBitRecord]] = {name: [] for name in section_order}
    all_matches: dict[str, list[list[NemotronBitRuleCandidate]]] = {
        name: [[] for _ in range(N_BITS)] for name in section_order
    }

    for output_index, output_column in enumerate(output_columns):
        for input_index, input_column in enumerate(input_columns):
            if input_column == output_column:
                all_matches["Identity"][output_index].append(
                    NemotronBitRuleCandidate("I", input_index, None, f"I{input_index}")
                )
            if input_inverted[input_index] == output_column:
                all_matches["NOT"][output_index].append(
                    NemotronBitRuleCandidate("NOT", input_index, None, f"NOT{input_index}")
                )
        if output_column.count("1") == 0:
            all_matches["Constant"][output_index].append(NemotronBitRuleCandidate("0", None, None, "C0"))
        if output_column.count("1") == example_count:
            all_matches["Constant"][output_index].append(NemotronBitRuleCandidate("1", None, None, "C1"))

    for label, column_bits in zip([str(index) for index in range(N_BITS)], input_columns, strict=True):
        matches = tuple(index for index, output_column in enumerate(output_columns) if column_bits == output_column)
        all_records["Identity"].append(
            NemotronBitRecord(
                label=label,
                col=column_bits,
                hash_=_column_hash(column_bits, example_count),
                matches=matches,
            )
        )
    for label, column_bits in zip([str(index) for index in range(N_BITS)], input_inverted, strict=True):
        matches = tuple(index for index, output_column in enumerate(output_columns) if column_bits == output_column)
        all_records["NOT"].append(
            NemotronBitRecord(
                label=label,
                col=column_bits,
                hash_=_column_hash(column_bits, example_count),
                matches=matches,
            )
        )
    for constant_value in ("0", "1"):
        column_bits = constant_value * example_count
        matches = tuple(index for index, output_column in enumerate(output_columns) if column_bits == output_column)
        all_records["Constant"].append(
            NemotronBitRecord(
                label=constant_value,
                col=column_bits,
                hash_=_column_hash(column_bits, example_count),
                matches=matches,
            )
        )

    for family in sym_families:
        for circular_diff in range(1, N_BITS // 2 + 1):
            pair_count = N_BITS // 2 if circular_diff == N_BITS // 2 else N_BITS
            for first_index in range(pair_count):
                second_index = (first_index + circular_diff) % N_BITS
                lower_index, higher_index = min(first_index, second_index), max(first_index, second_index)
                column_bits = _apply_family(input_columns[lower_index], input_columns[higher_index], family)
                matches = tuple(index for index, output_column in enumerate(output_columns) if column_bits == output_column)
                all_records[family].append(
                    NemotronBitRecord(
                        label=f"{first_index}{second_index} {second_index}{first_index}",
                        col=column_bits,
                        hash_=_column_hash(column_bits, example_count),
                        matches=matches,
                    )
                )
                for output_index in matches:
                    all_matches[family][output_index].append(
                        NemotronBitRuleCandidate(family, first_index, second_index, f"{family}{first_index}{second_index}")
                    )
                    all_matches[family][output_index].append(
                        NemotronBitRuleCandidate(family, second_index, first_index, f"{family}{second_index}{first_index}")
                    )

    for family in ASYM_FAMILIES:
        for diff in range(1, N_BITS):
            for first_index in range(N_BITS):
                second_index = (first_index + diff) % N_BITS
                column_bits = _apply_family(
                    input_columns[first_index],
                    input_columns[second_index],
                    family,
                    invert_second=True,
                )
                matches = tuple(index for index, output_column in enumerate(output_columns) if column_bits == output_column)
                all_records[family].append(
                    NemotronBitRecord(
                        label=f"{first_index}{second_index}",
                        col=column_bits,
                        hash_=_column_hash(column_bits, example_count),
                        matches=matches,
                    )
                )
                for output_index in matches:
                    all_matches[family][output_index].append(
                        NemotronBitRuleCandidate(family, first_index, second_index, f"{family}{first_index}{second_index}")
                    )

    for family in ternary_families:
        for first_index, second_index, third_index in _ternary_index_triples(family):
            column_bits = _apply_ternary_family(
                input_columns[first_index],
                input_columns[second_index],
                input_columns[third_index],
                family,
            )
            matches = tuple(index for index, output_column in enumerate(output_columns) if column_bits == output_column)
            all_records[family].append(
                NemotronBitRecord(
                    label=f"{first_index}{second_index}{third_index}",
                    col=column_bits,
                    hash_=_column_hash(column_bits, example_count),
                    matches=matches,
                )
            )
            for output_index in matches:
                all_matches[family][output_index].append(
                    NemotronBitRuleCandidate(
                        family,
                        first_index,
                        second_index,
                        f"{family}{first_index}{second_index}{third_index}",
                        tertiary=third_index,
                    )
                )

    for name in ("Identity", "NOT", "Constant"):
        all_records[name].sort(key=lambda record: record.label)

    blocks: list[dict[str, object]] = [
        {"kind": "intro"},
        _build_bit_examples_block("Output", outputs),
        {
            "kind": "output_columns",
            "columns": [
                {
                    "bit_index": bit_index,
                    "col": output_columns[bit_index],
                    "hash": _column_hash(output_columns[bit_index], example_count),
                }
                for bit_index in range(N_BITS)
            ],
        },
        _build_bit_examples_block("Input", inputs),
        {"kind": "matching_legend"},
    ]

    section_lefts: list[tuple[str, str]] = []
    section_rights: list[tuple[str, str]] = []

    def add_section(name: str) -> None:
        block, left_best, right_best = _build_family_section_block(name, all_records[name], all_matches[name])
        blocks.append(block)
        section_lefts.append((name, left_best))
        section_rights.append((name, right_best))

    for section_name in section_order:
        add_section(section_name)

    def parse_count(value: str) -> int:
        if value == "none":
            return 0
        try:
            return int(value.rsplit(": ", 1)[-1])
        except ValueError:
            return 0

    def pick_winner(entries: list[tuple[str, str]]) -> tuple[str | None, str, int]:
        best_name: str | None = None
        best_text = "none"
        best_count = 0
        for name, value in entries:
            count = parse_count(value)
            if count > best_count:
                best_name = name
                best_text = value
                best_count = count
        return best_name, best_text, best_count

    winner_section_lefts = [(name, best) for name, best in section_lefts if name not in ternary_families]
    winner_section_rights = [(name, best) for name, best in section_rights if name not in ternary_families]
    left_winner_name, left_winner_text, left_winner_count = pick_winner(winner_section_lefts)
    right_winner_name, right_winner_text, right_winner_count = pick_winner(winner_section_rights)

    ternary_middle_start = 0
    ternary_middle_run: list[NemotronBitRuleCandidate] = []
    for ternary_family in ternary_families:
        middle_start, middle_run = _find_best_middle_run(all_matches[ternary_family])
        if len(middle_run) > len(ternary_middle_run):
            ternary_middle_start = middle_start
            ternary_middle_run = middle_run

    def get_section_run(winner_name: str | None, direction: str) -> list[NemotronBitRuleCandidate]:
        if winner_name is None:
            return []
        per_bit_matches = all_matches[winner_name]
        runs = _find_all_left_runs(per_bit_matches) if direction == "left" else _find_all_right_runs(per_bit_matches)
        if not runs:
            return []
        best_chain, _failed = max(runs, key=lambda item: len(item[0]))
        return best_chain

    left_run = get_section_run(left_winner_name, "left")
    right_run = get_section_run(right_winner_name, "right")
    winner_order = "right_first" if right_winner_count > left_winner_count else "left_first"
    blocks.append(
        {
            "kind": "selection_summary",
            "lefts": [{"name": name, "best": best} for name, best in section_lefts],
            "rights": [{"name": name, "best": best} for name, best in section_rights],
            "left_longest": left_winner_count,
            "right_longest": right_winner_count,
            "winner_order": winner_order,
            "left_winner_name": left_winner_name,
            "right_winner_name": right_winner_name,
            "left_best_text": left_winner_text,
            "right_best_text": right_winner_text,
        }
    )

    left_length_final = left_winner_count
    right_length_final = right_winner_count
    if left_length_final + right_length_final > N_BITS:
        if right_length_final > left_length_final:
            left_length_final = N_BITS - right_length_final
            left_run = left_run[:left_length_final]
        else:
            right_length_final = N_BITS - left_length_final
            right_run = right_run[-right_length_final:] if right_length_final else []

    left_was_truncated = left_length_final < left_winner_count
    right_was_truncated = right_length_final < right_winner_count
    blocks.append(
        {
            "kind": "truncation_summary",
            "winner_order": winner_order,
            "truncated_left": _format_list(left_run, with_count=True),
            "left_was_truncated": left_was_truncated,
            "truncated_right": _format_list(list(reversed(right_run)), with_count=True),
            "right_was_truncated": right_was_truncated,
        }
    )

    right_start_final = N_BITS - right_length_final
    blocks.append(
        _build_assignment_rows_block(
            "Tentative from right",
            [
                (
                    bit_index,
                    right_run[bit_index - right_start_final].expr
                    if bit_index >= right_start_final and right_run
                    else "pending",
                )
                for bit_index in range(N_BITS - 1, -1, -1)
            ],
        )
    )
    blocks.append(
        _build_assignment_rows_block(
            "Tentative",
            [
                (
                    bit_index,
                    left_run[bit_index].expr
                    if bit_index < left_length_final
                    else (
                        right_run[bit_index - right_start_final].expr
                        if bit_index >= right_start_final and right_run
                        else "pending"
                    ),
                )
                for bit_index in range(N_BITS)
            ],
        )
    )

    def extrapolate_from(
        run: list[NemotronBitRuleCandidate],
        bit_index: int,
        run_start_bit: int,
        *,
        side: str,
    ) -> str | None:
        if not run:
            return None
        first_rule = run[0]
        primary = first_rule.primary
        secondary = first_rule.secondary
        tertiary = first_rule.tertiary
        expected_primary = (primary - run_start_bit + bit_index) % N_BITS if primary is not None else None
        expected_secondary = (secondary - run_start_bit + bit_index) % N_BITS if secondary is not None else None
        expected_tertiary = (tertiary - run_start_bit + bit_index) % N_BITS if tertiary is not None else None
        if expected_primary is not None and expected_secondary is not None and expected_tertiary is not None:
            return f"?{expected_primary}{expected_secondary}{expected_tertiary}"
        if expected_primary is not None and expected_secondary is not None:
            return f"?{expected_primary}{expected_secondary}"
        if expected_primary is not None:
            return f"?{expected_primary}?" if side == "left" else f"??{expected_primary}"
        return None

    left_family = left_run[0].family if left_run else None
    right_family = right_run[0].family if right_run else None
    left_is_binary = left_family in pair_families + ternary_families if left_family is not None else False
    right_is_binary = right_family in pair_families + ternary_families if right_family is not None else False
    left_is_unary = left_family in UNARY_FAMILIES if left_family is not None else False
    right_is_unary = right_family in UNARY_FAMILIES if right_family is not None else False

    if right_winner_count > left_winner_count:
        preferred: list[str] = []
        for bit_index in range(N_BITS):
            if bit_index >= right_start_final and right_run:
                preferred.append(right_run[bit_index - right_start_final].expr)
            elif bit_index < left_length_final:
                preferred.append(left_run[bit_index].expr)
            elif right_is_binary or right_is_unary:
                preferred.append(extrapolate_from(right_run, bit_index, right_start_final, side="right") or "pending")
            else:
                preferred.append("pending")

        blocks.append(
            _build_assignment_rows_block(
                "Preferred from right",
                [(bit_index, preferred[bit_index]) for bit_index in range(N_BITS - 1, -1, -1)],
            )
        )

        for bit_index in range(N_BITS):
            if preferred[bit_index] == "pending":
                preferred[bit_index] = (
                    extrapolate_from(left_run, bit_index, 0, side="left") or "?"
                    if left_is_binary or left_is_unary
                    else "?"
                )
            elif "?" in preferred[bit_index][1:] and left_is_unary:
                left_extrapolated = extrapolate_from(left_run, bit_index, 0, side="left")
                if left_extrapolated is not None:
                    merged = list(preferred[bit_index])
                    left_chars = list(left_extrapolated)
                    for character_index in range(1, min(len(merged), len(left_chars))):
                        if merged[character_index] == "?" and left_chars[character_index] != "?":
                            merged[character_index] = left_chars[character_index]
                    preferred[bit_index] = "".join(merged)

        blocks.append(
            _build_assignment_rows_block(
                "Preferred from left",
                [(bit_index, preferred[bit_index]) for bit_index in range(N_BITS)],
            )
        )
    else:
        preferred = []
        for bit_index in range(N_BITS):
            if bit_index < left_length_final:
                preferred.append(left_run[bit_index].expr)
            elif bit_index >= right_start_final and right_run:
                preferred.append(right_run[bit_index - right_start_final].expr)
            elif left_is_binary or left_is_unary:
                preferred.append(extrapolate_from(left_run, bit_index, 0, side="left") or "pending")
            else:
                preferred.append("pending")

        blocks.append(
            _build_assignment_rows_block(
                "Preferred from left",
                [(bit_index, preferred[bit_index]) for bit_index in range(N_BITS)],
            )
        )

        for bit_index in range(N_BITS):
            if preferred[bit_index] == "pending":
                preferred[bit_index] = (
                    extrapolate_from(right_run, bit_index, right_start_final, side="right") or "?"
                    if right_is_binary or right_is_unary
                    else "?"
                )
            elif "?" in preferred[bit_index][1:] and right_is_unary:
                right_extrapolated = extrapolate_from(right_run, bit_index, right_start_final, side="right")
                if right_extrapolated is not None:
                    merged = list(preferred[bit_index])
                    right_chars = list(right_extrapolated)
                    for character_index in range(1, min(len(merged), len(right_chars))):
                        if merged[character_index] == "?" and right_chars[character_index] != "?":
                            merged[character_index] = right_chars[character_index]
                    preferred[bit_index] = "".join(merged)

        blocks.append(
            _build_assignment_rows_block(
                "Preferred from right",
                [(bit_index, preferred[bit_index]) for bit_index in range(N_BITS - 1, -1, -1)],
            )
        )

    default_candidate = NemotronBitRuleCandidate(DEFAULT_FAMILY, None, None, "default 1")
    best_vector: list[NemotronBitRuleCandidate] = [default_candidate] * N_BITS
    for bit_index, rule in enumerate(left_run):
        best_vector[bit_index] = rule
    for bit_index, rule in enumerate(right_run):
        best_vector[right_start_final + bit_index] = rule

    ternary_override_active = profile.use_ternary_middle_run and len(ternary_middle_run) > max(
        left_winner_count, right_winner_count, 2
    )
    if ternary_override_active:
        best_vector = [default_candidate] * N_BITS
        for offset, rule in enumerate(ternary_middle_run):
            best_vector[ternary_middle_start + offset] = rule
        preferred = []
        ternary_middle_end = ternary_middle_start + len(ternary_middle_run)
        for bit_index in range(N_BITS):
            if ternary_middle_start <= bit_index < ternary_middle_end:
                preferred.append(ternary_middle_run[bit_index - ternary_middle_start].expr)
            else:
                preferred.append(extrapolate_from(ternary_middle_run, bit_index, ternary_middle_start, side="left") or "?")

    blocks.append(
        _build_assignment_rows_block(
            "Preferred",
            [(bit_index, _display_preferred_value(preferred_value)) for bit_index, preferred_value in enumerate(preferred)],
        )
    )

    pending_indices: list[int] = []
    per_bit_categories: dict[str, dict[int, list[NemotronBitRuleCandidate]]] = {
        name: {} for name in section_order
    }
    matching_rows: list[dict[str, object]] = []

    for bit_index in range(N_BITS):
        preferred_value = preferred[bit_index]
        if not preferred_value.startswith("?") or preferred_value == "?":
            matching_rows.append(
                {
                    "kind": "resolved",
                    "bit_index": bit_index,
                    "display_value": best_vector[bit_index].expr,
                }
            )
            continue

        pending_indices.append(bit_index)
        preferred_digits = [int(character) for character in preferred_value[1:] if character != "?"]
        checks: list[str] = []
        for section_name in section_order:
            candidates = all_matches[section_name][bit_index]
            if section_name in ("Identity", "NOT"):
                found = [candidate for candidate in candidates if candidate.primary in preferred_digits]
                if found:
                    checks.append(section_name + " " + " ".join(candidate.expr for candidate in found))
                    per_bit_categories[section_name][bit_index] = found
                else:
                    checks.append(f"{section_name} absent")
                continue

            if section_name == "Constant":
                if candidates:
                    checks.append("Constant " + " ".join(candidate.expr for candidate in candidates))
                    per_bit_categories[section_name][bit_index] = list(candidates)
                else:
                    checks.append("Constant absent")
                continue

            found_candidate: NemotronBitRuleCandidate | None = None
            desired_primary = int(preferred_value[1]) if len(preferred_value) > 1 and preferred_value[1] != "?" else None
            desired_secondary = int(preferred_value[2]) if len(preferred_value) > 2 and preferred_value[2] != "?" else None
            desired_tertiary = int(preferred_value[3]) if len(preferred_value) > 3 and preferred_value[3] != "?" else None
            if desired_tertiary is not None and section_name not in ternary_families:
                orderings = [
                    (first_digit, second_digit, None)
                    for first_digit in preferred_digits
                    for second_digit in preferred_digits
                    if first_digit != second_digit
                ]
            else:
                orderings = [(desired_primary, desired_secondary, desired_tertiary)]
                if desired_primary is not None and desired_secondary is not None and desired_primary != desired_secondary:
                    orderings.append((desired_secondary, desired_primary, desired_tertiary))

            for expected_primary, expected_secondary, expected_tertiary in orderings:
                if section_name in ternary_families:
                    for candidate in candidates:
                        if _ternary_candidate_matches_ordered_pattern(
                            candidate,
                            expected_primary,
                            expected_secondary,
                            expected_tertiary,
                        ):
                            found_candidate = candidate
                            break
                else:
                    for candidate in candidates:
                        if (
                            (expected_primary is None or candidate.primary == expected_primary)
                            and (expected_secondary is None or candidate.secondary == expected_secondary)
                            and (expected_tertiary is None or candidate.tertiary == expected_tertiary)
                        ):
                            found_candidate = candidate
                            break
                if found_candidate is not None:
                    break

            if found_candidate is not None:
                checks.append(found_candidate.expr)
                per_bit_categories[section_name][bit_index] = [found_candidate]
            else:
                checks.append(f"{section_name} absent")

        matching_rows.append(
            {
                "kind": "candidate_check",
                "bit_index": bit_index,
                "display_value": _display_preferred_value(preferred_value),
                "checks": checks,
            }
        )

    blocks.append({"kind": "matching_section", "rows": matching_rows})

    chosen_category: str | None = None
    perfect_match_rows: list[dict[str, object]] = []
    for category_name in section_order:
        is_perfect = (
            chosen_category is None
            and bool(pending_indices)
            and all(bit_index in per_bit_categories[category_name] for bit_index in pending_indices)
        )
        perfect_match_rows.append({"category_name": category_name, "is_perfect": is_perfect})
        if is_perfect:
            chosen_category = category_name
    blocks.append({"kind": "perfect_match", "rows": perfect_match_rows})

    pending_set = set(pending_indices)
    matched_rows: list[tuple[int, str]] = []
    for bit_index in range(N_BITS):
        if bit_index not in pending_set:
            matched_rows.append((bit_index, best_vector[bit_index].expr))
            continue

        if (
            chosen_category is not None
            and not ternary_override_active
            and bit_index in per_bit_categories[chosen_category]
        ):
            best_vector[bit_index] = per_bit_categories[chosen_category][bit_index][0]
            matched_rows.append((bit_index, best_vector[bit_index].expr))
            continue

        all_candidates_for_bit: list[NemotronBitRuleCandidate] = []
        for category_name in section_order:
            all_candidates_for_bit.extend(per_bit_categories[category_name].get(bit_index, []))
        if all_candidates_for_bit:
            matched_rows.append((bit_index, " ".join(candidate.expr for candidate in all_candidates_for_bit)))
            best_vector[bit_index] = all_candidates_for_bit[0]
        else:
            matched_rows.append((bit_index, "none"))
            best_vector[bit_index] = default_candidate

    blocks.append(_build_assignment_rows_block("Matched", matched_rows))

    if all(rule.is_default for rule in best_vector):
        return tuple(blocks), best_vector

    blocks.append(
        _build_assignment_rows_block(
            "Selected",
            [(bit_index, rule.expr) for bit_index, rule in enumerate(best_vector)],
        )
    )
    blocks.append(_build_apply_block(normalized_question_bits, best_vector))
    blocks.append({"kind": "return_boxed"})
    return tuple(blocks), best_vector


def _group_reasoning_sections(lines: tuple[str, ...] | list[str]) -> tuple[tuple[str, ...], ...]:
    sections: list[tuple[str, ...]] = []
    current_section: list[str] = []
    for line in lines:
        if line == "":
            if current_section:
                sections.append(tuple(current_section))
                current_section = []
            continue
        current_section.append(line)
    if current_section:
        sections.append(tuple(current_section))
    return tuple(sections)


__all__ = [
    "NemotronBitManipulationSolveResult",
    "NemotronBitRecord",
    "NemotronBitRuleCandidate",
    "solve_bit_manipulation_nemotron_compact_stage1_details",
    "format_nemotron_rule_vector",
    "parse_bit_manipulation_nemotron_prompt",
    "solve_bit_manipulation_nemotron",
    "solve_bit_manipulation_nemotron_details",
]
