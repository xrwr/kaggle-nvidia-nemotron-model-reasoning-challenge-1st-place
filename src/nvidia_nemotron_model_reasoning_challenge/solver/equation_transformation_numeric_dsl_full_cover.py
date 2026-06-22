from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_dsl_containment import (
    _build_equivalence_classes,
    _build_support_records,
    _iter_bits,
    analyze_solution_containment_frame,
)


@dataclass(frozen=True)
class NumericDslFullCoverAnalysis:
    """numeric DSL の full cover 解析結果をまとめる。"""

    representatives_frame: pd.DataFrame
    selected_representatives_frame: pd.DataFrame
    unit_coverage_frame: pd.DataFrame
    uncovered_units_frame: pd.DataFrame
    summary_frame: pd.DataFrame


def _build_representative_data(
    solutions_frame: pd.DataFrame,
    *,
    min_example_count_prior: int,
) -> tuple[
    dict[str, int],
    dict[str, int],
    dict[str, tuple[str, ...]],
    dict[int, tuple[str, str]],
]:
    """full cover に必要な representative ごとの support 情報を構築する。"""

    _support_records, support_masks, unit_to_bit = _build_support_records(
        solutions_frame,
        min_example_count=0,
    )
    _reliable_support_records, reliable_support_masks, _ = _build_support_records(
        solutions_frame,
        min_example_count=min_example_count_prior,
    )
    _equivalence_records, _solution_to_representative, representative_to_members = _build_equivalence_classes(
        support_masks
    )
    representative_support_masks = {
        representative: support_masks[representative]
        for representative in sorted(representative_to_members)
    }
    representative_reliable_support_masks = {
        representative: reliable_support_masks.get(representative, 0)
        for representative in sorted(representative_to_members)
    }
    bit_to_unit = {
        bit: (unit_id, target_operator)
        for (unit_id, target_operator), bit in unit_to_bit.items()
    }
    return (
        representative_support_masks,
        representative_reliable_support_masks,
        representative_to_members,
        bit_to_unit,
    )


def _union_mask(masks: dict[str, int]) -> int:
    """mask 群の和集合を返す。"""

    union = 0
    for mask in masks.values():
        union |= mask
    return union


def _extract_forced_candidates(
    residual_mask: int,
    candidate_masks: dict[str, int],
) -> tuple[tuple[str, ...], int]:
    """残差 unit のうち唯一の候補しか持たないものから forced 候補を固定する。"""

    forced_keys: list[str] = []
    remaining_mask = residual_mask
    remaining_candidates = dict(candidate_masks)

    while remaining_mask:
        forced_key: str | None = None
        for bit in _iter_bits(remaining_mask):
            covering_keys = [
                solution_key
                for solution_key, coverage_mask in remaining_candidates.items()
                if coverage_mask & bit
            ]
            if not covering_keys:
                break
            if len(covering_keys) == 1:
                forced_key = covering_keys[0]
                break
        else:
            forced_key = None

        if forced_key is None:
            break

        if forced_key not in forced_keys:
            forced_keys.append(forced_key)
        coverage_mask = remaining_candidates.pop(forced_key, 0)
        remaining_mask &= ~coverage_mask

    return tuple(sorted(forced_keys)), remaining_mask


def _reduce_optional_candidates(
    candidate_masks: dict[str, int],
) -> dict[str, int]:
    """exact search 前に coverage が冗長な optional 候補を落とす。"""

    deduped_candidates = dict(candidate_masks)
    for solution_key, coverage_mask in list(candidate_masks.items()):
        for other_solution_key, other_coverage_mask in candidate_masks.items():
            if solution_key == other_solution_key:
                continue
            if coverage_mask == other_coverage_mask and other_solution_key < solution_key:
                deduped_candidates.pop(solution_key, None)
                break
            if coverage_mask != other_coverage_mask and not (coverage_mask & ~other_coverage_mask):
                deduped_candidates.pop(solution_key, None)
                break
    return deduped_candidates


def _cover_score(
    solution_keys: tuple[str, ...],
    *,
    reliable_support_sizes: dict[str, int],
    support_sizes: dict[str, int],
) -> tuple[int, int, int, tuple[str, ...]]:
    """cover の比較用 score を返す。小さいほど良い。"""

    return (
        len(solution_keys),
        -sum(reliable_support_sizes[solution_key] for solution_key in solution_keys),
        -sum(support_sizes[solution_key] for solution_key in solution_keys),
        solution_keys,
    )


def _greedy_cover(
    residual_mask: int,
    candidate_masks: dict[str, int],
    *,
    reliable_support_sizes: dict[str, int],
    support_sizes: dict[str, int],
) -> tuple[str, ...] | None:
    """上界用の greedy cover を返す。"""

    remaining_mask = residual_mask
    selected_keys: list[str] = []
    while remaining_mask:
        best_key: str | None = None
        best_coverage_size = -1
        for solution_key, coverage_mask in candidate_masks.items():
            coverage_size = (coverage_mask & remaining_mask).bit_count()
            if coverage_size == 0:
                continue
            score = (
                coverage_size,
                reliable_support_sizes[solution_key],
                support_sizes[solution_key],
                -len(solution_key),
            )
            best_score = (
                best_coverage_size,
                reliable_support_sizes.get(best_key, -1) if best_key is not None else -1,
                support_sizes.get(best_key, -1) if best_key is not None else -1,
                -len(best_key) if best_key is not None else 0,
            )
            if best_key is None or score > best_score or (score == best_score and solution_key < best_key):
                best_key = solution_key
                best_coverage_size = coverage_size
        if best_key is None:
            return None
        selected_keys.append(best_key)
        remaining_mask &= ~candidate_masks[best_key]
    return tuple(sorted(selected_keys))


def _solve_exact_cover(
    residual_mask: int,
    candidate_masks: dict[str, int],
    *,
    reliable_support_sizes: dict[str, int],
    support_sizes: dict[str, int],
) -> tuple[str, ...] | None:
    """残差 unit を exact に被覆する最小 optional 集合を返す。"""

    if residual_mask == 0:
        return ()
    if not candidate_masks:
        return None

    reduced_candidates = _reduce_optional_candidates(candidate_masks)
    candidate_keys = sorted(reduced_candidates)
    candidate_coverages = [reduced_candidates[solution_key] for solution_key in candidate_keys]
    candidate_indexes_by_bit = {
        bit: tuple(
            index
            for index, coverage_mask in enumerate(candidate_coverages)
            if coverage_mask & bit
        )
        for bit in _iter_bits(residual_mask)
    }

    @cache
    def solve(remaining_mask: int) -> tuple[str, ...] | None:
        if remaining_mask == 0:
            return ()

        active_candidate_indexes_by_bit = {
            bit: tuple(
                index
                for index in candidate_indexes_by_bit.get(bit, ())
                if candidate_coverages[index] & remaining_mask
            )
            for bit in _iter_bits(remaining_mask)
        }
        if any(len(candidate_indexes) == 0 for candidate_indexes in active_candidate_indexes_by_bit.values()):
            return None

        chosen_bit = min(
            active_candidate_indexes_by_bit,
            key=lambda bit: (
                len(active_candidate_indexes_by_bit[bit]),
                bit,
            ),
        )
        candidate_indexes = list(active_candidate_indexes_by_bit[chosen_bit])
        best_local_cover: tuple[str, ...] | None = None
        candidate_indexes.sort(
            key=lambda index: (
                -((candidate_coverages[index] & remaining_mask).bit_count()),
                -reliable_support_sizes[candidate_keys[index]],
                -support_sizes[candidate_keys[index]],
                candidate_keys[index],
            )
        )

        for index in candidate_indexes:
            next_remaining_mask = remaining_mask & ~candidate_coverages[index]
            suffix_cover = solve(next_remaining_mask)
            if suffix_cover is None:
                continue
            current_cover = tuple(sorted((candidate_keys[index],) + suffix_cover))
            current_score = _cover_score(
                current_cover,
                reliable_support_sizes=reliable_support_sizes,
                support_sizes=support_sizes,
            )
            if best_local_cover is None or current_score < _cover_score(
                best_local_cover,
                reliable_support_sizes=reliable_support_sizes,
                support_sizes=support_sizes,
            ):
                best_local_cover = current_cover
        return best_local_cover

    return solve(residual_mask)


def _build_representatives_frame(
    *,
    representative_support_masks: dict[str, int],
    representative_reliable_support_masks: dict[str, int],
    representative_to_members: dict[str, tuple[str, ...]],
    mandatory_keys: set[str],
    forced_keys: set[str],
    selected_keys: set[str],
) -> pd.DataFrame:
    """representative 一覧を DataFrame にまとめる。"""

    records = []
    for solution_key in sorted(
        representative_support_masks,
        key=lambda key: (
            -representative_support_masks[key].bit_count(),
            key,
        ),
    ):
        if solution_key in mandatory_keys:
            selection_reason = "mandatory"
        elif solution_key in forced_keys:
            selection_reason = "forced"
        elif solution_key in selected_keys:
            selection_reason = "optional"
        else:
            selection_reason = "unselected"
        records.append(
            {
                "representative_solution_key": solution_key,
                "support_size": representative_support_masks[solution_key].bit_count(),
                "reliable_support_size": representative_reliable_support_masks[solution_key].bit_count(),
                "equivalence_class_size": len(representative_to_members[solution_key]),
                "equivalent_solution_keys": list(representative_to_members[solution_key]),
                "is_mandatory": solution_key in mandatory_keys,
                "is_selected": solution_key in selected_keys,
                "selection_reason": selection_reason,
            }
        )
    representatives_frame = pd.DataFrame(records)
    if representatives_frame.empty:
        representatives_frame = pd.DataFrame(
            columns=[
                "representative_solution_key",
                "support_size",
                "reliable_support_size",
                "equivalence_class_size",
                "equivalent_solution_keys",
                "is_mandatory",
                "is_selected",
                "selection_reason",
            ]
        )
    return representatives_frame


def _build_unit_coverage_frames(
    *,
    universe_mask: int,
    selected_keys: tuple[str, ...],
    representative_support_masks: dict[str, int],
    bit_to_unit: dict[int, tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """選択済み representative による unit coverage を返す。"""

    coverage_records: list[dict[str, object]] = []
    uncovered_records: list[dict[str, object]] = []
    for bit in sorted(_iter_bits(universe_mask)):
        unit_id, target_operator = bit_to_unit[bit]
        covering_keys = [
            solution_key
            for solution_key in selected_keys
            if representative_support_masks[solution_key] & bit
        ]
        if not covering_keys:
            uncovered_records.append(
                {
                    "id": unit_id,
                    "target_operator": target_operator,
                }
            )
            continue
        coverage_records.append(
            {
                "id": unit_id,
                "target_operator": target_operator,
                "cover_count": len(covering_keys),
                "covering_representative_solution_keys": covering_keys,
            }
        )

    unit_coverage_frame = pd.DataFrame(coverage_records)
    if unit_coverage_frame.empty:
        unit_coverage_frame = pd.DataFrame(
            columns=[
                "id",
                "target_operator",
                "cover_count",
                "covering_representative_solution_keys",
            ]
        )
    else:
        unit_coverage_frame = unit_coverage_frame.sort_values(
            ["id", "target_operator"],
            kind="stable",
        ).reset_index(drop=True)

    uncovered_units_frame = pd.DataFrame(uncovered_records)
    if uncovered_units_frame.empty:
        uncovered_units_frame = pd.DataFrame(columns=["id", "target_operator"])
    else:
        uncovered_units_frame = uncovered_units_frame.sort_values(
            ["id", "target_operator"],
            kind="stable",
        ).reset_index(drop=True)
    return unit_coverage_frame, uncovered_units_frame


def _build_summary_frame(
    *,
    input_row_count: int,
    universe_mask: int,
    representative_support_masks: dict[str, int],
    mandatory_keys: set[str],
    forced_keys: set[str],
    selected_keys: tuple[str, ...],
    uncovered_unit_count: int,
) -> pd.DataFrame:
    """full cover の概要をまとめる。"""

    rows = [
        {"summary_type": "dataset", "key": "input_row_count", "value": int(input_row_count)},
        {"summary_type": "dataset", "key": "unit_count", "value": int(universe_mask.bit_count())},
        {"summary_type": "dataset", "key": "representative_count", "value": int(len(representative_support_masks))},
        {"summary_type": "dataset", "key": "selected_representative_count", "value": int(len(selected_keys))},
        {"summary_type": "dataset", "key": "mandatory_count", "value": int(len(mandatory_keys))},
        {"summary_type": "dataset", "key": "forced_count", "value": int(len(forced_keys))},
        {
            "summary_type": "dataset",
            "key": "optional_selected_count",
            "value": int(len(selected_keys) - len(mandatory_keys) - len(forced_keys)),
        },
        {"summary_type": "dataset", "key": "uncovered_unit_count", "value": int(uncovered_unit_count)},
    ]
    rows.sort(key=lambda row: (-int(row["value"]), str(row["key"])))
    return pd.DataFrame(rows)


def analyze_solution_full_cover_frame(
    solutions_frame: pd.DataFrame,
    *,
    min_example_count_prior: int = 2,
) -> NumericDslFullCoverAnalysis:
    """`solutions.csv` 相当の DataFrame から full cover を exact に解く。"""

    (
        representative_support_masks,
        representative_reliable_support_masks,
        representative_to_members,
        bit_to_unit,
    ) = _build_representative_data(
        solutions_frame,
        min_example_count_prior=min_example_count_prior,
    )
    universe_mask = _union_mask(representative_support_masks)

    containment_analysis = analyze_solution_containment_frame(solutions_frame, min_example_count=0)
    mandatory_keys = set(
        containment_analysis.min_covers_frame.loc[
            ~containment_analysis.min_covers_frame["cover_found"],
            "target_solution_key",
        ]
    )
    mandatory_mask = _union_mask(
        {
            solution_key: representative_support_masks[solution_key]
            for solution_key in mandatory_keys
        }
    )
    residual_mask = universe_mask & ~mandatory_mask

    optional_candidate_masks = {
        solution_key: representative_support_masks[solution_key] & residual_mask
        for solution_key in representative_support_masks
        if solution_key not in mandatory_keys
    }
    optional_candidate_masks = {
        solution_key: coverage_mask
        for solution_key, coverage_mask in optional_candidate_masks.items()
        if coverage_mask != 0
    }

    forced_keys_tuple, forced_residual_mask = _extract_forced_candidates(
        residual_mask,
        optional_candidate_masks,
    )
    forced_keys = set(forced_keys_tuple)
    optional_candidate_masks = {
        solution_key: coverage_mask & forced_residual_mask
        for solution_key, coverage_mask in optional_candidate_masks.items()
        if solution_key not in forced_keys
    }
    optional_candidate_masks = {
        solution_key: coverage_mask
        for solution_key, coverage_mask in optional_candidate_masks.items()
        if coverage_mask != 0
    }

    optional_cover = _solve_exact_cover(
        forced_residual_mask,
        optional_candidate_masks,
        reliable_support_sizes={
            solution_key: representative_reliable_support_masks[solution_key].bit_count()
            for solution_key in representative_support_masks
        },
        support_sizes={
            solution_key: representative_support_masks[solution_key].bit_count()
            for solution_key in representative_support_masks
        },
    )
    optional_selected_keys = tuple() if optional_cover is None else optional_cover
    selected_keys = tuple(sorted(mandatory_keys | forced_keys | set(optional_selected_keys)))

    representatives_frame = _build_representatives_frame(
        representative_support_masks=representative_support_masks,
        representative_reliable_support_masks=representative_reliable_support_masks,
        representative_to_members=representative_to_members,
        mandatory_keys=mandatory_keys,
        forced_keys=forced_keys,
        selected_keys=set(selected_keys),
    )
    selected_representatives_frame = representatives_frame.loc[
        representatives_frame["is_selected"]
    ].reset_index(drop=True)

    unit_coverage_frame, uncovered_units_frame = _build_unit_coverage_frames(
        universe_mask=universe_mask,
        selected_keys=selected_keys,
        representative_support_masks=representative_support_masks,
        bit_to_unit=bit_to_unit,
    )
    summary_frame = _build_summary_frame(
        input_row_count=int(len(solutions_frame)),
        universe_mask=universe_mask,
        representative_support_masks=representative_support_masks,
        mandatory_keys=mandatory_keys,
        forced_keys=forced_keys,
        selected_keys=selected_keys,
        uncovered_unit_count=int(len(uncovered_units_frame)),
    )

    return NumericDslFullCoverAnalysis(
        representatives_frame=representatives_frame,
        selected_representatives_frame=selected_representatives_frame,
        unit_coverage_frame=unit_coverage_frame,
        uncovered_units_frame=uncovered_units_frame,
        summary_frame=summary_frame,
    )


__all__ = [
    "NumericDslFullCoverAnalysis",
    "analyze_solution_full_cover_frame",
]
