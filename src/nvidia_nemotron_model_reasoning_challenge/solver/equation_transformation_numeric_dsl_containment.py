from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class NumericDslContainmentAnalysis:
    """numeric DSL の包含解析結果をまとめる。"""

    support_frame: pd.DataFrame
    equivalence_classes_frame: pd.DataFrame
    implication_edges_frame: pd.DataFrame
    min_covers_frame: pd.DataFrame
    summary_frame: pd.DataFrame


def load_solutions_frame(solutions_path: str | Path) -> pd.DataFrame:
    """`solutions.csv` を DataFrame として読む。"""

    return pd.read_csv(Path(solutions_path))


def _iter_bits(mask: int) -> list[int]:
    """ビット集合を 1 ビットごとの整数へ展開する。"""

    bits: list[int] = []
    remaining = mask
    while remaining:
        lowest_bit = remaining & -remaining
        bits.append(lowest_bit)
        remaining ^= lowest_bit
    return bits


def _build_support_records(
    solutions_frame: pd.DataFrame,
    *,
    min_example_count: int,
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, int]]:
    """solution_key ごとの support bitmask を構築する。"""

    if solutions_frame.empty:
        return [], {}, {}

    filtered_frame = (
        solutions_frame.loc[
            solutions_frame["target_operator_example_count"].fillna(0).astype(int) >= int(min_example_count)
        ]
        .loc[:, ["id", "target_operator", "solution_key"]]
        .drop_duplicates()
        .sort_values(["id", "target_operator", "solution_key"], kind="stable")
        .reset_index(drop=True)
    )

    unit_rows = filtered_frame[["id", "target_operator"]].drop_duplicates().sort_values(
        ["id", "target_operator"],
        kind="stable",
    )
    unit_to_bit = {
        (str(row.id), str(row.target_operator)): 1 << index
        for index, row in enumerate(unit_rows.itertuples(index=False))
    }

    support_masks: dict[str, int] = {}
    for row in filtered_frame.itertuples(index=False):
        unit_bit = unit_to_bit[(str(row.id), str(row.target_operator))]
        support_masks[str(row.solution_key)] = support_masks.get(str(row.solution_key), 0) | unit_bit

    support_records = [
        {
            "solution_key": solution_key,
            "support_size": support_mask.bit_count(),
        }
        for solution_key, support_mask in sorted(
            support_masks.items(),
            key=lambda item: (-item[1].bit_count(), str(item[0])),
        )
    ]
    return support_records, support_masks, unit_to_bit


def _build_equivalence_classes(
    support_masks: dict[str, int],
) -> tuple[list[dict[str, object]], dict[str, str], dict[str, tuple[str, ...]]]:
    """support が一致する solution_key を同値類へまとめる。"""

    mask_to_members: dict[int, list[str]] = {}
    for solution_key, support_mask in support_masks.items():
        mask_to_members.setdefault(support_mask, []).append(solution_key)

    equivalence_records: list[dict[str, object]] = []
    solution_to_representative: dict[str, str] = {}
    representative_to_members: dict[str, tuple[str, ...]] = {}

    for _support_mask, members in sorted(
        mask_to_members.items(),
        key=lambda item: (-item[0].bit_count(), tuple(sorted(item[1]))),
    ):
        sorted_members = tuple(sorted(members))
        representative = sorted_members[0]
        representative_to_members[representative] = sorted_members
        for solution_key in sorted_members:
            solution_to_representative[solution_key] = representative
            equivalence_records.append(
                {
                    "representative_solution_key": representative,
                    "solution_key": solution_key,
                    "support_size": support_masks[solution_key].bit_count(),
                    "equivalence_class_size": len(sorted_members),
                }
            )

    equivalence_records.sort(
        key=lambda record: (
            str(record["representative_solution_key"]),
            str(record["solution_key"]),
        )
    )
    return equivalence_records, solution_to_representative, representative_to_members


def _build_implication_edges(
    representative_support_masks: dict[str, int],
) -> list[dict[str, object]]:
    """representative 間の直接包含辺を作る。"""

    representatives = sorted(
        representative_support_masks,
        key=lambda solution_key: (
            representative_support_masks[solution_key].bit_count(),
            solution_key,
        ),
    )
    implication_records: list[dict[str, object]] = []

    for smaller_solution_key in representatives:
        smaller_mask = representative_support_masks[smaller_solution_key]
        for larger_solution_key in representatives:
            larger_mask = representative_support_masks[larger_solution_key]
            if smaller_solution_key == larger_solution_key:
                continue
            if smaller_mask == larger_mask:
                continue
            if smaller_mask & ~larger_mask:
                continue

            if _is_direct_implication(
                representatives=representatives,
                representative_support_masks=representative_support_masks,
                smaller_solution_key=smaller_solution_key,
                larger_solution_key=larger_solution_key,
            ):
                implication_records.append(
                    {
                        "subsumed_solution_key": smaller_solution_key,
                        "subsuming_solution_key": larger_solution_key,
                        "subsumed_support_size": smaller_mask.bit_count(),
                        "subsuming_support_size": larger_mask.bit_count(),
                        "added_support_size": (larger_mask & ~smaller_mask).bit_count(),
                    }
                )

    implication_records.sort(
        key=lambda record: (
            str(record["subsumed_solution_key"]),
            str(record["subsuming_solution_key"]),
        )
    )
    return implication_records


def _is_direct_implication(
    *,
    representatives: list[str],
    representative_support_masks: dict[str, int],
    smaller_solution_key: str,
    larger_solution_key: str,
) -> bool:
    """2 つの包含関係の間に中間 representative が無いかを返す。"""

    smaller_mask = representative_support_masks[smaller_solution_key]
    larger_mask = representative_support_masks[larger_solution_key]
    for middle_solution_key in representatives:
        if middle_solution_key in {smaller_solution_key, larger_solution_key}:
            continue
        middle_mask = representative_support_masks[middle_solution_key]
        if smaller_mask == middle_mask or middle_mask == larger_mask:
            continue
        if smaller_mask & ~middle_mask:
            continue
        if middle_mask & ~larger_mask:
            continue
        return False
    return True


def _reduce_cover_candidates(
    candidate_masks: dict[str, int],
) -> list[tuple[str, int]]:
    """cover 探索に不要な候補を落として、順序付きの候補列へする。"""

    best_for_mask: dict[int, str] = {}
    for solution_key, coverage_mask in candidate_masks.items():
        current = best_for_mask.get(coverage_mask)
        if current is None or solution_key < current:
            best_for_mask[coverage_mask] = solution_key

    deduped_candidates = sorted(
        ((solution_key, coverage_mask) for coverage_mask, solution_key in best_for_mask.items()),
        key=lambda item: (-item[1].bit_count(), item[0]),
    )

    reduced_candidates: list[tuple[str, int]] = []
    for solution_key, coverage_mask in deduped_candidates:
        is_dominated = False
        for other_solution_key, other_coverage_mask in deduped_candidates:
            if solution_key == other_solution_key:
                continue
            if coverage_mask == other_coverage_mask:
                continue
            if coverage_mask & ~other_coverage_mask:
                continue
            is_dominated = True
            break
        if not is_dominated:
            reduced_candidates.append((solution_key, coverage_mask))

    reduced_candidates.sort(key=lambda item: (-item[1].bit_count(), item[0]))
    return reduced_candidates


def _find_min_cover(
    target_mask: int,
    representative_support_masks: dict[str, int],
    *,
    target_solution_key: str,
) -> tuple[str, ...] | None:
    """別 representative 群で target support を被覆する最小組合せを返す。"""

    candidate_masks = {
        solution_key: support_mask & target_mask
        for solution_key, support_mask in representative_support_masks.items()
        if solution_key != target_solution_key
    }
    candidate_masks = {
        solution_key: coverage_mask
        for solution_key, coverage_mask in candidate_masks.items()
        if coverage_mask != 0
    }
    if not candidate_masks:
        return None

    reduced_candidates = _reduce_cover_candidates(candidate_masks)
    union_mask = 0
    for _solution_key, coverage_mask in reduced_candidates:
        union_mask |= coverage_mask
    if union_mask != target_mask:
        return None

    candidate_keys = [solution_key for solution_key, _coverage_mask in reduced_candidates]
    candidate_coverages = [coverage_mask for _solution_key, coverage_mask in reduced_candidates]
    bit_to_candidate_indexes = {
        bit: tuple(
            index
            for index, coverage_mask in enumerate(candidate_coverages)
            if coverage_mask & bit
        )
        for bit in _iter_bits(target_mask)
    }

    @cache
    def solve(remaining_mask: int) -> tuple[str, ...] | None:
        if remaining_mask == 0:
            return ()

        chosen_bit = min(
            _iter_bits(remaining_mask),
            key=lambda bit: (
                len(bit_to_candidate_indexes[bit]),
                bit,
            ),
        )
        best_cover: tuple[str, ...] | None = None
        candidate_indexes = sorted(
            bit_to_candidate_indexes[chosen_bit],
            key=lambda index: (
                -(candidate_coverages[index] & remaining_mask).bit_count(),
                candidate_keys[index],
            ),
        )
        for index in candidate_indexes:
            next_remaining_mask = remaining_mask & ~candidate_coverages[index]
            suffix_cover = solve(next_remaining_mask)
            if suffix_cover is None:
                continue
            current_cover = tuple(sorted((candidate_keys[index],) + suffix_cover))
            if best_cover is None or (len(current_cover), current_cover) < (len(best_cover), best_cover):
                best_cover = current_cover
        return best_cover

    return solve(target_mask)


def _build_min_cover_records(
    representative_support_masks: dict[str, int],
) -> list[dict[str, object]]:
    """各 representative に対する最小 cover を作る。"""

    min_cover_records: list[dict[str, object]] = []
    for solution_key in sorted(
        representative_support_masks,
        key=lambda item: (
            -representative_support_masks[item].bit_count(),
            item,
        ),
    ):
        target_mask = representative_support_masks[solution_key]
        cover_solution_keys = _find_min_cover(
            target_mask,
            representative_support_masks,
            target_solution_key=solution_key,
        )
        cover_found = cover_solution_keys is not None
        covered_mask = 0
        if cover_solution_keys is not None:
            for cover_solution_key in cover_solution_keys:
                covered_mask |= representative_support_masks[cover_solution_key]

        min_cover_records.append(
            {
                "target_solution_key": solution_key,
                "target_support_size": target_mask.bit_count(),
                "cover_found": cover_found,
                "cover_size": None if cover_solution_keys is None else len(cover_solution_keys),
                "cover_solution_keys": [] if cover_solution_keys is None else list(cover_solution_keys),
                "covered_support_size": covered_mask.bit_count(),
                "uncovered_support_size": (target_mask & ~covered_mask).bit_count(),
                "extra_support_size": (covered_mask & ~target_mask).bit_count(),
            }
        )

    return min_cover_records


def _build_summary_frame(
    *,
    input_row_count: int,
    filtered_row_count: int,
    support_records: list[dict[str, object]],
    equivalence_records: list[dict[str, object]],
    implication_records: list[dict[str, object]],
    min_cover_records: list[dict[str, object]],
) -> pd.DataFrame:
    """containment 解析の概要をまとめる。"""

    rows = [
        {"summary_type": "dataset", "key": "input_row_count", "value": int(input_row_count)},
        {"summary_type": "dataset", "key": "filtered_row_count", "value": int(filtered_row_count)},
        {"summary_type": "dataset", "key": "solution_key_count", "value": int(len(support_records))},
        {
            "summary_type": "dataset",
            "key": "equivalence_class_count",
            "value": int(len({record["representative_solution_key"] for record in equivalence_records})),
        },
        {"summary_type": "dataset", "key": "implication_edge_count", "value": int(len(implication_records))},
        {
            "summary_type": "dataset",
            "key": "cover_found_count",
            "value": int(sum(bool(record["cover_found"]) for record in min_cover_records)),
        },
        {
            "summary_type": "dataset",
            "key": "cover_missing_count",
            "value": int(sum(not bool(record["cover_found"]) for record in min_cover_records)),
        },
    ]
    rows.sort(key=lambda row: (-int(row["value"]), str(row["key"])))
    return pd.DataFrame(rows)


def analyze_solution_containment_frame(
    solutions_frame: pd.DataFrame,
    *,
    min_example_count: int = 1,
) -> NumericDslContainmentAnalysis:
    """`solutions.csv` 相当の DataFrame から包含解析を実行する。"""

    support_records, support_masks, _unit_to_bit = _build_support_records(
        solutions_frame,
        min_example_count=min_example_count,
    )
    equivalence_records, solution_to_representative, representative_to_members = _build_equivalence_classes(
        support_masks
    )

    support_frame = pd.DataFrame(support_records)
    if support_frame.empty:
        support_frame = pd.DataFrame(
            columns=[
                "solution_key",
                "support_size",
                "representative_solution_key",
                "equivalence_class_size",
            ]
        )
    else:
        support_frame["representative_solution_key"] = support_frame["solution_key"].map(solution_to_representative)
        support_frame["equivalence_class_size"] = support_frame["representative_solution_key"].map(
            lambda representative: len(representative_to_members[str(representative)])
        )

    equivalence_classes_frame = pd.DataFrame(equivalence_records)
    if equivalence_classes_frame.empty:
        equivalence_classes_frame = pd.DataFrame(
            columns=[
                "representative_solution_key",
                "solution_key",
                "support_size",
                "equivalence_class_size",
            ]
        )

    representative_support_masks = {
        representative: support_masks[representative]
        for representative in sorted(representative_to_members)
    }
    implication_records = _build_implication_edges(representative_support_masks)
    implication_edges_frame = pd.DataFrame(implication_records)
    if implication_edges_frame.empty:
        implication_edges_frame = pd.DataFrame(
            columns=[
                "subsumed_solution_key",
                "subsuming_solution_key",
                "subsumed_support_size",
                "subsuming_support_size",
                "added_support_size",
            ]
        )

    min_cover_records = _build_min_cover_records(representative_support_masks)
    min_covers_frame = pd.DataFrame(min_cover_records)
    if min_covers_frame.empty:
        min_covers_frame = pd.DataFrame(
            columns=[
                "target_solution_key",
                "target_support_size",
                "cover_found",
                "cover_size",
                "cover_solution_keys",
                "covered_support_size",
                "uncovered_support_size",
                "extra_support_size",
            ]
        )

    filtered_row_count = int(
        solutions_frame.loc[
            solutions_frame["target_operator_example_count"].fillna(0).astype(int) >= int(min_example_count)
        ][["id", "target_operator", "solution_key"]]
        .drop_duplicates()
        .shape[0]
    )
    summary_frame = _build_summary_frame(
        input_row_count=int(len(solutions_frame)),
        filtered_row_count=filtered_row_count,
        support_records=support_records,
        equivalence_records=equivalence_records,
        implication_records=implication_records,
        min_cover_records=min_cover_records,
    )

    return NumericDslContainmentAnalysis(
        support_frame=support_frame,
        equivalence_classes_frame=equivalence_classes_frame,
        implication_edges_frame=implication_edges_frame,
        min_covers_frame=min_covers_frame,
        summary_frame=summary_frame,
    )


__all__ = [
    "NumericDslContainmentAnalysis",
    "analyze_solution_containment_frame",
    "load_solutions_frame",
]
