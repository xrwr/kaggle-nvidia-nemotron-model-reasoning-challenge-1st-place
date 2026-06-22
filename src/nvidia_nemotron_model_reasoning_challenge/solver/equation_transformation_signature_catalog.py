from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    FORMAT_SPEC_BY_NAME,
    OPERATION_SPEC_BY_NAME,
    PARSE_SPEC_BY_NAME,
    RULE_SPECS,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_dsl import (
    parse_numeric_expression,
)

CATALOG_OPERATOR = "-"
JOIN_RULE_NAMES = frozenset({"join", "join_swap"})


@dataclass(frozen=True)
class SignatureCandidateRow:
    """1 concrete 入力から得た signature candidate 行。"""

    rule_name: str
    target_len: int
    left: str
    right: str
    target: str
    digits: str
    signature: str
    state: str


@dataclass(frozen=True)
class SignatureCatalogEntry:
    """rule, target_len, signature ごとの候補行集合。"""

    rule_name: str
    target_len: int
    signature: str
    n_rows: int
    rows: tuple[str, ...]
    states: tuple[str, ...]


@dataclass(frozen=True)
class SignatureCatalogArtifacts:
    """signature catalog 生成 artifact の path 群。"""

    summary_path: Path
    rows_path: Path | None
    metadata_path: Path


def numeric24_non_join_rule_names() -> tuple[str, ...]:
    """24-rule から join/join_swap を除いた 22-rule 名を返す。"""

    return tuple(rule.name for rule in RULE_SPECS if rule.name not in JOIN_RULE_NAMES)


def canonical_digit_signature(digits: str) -> str:
    """digit 列と sign marker を初出順 A,B,C,... の equality pattern に変換する。"""

    if any(not (char.isdigit() or char == "-") for char in digits):
        raise ValueError(f"digit または '-' だけを受け取ります: {digits!r}")
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    label_by_digit: dict[str, str] = {}
    parts: list[str] = []
    for digit in digits:
        if digit == "-":
            parts.append("-")
            continue
        label = label_by_digit.get(digit)
        if label is None:
            index = len(label_by_digit)
            label = labels[index] if index < len(labels) else f"N{index}"
            label_by_digit[digit] = label
        parts.append(label)
    return "".join(parts)


def state_for_signature(signature: str, digits: str) -> str:
    """signature の初出文字順に対応する digit state を返す。"""

    seen: set[str] = set()
    state_digits: list[str] = []
    for label, digit in zip(signature, digits, strict=True):
        if label == "-":
            continue
        if label in seen:
            continue
        seen.add(label)
        state_digits.append(digit)
    return "".join(state_digits)


def candidate_row_for_rule(rule_name: str, *, left: str, right: str) -> SignatureCandidateRow | None:
    """22-rule の concrete 入力から、render 結果そのままの candidate 行を作る。"""

    if len(left) != 2 or len(right) != 2 or not left.isdigit() or not right.isdigit():
        raise ValueError(f"left/right は 2 桁数字列である必要があります: {left!r}, {right!r}")
    rule_spec = next((rule for rule in RULE_SPECS if rule.name == rule_name), None)
    if rule_spec is None or rule_spec.name in JOIN_RULE_NAMES:
        raise ValueError(f"未対応の 22-rule 名です: {rule_name}")

    expression = f"{left}{CATALOG_OPERATOR}{right}"
    parsed = parse_numeric_expression(expression)
    parse_spec = PARSE_SPEC_BY_NAME[rule_spec.parse_name]
    operation_spec = OPERATION_SPEC_BY_NAME[rule_spec.operation_name]
    format_spec = FORMAT_SPEC_BY_NAME[rule_spec.format_name]
    operands = parse_spec.apply(parsed)
    operation_value = operation_spec.apply(operands)
    if operation_value is None:
        return None
    rendered = format_spec.render(operation_value, parsed.operator)
    if rendered is None:
        return None
    rendered_digits = "".join(char for char in rendered if char.isdigit())
    if not rendered_digits:
        return None

    target = rendered
    digits = f"{left}{right}{target}"
    signature = canonical_digit_signature(digits)
    return SignatureCandidateRow(
        rule_name=rule_name,
        target_len=len(target),
        left=left,
        right=right,
        target=target,
        digits=digits,
        signature=signature,
        state=state_for_signature(signature, digits),
    )


def build_signature_catalog(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> tuple[SignatureCatalogEntry, ...]:
    """22-rule ごとの signature candidate catalog を作る。"""

    effective_rule_names = rule_names or numeric24_non_join_rule_names()
    grouped_rows: dict[tuple[str, str], list[SignatureCandidateRow]] = defaultdict(list)
    for rule_name in effective_rule_names:
        for left_value in range(100):
            left = f"{left_value:02d}"
            for right_value in range(100):
                right = f"{right_value:02d}"
                row = candidate_row_for_rule(rule_name, left=left, right=right)
                if row is None:
                    continue
                grouped_rows[(rule_name, row.signature)].append(row)

    entries: list[SignatureCatalogEntry] = []
    for rule_name, signature in sorted(grouped_rows):
        rows = sorted(grouped_rows[(rule_name, signature)], key=lambda row: row.digits)
        entries.append(
            SignatureCatalogEntry(
                rule_name=rule_name,
                target_len=rows[0].target_len,
                signature=signature,
                n_rows=len(rows),
                rows=tuple(row.digits for row in rows),
                states=tuple(row.state for row in rows),
            )
        )
    return tuple(entries)


@lru_cache(maxsize=16)
def build_signature_candidate_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[str, tuple[SignatureCandidateRow, ...]]:
    """signature だけから rule 付き candidate 行を引く index を返す。"""

    effective_rule_names = rule_names or numeric24_non_join_rule_names()
    grouped_rows: dict[str, list[SignatureCandidateRow]] = defaultdict(list)
    for rule_name in effective_rule_names:
        for left_value in range(100):
            left = f"{left_value:02d}"
            for right_value in range(100):
                right = f"{right_value:02d}"
                row = candidate_row_for_rule(rule_name, left=left, right=right)
                if row is None:
                    continue
                grouped_rows[row.signature].append(row)

    rule_order = {rule_name: index for index, rule_name in enumerate(effective_rule_names)}
    index = {
        signature: tuple(
            sorted(
                rows,
                key=lambda row: (rule_order[row.rule_name], row.digits),
            )
        )
        for signature, rows in grouped_rows.items()
    }
    return MappingProxyType(index)


@lru_cache(maxsize=16)
def build_signature_row_count_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[tuple[str, str], int]:
    """(rule_name, signature) から候補行数を引く軽量 index を返す。"""

    catalog = build_signature_catalog(rule_names=rule_names)
    index = {(entry.rule_name, entry.signature): entry.n_rows for entry in catalog}
    return MappingProxyType(index)


@lru_cache(maxsize=16)
def build_signature_row_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[tuple[str, str], tuple[str, ...]]:
    """(rule_name, signature) から候補 row digit 列を引く index を返す。"""

    catalog = build_signature_catalog(rule_names=rule_names)
    index = {(entry.rule_name, entry.signature): entry.rows for entry in catalog}
    return MappingProxyType(index)


def build_signature_catalog_artifacts(
    output_dir: Path,
    *,
    rule_names: tuple[str, ...] | None = None,
    include_rows: bool = False,
) -> SignatureCatalogArtifacts:
    """signature catalog の summary/rows/metadata を保存する。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_signature_catalog(rule_names=rule_names)
    summary_path = output_dir / "summary.csv"
    rows_path = output_dir / "rows.jsonl" if include_rows else None
    metadata_path = output_dir / "metadata.json"

    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("rule_name", "target_len", "signature", "n_rows"))
        writer.writeheader()
        for entry in catalog:
            writer.writerow(
                {
                    "rule_name": entry.rule_name,
                    "target_len": entry.target_len,
                    "signature": entry.signature,
                    "n_rows": entry.n_rows,
                }
            )

    if rows_path is not None:
        with rows_path.open("w", encoding="utf-8") as file:
            for entry in catalog:
                record = {
                    "rule_name": entry.rule_name,
                    "target_len": entry.target_len,
                    "signature": entry.signature,
                    "n_rows": entry.n_rows,
                    "rows": list(entry.rows),
                    "states": list(entry.states),
                }
                file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    metadata = {
        "rule_names": list(rule_names or numeric24_non_join_rule_names()),
        "rule_count": len(rule_names or numeric24_non_join_rule_names()),
        "entry_count": len(catalog),
        "summary_path": str(summary_path),
        "rows_path": str(rows_path) if rows_path is not None else None,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return SignatureCatalogArtifacts(summary_path=summary_path, rows_path=rows_path, metadata_path=metadata_path)
