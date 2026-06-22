from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REQUIRED_RECORD_COLUMNS = (
    "parse_status",
    "subtype",
    "difficulty_bucket",
    "mode_name",
    "example_count",
    "distinct_operator_count",
    "query_operator",
    "query_operator_in_examples",
    "same_operator_example_count",
    "prompt_order_json",
    "assignments_json",
)


@dataclass(frozen=True, slots=True)
class EquationTransformationNumericGenerationPrior:
    """equation_transformation numeric generator 用の固定 prior。"""

    version: str
    source_record_file: str | None
    difficulty_weights: dict[str, int]
    skeleton_profiles_by_difficulty: dict[str, list[dict[str, Any]]]
    mode_weights_by_difficulty: dict[str, dict[str, int]]
    prompt_order_weights_by_difficulty_mode: dict[str, dict[str, dict[str, int]]]
    query_operator_weights_by_difficulty_mode: dict[str, dict[str, dict[str, int]]]
    query_group_weights_by_difficulty_mode_operator: dict[str, dict[str, dict[str, dict[str, int]]]]
    group_weights_by_mode_operator: dict[str, dict[str, dict[str, int]]]
    non_query_group_profile_weights_by_context: dict[str, dict[str, dict[int, dict[str, dict[str, int]]]]]
    rule_weights_by_mode_operator_group: dict[str, dict[str, dict[str, dict[str, int]]]]

    def to_dict(self) -> dict[str, Any]:
        """YAML 保存用の plain dict を返す。"""

        return {
            "version": self.version,
            "source_record_file": self.source_record_file,
            "difficulty_weights": self.difficulty_weights,
            "skeleton_profiles_by_difficulty": self.skeleton_profiles_by_difficulty,
            "mode_weights_by_difficulty": self.mode_weights_by_difficulty,
            "prompt_order_weights_by_difficulty_mode": self.prompt_order_weights_by_difficulty_mode,
            "query_operator_weights_by_difficulty_mode": self.query_operator_weights_by_difficulty_mode,
            "query_group_weights_by_difficulty_mode_operator": self.query_group_weights_by_difficulty_mode_operator,
            "group_weights_by_mode_operator": self.group_weights_by_mode_operator,
            "non_query_group_profile_weights_by_context": self.non_query_group_profile_weights_by_context,
            "rule_weights_by_mode_operator_group": self.rule_weights_by_mode_operator_group,
        }


def build_equation_transformation_numeric_generation_prior(
    record_frame: pd.DataFrame,
    *,
    version: str,
    source_record_file: str | None = None,
) -> EquationTransformationNumericGenerationPrior:
    """prompt-level record から weighted prior を構築する。"""

    _validate_record_frame(record_frame)
    filtered = record_frame[
        (record_frame["parse_status"].astype("string") == "ok")
        & (record_frame["subtype"].astype("string") == "numeric")
    ].copy()

    difficulty_counter: Counter[str] = Counter()
    skeleton_counter: Counter[tuple[str, int, int, bool, int]] = Counter()
    mode_counter: Counter[tuple[str, str]] = Counter()
    prompt_order_counter: Counter[tuple[str, str, str]] = Counter()
    query_operator_counter: Counter[tuple[str, str, str]] = Counter()
    query_group_counter: Counter[tuple[str, str, str, str]] = Counter()
    group_counter: Counter[tuple[str, str, str]] = Counter()
    non_query_group_profile_counter: Counter[tuple[str, str, int, str, str]] = Counter()
    rule_counter: Counter[tuple[str, str, str, str]] = Counter()

    for row in filtered.itertuples(index=False):
        difficulty = str(row.difficulty_bucket)
        mode = str(row.mode_name)
        example_count = _coerce_int(row.example_count)
        distinct_operator_count = _coerce_int(row.distinct_operator_count)
        query_operator = str(row.query_operator)
        query_operator_in_examples = _coerce_bool(row.query_operator_in_examples)
        same_operator_example_count = _coerce_int(row.same_operator_example_count)
        prompt_order = _parse_json_list(row.prompt_order_json)
        assignments = _parse_json_list(row.assignments_json)
        query_assignment = _extract_query_assignment(assignments)
        query_group = str(query_assignment["semantic_group"])
        non_query_groups = sorted(
            str(assignment["semantic_group"])
            for assignment in assignments
            if not _coerce_bool(assignment["is_query_operator"])
        )
        non_query_group_profile = "|".join(non_query_groups)

        difficulty_counter[difficulty] += 1
        skeleton_counter[
            (
                difficulty,
                example_count,
                distinct_operator_count,
                query_operator_in_examples,
                same_operator_example_count,
            )
        ] += 1
        mode_counter[(difficulty, mode)] += 1
        prompt_order_counter[(difficulty, mode, "|".join(prompt_order))] += 1
        query_operator_counter[(difficulty, mode, query_operator)] += 1
        query_group_counter[(difficulty, mode, query_operator, query_group)] += 1
        non_query_group_profile_counter[
            (difficulty, mode, distinct_operator_count, query_group, non_query_group_profile)
        ] += 1

        for assignment in assignments:
            operator = str(assignment["operator"])
            semantic_group = str(assignment["semantic_group"])
            rule_name = str(assignment["rule_name"])
            group_counter[(mode, operator, semantic_group)] += 1
            rule_counter[(mode, operator, semantic_group, rule_name)] += 1

    return EquationTransformationNumericGenerationPrior(
        version=version,
        source_record_file=source_record_file,
        difficulty_weights=_sorted_flat_counter(difficulty_counter),
        skeleton_profiles_by_difficulty=_build_skeleton_profiles(skeleton_counter),
        mode_weights_by_difficulty=_build_nested_counter_dict(mode_counter),
        prompt_order_weights_by_difficulty_mode=_build_nested_counter_dict(prompt_order_counter),
        query_operator_weights_by_difficulty_mode=_build_nested_counter_dict(query_operator_counter),
        query_group_weights_by_difficulty_mode_operator=_build_nested_counter_dict(query_group_counter),
        group_weights_by_mode_operator=_build_nested_counter_dict(group_counter),
        non_query_group_profile_weights_by_context=_build_nested_counter_dict(non_query_group_profile_counter),
        rule_weights_by_mode_operator_group=_build_nested_counter_dict(rule_counter),
    )


def dump_equation_transformation_numeric_generation_prior(
    prior: EquationTransformationNumericGenerationPrior,
    output_path: str | Path,
) -> None:
    """prior を YAML として保存する。"""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            prior.to_dict(),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def load_equation_transformation_numeric_generation_prior(
    path: str | Path,
) -> EquationTransformationNumericGenerationPrior:
    """YAML から prior を読み込む。"""

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("equation_transformation prior YAML の root は mapping である必要があります。")
    return EquationTransformationNumericGenerationPrior(
        version=str(raw["version"]),
        source_record_file=_normalize_optional_string(raw.get("source_record_file")),
        difficulty_weights=_normalize_int_dict(raw["difficulty_weights"]),
        skeleton_profiles_by_difficulty={
            str(key): [
                {
                    "example_count": _coerce_int(profile["example_count"]),
                    "distinct_operator_count": _coerce_int(profile["distinct_operator_count"]),
                    "query_operator_in_examples": _coerce_bool(profile["query_operator_in_examples"]),
                    "same_operator_example_count": _coerce_int(profile["same_operator_example_count"]),
                    "weight": _coerce_int(profile["weight"]),
                }
                for profile in value
            ]
            for key, value in raw["skeleton_profiles_by_difficulty"].items()
        },
        mode_weights_by_difficulty=_normalize_nested_int_dict(raw["mode_weights_by_difficulty"]),
        prompt_order_weights_by_difficulty_mode=_normalize_nested_int_dict(
            raw["prompt_order_weights_by_difficulty_mode"]
        ),
        query_operator_weights_by_difficulty_mode=_normalize_nested_int_dict(
            raw["query_operator_weights_by_difficulty_mode"]
        ),
        query_group_weights_by_difficulty_mode_operator=_normalize_nested_int_dict(
            raw["query_group_weights_by_difficulty_mode_operator"]
        ),
        group_weights_by_mode_operator=_normalize_nested_int_dict(raw["group_weights_by_mode_operator"]),
        non_query_group_profile_weights_by_context=_normalize_nested_int_dict(
            raw["non_query_group_profile_weights_by_context"]
        ),
        rule_weights_by_mode_operator_group=_normalize_nested_int_dict(
            raw["rule_weights_by_mode_operator_group"]
        ),
    )


def _validate_record_frame(record_frame: pd.DataFrame) -> None:
    """builder に必要な columns が揃っているかを検証する。"""

    missing_columns = [column for column in REQUIRED_RECORD_COLUMNS if column not in record_frame.columns]
    if missing_columns:
        raise ValueError(f"equation_transformation prior builder に必要な列が不足しています: {missing_columns}")


def _extract_query_assignment(assignments: list[dict[str, Any]]) -> dict[str, Any]:
    """assignment 群から query operator の assignment を 1 件取り出す。"""

    matches = [assignment for assignment in assignments if _coerce_bool(assignment["is_query_operator"])]
    if len(matches) != 1:
        raise ValueError(f"query assignment は 1 件である必要があります: {matches}")
    return matches[0]


def _parse_json_list(raw_value: object) -> list[Any]:
    """JSON 文字列または list を list として返す。"""

    if isinstance(raw_value, list):
        return raw_value
    loaded = json.loads(str(raw_value))
    if not isinstance(loaded, list):
        raise TypeError(f"list を期待しましたが {type(loaded)!r} でした。")
    return loaded


def _coerce_bool(value: object) -> bool:
    """CSV 由来の bool 値を正規化する。"""

    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0", ""}:
        return False
    raise ValueError(f"bool へ変換できません: {value!r}")


def _coerce_int(value: object) -> int:
    """CSV 由来の int 値を正規化する。"""

    return int(str(value))


def _normalize_optional_string(value: object) -> str | None:
    """空文字を `None` へ正規化する。"""

    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _sorted_flat_counter(counter: Counter[str]) -> dict[str, int]:
    """flat counter を安定順の dict へ変換する。"""

    return {key: counter[key] for key in sorted(counter)}


def _build_skeleton_profiles(
    counter: Counter[tuple[str, int, int, bool, int]],
) -> dict[str, list[dict[str, Any]]]:
    """difficulty ごとの skeleton profile list を作る。"""

    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for (
        difficulty,
        example_count,
        distinct_operator_count,
        query_operator_in_examples,
        same_operator_example_count,
    ), weight in counter.items():
        grouped[difficulty].append(
            {
                "example_count": example_count,
                "distinct_operator_count": distinct_operator_count,
                "query_operator_in_examples": query_operator_in_examples,
                "same_operator_example_count": same_operator_example_count,
                "weight": weight,
            }
        )
    return {
        difficulty: sorted(
            profiles,
            key=lambda profile: (
                -profile["weight"],
                profile["example_count"],
                profile["distinct_operator_count"],
                int(profile["query_operator_in_examples"]),
                profile["same_operator_example_count"],
            ),
        )
        for difficulty, profiles in sorted(grouped.items())
    }


def _build_nested_counter_dict(counter: Counter[tuple[Any, ...]]) -> dict[Any, Any]:
    """tuple key の Counter を nested dict へ変換する。"""

    root: dict[Any, Any] = {}
    for keys, value in sorted(counter.items(), key=lambda item: tuple(str(part) for part in item[0])):
        current = root
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = value
    return root


def _normalize_int_dict(raw_mapping: dict[Any, Any]) -> dict[str, int]:
    """flat int dict を正規化する。"""

    return {str(key): int(value) for key, value in raw_mapping.items()}


def _normalize_nested_int_dict(raw_value: Any) -> Any:
    """nested int dict を再帰的に正規化する。"""

    if isinstance(raw_value, dict):
        normalized: dict[Any, Any] = {}
        for key, value in raw_value.items():
            normalized_key: Any = key
            if isinstance(key, str) and key.isdigit():
                normalized_key = int(key)
            normalized[normalized_key] = _normalize_nested_int_dict(value)
        return normalized
    return int(raw_value)
