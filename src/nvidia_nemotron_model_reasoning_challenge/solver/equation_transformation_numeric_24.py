from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_dsl import (
    FORMAT_SPECS,
    OPERATION_SPECS,
    PARSE_SPECS,
    evaluate_numeric_dsl_combo,
    is_equation_transformation_numeric_prompt,
    parse_numeric_expression,
)

QUERY_PREFIX = "Now, determine the result for:"
NUMERIC_EXPRESSION_PATTERN = re.compile(r"^\d{2}[^\d]\d{2}$")
REPO_ROOT = Path(__file__).resolve().parents[3]
NUMERIC24_PRIORITY_CONFIG_DIR = REPO_ROOT / "configs/generate/equation_transformation_numeric24_priority"
NUMERIC24_PRIORITY_PROFILE_ENV_VAR = "NEMOTRON_NUMERIC24_PRIORITY_PROFILE"
DEFAULT_NUMERIC24_PRIORITY_PROFILE = "default"
HILLCLIMB_NUMERIC24_PRIORITY_PROFILE = "hillclimb_train_v001"
JOIN_LAST_NUMERIC24_PRIORITY_PROFILE = "join_last"
DEFAULT_NUMERIC24_PRIORITY_CONFIG_PATH = NUMERIC24_PRIORITY_CONFIG_DIR / "default.yaml"
HILLCLIMB_NUMERIC24_PRIORITY_CONFIG_PATH = NUMERIC24_PRIORITY_CONFIG_DIR / "hillclimb_train_v001.yaml"
JOIN_LAST_NUMERIC24_PRIORITY_CONFIG_PATH = NUMERIC24_PRIORITY_CONFIG_DIR / "join_last.yaml"
NUMERIC24_PRIORITY_CONFIG_PATH_BY_PROFILE = {
    DEFAULT_NUMERIC24_PRIORITY_PROFILE: DEFAULT_NUMERIC24_PRIORITY_CONFIG_PATH,
    HILLCLIMB_NUMERIC24_PRIORITY_PROFILE: HILLCLIMB_NUMERIC24_PRIORITY_CONFIG_PATH,
    JOIN_LAST_NUMERIC24_PRIORITY_PROFILE: JOIN_LAST_NUMERIC24_PRIORITY_CONFIG_PATH,
}


@dataclass(frozen=True)
class Numeric24RuleSpec:
    """24-rule solver の primitive 1 個分を表す。"""

    name: str
    legacy_solution_key: str
    support_size: int

    @property
    def parse_name(self) -> str:
        return self.legacy_solution_key.split("|", 2)[0]

    @property
    def operation_name(self) -> str:
        return self.legacy_solution_key.split("|", 2)[1]

    @property
    def format_name(self) -> str:
        return self.legacy_solution_key.split("|", 2)[2]


@dataclass(frozen=True)
class Numeric24RuleMatch:
    """prompt に整合した 24-rule の 1 件を表す。"""

    rule_name: str
    legacy_solution_key: str
    query_output: str
    support_size: int
    priority_rank: int


@dataclass(frozen=True)
class Numeric24OperatorCandidate:
    """演算子 1 個に対する compatible candidate 1 件を表す。"""

    target_operator: str
    expressions: tuple[str, ...]
    outputs: tuple[str, ...]
    rule_name: str
    legacy_solution_key: str
    family: str
    semantic_group: str
    support_size: int
    priority_rank: int
    prior_offset: int
    adjusted_priority: int
    target_operator_example_count: int
    query_expression: str | None
    query_output: str | None

    @property
    def raw_priority(self) -> int:
        """canonical rule の生 priority rank を返す。"""

        return self.priority_rank


@dataclass(frozen=True)
class Numeric24RepresentativeGroup:
    """semantic group ごとの代表 rule を表す。"""

    semantic_group: str
    representative_candidate: Numeric24OperatorCandidate

    @property
    def representative_rule_name(self) -> str:
        """代表 rule 名を返す。"""

        return self.representative_candidate.rule_name

    @property
    def raw_priority(self) -> int:
        """代表 rule の raw priority を返す。"""

        return self.representative_candidate.raw_priority

    @property
    def prior_offset(self) -> int:
        """代表 rule の prior offset を返す。"""

        return self.representative_candidate.prior_offset

    @property
    def adjusted_priority(self) -> int:
        """代表 rule の adjusted priority を返す。"""

        return self.representative_candidate.adjusted_priority


@dataclass(frozen=True)
class Numeric24ResolvedSection:
    """compatible rule が 1 件に確定した operator を表す。"""

    operator: str
    selected_candidate: Numeric24OperatorCandidate


@dataclass(frozen=True)
class Numeric24UnresolvedSection:
    """compatible rule が複数残った operator を表す。"""

    operator: str
    compatible_candidates: tuple[Numeric24OperatorCandidate, ...]
    group_representatives: tuple[Numeric24RepresentativeGroup, ...]


@dataclass(frozen=True)
class Numeric24ModeGroupOption:
    """mode ごとの unresolved operator 選択肢を表す。"""

    operator: str
    groups: tuple[Numeric24RepresentativeGroup, ...]


@dataclass(frozen=True)
class Numeric24ModeAssignment:
    """mode 内の 1 つの valid unresolved group assignment を表す。"""

    assignment_label: str
    full_assignment: Numeric24GlobalAssignment
    unresolved_adjusted_priority_sum: int
    full_raw_total_priority_rank: int
    full_prompt_order_rank_vector: tuple[int, ...]
    full_rule_name_vector: tuple[str, ...]

    @property
    def assignment_text(self) -> str:
        """full assignment を trace 用の 1 行へ整形する。"""

        return _format_assignment_text(self.full_assignment, prompt_order=self.full_assignment.prompt_order)


@dataclass(frozen=True)
class Numeric24ModeWinner:
    """mode ごとの最良 assignment を表す。"""

    mode_name: str
    mode_text: str
    full_assignment: Numeric24GlobalAssignment
    assignment_text: str
    winner_unresolved_adjusted_priority_sum: int
    winner_full_raw_total_priority_rank: int
    winner_full_prompt_order_rank_vector: tuple[int, ...]
    winner_full_rule_name_vector: tuple[str, ...]


@dataclass(frozen=True)
class Numeric24ModeCandidate:
    """resolved / unresolved phase を踏まえた mode ごとの検討結果を表す。"""

    mode_name: str
    mode_text: str
    is_feasible: bool
    rejection_reason_lines: tuple[str, ...]
    resolved_summary_lines: tuple[str, ...]
    resolved_used_non_join_groups: tuple[str, ...]
    unresolved_group_options: tuple[Numeric24ModeGroupOption, ...]
    valid_group_assignments: tuple[Numeric24ModeAssignment, ...]
    winner: Numeric24ModeWinner | None

    @property
    def winner_assignment_text(self) -> str | None:
        """mode winner の assignment text を返す。"""

        if self.winner is None:
            return None
        return self.winner.assignment_text

    @property
    def winner_unresolved_adjusted_priority_sum(self) -> int | None:
        """mode winner の unresolved adjusted priority sum を返す。"""

        if self.winner is None:
            return None
        return self.winner.winner_unresolved_adjusted_priority_sum

    @property
    def winner_full_raw_total_priority_rank(self) -> int | None:
        """mode winner の full raw total priority rank を返す。"""

        if self.winner is None:
            return None
        return self.winner.winner_full_raw_total_priority_rank

    @property
    def winner_full_prompt_order_rank_vector(self) -> tuple[int, ...] | None:
        """mode winner の full prompt-order rank vector を返す。"""

        if self.winner is None:
            return None
        return self.winner.winner_full_prompt_order_rank_vector

    @property
    def winner_full_rule_name_vector(self) -> tuple[str, ...] | None:
        """mode winner の full rule-name vector を返す。"""

        if self.winner is None:
            return None
        return self.winner.winner_full_rule_name_vector


@dataclass(frozen=True)
class Numeric24GlobalAssignment:
    """prompt 全体の 1 個の valid assignment を表す。"""

    prompt_order: tuple[str, ...]
    selected_candidates: tuple[Numeric24OperatorCandidate, ...]
    mode_name: str | None
    total_priority_rank: int
    rank_vector: tuple[int, ...]
    rule_name_vector: tuple[str, ...]

    @property
    def candidates_by_operator(self) -> dict[str, Numeric24OperatorCandidate]:
        """演算子ごとの選択結果を返す。"""

        return dict(zip(self.prompt_order, self.selected_candidates, strict=True))


@dataclass(frozen=True)
class Numeric24PromptAnalysis:
    """prompt 1 件ぶんの 24-rule 解析結果を保持する。"""

    prompt: str
    answer: str | None
    query_expression: str
    query_operator: str
    same_operator_example_count: int
    same_operator_example_expressions: tuple[str, ...]
    matches: tuple[Numeric24RuleMatch, ...]


@dataclass(frozen=True)
class Numeric24PromptResolution:
    """prompt 全体の global assignment 結果を保持する。"""

    prompt: str
    query_expression: str
    query_operator: str
    query_operator_in_examples: bool
    prompt_order: tuple[str, ...]
    operator_candidates: dict[str, tuple[Numeric24OperatorCandidate, ...]]
    resolved_sections: tuple[Numeric24ResolvedSection, ...]
    unresolved_sections: tuple[Numeric24UnresolvedSection, ...]
    mode_candidates: tuple[Numeric24ModeCandidate, ...]
    mode_winners: tuple[Numeric24ModeWinner, ...]
    selected_mode_winner: Numeric24ModeWinner
    provisional_query_candidate: Numeric24OperatorCandidate
    final_query_candidates: tuple[Numeric24OperatorCandidate, ...]
    valid_assignments: tuple[Numeric24GlobalAssignment, ...]
    selected_assignment: Numeric24GlobalAssignment
    mode_name: str | None
    selected_query_candidate: Numeric24OperatorCandidate


@dataclass(frozen=True)
class Numeric24SolveResult:
    """24-rule solver が選んだ query 解を表す。"""

    rule_name: str
    legacy_solution_key: str
    query_output: str
    support_size: int
    priority_rank: int
    mode_name: str | None
    provisional_rule_name: str | None


@dataclass(frozen=True)
class Numeric24DatasetAnalysis:
    """dataset 全体の 24-rule 被覆結果をまとめる。"""

    results_frame: pd.DataFrame
    solutions_frame: pd.DataFrame
    uncovered_frame: pd.DataFrame


@dataclass(frozen=True)
class Numeric24PriorityConfig:
    """numeric24 solver の priority 設定を表す。"""

    rule_order: tuple[str, ...]
    operator_prior_offsets: dict[str, dict[str, int]]


RULE_SPECS = (
    Numeric24RuleSpec(name="sub", legacy_solution_key="AB_CD|sub_lr|raw", support_size=161),
    Numeric24RuleSpec(name="absdiff", legacy_solution_key="AB_CD|abs_sub|raw", support_size=144),
    Numeric24RuleSpec(
        name="absdiff_prefix",
        legacy_solution_key="AB_CD|abs_sub|sign_prefix_raw",
        support_size=99,
    ),
    Numeric24RuleSpec(name="join", legacy_solution_key="AB_CD|concat_lr|raw", support_size=115),
    Numeric24RuleSpec(name="join_swap", legacy_solution_key="AB_CD|concat_rl|raw", support_size=128),
    Numeric24RuleSpec(name="add", legacy_solution_key="AB_CD|add|raw", support_size=79),
    Numeric24RuleSpec(name="add_p1", legacy_solution_key="AB_CD|add_p1|raw", support_size=56),
    Numeric24RuleSpec(name="add_m1", legacy_solution_key="AB_CD|add_m1|raw", support_size=47),
    Numeric24RuleSpec(name="mul", legacy_solution_key="AB_CD|mul|raw", support_size=76),
    Numeric24RuleSpec(name="mul_p1", legacy_solution_key="AB_CD|mul_p1|raw", support_size=48),
    Numeric24RuleSpec(name="mul_m1", legacy_solution_key="AB_CD|mul_m1|raw", support_size=48),
    Numeric24RuleSpec(
        name="maxmodmin",
        legacy_solution_key="AB_CD|max_mod_min|raw",
        support_size=93,
    ),
    Numeric24RuleSpec(name="flip_add", legacy_solution_key="BA_DC|add|rev", support_size=219),
    Numeric24RuleSpec(name="flip_add_p1", legacy_solution_key="BA_DC|add_p1|rev", support_size=65),
    Numeric24RuleSpec(name="flip_add_m1", legacy_solution_key="BA_DC|add_m1|rev", support_size=52),
    Numeric24RuleSpec(name="flip_mul", legacy_solution_key="BA_DC|mul|rev", support_size=189),
    Numeric24RuleSpec(name="flip_mul_p1", legacy_solution_key="BA_DC|mul_p1|rev", support_size=77),
    Numeric24RuleSpec(name="flip_mul_m1", legacy_solution_key="BA_DC|mul_m1|rev", support_size=69),
    Numeric24RuleSpec(name="flip_absdiff", legacy_solution_key="BA_DC|abs_sub|rev", support_size=180),
    Numeric24RuleSpec(
        name="flip_maxmodmin",
        legacy_solution_key="BA_DC|max_mod_min|rev",
        support_size=123,
    ),
    Numeric24RuleSpec(
        name="flip_sub_prefix",
        legacy_solution_key="BA_DC|sub_lr|sign_prefix_rev",
        support_size=243,
    ),
    Numeric24RuleSpec(
        name="flip_sub_suffix",
        legacy_solution_key="BA_DC|sub_rl|rev_or_neg_suffix",
        support_size=93,
    ),
    Numeric24RuleSpec(
        name="flip_absdiff_prefix",
        legacy_solution_key="BA_DC|abs_sub|always_prefix_rev",
        support_size=129,
    ),
    Numeric24RuleSpec(
        name="flip_absdiff_suffix",
        legacy_solution_key="BA_DC|abs_sub|always_suffix_rev",
        support_size=31,
    ),
)

RULE_SPEC_BY_NAME = {rule_spec.name: rule_spec for rule_spec in RULE_SPECS}
PARSE_SPEC_BY_NAME = {parse_spec.name: parse_spec for parse_spec in PARSE_SPECS}
OPERATION_SPEC_BY_NAME = {operation_spec.name: operation_spec for operation_spec in OPERATION_SPECS}
FORMAT_SPEC_BY_NAME = {format_spec.name: format_spec for format_spec in FORMAT_SPECS}


def _normalize_numeric24_rule_order(raw: object, config_path: Path) -> tuple[str, ...]:
    """priority config の rule_order を検証しつつ正規化する。"""

    expected_rule_names = {rule_spec.name for rule_spec in RULE_SPECS}
    raw_rule_order = raw.get("rule_order")
    if not isinstance(raw_rule_order, list) or not all(isinstance(item, str) for item in raw_rule_order):
        raise ValueError(f"rule_order は rule 名の配列である必要があります: {config_path}")
    normalized_rule_order = tuple(raw_rule_order)
    if len(normalized_rule_order) != len(expected_rule_names):
        raise ValueError(f"rule_order の長さが 24-rule と一致しません: {config_path}")
    if len(set(normalized_rule_order)) != len(normalized_rule_order):
        raise ValueError(f"rule_order に重複があります: {config_path}")
    if set(normalized_rule_order) != expected_rule_names:
        raise ValueError(f"rule_order が 24-rule 全体と一致しません: {config_path}")
    return normalized_rule_order


def _normalize_numeric24_operator_prior_offsets(
    raw: object,
    config_path: Path,
) -> dict[str, dict[str, int]]:
    """priority config の operator prior offset を検証しつつ正規化する。"""

    expected_rule_names = {rule_spec.name for rule_spec in RULE_SPECS}
    raw_operator_prior_offsets = raw.get("operator_prior_offsets", {})
    if not isinstance(raw_operator_prior_offsets, dict):
        raise ValueError(f"operator_prior_offsets は mapping である必要があります: {config_path}")
    normalized_operator_prior_offsets: dict[str, dict[str, int]] = {}
    for operator, offsets in raw_operator_prior_offsets.items():
        if not isinstance(operator, str) or not isinstance(offsets, dict):
            raise ValueError(
                f"operator_prior_offsets は operator -> rule -> int の mapping である必要があります: {config_path}"
            )
        normalized_offsets: dict[str, int] = {}
        for rule_name, offset in offsets.items():
            if not isinstance(rule_name, str) or rule_name not in expected_rule_names:
                raise ValueError(f"未知の rule 名があります: {config_path}: {rule_name!r}")
            if not isinstance(offset, int):
                raise ValueError(f"prior offset は int である必要があります: {config_path}: {rule_name!r}")
            normalized_offsets[rule_name] = offset
        normalized_operator_prior_offsets[operator] = normalized_offsets
    return normalized_operator_prior_offsets


def load_numeric24_priority_config(path: str | Path) -> Numeric24PriorityConfig:
    """priority 設定 YAML を読み、numeric24 用設定へ正規化する。"""

    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"priority config は mapping である必要があります: {config_path}")

    return Numeric24PriorityConfig(
        rule_order=_normalize_numeric24_rule_order(raw=raw, config_path=config_path),
        operator_prior_offsets=_normalize_numeric24_operator_prior_offsets(
            raw=raw,
            config_path=config_path,
        ),
    )


def _build_rule_specs_by_priority(rule_order: tuple[str, ...]) -> tuple[Numeric24RuleSpec, ...]:
    """rule 名の順序から priority 順の rule spec 列を作る。"""

    return tuple(RULE_SPEC_BY_NAME[rule_name] for rule_name in rule_order)


def resolve_numeric24_priority_config_path(profile_name: str) -> Path:
    """profile 名から対応する priority config path を返す。"""

    normalized_profile_name = str(profile_name).strip()
    config_path = NUMERIC24_PRIORITY_CONFIG_PATH_BY_PROFILE.get(normalized_profile_name)
    if config_path is None:
        raise ValueError(f"未知の numeric24 priority profile です: {profile_name}")
    return config_path


def configure_numeric24_priority_profile(profile_name: str | None) -> Numeric24PriorityConfig:
    """numeric24 solver の priority profile を切り替える。"""

    effective_profile_name = str(profile_name or DEFAULT_NUMERIC24_PRIORITY_PROFILE).strip()
    config_path = resolve_numeric24_priority_config_path(effective_profile_name)
    config = load_numeric24_priority_config(config_path)

    global NUMERIC24_PRIORITY_CONFIG_PROFILE
    global NUMERIC24_PRIORITY_CONFIG
    global RULE_SPECS_BY_PRIORITY
    global RULE_PRIORITY_BY_NAME

    NUMERIC24_PRIORITY_CONFIG_PROFILE = effective_profile_name
    NUMERIC24_PRIORITY_CONFIG = config
    RULE_SPECS_BY_PRIORITY = _build_rule_specs_by_priority(config.rule_order)
    RULE_PRIORITY_BY_NAME = {
        rule_spec.name: priority_rank
        for priority_rank, rule_spec in enumerate(RULE_SPECS_BY_PRIORITY, start=1)
    }
    os.environ[NUMERIC24_PRIORITY_PROFILE_ENV_VAR] = effective_profile_name
    return config


NUMERIC24_PRIORITY_CONFIG_PROFILE = DEFAULT_NUMERIC24_PRIORITY_PROFILE
NUMERIC24_PRIORITY_CONFIG = load_numeric24_priority_config(DEFAULT_NUMERIC24_PRIORITY_CONFIG_PATH)
RULE_SPECS_BY_PRIORITY = _build_rule_specs_by_priority(NUMERIC24_PRIORITY_CONFIG.rule_order)
RULE_PRIORITY_BY_NAME = {
    rule_spec.name: priority_rank
    for priority_rank, rule_spec in enumerate(RULE_SPECS_BY_PRIORITY, start=1)
}
configure_numeric24_priority_profile(
    os.environ.get(NUMERIC24_PRIORITY_PROFILE_ENV_VAR, DEFAULT_NUMERIC24_PRIORITY_PROFILE)
)
SEMANTIC_GROUP_ORDER = (
    "sub_or_mod_like",
    "add_like",
    "mul_like",
    "join_like",
)
VISIBLE_RULE_NAMES = {
    "sub": "subtraction",
    "absdiff": "absolute difference",
    "absdiff_prefix": "absolute difference+prefix",
    "join": "concatenation",
    "join_swap": "reverse concatenation",
    "add": "addition",
    "add_p1": "add+1",
    "add_m1": "add-1",
    "mul": "multiplication",
    "mul_p1": "multiply+1",
    "mul_m1": "multiply-1",
    "maxmodmin": "max mod min",
    "flip_add": "reversed addition",
    "flip_add_p1": "reversed add+1",
    "flip_add_m1": "reversed add-1",
    "flip_mul": "reversed multiplication",
    "flip_mul_p1": "reversed multiply+1",
    "flip_mul_m1": "reversed multiply-1",
    "flip_absdiff": "reversed absolute difference",
    "flip_maxmodmin": "reversed max mod min",
    "flip_sub_prefix": "reversed subtraction",
    "flip_sub_suffix": "reversed reverse subtraction",
    "flip_absdiff_prefix": "reversed absolute difference+prefix",
    "flip_absdiff_suffix": "reversed absolute difference+suffix",
}


def _parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    """prompt から例題と query を抜き出す。"""

    examples: list[tuple[str, str]] = []
    query: str | None = None
    for line in prompt.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(QUERY_PREFIX):
            query = stripped.removeprefix(QUERY_PREFIX).strip()
            continue
        if " = " not in stripped:
            continue
        expression, output = stripped.split(" = ", 1)
        examples.append((expression.strip(), output.strip()))
    if not examples or query is None:
        return None
    return examples, query


def _ordered_prompt_operators(
    examples: list[tuple[str, str]],
    query_operator: str,
) -> list[str]:
    """prompt 内に現れる operator を出現順で返す。"""

    operators: list[str] = []
    for expression, _output in examples:
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is None:
            continue
        operator = expression[2]
        if operator not in operators:
            operators.append(operator)
    if query_operator not in operators:
        operators.append(query_operator)
    return operators


def _rule_family(rule_name: str) -> str:
    """rule 名から family を返す。"""

    if rule_name in {"join", "join_swap"}:
        return "join"
    if rule_name.startswith("flip_"):
        return "flip"
    return "normal"


def _semantic_group(rule_name: str) -> str:
    """rule 名から上位 semantic group を返す。"""

    if rule_name in {"join", "join_swap"}:
        return "join_like"
    if "add" in rule_name:
        return "add_like"
    if "mul" in rule_name:
        return "mul_like"
    return "sub_or_mod_like"


def _mode_text(mode_name: str) -> str:
    """mode 名を template 用テキストへ変換する。"""

    return f"{mode_name} + join"


def _visible_rule_name(rule_name: str) -> str:
    """internal rule 名を visible trace 用ラベルへ変換する。"""

    return VISIBLE_RULE_NAMES.get(rule_name, rule_name)


def _visible_family_name(family_name: str) -> str:
    """family 名を visible trace 用ラベルへ変換する。"""

    if family_name == "flip":
        return "reversed"
    return family_name


def _visible_mode_text(mode_name: str) -> str:
    """mode 名を visible trace 用テキストへ変換する。"""

    return f"{_visible_family_name(mode_name)} + join"


def _format_visible_group_set(groups: tuple[str, ...] | list[str]) -> str:
    """non-join group 集合を trace 用の `{...}` 文字列へ整形する。"""

    return "{" + ", ".join(groups) + "}"


def _format_priority_list(values: tuple[int, ...] | list[int]) -> str:
    """priority 値列を `1, 3` の形へ整形する。"""

    return ", ".join(str(value) for value in values)


def _format_priority_sum_expression(values: tuple[int, ...] | list[int]) -> str:
    """priority 値列を `1 + 3 = 4` の形へ整形する。"""

    parts = [str(value) for value in values]
    return f"{' + '.join(parts)} = {sum(values)}"


def _format_rule_name_vector(rule_names: tuple[str, ...] | list[str]) -> str:
    """rule 名列を visible trace 用 tuple 文字列へ整形する。"""

    visible_names = tuple(_visible_rule_name(rule_name) for rule_name in rule_names)
    return repr(visible_names)


def _prior_offset(target_operator: str, rule_name: str) -> int:
    """operator 記号に対する rule prior offset を返す。"""

    return NUMERIC24_PRIORITY_CONFIG.operator_prior_offsets.get(target_operator, {}).get(rule_name, 0)


def _representative_sort_key(candidate: Numeric24OperatorCandidate) -> tuple[object, ...]:
    """representative 選択用 key を返す。"""

    return (
        candidate.adjusted_priority,
        candidate.priority_rank,
        candidate.rule_name,
    )


def _mode_assignment_sort_key(assignment: Numeric24ModeAssignment) -> tuple[object, ...]:
    """mode 内 assignment 比較用 key を返す。"""

    return (
        assignment.unresolved_adjusted_priority_sum,
        assignment.full_raw_total_priority_rank,
        assignment.full_prompt_order_rank_vector,
        assignment.full_rule_name_vector,
    )


def _mode_winner_sort_key(winner: Numeric24ModeWinner) -> tuple[object, ...]:
    """mode winner 比較用 key を返す。"""

    return (
        winner.winner_unresolved_adjusted_priority_sum,
        winner.winner_full_raw_total_priority_rank,
        winner.winner_full_prompt_order_rank_vector,
        winner.winner_full_rule_name_vector,
    )


def _is_candidate_mode_compatible(
    candidate: Numeric24OperatorCandidate,
    mode_name: str,
) -> bool:
    """candidate が mode に整合するかを返す。"""

    if candidate.family == "join":
        return True
    return candidate.family == mode_name


def _build_group_representatives(
    candidates: tuple[Numeric24OperatorCandidate, ...],
) -> tuple[Numeric24RepresentativeGroup, ...]:
    """candidate 群から semantic group ごとの代表 rule を作る。"""

    best_by_group: dict[str, Numeric24OperatorCandidate] = {}
    for candidate in candidates:
        current = best_by_group.get(candidate.semantic_group)
        if current is None or _representative_sort_key(candidate) < _representative_sort_key(current):
            best_by_group[candidate.semantic_group] = candidate
    return tuple(
        Numeric24RepresentativeGroup(
            semantic_group=semantic_group,
            representative_candidate=best_by_group[semantic_group],
        )
        for semantic_group in SEMANTIC_GROUP_ORDER
        if semantic_group in best_by_group
    )


def _build_global_assignment(
    *,
    prompt_order: tuple[str, ...],
    selected_by_operator: dict[str, Numeric24OperatorCandidate],
    mode_name: str | None,
) -> Numeric24GlobalAssignment:
    """選択済み candidate 群から assignment record を作る。"""

    selected_candidates = tuple(selected_by_operator[operator] for operator in prompt_order)
    rank_vector = tuple(candidate.priority_rank for candidate in selected_candidates)
    rule_name_vector = tuple(candidate.rule_name for candidate in selected_candidates)
    return Numeric24GlobalAssignment(
        prompt_order=prompt_order,
        selected_candidates=selected_candidates,
        mode_name=mode_name,
        total_priority_rank=sum(rank_vector),
        rank_vector=rank_vector,
        rule_name_vector=rule_name_vector,
    )


def _build_resolved_summary_line(section: Numeric24ResolvedSection) -> str:
    """resolved operator の簡潔な summary 行を返す。"""

    candidate = section.selected_candidate
    return (
        f"{section.operator}->{candidate.rule_name} "
        f"[{candidate.raw_priority}] ({candidate.semantic_group}, {candidate.family})"
    )


def _build_mode_group_options(
    *,
    mode_name: str,
    unresolved_sections: tuple[Numeric24UnresolvedSection, ...],
    resolved_used_non_join_groups: tuple[str, ...],
) -> tuple[Numeric24ModeGroupOption, ...]:
    """mode ごとに unresolved operator の representative groups を作る。"""

    resolved_group_set = set(resolved_used_non_join_groups)
    options: list[Numeric24ModeGroupOption] = []
    for section in unresolved_sections:
        compatible_candidates = tuple(
            candidate
            for candidate in section.compatible_candidates
            if _is_candidate_mode_compatible(candidate, mode_name)
            and (
                candidate.semantic_group == "join_like"
                or candidate.semantic_group not in resolved_group_set
            )
        )
        options.append(
            Numeric24ModeGroupOption(
                operator=section.operator,
                groups=_build_group_representatives(compatible_candidates),
            )
        )
    return tuple(options)


def _iter_valid_global_assignments(
    *,
    mode_name: str,
    prompt_order: tuple[str, ...],
    resolved_sections: tuple[Numeric24ResolvedSection, ...],
    unresolved_group_options: tuple[Numeric24ModeGroupOption, ...],
    resolved_used_non_join_groups: tuple[str, ...],
) -> tuple[Numeric24ModeAssignment, ...]:
    """mode 内で有効な unresolved group assignment を列挙する。"""

    resolved_by_operator = {
        section.operator: section.selected_candidate
        for section in resolved_sections
    }
    if not unresolved_group_options:
        return ()

    assignments: list[Numeric24ModeAssignment] = []
    selected_by_operator: dict[str, Numeric24OperatorCandidate] = dict(resolved_by_operator)
    used_non_join_groups = set(resolved_used_non_join_groups)

    def backtrack(option_index: int, current_sum: int) -> None:
        if option_index >= len(unresolved_group_options):
            full_assignment = _build_global_assignment(
                prompt_order=prompt_order,
                selected_by_operator=selected_by_operator,
                mode_name=mode_name,
            )
            assignments.append(
                Numeric24ModeAssignment(
                    assignment_label="",
                    full_assignment=full_assignment,
                    unresolved_adjusted_priority_sum=current_sum,
                    full_raw_total_priority_rank=full_assignment.total_priority_rank,
                    full_prompt_order_rank_vector=full_assignment.rank_vector,
                    full_rule_name_vector=full_assignment.rule_name_vector,
                )
            )
            return

        option = unresolved_group_options[option_index]
        for group in option.groups:
            candidate = group.representative_candidate
            semantic_group = candidate.semantic_group
            if semantic_group != "join_like" and semantic_group in used_non_join_groups:
                continue
            if semantic_group != "join_like":
                used_non_join_groups.add(semantic_group)
            selected_by_operator[option.operator] = candidate
            backtrack(option_index + 1, current_sum + candidate.adjusted_priority)
            selected_by_operator.pop(option.operator, None)
            if semantic_group != "join_like":
                used_non_join_groups.remove(semantic_group)

    backtrack(0, 0)
    sorted_assignments = sorted(assignments, key=_mode_assignment_sort_key)
    return tuple(
        Numeric24ModeAssignment(
            assignment_label=f"Assignment {index}",
            full_assignment=assignment.full_assignment,
            unresolved_adjusted_priority_sum=assignment.unresolved_adjusted_priority_sum,
            full_raw_total_priority_rank=assignment.full_raw_total_priority_rank,
            full_prompt_order_rank_vector=assignment.full_prompt_order_rank_vector,
            full_rule_name_vector=assignment.full_rule_name_vector,
        )
        for index, assignment in enumerate(sorted_assignments, start=1)
    )


def _assignment_sort_key(assignment: Numeric24GlobalAssignment) -> tuple[object, ...]:
    """assignment 比較用の deterministic key を返す。"""

    return (
        assignment.total_priority_rank,
        assignment.rank_vector,
        assignment.rule_name_vector,
    )


def _select_best_global_assignment(
    assignments: tuple[Numeric24GlobalAssignment, ...],
) -> Numeric24GlobalAssignment | None:
    """priority rank 最小の assignment を返す。"""

    if not assignments:
        return None
    return min(assignments, key=_assignment_sort_key)


def _build_query_candidates(
    *,
    query_operator: str,
    assignments: tuple[Numeric24GlobalAssignment, ...],
) -> tuple[Numeric24OperatorCandidate, ...]:
    """valid assignment 群から query candidate の一意集合を作る。"""

    unique_candidates: dict[tuple[str, str | None, int], Numeric24OperatorCandidate] = {}
    for assignment in assignments:
        candidate = assignment.candidates_by_operator[query_operator]
        key = (candidate.rule_name, candidate.query_output, candidate.priority_rank)
        unique_candidates[key] = candidate
    return tuple(
        sorted(
            unique_candidates.values(),
            key=lambda candidate: (
                candidate.priority_rank,
                candidate.rule_name,
                "" if candidate.query_output is None else candidate.query_output,
            ),
        )
    )


def _select_mode_winner(
    *,
    mode_name: str,
    mode_assignments: tuple[Numeric24ModeAssignment, ...],
) -> Numeric24ModeWinner | None:
    """mode 内の最良 assignment を返す。"""

    if not mode_assignments:
        return None
    winner_assignment = min(mode_assignments, key=_mode_assignment_sort_key)
    return Numeric24ModeWinner(
        mode_name=mode_name,
        mode_text=_mode_text(mode_name),
        full_assignment=winner_assignment.full_assignment,
        assignment_text=winner_assignment.assignment_text,
        winner_unresolved_adjusted_priority_sum=winner_assignment.unresolved_adjusted_priority_sum,
        winner_full_raw_total_priority_rank=winner_assignment.full_raw_total_priority_rank,
        winner_full_prompt_order_rank_vector=winner_assignment.full_prompt_order_rank_vector,
        winner_full_rule_name_vector=winner_assignment.full_rule_name_vector,
    )


def _build_mode_candidate(
    *,
    mode_name: str,
    prompt_order: tuple[str, ...],
    resolved_sections: tuple[Numeric24ResolvedSection, ...],
    unresolved_sections: tuple[Numeric24UnresolvedSection, ...],
) -> Numeric24ModeCandidate:
    """resolved / unresolved 情報から mode ごとの検討結果を作る。"""

    rejection_reason_lines: list[str] = []
    resolved_summary_lines = tuple(_build_resolved_summary_line(section) for section in resolved_sections)
    resolved_used_non_join_groups: list[str] = []
    for section in resolved_sections:
        candidate = section.selected_candidate
        if not _is_candidate_mode_compatible(candidate, mode_name):
            rejection_reason_lines.append(
                f"Resolved operator {section.operator} uses {candidate.rule_name}, which is incompatible with {mode_name}."
            )
            continue
        if candidate.semantic_group == "join_like":
            continue
        if candidate.semantic_group in resolved_used_non_join_groups:
            rejection_reason_lines.append(
                f"Resolved operator {section.operator} reuses non-join semantic group {candidate.semantic_group}."
            )
            continue
        resolved_used_non_join_groups.append(candidate.semantic_group)

    unresolved_group_options = _build_mode_group_options(
        mode_name=mode_name,
        unresolved_sections=unresolved_sections,
        resolved_used_non_join_groups=tuple(resolved_used_non_join_groups),
    )
    for option in unresolved_group_options:
        if option.groups:
            continue
        rejection_reason_lines.append(
            f"Unresolved operator {option.operator} has no representative groups left in {mode_name}."
        )

    if rejection_reason_lines:
        return Numeric24ModeCandidate(
            mode_name=mode_name,
            mode_text=_mode_text(mode_name),
            is_feasible=False,
            rejection_reason_lines=tuple(rejection_reason_lines),
            resolved_summary_lines=resolved_summary_lines,
            resolved_used_non_join_groups=tuple(resolved_used_non_join_groups),
            unresolved_group_options=unresolved_group_options,
            valid_group_assignments=(),
            winner=None,
        )

    mode_assignments = _iter_valid_global_assignments(
        mode_name=mode_name,
        prompt_order=prompt_order,
        resolved_sections=resolved_sections,
        unresolved_group_options=unresolved_group_options,
        resolved_used_non_join_groups=tuple(resolved_used_non_join_groups),
    )
    if not unresolved_group_options:
        full_assignment = _build_global_assignment(
            prompt_order=prompt_order,
            selected_by_operator={
                section.operator: section.selected_candidate
                for section in resolved_sections
            },
            mode_name=mode_name,
        )
        mode_winner = Numeric24ModeWinner(
            mode_name=mode_name,
            mode_text=_mode_text(mode_name),
            full_assignment=full_assignment,
            assignment_text=_format_assignment_text(full_assignment, prompt_order=prompt_order),
            winner_unresolved_adjusted_priority_sum=0,
            winner_full_raw_total_priority_rank=full_assignment.total_priority_rank,
            winner_full_prompt_order_rank_vector=full_assignment.rank_vector,
            winner_full_rule_name_vector=full_assignment.rule_name_vector,
        )
        return Numeric24ModeCandidate(
            mode_name=mode_name,
            mode_text=_mode_text(mode_name),
            is_feasible=True,
            rejection_reason_lines=(),
            resolved_summary_lines=resolved_summary_lines,
            resolved_used_non_join_groups=tuple(resolved_used_non_join_groups),
            unresolved_group_options=(),
            valid_group_assignments=(),
            winner=mode_winner,
        )
    if not mode_assignments:
        return Numeric24ModeCandidate(
            mode_name=mode_name,
            mode_text=_mode_text(mode_name),
            is_feasible=False,
            rejection_reason_lines=("No valid unresolved group assignments remain after filtering.",),
            resolved_summary_lines=resolved_summary_lines,
            resolved_used_non_join_groups=tuple(resolved_used_non_join_groups),
            unresolved_group_options=unresolved_group_options,
            valid_group_assignments=(),
            winner=None,
        )

    mode_winner = _select_mode_winner(mode_name=mode_name, mode_assignments=mode_assignments)
    return Numeric24ModeCandidate(
        mode_name=mode_name,
        mode_text=_mode_text(mode_name),
        is_feasible=True,
        rejection_reason_lines=(),
        resolved_summary_lines=resolved_summary_lines,
        resolved_used_non_join_groups=tuple(resolved_used_non_join_groups),
        unresolved_group_options=unresolved_group_options,
        valid_group_assignments=mode_assignments,
        winner=mode_winner,
    )


def evaluate_numeric_24_rule(expression: str, *, rule_name: str) -> str | None:
    """単一 expression に 24-rule の 1 つを適用する。"""

    rule_spec = next(spec for spec in RULE_SPECS if spec.name == rule_name)
    return evaluate_numeric_dsl_combo(
        expression,
        parse_name=rule_spec.parse_name,
        operation_name=rule_spec.operation_name,
        format_name=rule_spec.format_name,
    )


def analyze_numeric_24_prompt(prompt: str, answer: str | None = None) -> Numeric24PromptAnalysis:
    """prompt 1 件に対して整合する 24-rule を列挙する。"""

    parsed = _parse_prompt(prompt)
    if parsed is None:
        raise ValueError("prompt から例題と query を抽出できません。")
    examples, query_expression = parsed
    query_operator = query_expression[2]
    same_operator_pairs = tuple(
        (expression, output)
        for expression, output in examples
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == query_operator
    )
    same_operator_expressions = tuple(expression for expression, _output in same_operator_pairs)

    matches: list[Numeric24RuleMatch] = []
    for priority_rank, rule_spec in enumerate(RULE_SPECS_BY_PRIORITY, start=1):
        is_compatible = True
        for expression, expected_output in same_operator_pairs:
            actual_output = evaluate_numeric_dsl_combo(
                expression,
                parse_name=rule_spec.parse_name,
                operation_name=rule_spec.operation_name,
                format_name=rule_spec.format_name,
            )
            if actual_output != expected_output:
                is_compatible = False
                break
        if not is_compatible:
            continue
        query_output = evaluate_numeric_dsl_combo(
            query_expression,
            parse_name=rule_spec.parse_name,
            operation_name=rule_spec.operation_name,
            format_name=rule_spec.format_name,
        )
        if query_output is None:
            continue
        if answer is not None and query_output != answer:
            continue
        matches.append(
            Numeric24RuleMatch(
                rule_name=rule_spec.name,
                legacy_solution_key=rule_spec.legacy_solution_key,
                query_output=query_output,
                support_size=rule_spec.support_size,
                priority_rank=priority_rank,
            )
        )

    matches.sort(
        key=lambda match: (
            match.priority_rank,
            match.rule_name,
            match.query_output,
        )
    )
    return Numeric24PromptAnalysis(
        prompt=prompt,
        answer=answer,
        query_expression=query_expression,
        query_operator=query_operator,
        same_operator_example_count=len(same_operator_pairs),
        same_operator_example_expressions=same_operator_expressions,
        matches=tuple(matches),
    )


def resolve_numeric_24_prompt(
    prompt: str,
    answer: str | None = None,
) -> Numeric24PromptResolution | None:
    """prompt 全体を global assignment として解く。"""

    if not is_equation_transformation_numeric_prompt(prompt):
        return None
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return None
    examples, query_expression = parsed
    if NUMERIC_EXPRESSION_PATTERN.fullmatch(query_expression) is None:
        return None
    query_operator = query_expression[2]
    prompt_order, operator_candidates, _solution_records, _uncovered_records = _enumerate_operator_candidates(
        examples=examples,
        query_expression=query_expression,
        query_operator=query_operator,
        answer=answer,
    )
    if any(not operator_candidates.get(operator) for operator in prompt_order):
        return None

    resolved_sections = tuple(
        Numeric24ResolvedSection(
            operator=operator,
            selected_candidate=operator_candidates[operator][0],
        )
        for operator in prompt_order
        if len(operator_candidates[operator]) == 1
    )
    unresolved_sections = tuple(
        Numeric24UnresolvedSection(
            operator=operator,
            compatible_candidates=operator_candidates[operator],
            group_representatives=_build_group_representatives(operator_candidates[operator]),
        )
        for operator in prompt_order
        if len(operator_candidates[operator]) >= 2
    )
    query_candidates = operator_candidates.get(query_operator, ())
    if not query_candidates:
        return None
    provisional_query_candidate = query_candidates[0]
    mode_candidates = tuple(
        _build_mode_candidate(
            mode_name=mode_name,
            prompt_order=tuple(prompt_order),
            resolved_sections=resolved_sections,
            unresolved_sections=unresolved_sections,
        )
        for mode_name in ("normal", "flip")
    )
    mode_winners = tuple(
        candidate.winner
        for candidate in mode_candidates
        if candidate.is_feasible and candidate.winner is not None
    )
    if not mode_winners:
        return None
    selected_mode_winner = min(mode_winners, key=_mode_winner_sort_key)
    valid_assignments = tuple(
        assignment.full_assignment
        for mode_candidate in mode_candidates
        for assignment in mode_candidate.valid_group_assignments
    )
    valid_assignments = tuple(sorted(valid_assignments, key=_assignment_sort_key))
    selected_assignment = selected_mode_winner.full_assignment
    final_query_candidates = _build_query_candidates(
        query_operator=query_operator,
        assignments=valid_assignments,
    )
    selected_query_candidate = selected_assignment.candidates_by_operator[query_operator]
    query_operator_in_examples = any(
        NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == query_operator
        for expression, _output in examples
    )
    return Numeric24PromptResolution(
        prompt=prompt,
        query_expression=query_expression,
        query_operator=query_operator,
        query_operator_in_examples=query_operator_in_examples,
        prompt_order=tuple(prompt_order),
        operator_candidates=operator_candidates,
        resolved_sections=resolved_sections,
        unresolved_sections=unresolved_sections,
        mode_candidates=mode_candidates,
        mode_winners=mode_winners,
        selected_mode_winner=selected_mode_winner,
        provisional_query_candidate=provisional_query_candidate,
        final_query_candidates=final_query_candidates,
        valid_assignments=valid_assignments,
        selected_assignment=selected_assignment,
        mode_name=selected_mode_winner.mode_name,
        selected_query_candidate=selected_query_candidate,
    )


def solve_numeric_24_prompt(prompt: str, answer: str | None = None) -> Numeric24SolveResult | None:
    """query への解を global assignment から返す。"""

    resolution = resolve_numeric_24_prompt(prompt=prompt, answer=answer)
    if resolution is None:
        return None
    return Numeric24SolveResult(
        rule_name=resolution.selected_query_candidate.rule_name,
        legacy_solution_key=resolution.selected_query_candidate.legacy_solution_key,
        query_output=resolution.selected_query_candidate.query_output or "",
        support_size=resolution.selected_query_candidate.support_size,
        priority_rank=resolution.selected_query_candidate.priority_rank,
        mode_name=resolution.mode_name,
        provisional_rule_name=resolution.provisional_query_candidate.rule_name,
    )


def build_numeric_24_trace_lines(prompt: str) -> tuple[str, ...]:
    """24-rule solver 用の簡潔な trace 行を返す。"""

    resolution = resolve_numeric_24_prompt(prompt)
    if resolution is None:
        return (
            "Attempt 1: Parse the numeric 24-rule prompt. Failed to read a valid numeric equation transformation task.",
        )

    trace_lines: list[str] = []
    attempt_number = 1
    trace_lines.append(
        f"Attempt {attempt_number}: The question operator is "
        f"{'found' if resolution.query_operator_in_examples else 'not found'} in the examples. "
        f"Operator '{resolution.query_operator}'."
    )
    attempt_number += 1

    for operator in resolution.prompt_order:
        candidates = resolution.operator_candidates[operator]
        compatible_text = ", ".join(
            f"{candidate.rule_name} [{candidate.priority_rank}]"
            for candidate in candidates
        )
        trace_lines.append(
            f"Attempt {attempt_number}: Enumerate 24-rule candidates for operator '{operator}'. "
            f"Compatible rules: {compatible_text}."
        )
        attempt_number += 1

    trace_lines.append(
        f"Attempt {attempt_number}: Resolve the prompt globally under mode/group constraints."
    )
    attempt_number += 1

    for assignment in sorted(resolution.valid_assignments, key=_assignment_sort_key):
        assignment_text = ", ".join(
            f"{operator}->{assignment.candidates_by_operator[operator].rule_name} "
            f"[{assignment.candidates_by_operator[operator].priority_rank}]"
            for operator in resolution.prompt_order
        )
        trace_lines.append(
            f"Attempt {attempt_number}: Valid assignment {assignment_text}. "
            f"total priority rank = {assignment.total_priority_rank}."
        )
        attempt_number += 1

    selected_mode_text = (
        "join-only"
        if resolution.selected_assignment.mode_name is None
        else f"{resolution.selected_assignment.mode_name}+join"
    )
    trace_lines.append(
        f"Attempt {attempt_number}: Select the minimum total priority rank assignment. "
        f"mode = {selected_mode_text}. "
        f"query rule = {resolution.selected_query_candidate.rule_name}."
    )
    attempt_number += 1

    selected = resolution.selected_query_candidate
    trace_lines.append(
        f"Attempt {attempt_number}: Apply {selected.rule_name} to {resolution.query_expression} -> {selected.query_output}."
    )
    return tuple(trace_lines)


def _format_operation_formula(
    *,
    operation_name: str,
    left_text: str,
    right_text: str,
    left_value: int,
    right_value: int,
    operation_value: int | str | None,
) -> str:
    """operation 適用過程を短い英語で返す。"""

    if operation_name == "max_mod_min":
        if operation_value is None:
            return (
                f"max({left_value}, {right_value}) % min({left_value}, {right_value}) "
                "is undefined because min = 0"
            )
        larger = max(left_value, right_value)
        smaller = min(left_value, right_value)
        return f"max({left_value}, {right_value}) % min({left_value}, {right_value}) = {larger} % {smaller} = {operation_value}"
    templates = {
        "concat_lr": f"{left_text} || {right_text} = {operation_value}",
        "concat_rl": f"{right_text} || {left_text} = {operation_value}",
        "add": f"{left_value} + {right_value} = {operation_value}",
        "add_p1": f"{left_value} + {right_value} + 1 = {operation_value}",
        "add_m1": f"{left_value} + {right_value} - 1 = {operation_value}",
        "sub_lr": f"{left_value} - {right_value} = {operation_value}",
        "sub_rl": f"{right_value} - {left_value} = {operation_value}",
        "abs_sub": f"|{left_value} - {right_value}| = {operation_value}",
        "mul": f"{left_value} * {right_value} = {operation_value}",
        "mul_p1": f"{left_value} * {right_value} + 1 = {operation_value}",
        "mul_m1": f"{left_value} * {right_value} - 1 = {operation_value}",
    }
    return templates.get(operation_name, f"{operation_name} -> {operation_value}")


def _format_render_formula(
    *,
    format_name: str,
    operation_value: int | str,
    operator: str,
    rendered_output: str | None,
) -> str:
    """format 適用過程を短い英語で返す。"""

    if rendered_output is None:
        if format_name == "rev":
            return "reverse digits is invalid for a negative value"
        return f"{format_name} is invalid for this intermediate value"
    if format_name == "raw":
        if isinstance(operation_value, int) and operation_value < 0:
            return f"replace the negative sign with operator {operator} -> {rendered_output}"
        return f"keep the raw value -> {rendered_output}"
    templates = {
        "rev": f"reverse the digits -> {rendered_output}",
        "sign_prefix_rev": (
            f"reverse the absolute digits and keep the operator as a prefix when needed -> {rendered_output}"
        ),
        "always_prefix_rev": (
            f"reverse the absolute digits and add the operator as a prefix when nonzero -> {rendered_output}"
        ),
        "sign_prefix_raw": f"keep the absolute value and add the operator as a prefix when nonzero -> {rendered_output}",
        "always_suffix_rev": (
            f"reverse the absolute digits and add the operator as a suffix when nonzero -> {rendered_output}"
        ),
        "rev_or_neg_suffix": (
            f"reverse the digits when nonnegative, otherwise append the operator as a suffix -> {rendered_output}"
        ),
    }
    return templates.get(format_name, f"{format_name} -> {rendered_output}")


def _operation_label(operation_name: str) -> str:
    """operation 名を compact な英語ラベルへ変換する。"""

    labels = {
        "concat_lr": "concatenation",
        "concat_rl": "reverse concatenation",
        "add": "addition",
        "add_p1": "add+1",
        "add_m1": "add-1",
        "sub_lr": "subtraction",
        "sub_rl": "reverse subtraction",
        "abs_sub": "absolute difference",
        "mul": "multiplication",
        "mul_p1": "multiply+1",
        "mul_m1": "multiply-1",
        "max_mod_min": "max mod min",
    }
    return labels.get(operation_name, operation_name)


def _format_render_suffix(
    *,
    format_name: str,
    operation_value: int | str,
    operator: str,
    rendered_output: str | None,
) -> str:
    """format 適用結果を compact な suffix として返す。"""

    if rendered_output is None:
        return f" -{format_name}-> invalid"
    if format_name == "raw":
        if isinstance(operation_value, int) and operation_value < 0:
            return f" -op-> {rendered_output}"
        return ""
    templates = {
        "rev": f" -rev-> {rendered_output}",
        "sign_prefix_rev": f" -rev,prefix(op)-> {rendered_output}",
        "always_prefix_rev": f" -rev,prefix-> {rendered_output}",
        "sign_prefix_raw": f" -prefix(op)-> {rendered_output}",
        "always_suffix_rev": f" -rev,suffix-> {rendered_output}",
        "rev_or_neg_suffix": f" -rev_or_suffix-> {rendered_output}",
    }
    return templates.get(format_name, f" -{format_name}-> {rendered_output}")


def _rule_semantics_text(rule_spec: Numeric24RuleSpec) -> str:
    """no-example operator 用の簡潔な rule semantics 行を返す。"""

    parse_text = {
        "AB_CD": "orig operands",
        "BA_DC": "rev operands",
    }.get(rule_spec.parse_name, rule_spec.parse_name)
    operation_text = {
        "concat_lr": "concat",
        "concat_rl": "swap concat",
        "add": "add",
        "add_p1": "add+1",
        "add_m1": "add-1",
        "sub_lr": "subtract",
        "sub_rl": "reverse subtract",
        "abs_sub": "absolute difference",
        "mul": "multiply",
        "mul_p1": "mul+1",
        "mul_m1": "mul-1",
        "max_mod_min": "max mod min",
    }.get(rule_spec.operation_name, rule_spec.operation_name)
    format_text = {
        "raw": "raw, prefix if negative",
        "rev": "rev digits",
        "sign_prefix_rev": "rev digits, prefix if negative",
        "always_prefix_rev": "rev digits, always prefix",
        "sign_prefix_raw": "raw, prefix operator",
        "always_suffix_rev": "rev digits, suffix operator",
        "rev_or_neg_suffix": "rev abs digits, suffix operator",
    }.get(rule_spec.format_name, rule_spec.format_name)
    return f"{parse_text}; {operation_text}; {format_text}"


def _describe_rule_application_body(expression: str, rule_spec: Numeric24RuleSpec) -> str:
    """単一 expression に対する 24-rule の計算本体を返す。"""

    parsed_expression = parse_numeric_expression(expression)
    parse_spec = PARSE_SPEC_BY_NAME[rule_spec.parse_name]
    operation_spec = OPERATION_SPEC_BY_NAME[rule_spec.operation_name]
    format_spec = FORMAT_SPEC_BY_NAME[rule_spec.format_name]

    operands = parse_spec.apply(parsed_expression)
    operation_value = operation_spec.apply(operands)
    operation_text = _format_operation_formula(
        operation_name=rule_spec.operation_name,
        left_text=operands.left_text,
        right_text=operands.right_text,
        left_value=operands.left_value,
        right_value=operands.right_value,
        operation_value=operation_value,
    )
    if operation_value is None:
        return f"f({operands.left_text}, {operands.right_text}) = {operation_text}"
    rendered_output = format_spec.render(operation_value, parsed_expression.operator)
    format_suffix = _format_render_suffix(
        format_name=rule_spec.format_name,
        operation_value=operation_value,
        operator=parsed_expression.operator,
        rendered_output=rendered_output,
    )
    return f"f({operands.left_text}, {operands.right_text}) = {operation_text}{format_suffix}"


def _describe_rule_application(expression: str, rule_spec: Numeric24RuleSpec) -> str:
    """単一 expression に対する visible trace 用の計算説明を返す。"""

    return f"{_visible_rule_name(rule_spec.name)}: {expression}: {_describe_rule_application_body(expression, rule_spec)}"


def _build_rule_trial_text(
    *,
    operator_example_pairs: list[tuple[str, str]],
    query_expression: str,
    target_operator: str,
    query_operator: str,
    rule_spec: Numeric24RuleSpec,
) -> str:
    """rule 試行 1 本ぶんの説明文を返す。"""

    parts: list[str] = []
    if operator_example_pairs:
        stop_on_first_mismatch = len(operator_example_pairs) > 1
        for expression, expected_output in operator_example_pairs:
            actual_output = evaluate_numeric_dsl_combo(
                expression,
                parse_name=rule_spec.parse_name,
                operation_name=rule_spec.operation_name,
                format_name=rule_spec.format_name,
            )
            is_match = actual_output == expected_output
            verdict = "match" if is_match else "wrong"
            parts.append(f"{expression}: {_describe_rule_application_body(expression, rule_spec)} {verdict}")
            if stop_on_first_mismatch and not is_match:
                break
    else:
        parts.append(_rule_semantics_text(rule_spec))
    priority_rank = next(index for index, item in enumerate(RULE_SPECS_BY_PRIORITY, start=1) if item.name == rule_spec.name)
    return f"[{priority_rank}] {_visible_rule_name(rule_spec.name)}: " + "; ".join(parts)


def _format_assignment_text(
    assignment: Numeric24GlobalAssignment,
    *,
    prompt_order: tuple[str, ...],
) -> str:
    """assignment を trace / template 用の 1 行へ整形する。"""

    return ", ".join(
        f"{operator}->{assignment.candidates_by_operator[operator].rule_name} "
        f"[{assignment.candidates_by_operator[operator].priority_rank}]"
        for operator in prompt_order
    )


def _build_candidate_text(candidate: Numeric24OperatorCandidate) -> str:
    """candidate 1 件ぶんの表示用テキストを返す。"""

    return (
        f"{_visible_rule_name(candidate.rule_name)} "
        f"[raw={candidate.raw_priority}, offset={candidate.prior_offset}, adjusted={candidate.adjusted_priority}] "
        f"({candidate.semantic_group}, {_visible_family_name(candidate.family)})"
    )


def _build_candidate_payload(candidate: Numeric24OperatorCandidate) -> dict[str, object]:
    """candidate を template 用 dict に変換する。"""

    return {
        "text": _build_candidate_text(candidate),
        "rule_name": candidate.rule_name,
        "display_rule_name": _visible_rule_name(candidate.rule_name),
        "raw_priority": candidate.raw_priority,
        "prior_offset": candidate.prior_offset,
        "adjusted_priority": candidate.adjusted_priority,
        "semantic_group": candidate.semantic_group,
        "family": candidate.family,
        "display_family": _visible_family_name(candidate.family),
    }


def _build_representative_payload(group: Numeric24RepresentativeGroup) -> dict[str, object]:
    """representative group を template 用 dict に変換する。"""

    candidate = group.representative_candidate
    return {
        "semantic_group": group.semantic_group,
        "candidate_text": _build_candidate_text(candidate),
        "rule_name": candidate.rule_name,
        "display_rule_name": _visible_rule_name(candidate.rule_name),
        "representative_rule_name": _visible_rule_name(candidate.rule_name),
        "raw_priority": candidate.raw_priority,
        "prior_offset": candidate.prior_offset,
        "adjusted_priority": candidate.adjusted_priority,
    }


def _build_visible_assignment_rule_text(
    *,
    operator: str,
    candidate: Numeric24OperatorCandidate,
) -> str:
    """単一 operator の assignment 行を visible trace 用に返す。"""

    return f"`{operator}` -> {_visible_rule_name(candidate.rule_name)} [{candidate.raw_priority}]"


def _build_visible_assignment_rule_texts(
    *,
    assignment: Numeric24GlobalAssignment,
    operator_order: tuple[str, ...],
) -> list[str]:
    """指定 operator 順の assignment 行を visible trace 用に返す。"""

    return [
        _build_visible_assignment_rule_text(
            operator=operator,
            candidate=assignment.candidates_by_operator[operator],
        )
        for operator in operator_order
    ]


def build_numeric24_reasoning_payload(
    prompt: str,
    answer: str,
) -> dict[str, object] | None:
    """numeric24 trace 用の structured payload を返す。"""

    if not is_equation_transformation_numeric_prompt(prompt):
        return None
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return None
    resolution = resolve_numeric_24_prompt(prompt)
    if resolution is None:
        return None
    if resolution.selected_query_candidate.query_output != answer:
        return None

    examples, query_expression = parsed
    inputs = [part for expression, _output in examples for part in (expression[:2], expression[3:])]
    output_values = [output for _expression, output in examples]
    output_token_note = (
        "No outputs have a symbol prefix or suffix."
        if all(output.isdigit() for output in output_values)
        else "Some outputs use the operator as a prefix or suffix."
    )

    operator_sections: list[dict[str, object]] = []
    for operator in resolution.prompt_order:
        operator_example_pairs = [
            (expression, output)
            for expression, output in examples
            if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == operator
        ]
        rule_trials = [
            {
                "rule_name": rule_spec.name,
                "priority_rank": priority_rank,
                "text": _build_rule_trial_text(
                    operator_example_pairs=operator_example_pairs,
                    query_expression=query_expression,
                    target_operator=operator,
                    query_operator=resolution.query_operator,
                    rule_spec=rule_spec,
                ),
            }
            for priority_rank, rule_spec in enumerate(RULE_SPECS_BY_PRIORITY, start=1)
        ]

        compatible_candidates: list[dict[str, object]] = []
        for candidate in resolution.operator_candidates[operator]:
            if candidate.query_output is None:
                text = f"{candidate.rule_name} [{candidate.priority_rank}]"
            else:
                text = f"{candidate.rule_name} [{candidate.priority_rank}] -> {candidate.query_output}"
            compatible_candidates.append(
                {
                    "rule_name": candidate.rule_name,
                    "priority_rank": candidate.priority_rank,
                    "query_output": candidate.query_output,
                    "text": text,
                }
            )

        operator_sections.append(
            {
                "operator": operator,
                "example_summary": ", ".join(
                    f"{expression} = {output}" for expression, output in operator_example_pairs
                ),
                "has_examples": bool(operator_example_pairs),
                "rule_trials": rule_trials,
                "compatible_candidates": compatible_candidates,
            }
        )

    sorted_assignments = sorted(resolution.valid_assignments, key=_assignment_sort_key)
    global_assignments = [
        {
            "assignment_text": _format_assignment_text(
                assignment,
                prompt_order=resolution.prompt_order,
            ),
            "total_priority_rank": assignment.total_priority_rank,
        }
        for assignment in sorted_assignments
    ]
    selected_assignment_text = _format_assignment_text(
        resolution.selected_assignment,
        prompt_order=resolution.prompt_order,
    )
    selected_mode_text = (
        "join-only"
        if resolution.selected_assignment.mode_name is None
        else f"{resolution.selected_assignment.mode_name}+join"
    )
    final_rule_spec = RULE_SPEC_BY_NAME[resolution.selected_query_candidate.rule_name]

    return {
        "examples": [
            {"expression": expression, "output": output}
            for expression, output in examples
        ],
        "inputs": inputs,
        "example_outputs": output_values,
        "output_token_note": output_token_note,
        "query_expression": query_expression,
        "query_operator": resolution.query_operator,
        "query_operator_in_examples": resolution.query_operator_in_examples,
        "operator_sections": operator_sections,
        "global_assignments": global_assignments,
        "selected_assignment": {
            "assignment_text": selected_assignment_text,
            "mode_text": selected_mode_text,
            "minimum_total_priority_rank": resolution.selected_assignment.total_priority_rank,
        },
        "selected_rule_name": resolution.selected_query_candidate.rule_name,
        "selected_mode_name": resolution.selected_assignment.mode_name,
        "final_application": {
            "rule_name": resolution.selected_query_candidate.rule_name,
            "detail": _describe_rule_application(query_expression, final_rule_spec),
            "answer": answer,
        },
    }


def build_numeric24_prior_mode_reasoning_payload(  # noqa: C901
    prompt: str,
    answer: str,
    *,
    allow_answer_mismatch: bool = False,
) -> dict[str, object] | None:
    """prior + mode reduction trace 用の structured payload を返す。"""

    if not is_equation_transformation_numeric_prompt(prompt):
        return None
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return None
    resolution = resolve_numeric_24_prompt(prompt)
    if resolution is None:
        return None
    solver_prediction = resolution.selected_query_candidate.query_output
    if solver_prediction != answer and not allow_answer_mismatch:
        return None

    examples, query_expression = parsed
    inputs = [part for expression, _output in examples for part in (expression[:2], expression[3:])]
    output_values = [output for _expression, output in examples]
    output_token_note = (
        "No outputs have a symbol prefix or suffix."
        if all(output.isdigit() for output in output_values)
        else "Some outputs use the operator as a prefix or suffix."
    )

    def build_best_assignment_lines(assignments: tuple[Numeric24ModeAssignment, ...]) -> list[str]:
        if not assignments:
            return []
        if len(assignments) == 1:
            return [f"only one assignment exists, so {assignments[0].assignment_label} wins"]

        surviving_assignments = list(assignments)
        lines = [
            "compare unresolved adjusted priority sums: "
            + ", ".join(str(assignment.unresolved_adjusted_priority_sum) for assignment in surviving_assignments)
        ]
        min_unresolved_sum = min(
            assignment.unresolved_adjusted_priority_sum
            for assignment in surviving_assignments
        )
        surviving_assignments = [
            assignment
            for assignment in surviving_assignments
            if assignment.unresolved_adjusted_priority_sum == min_unresolved_sum
        ]
        if len(surviving_assignments) == 1:
            lines.append(
                f"the smallest is {min_unresolved_sum}, so {surviving_assignments[0].assignment_label} wins"
            )
            return lines

        lines.append(
            "the smallest is "
            f"{min_unresolved_sum}, so keep only: "
            + ", ".join(assignment.assignment_label for assignment in surviving_assignments)
        )
        lines.append(
            "compare full raw total priority ranks: "
            + ", ".join(str(assignment.full_raw_total_priority_rank) for assignment in surviving_assignments)
        )
        min_raw_total = min(
            assignment.full_raw_total_priority_rank
            for assignment in surviving_assignments
        )
        surviving_assignments = [
            assignment
            for assignment in surviving_assignments
            if assignment.full_raw_total_priority_rank == min_raw_total
        ]
        if len(surviving_assignments) == 1:
            lines.append(
                f"the smallest is {min_raw_total}, so {surviving_assignments[0].assignment_label} wins"
            )
            return lines

        lines.append(
            "the smallest is "
            f"{min_raw_total}, so keep only: "
            + ", ".join(assignment.assignment_label for assignment in surviving_assignments)
        )
        lines.append(
            "compare raw priorities in prompt order: "
            + " ; ".join(
                _format_priority_list(assignment.full_prompt_order_rank_vector)
                for assignment in surviving_assignments
            )
        )
        surviving_assignments = sorted(surviving_assignments, key=_mode_assignment_sort_key)
        if len(surviving_assignments) == 1:
            lines.append(f"{surviving_assignments[0].assignment_label} wins")
            return lines
        lines.append(
            "compare rule names in prompt order: "
            + " ; ".join(
                _format_rule_name_vector(assignment.full_rule_name_vector)
                for assignment in surviving_assignments
            )
        )
        lines.append(f"{surviving_assignments[0].assignment_label} wins")
        return lines

    def build_mode_winner_lines(winners: tuple[Numeric24ModeWinner, ...]) -> dict[str, object]:
        selected_rule_texts = _build_visible_assignment_rule_texts(
            assignment=resolution.selected_mode_winner.full_assignment,
            operator_order=resolution.prompt_order,
        )
        if len(winners) == 1:
            return {
                "single_mode": True,
                "surviving_modes": [_visible_mode_text(winners[0].mode_name)],
                "comparison_lines": [],
                "selected_rule_texts": selected_rule_texts,
            }

        surviving_winners = list(winners)
        comparison_lines = [
            "compare unresolved adjusted priority sums: "
            + ", ".join(str(winner.winner_unresolved_adjusted_priority_sum) for winner in surviving_winners)
        ]
        min_unresolved_sum = min(
            winner.winner_unresolved_adjusted_priority_sum
            for winner in surviving_winners
        )
        surviving_winners = [
            winner
            for winner in surviving_winners
            if winner.winner_unresolved_adjusted_priority_sum == min_unresolved_sum
        ]
        if len(surviving_winners) == 1:
            comparison_lines.append(
                "the smallest is "
                f"{min_unresolved_sum}, so mode `{_visible_mode_text(surviving_winners[0].mode_name)}` wins"
            )
            return {
                "single_mode": False,
                "surviving_modes": [],
                "comparison_lines": comparison_lines,
                "selected_rule_texts": selected_rule_texts,
            }

        comparison_lines.append(
            "the smallest is "
            f"{min_unresolved_sum}, so keep only modes: "
            + ", ".join(f"`{_visible_mode_text(winner.mode_name)}`" for winner in surviving_winners)
        )
        comparison_lines.append(
            "compare full raw total priority ranks: "
            + ", ".join(str(winner.winner_full_raw_total_priority_rank) for winner in surviving_winners)
        )
        min_raw_total = min(
            winner.winner_full_raw_total_priority_rank
            for winner in surviving_winners
        )
        surviving_winners = [
            winner
            for winner in surviving_winners
            if winner.winner_full_raw_total_priority_rank == min_raw_total
        ]
        if len(surviving_winners) == 1:
            comparison_lines.append(
                "the smallest is "
                f"{min_raw_total}, so mode `{_visible_mode_text(surviving_winners[0].mode_name)}` wins"
            )
            return {
                "single_mode": False,
                "surviving_modes": [],
                "comparison_lines": comparison_lines,
                "selected_rule_texts": selected_rule_texts,
            }

        comparison_lines.append(
            "compare raw priorities in prompt order: "
            + " ; ".join(
                _format_priority_list(winner.winner_full_prompt_order_rank_vector)
                for winner in surviving_winners
            )
        )
        surviving_winners = sorted(surviving_winners, key=_mode_winner_sort_key)
        comparison_lines.append(f"mode `{_visible_mode_text(surviving_winners[0].mode_name)}` wins")
        return {
            "single_mode": False,
            "surviving_modes": [],
            "comparison_lines": comparison_lines,
            "selected_rule_texts": selected_rule_texts,
        }

    operator_sections: list[dict[str, object]] = []
    for operator in resolution.prompt_order:
        operator_example_pairs = [
            (expression, output)
            for expression, output in examples
            if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == operator
        ]
        rule_trials = [
            {
                "rule_name": rule_spec.name,
                "priority_rank": priority_rank,
                "text": _build_rule_trial_text(
                    operator_example_pairs=operator_example_pairs,
                    query_expression=query_expression,
                    target_operator=operator,
                    query_operator=resolution.query_operator,
                    rule_spec=rule_spec,
                ),
            }
            for priority_rank, rule_spec in enumerate(RULE_SPECS_BY_PRIORITY, start=1)
        ]
        compatible_candidates = [
            _build_candidate_payload(candidate)
            for candidate in resolution.operator_candidates[operator]
        ]
        operator_sections.append(
            {
                "operator": operator,
                "example_summary": ", ".join(
                    f"{expression} = {output}" for expression, output in operator_example_pairs
                ),
                "has_examples": bool(operator_example_pairs),
                "rule_trials": rule_trials,
                "compatible_candidates": compatible_candidates,
            }
        )

    resolved_sections = [
        {
            "operator": section.operator,
            "selected_candidate": _build_candidate_payload(section.selected_candidate),
        }
        for section in resolution.resolved_sections
    ]
    unresolved_sections = [
        {
            "operator": section.operator,
            "compatible_candidates": [
                _build_candidate_payload(candidate)
                for candidate in section.compatible_candidates
            ],
            "group_representatives": [
                _build_representative_payload(group)
                for group in section.group_representatives
            ],
        }
        for section in resolution.unresolved_sections
    ]

    legacy_mode_candidates = [
        {
            "mode_text": candidate.mode_text,
            "is_feasible": candidate.is_feasible,
            "rejection_reason_lines": list(candidate.rejection_reason_lines),
            "resolved_summary_lines": list(candidate.resolved_summary_lines),
            "resolved_used_non_join_groups": list(candidate.resolved_used_non_join_groups),
            "unresolved_group_options": [
                {
                    "operator": option.operator,
                    "groups": [
                        _build_representative_payload(group)
                        for group in option.groups
                    ],
                }
                for option in candidate.unresolved_group_options
            ],
            "valid_group_assignments": [
                {
                    "assignment_label": assignment.assignment_label,
                    "assignment_text": assignment.assignment_text,
                    "unresolved_adjusted_priority_sum": assignment.unresolved_adjusted_priority_sum,
                    "full_raw_total_priority_rank": assignment.full_raw_total_priority_rank,
                    "full_prompt_order_rank_vector": assignment.full_prompt_order_rank_vector,
                    "full_rule_name_vector": assignment.full_rule_name_vector,
                }
                for assignment in candidate.valid_group_assignments
            ],
            "winner_assignment_text": candidate.winner_assignment_text,
            "winner_unresolved_adjusted_priority_sum": candidate.winner_unresolved_adjusted_priority_sum,
            "winner_full_raw_total_priority_rank": candidate.winner_full_raw_total_priority_rank,
            "winner_full_prompt_order_rank_vector": candidate.winner_full_prompt_order_rank_vector,
            "winner_full_rule_name_vector": candidate.winner_full_rule_name_vector,
        }
        for candidate in resolution.mode_candidates
    ]
    legacy_selected_mode_winner = {
        "mode_text": resolution.selected_mode_winner.mode_text,
        "assignment_text": resolution.selected_mode_winner.assignment_text,
        "winner_unresolved_adjusted_priority_sum": (
            resolution.selected_mode_winner.winner_unresolved_adjusted_priority_sum
        ),
        "winner_full_raw_total_priority_rank": (
            resolution.selected_mode_winner.winner_full_raw_total_priority_rank
        ),
        "winner_full_prompt_order_rank_vector": (
            resolution.selected_mode_winner.winner_full_prompt_order_rank_vector
        ),
        "winner_full_rule_name_vector": resolution.selected_mode_winner.winner_full_rule_name_vector,
    }

    visible_mode_candidates: list[dict[str, object]] = []
    for candidate in resolution.mode_candidates:
        visible_mode_text = _visible_mode_text(candidate.mode_name)
        visible_mode_family = _visible_family_name(candidate.mode_name)
        fixed_resolved_rules = [
            _build_visible_assignment_rule_text(
                operator=section.operator,
                candidate=section.selected_candidate,
            )
            for section in resolution.resolved_sections
        ]

        step3_lines: list[str] = []
        step3_kept = True
        used_non_join_groups: list[str] = []
        for section in resolution.resolved_sections:
            resolved_candidate = section.selected_candidate
            step3_lines.append(
                f"resolved `{section.operator}` -> "
                f"{_visible_rule_name(resolved_candidate.rule_name)} [{resolved_candidate.raw_priority}]"
            )
            if resolved_candidate.semantic_group == "join_like":
                step3_lines.append(
                    "this is a join-like rule, so it is allowed and does not change used non-join groups"
                )
                continue
            required_family = _visible_family_name(resolved_candidate.family)
            if resolved_candidate.family != candidate.mode_name:
                step3_lines.append(
                    f"this rule needs `{required_family}`, so `{visible_mode_family}` is impossible"
                )
                step3_lines.append(f"discard mode `{visible_mode_text}`")
                step3_kept = False
                break
            if resolved_candidate.semantic_group in used_non_join_groups:
                step3_lines.append(
                    f"non-join group `{resolved_candidate.semantic_group}` is already used, so discard mode `{visible_mode_text}`"
                )
                step3_kept = False
                break
            step3_lines.append(f"this rule is allowed in `{visible_mode_family}`")
            used_non_join_groups.append(resolved_candidate.semantic_group)
            step3_lines.append(
                f"used non-join groups = {_format_visible_group_set(tuple(used_non_join_groups))}"
            )
        if step3_kept:
            step3_lines.append(f"keep mode `{visible_mode_text}`")

        step4 = None
        step5 = None
        if step3_kept:
            step4_operator_blocks: list[dict[str, object]] = []
            step4_kept = True
            used_group_set = set(used_non_join_groups)
            for section in resolution.unresolved_sections:
                mode_compatible_candidates = [
                    unresolved_candidate
                    for unresolved_candidate in section.compatible_candidates
                    if _is_candidate_mode_compatible(unresolved_candidate, candidate.mode_name)
                ]
                removed_candidates = [
                    unresolved_candidate
                    for unresolved_candidate in mode_compatible_candidates
                    if unresolved_candidate.semantic_group != "join_like"
                    and unresolved_candidate.semantic_group in used_group_set
                ]
                remaining_candidates = [
                    unresolved_candidate
                    for unresolved_candidate in mode_compatible_candidates
                    if unresolved_candidate not in removed_candidates
                ]
                representatives = _build_group_representatives(tuple(remaining_candidates))
                if not representatives:
                    step4_kept = False
                step4_operator_blocks.append(
                    {
                        "operator": section.operator,
                        "compatible_candidates": [
                            _build_candidate_payload(unresolved_candidate)
                            for unresolved_candidate in mode_compatible_candidates
                        ],
                        "used_non_join_groups_text": _format_visible_group_set(tuple(used_non_join_groups)),
                        "removed_candidates": [
                            {
                                "display_rule_name": _visible_rule_name(unresolved_candidate.rule_name),
                                "raw_priority": unresolved_candidate.raw_priority,
                            }
                            for unresolved_candidate in removed_candidates
                        ],
                        "representatives": [
                            _build_representative_payload(group)
                            for group in representatives
                        ],
                    }
                )

            if not resolution.unresolved_sections:
                step4 = {
                    "operator_blocks": [],
                    "summary_lines": [
                        "There are no unresolved operators, so the resolved operators already determine the full assignment."
                    ],
                    "kept": True,
                }
            elif step4_kept:
                step4 = {
                    "operator_blocks": step4_operator_blocks,
                    "summary_lines": [
                        "All unresolved operators still have at least one representative.",
                        f"So mode `{visible_mode_text}` remains feasible.",
                    ],
                    "kept": True,
                }
            else:
                step4 = {
                    "operator_blocks": step4_operator_blocks,
                    "summary_lines": [
                        f"At least one unresolved operator has no representatives left, so discard mode `{visible_mode_text}`."
                    ],
                    "kept": False,
                }

        if step3_kept and step4 is not None and step4["kept"]:
            unresolved_operator_order = tuple(section.operator for section in resolution.unresolved_sections)
            assignment_payloads = []
            for assignment in candidate.valid_group_assignments:
                unresolved_candidates = [
                    assignment.full_assignment.candidates_by_operator[operator]
                    for operator in unresolved_operator_order
                ]
                assignment_payloads.append(
                    {
                        "assignment_label": assignment.assignment_label,
                        "choice_text": ", ".join(
                            _build_visible_assignment_rule_text(
                                operator=operator,
                                candidate=assignment.full_assignment.candidates_by_operator[operator],
                            )
                            for operator in unresolved_operator_order
                        ),
                        "unresolved_adjusted_priorities": _format_priority_list(
                            [unresolved_candidate.adjusted_priority for unresolved_candidate in unresolved_candidates]
                        ),
                        "unresolved_adjusted_priority_sum": assignment.unresolved_adjusted_priority_sum,
                        "raw_priorities_in_prompt_order": _format_priority_list(
                            assignment.full_prompt_order_rank_vector
                        ),
                        "full_raw_total_priority_rank": _format_priority_sum_expression(
                            assignment.full_prompt_order_rank_vector
                        ),
                        "rule_names_in_prompt_order": _format_rule_name_vector(
                            assignment.full_rule_name_vector
                        ),
                    }
                )

            representative_choices = [
                _build_visible_assignment_rule_text(
                    operator=operator_block["operator"],
                    candidate=group.representative_candidate,
                )
                for option, operator_block in zip(
                    candidate.unresolved_group_options,
                    step4["operator_blocks"],
                    strict=True,
                )
                for group in option.groups
            ]

            step5 = {
                "fixed_resolved_rules": fixed_resolved_rules,
                "representative_choices": representative_choices,
                "has_unresolved": bool(unresolved_operator_order),
                "assignments": assignment_payloads,
                "best_assignment_lines": build_best_assignment_lines(candidate.valid_group_assignments),
                "mode_winner_rule_texts": (
                    []
                    if candidate.winner is None
                    else _build_visible_assignment_rule_texts(
                        assignment=candidate.winner.full_assignment,
                        operator_order=resolution.prompt_order,
                    )
                ),
            }

        visible_mode_candidates.append(
            {
                "mode_text": visible_mode_text,
                "step3_lines": step3_lines,
                "step3_kept": step3_kept,
                "step4": step4,
                "step5": step5,
            }
        )

    step6 = build_mode_winner_lines(resolution.mode_winners)
    final_rule_spec = RULE_SPEC_BY_NAME[resolution.selected_query_candidate.rule_name]

    return {
        "examples": [
            {"expression": expression, "output": output}
            for expression, output in examples
        ],
        "operators_in_prompt": list(resolution.prompt_order),
        "inputs": inputs,
        "example_outputs": output_values,
        "output_token_note": output_token_note,
        "query_expression": query_expression,
        "query_operator": resolution.query_operator,
        "query_operator_in_examples": resolution.query_operator_in_examples,
        "operator_sections": operator_sections,
        "resolved_sections": resolved_sections,
        "unresolved_sections": unresolved_sections,
        "mode_candidates": visible_mode_candidates,
        "legacy_mode_candidates": legacy_mode_candidates,
        "step6": step6,
        "legacy_selected_mode_winner": legacy_selected_mode_winner,
        "selected_mode_text": _visible_mode_text(resolution.selected_mode_winner.mode_name),
        "selected_query_rule_display_name": _visible_rule_name(resolution.selected_query_candidate.rule_name),
        "selected_query_rule_priority": resolution.selected_query_candidate.raw_priority,
        "selected_rule_name": resolution.selected_query_candidate.rule_name,
        "selected_mode_name": resolution.selected_mode_winner.mode_name,
        "solver_prediction": solver_prediction,
        "answer_matches_solver_prediction": solver_prediction == answer,
        "final_application": {
            "rule_name": resolution.selected_query_candidate.rule_name,
            "detail": _describe_rule_application(query_expression, final_rule_spec),
            "answer": answer,
        },
    }


def _build_result_record(
    *,
    row_id: object,
    prompt: str,
    answer: str | None,
    analysis: Numeric24PromptAnalysis,
    solve_result: Numeric24SolveResult | None,
) -> dict[str, object]:
    """1 問ぶんの query 結果 record を返す。"""

    return {
        "id": row_id,
        "prompt": prompt,
        "answer": answer,
        "query_expression": analysis.query_expression,
        "query_operator": analysis.query_operator,
        "same_operator_example_count": analysis.same_operator_example_count,
        "same_operator_example_expressions": list(analysis.same_operator_example_expressions),
        "num_matches": len(analysis.matches),
        "matching_rule_names": [match.rule_name for match in analysis.matches],
        "matching_legacy_solution_keys": [match.legacy_solution_key for match in analysis.matches],
        "query_outputs": sorted({match.query_output for match in analysis.matches}),
        "selected_rule_name": None if solve_result is None else solve_result.rule_name,
        "selected_query_output": None if solve_result is None else solve_result.query_output,
        "selected_mode_name": None if solve_result is None else solve_result.mode_name,
        "provisional_rule_name": None if solve_result is None else solve_result.provisional_rule_name,
    }


def _is_compatible_rule(
    *,
    rule_spec: Numeric24RuleSpec,
    validation_pairs: list[tuple[str, str | None]],
) -> bool:
    """rule が validation_pairs と整合するかを返す。"""

    for expression, expected_output in validation_pairs:
        predicted_output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=rule_spec.parse_name,
            operation_name=rule_spec.operation_name,
            format_name=rule_spec.format_name,
        )
        if predicted_output != expected_output:
            return False
    return True


def _predict_rule_outputs(
    *,
    rule_spec: Numeric24RuleSpec,
    row_pairs: list[tuple[str, str | None]],
) -> list[str] | None:
    """row_pairs に対する rule の予測出力列を返す。"""

    predicted_outputs: list[str] = []
    for expression, _expected_output in row_pairs:
        predicted_output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=rule_spec.parse_name,
            operation_name=rule_spec.operation_name,
            format_name=rule_spec.format_name,
        )
        if predicted_output is None:
            return None
        predicted_outputs.append(predicted_output)
    return predicted_outputs


def _enumerate_operator_candidates(
    *,
    examples: list[tuple[str, str]],
    query_expression: str,
    query_operator: str,
    answer: str | None,
) -> tuple[
    list[str],
    dict[str, tuple[Numeric24OperatorCandidate, ...]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """演算子ごとの compatible candidate を列挙する。"""

    operator_candidates: dict[str, tuple[Numeric24OperatorCandidate, ...]] = {}
    solution_records: list[dict[str, object]] = []
    uncovered_records: list[dict[str, object]] = []
    prompt_order = _ordered_prompt_operators(examples, query_operator)

    for target_operator in prompt_order:
        operator_example_pairs = [
            (expression, output)
            for expression, output in examples
            if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == target_operator
        ]
        validation_pairs = list(operator_example_pairs)
        if target_operator == query_operator and answer is not None:
            validation_pairs.append((query_expression, answer))

        compatible_candidates: list[Numeric24OperatorCandidate] = []
        for priority_rank, rule_spec in enumerate(RULE_SPECS_BY_PRIORITY, start=1):
            if not _is_compatible_rule(
                rule_spec=rule_spec,
                validation_pairs=validation_pairs,
            ):
                continue
            predicted_outputs = _predict_rule_outputs(
                rule_spec=rule_spec,
                row_pairs=operator_example_pairs,
            )
            if predicted_outputs is None:
                continue
            query_output = None
            query_text = None
            if target_operator == query_operator:
                query_output = evaluate_numeric_dsl_combo(
                    query_expression,
                    parse_name=rule_spec.parse_name,
                    operation_name=rule_spec.operation_name,
                    format_name=rule_spec.format_name,
                )
                if query_output is None:
                    continue
                query_text = query_expression
            prior_offset = _prior_offset(target_operator, rule_spec.name)
            candidate = Numeric24OperatorCandidate(
                target_operator=target_operator,
                expressions=tuple(expression for expression, _output in operator_example_pairs),
                outputs=tuple(predicted_outputs),
                rule_name=rule_spec.name,
                legacy_solution_key=rule_spec.legacy_solution_key,
                family=_rule_family(rule_spec.name),
                semantic_group=_semantic_group(rule_spec.name),
                support_size=rule_spec.support_size,
                priority_rank=priority_rank,
                prior_offset=prior_offset,
                adjusted_priority=priority_rank + prior_offset,
                target_operator_example_count=len(operator_example_pairs),
                query_expression=query_text,
                query_output=query_output,
            )
            compatible_candidates.append(candidate)
            solution_records.append(
                {
                    "target_operator": candidate.target_operator,
                    "expressions": list(candidate.expressions),
                    "outputs": list(candidate.outputs),
                    "rule_name": candidate.rule_name,
                    "legacy_solution_key": candidate.legacy_solution_key,
                    "family": candidate.family,
                    "semantic_group": candidate.semantic_group,
                    "support_size": candidate.support_size,
                    "priority_rank": candidate.priority_rank,
                    "prior_offset": candidate.prior_offset,
                    "adjusted_priority": candidate.adjusted_priority,
                    "target_operator_example_count": candidate.target_operator_example_count,
                    "query_output": candidate.query_output,
                }
            )

        operator_candidates[target_operator] = tuple(compatible_candidates)
        if compatible_candidates:
            continue
        uncovered_records.append(
            {
                "target_operator": target_operator,
                "expressions": [expression for expression, _output in operator_example_pairs],
                "target_operator_example_count": len(operator_example_pairs),
            }
        )

    return prompt_order, operator_candidates, solution_records, uncovered_records


def _build_operator_rule_records(
    *,
    row_id: object,
    examples: list[tuple[str, str]],
    query_expression: str,
    query_operator: str,
    answer: str | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """1 問ぶんの operator 別 compatible rules と未被覆 unit を返す。"""

    _prompt_order, _operator_candidates, solution_records, uncovered_records = _enumerate_operator_candidates(
        examples=examples,
        query_expression=query_expression,
        query_operator=query_operator,
        answer=answer,
    )
    return (
        [{"id": row_id, **record} for record in solution_records],
        [{"id": row_id, **record} for record in uncovered_records],
    )


def analyze_numeric_24_problem_frame(problem_frame: pd.DataFrame) -> Numeric24DatasetAnalysis:
    """DataFrame 全体に対して 24-rule の被覆解析を実行する。"""

    result_records: list[dict[str, object]] = []
    solution_records: list[dict[str, object]] = []
    uncovered_records: list[dict[str, object]] = []

    for row in problem_frame.to_dict(orient="records"):
        prompt = str(row["prompt"])
        if not is_equation_transformation_numeric_prompt(prompt):
            continue
        parsed = _parse_prompt(prompt)
        if parsed is None:
            continue
        examples, query_expression = parsed
        query_operator = query_expression[2]
        answer_value = row.get("answer")
        answer = None if answer_value is None or pd.isna(answer_value) else str(answer_value)

        analysis = analyze_numeric_24_prompt(prompt=prompt, answer=answer)
        solve_result = solve_numeric_24_prompt(prompt=prompt, answer=answer)
        result_records.append(
            _build_result_record(
                row_id=row.get("id"),
                prompt=prompt,
                answer=answer,
                analysis=analysis,
                solve_result=solve_result,
            )
        )
        operator_solution_records, operator_uncovered_records = _build_operator_rule_records(
            row_id=row.get("id"),
            examples=examples,
            query_expression=query_expression,
            query_operator=query_operator,
            answer=answer,
        )
        solution_records.extend(operator_solution_records)
        uncovered_records.extend(operator_uncovered_records)

    results_frame = pd.DataFrame(result_records)
    solutions_frame = pd.DataFrame(solution_records)
    uncovered_frame = pd.DataFrame(uncovered_records)
    if uncovered_frame.empty:
        uncovered_frame = pd.DataFrame(
            columns=[
                "id",
                "target_operator",
                "expressions",
                "target_operator_example_count",
            ]
        )
    return Numeric24DatasetAnalysis(
        results_frame=results_frame,
        solutions_frame=solutions_frame,
        uncovered_frame=uncovered_frame,
    )


def build_numeric_24_summary_frame(
    results_frame: pd.DataFrame,
    solutions_frame: pd.DataFrame,
    uncovered_frame: pd.DataFrame,
) -> pd.DataFrame:
    """24-rule coverage の summary を組み立てる。"""

    covered_units = (
        solutions_frame.loc[:, ["id", "target_operator"]].drop_duplicates()
        if not solutions_frame.empty
        else pd.DataFrame(columns=["id", "target_operator"])
    )
    uncovered_units = (
        uncovered_frame.loc[:, ["id", "target_operator"]].drop_duplicates()
        if not uncovered_frame.empty
        else pd.DataFrame(columns=["id", "target_operator"])
    )
    all_units = pd.concat([covered_units, uncovered_units], ignore_index=True).drop_duplicates()

    rows = [
        {"summary_type": "dataset", "key": "input_row_count", "value": int(len(results_frame))},
        {"summary_type": "dataset", "key": "problem_operator_count", "value": int(len(all_units))},
        {"summary_type": "dataset", "key": "covered_problem_operator_count", "value": int(len(covered_units))},
        {"summary_type": "dataset", "key": "uncovered_problem_operator_count", "value": int(len(uncovered_units))},
    ]

    if not solutions_frame.empty:
        rule_counts = (
            solutions_frame.loc[:, ["id", "target_operator", "rule_name"]]
            .drop_duplicates()
            .groupby("rule_name")
            .size()
            .sort_values(ascending=False)
        )
        for rule_name, count in rule_counts.items():
            rows.append(
                {
                    "summary_type": "rule_name",
                    "key": str(rule_name),
                    "value": int(count),
                }
            )

    rows.sort(key=lambda row: (str(row["summary_type"]), -int(row["value"]), str(row["key"])))
    return pd.DataFrame(rows)


def load_problem_frame(problem_path: str | Path) -> pd.DataFrame:
    """問題 CSV を DataFrame として読む。"""

    return pd.read_csv(Path(problem_path))


__all__ = [
    "DEFAULT_NUMERIC24_PRIORITY_CONFIG_PATH",
    "DEFAULT_NUMERIC24_PRIORITY_PROFILE",
    "HILLCLIMB_NUMERIC24_PRIORITY_CONFIG_PATH",
    "HILLCLIMB_NUMERIC24_PRIORITY_PROFILE",
    "JOIN_LAST_NUMERIC24_PRIORITY_CONFIG_PATH",
    "JOIN_LAST_NUMERIC24_PRIORITY_PROFILE",
    "NUMERIC24_PRIORITY_CONFIG_PROFILE",
    "NUMERIC24_PRIORITY_CONFIG",
    "RULE_SPECS",
    "RULE_SPECS_BY_PRIORITY",
    "Numeric24PriorityConfig",
    "Numeric24DatasetAnalysis",
    "Numeric24GlobalAssignment",
    "Numeric24OperatorCandidate",
    "Numeric24PromptAnalysis",
    "Numeric24PromptResolution",
    "Numeric24RuleMatch",
    "Numeric24RuleSpec",
    "Numeric24SolveResult",
    "analyze_numeric_24_problem_frame",
    "analyze_numeric_24_prompt",
    "build_numeric_24_summary_frame",
    "build_numeric_24_trace_lines",
    "build_numeric24_prior_mode_reasoning_payload",
    "build_numeric24_reasoning_payload",
    "configure_numeric24_priority_profile",
    "evaluate_numeric_24_rule",
    "load_problem_frame",
    "load_numeric24_priority_config",
    "resolve_numeric24_priority_config_path",
    "resolve_numeric_24_prompt",
    "solve_numeric_24_prompt",
]
