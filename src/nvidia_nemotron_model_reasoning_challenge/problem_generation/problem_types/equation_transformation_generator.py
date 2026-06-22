from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.problem_analysis.problem_types.equation_transformation import (
    analyze_equation_transformation_problem,
)
from nvidia_nemotron_model_reasoning_challenge.problem_generation.problem_types.equation_transformation_prior import (
    EquationTransformationNumericGenerationPrior,
    load_equation_transformation_numeric_generation_prior,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    _is_numeric_problem,
    _parse_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    RULE_SPEC_BY_NAME,
    _rule_family,
    _semantic_group,
    resolve_numeric_24_prompt,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_dsl import (
    evaluate_numeric_dsl_combo,
)

PROMPT_HEADER = "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:"
MAX_EXPRESSION_SAMPLE_ATTEMPTS = 256
LOCAL_BUNDLE_MAX_ATTEMPTS = 256
FALLBACK_OPERATOR_SYMBOLS = tuple("!#$%&()*+,-./:;<=>?@[\\]^_`{|}~")
PURE_SYMBOL_SYMBOLS = FALLBACK_OPERATOR_SYMBOLS
ARITHMETIC_OPERATOR_SYMBOLS = frozenset({"+", "-", "*"})


@dataclass(frozen=True, slots=True)
class EquationTransformationNumericSkeleton:
    """difficulty から引いた prompt 骨格を表す。"""

    example_count: int
    distinct_operator_count: int
    query_operator_in_examples: bool
    same_operator_example_count: int


@dataclass(frozen=True, slots=True)
class EquationTransformationNumericAssignment:
    """演算子 1 個に割り当てた rule を表す。"""

    operator: str
    semantic_group: str
    rule_name: str
    is_query_operator: bool


@dataclass(frozen=True, slots=True)
class EquationTransformationNumericProblem:
    """render 前の equation_transformation numeric 問題を表す。"""

    difficulty_bucket: str
    skeleton: EquationTransformationNumericSkeleton
    mode_name: str
    query_operator: str
    query_group: str
    query_rule_name: str
    prompt_order: tuple[str, ...]
    assignments: tuple[EquationTransformationNumericAssignment, ...]
    examples: tuple[tuple[str, str], ...]
    query_expression: str
    answer: str
    signature: str

    @property
    def assignments_json(self) -> str:
        """assignment 群を JSON 文字列で返す。"""

        return json.dumps(
            [
                {
                    "operator": assignment.operator,
                    "is_query_operator": assignment.is_query_operator,
                    "semantic_group": assignment.semantic_group,
                    "rule_name": assignment.rule_name,
                }
                for assignment in self.assignments
            ],
            ensure_ascii=False,
        )


@dataclass(frozen=True, slots=True)
class EquationTransformationPureSymbolProblem:
    """記号化後の equation_transformation pure_symbol 問題を表す。"""

    subtype: str
    hidden_problem: EquationTransformationNumericProblem
    examples: tuple[tuple[str, str], ...]
    query_expression: str
    answer: str
    signature: str
    digit_symbol_map: dict[str, str]
    operator_symbol_map: dict[str, str]

    @property
    def hidden_answer(self) -> str:
        """記号化前の hidden numeric answer を返す。"""

        return self.hidden_problem.answer

    @property
    def query_operator(self) -> str:
        """記号化後の query operator を返す。"""

        return self.query_expression[2]

    @property
    def hidden_query_operator(self) -> str:
        """記号化前の query operator を返す。"""

        return self.hidden_problem.query_operator

    @property
    def hidden_query_rule_name(self) -> str:
        """記号化前の query rule 名を返す。"""

        return self.hidden_problem.query_rule_name

    @property
    def digit_symbol_map_json(self) -> str:
        """digit-to-symbol map を JSON 文字列で返す。"""

        return json.dumps(self.digit_symbol_map, ensure_ascii=False, sort_keys=True)

    @property
    def operator_symbol_map_json(self) -> str:
        """operator-to-symbol map を JSON 文字列で返す。"""

        return json.dumps(self.operator_symbol_map, ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True, slots=True)
class _SampledExpression:
    """1 つの expression と output をまとめる。"""

    expression: str
    output: str


@dataclass(frozen=True, slots=True)
class _SampledBlueprint:
    """問題 1 件ぶんの sampled assignment をまとめる。"""

    difficulty_bucket: str
    skeleton: EquationTransformationNumericSkeleton
    mode_name: str
    query_operator: str
    query_group: str
    query_rule_name: str
    prompt_order: tuple[str, ...]
    assignments: tuple[EquationTransformationNumericAssignment, ...]


def sample_equation_transformation_numeric_difficulty(
    prior: EquationTransformationNumericGenerationPrior,
    *,
    rng: random.Random,
    difficulty_prior: dict[str, int] | None = None,
) -> str:
    """difficulty bucket を 1 つ引く。"""

    weights = prior.difficulty_weights
    if difficulty_prior is not None:
        filtered_override = {
            str(key): int(value)
            for key, value in difficulty_prior.items()
            if int(value) > 0 and str(key) in prior.skeleton_profiles_by_difficulty
        }
        if filtered_override:
            weights = filtered_override
    return _sample_weighted_key(weights, rng)


def generate_equation_transformation_numeric_problem(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    rng: random.Random,
    target_difficulty: str,
    generated_problem_signatures: set[str],
    train_problem_signatures: set[str],
    max_attempts: int = 64,
    required_query_group: str | None = None,
    required_query_operator_in_examples: bool | None = None,
) -> EquationTransformationNumericProblem:
    """difficulty と dedup 制約を満たす numeric prompt を生成する。"""

    for _ in range(max_attempts):
        problem = _generate_single_problem(
            prior=prior,
            rng=rng,
            target_difficulty=target_difficulty,
            required_query_group=required_query_group,
            required_query_operator_in_examples=required_query_operator_in_examples,
        )
        if problem is None:
            continue
        if problem.signature in generated_problem_signatures or problem.signature in train_problem_signatures:
            continue
        generated_problem_signatures.add(problem.signature)
        return problem
    raise RuntimeError("target difficulty と dedup 制約を満たす equation_transformation numeric problem を生成できませんでした。")


def generate_equation_transformation_pure_symbol_problem(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    rng: random.Random,
    target_difficulty: str,
    generated_problem_signatures: set[str],
    train_problem_signatures: set[str],
    max_attempts: int = 64,
    required_query_group: str | None = None,
    required_query_operator_in_examples: bool | None = None,
    symbol_pool: tuple[str, ...] | None = None,
) -> EquationTransformationPureSymbolProblem:
    """hidden numeric problem を作って digit/operator を記号化する。"""

    hidden_generated_signatures: set[str] = set()
    for _ in range(max_attempts):
        hidden_problem = generate_equation_transformation_numeric_problem(
            prior=prior,
            rng=rng,
            target_difficulty=target_difficulty,
            generated_problem_signatures=hidden_generated_signatures,
            train_problem_signatures=set(),
            max_attempts=max_attempts,
            required_query_group=required_query_group,
            required_query_operator_in_examples=required_query_operator_in_examples,
        )
        problem = _symbolize_numeric_problem(hidden_problem, rng=rng, symbol_pool=symbol_pool)
        if problem.signature in generated_problem_signatures or problem.signature in train_problem_signatures:
            continue
        generated_problem_signatures.add(problem.signature)
        return problem
    raise RuntimeError("target difficulty と dedup 制約を満たす equation_transformation pure_symbol problem を生成できませんでした。")


def render_equation_transformation_numeric_prompt(problem: EquationTransformationNumericProblem) -> str:
    """problem を train 互換 prompt へ変換する。"""

    example_lines = [f"{expression} = {output}" for expression, output in problem.examples]
    return "\n".join(
        [
            PROMPT_HEADER,
            *example_lines,
            f"Now, determine the result for: {problem.query_expression}",
        ]
    )


def render_equation_transformation_pure_symbol_prompt(problem: EquationTransformationPureSymbolProblem) -> str:
    """pure_symbol problem を train 互換 prompt へ変換する。"""

    example_lines = [f"{expression} = {output}" for expression, output in problem.examples]
    return "\n".join(
        [
            PROMPT_HEADER,
            *example_lines,
            f"Now, determine the result for: {problem.query_expression}",
        ]
    )


def load_train_equation_transformation_problem_signatures(path: str | Path) -> set[str]:
    """train corpus から numeric equation_transformation の exact signature 集合を作る。"""

    source_path = Path(path)
    frame = pd.read_csv(source_path, dtype="string").fillna("")
    signatures: set[str] = set()
    for row in frame.itertuples(index=False):
        prompt = str(row.prompt)
        parsed = _parse_prompt(prompt)
        if parsed is None:
            continue
        examples, query_expression = parsed
        if not _is_numeric_problem(examples, query_expression):
            continue
        signatures.add(problem_signature(query_expression=query_expression, examples=tuple(examples)))
    return signatures


def load_train_equation_transformation_pure_symbol_problem_signatures(path: str | Path) -> set[str]:
    """train corpus から pure_symbol equation_transformation の exact signature 集合を作る。"""

    source_path = Path(path)
    frame = pd.read_csv(source_path, dtype="string").fillna("")
    signatures: set[str] = set()
    for row in frame.itertuples(index=False):
        prompt = str(row.prompt)
        parsed = _parse_prompt(prompt)
        if parsed is None:
            continue
        examples, query_expression = parsed
        if not _is_numeric_problem(examples, query_expression):
            signatures.add(problem_signature(query_expression=query_expression, examples=tuple(examples)))
    return signatures


def load_train_equation_transformation_pure_symbol_alphabet(path: str | Path) -> tuple[str, ...]:
    """train corpus の pure_symbol equation_transformation で実際に使われる記号集合を返す。"""

    source_path = Path(path)
    frame = pd.read_csv(source_path, dtype="string").fillna("")
    symbols: set[str] = set()
    for row in frame.itertuples(index=False):
        prompt = str(row.prompt)
        parsed = _parse_prompt(prompt)
        if parsed is None:
            continue
        examples, query_expression = parsed
        if _is_numeric_problem(examples, query_expression):
            continue
        text_values = [query_expression, str(row.answer)]
        for expression, output in examples:
            text_values.extend([expression, output])
        symbols.update(
            char
            for text in text_values
            for char in text
            if not char.isdecimal() and not char.isspace() and char != "="
        )
    if not symbols:
        raise ValueError(f"train corpus から pure_symbol 記号集合を抽出できませんでした: {source_path}")
    return tuple(sorted(symbols))


def problem_signature(
    *,
    query_expression: str,
    examples: tuple[tuple[str, str], ...],
) -> str:
    """query と ordered examples から exact dedup 用 signature を作る。"""

    example_parts = [f"{expression}={output}" for expression, output in examples]
    return "||".join([query_expression, *example_parts])


def _symbolize_numeric_problem(
    hidden_problem: EquationTransformationNumericProblem,
    *,
    rng: random.Random,
    symbol_pool: tuple[str, ...] | None = None,
) -> EquationTransformationPureSymbolProblem:
    """hidden numeric problem の digit/operator を prompt-local symbols へ置換する。"""

    digit_symbol_map = _sample_digit_symbol_map(hidden_problem, rng=rng, symbol_pool=symbol_pool)
    operator_symbol_map = _sample_operator_symbol_map(
        hidden_problem=hidden_problem,
        used_symbols=set(digit_symbol_map.values()),
        rng=rng,
        symbol_pool=symbol_pool,
    )
    examples = tuple(
        (
            _symbolize_text(expression, digit_symbol_map=digit_symbol_map, operator_symbol_map=operator_symbol_map),
            _symbolize_text(output, digit_symbol_map=digit_symbol_map, operator_symbol_map=operator_symbol_map),
        )
        for expression, output in hidden_problem.examples
    )
    query_expression = _symbolize_text(
        hidden_problem.query_expression,
        digit_symbol_map=digit_symbol_map,
        operator_symbol_map=operator_symbol_map,
    )
    answer = _symbolize_text(
        hidden_problem.answer,
        digit_symbol_map=digit_symbol_map,
        operator_symbol_map=operator_symbol_map,
    )
    return EquationTransformationPureSymbolProblem(
        subtype="pure_symbol",
        hidden_problem=hidden_problem,
        examples=examples,
        query_expression=query_expression,
        answer=answer,
        signature=problem_signature(query_expression=query_expression, examples=examples),
        digit_symbol_map=digit_symbol_map,
        operator_symbol_map=operator_symbol_map,
    )


def _sample_digit_symbol_map(
    hidden_problem: EquationTransformationNumericProblem,
    *,
    rng: random.Random,
    symbol_pool: tuple[str, ...] | None = None,
) -> dict[str, str]:
    """hidden problem に出る digit へ重複しない symbol を割り当てる。"""

    used_digits = sorted(
        {
            char
            for text in _hidden_problem_text_values(hidden_problem)
            for char in text
            if char.isdecimal()
        }
    )
    available_symbols = symbol_pool or PURE_SYMBOL_SYMBOLS
    candidates = [
        symbol
        for symbol in available_symbols
        if symbol not in ARITHMETIC_OPERATOR_SYMBOLS and not symbol.isdecimal()
    ]
    if len(candidates) < len(used_digits):
        raise RuntimeError(
            f"pure_symbol digit 用の記号が不足しています: candidates={len(candidates)} used_digits={len(used_digits)}"
        )
    sampled_symbols = rng.sample(candidates, k=len(used_digits))
    return dict(zip(used_digits, sampled_symbols, strict=True))


def _sample_operator_symbol_map(
    *,
    hidden_problem: EquationTransformationNumericProblem,
    used_symbols: set[str],
    rng: random.Random,
    symbol_pool: tuple[str, ...] | None = None,
) -> dict[str, str]:
    """hidden operator へ visible operator symbol を割り当てる。"""

    available_symbols = symbol_pool or PURE_SYMBOL_SYMBOLS
    operator_map: dict[str, str] = {}
    for operator in hidden_problem.prompt_order:
        if operator in ARITHMETIC_OPERATOR_SYMBOLS and operator in available_symbols and operator not in used_symbols:
            operator_map[operator] = operator
            used_symbols.add(operator)
            continue
        candidates = [
            symbol
            for symbol in available_symbols
            if symbol not in used_symbols and not symbol.isdecimal()
        ]
        if not candidates:
            raise RuntimeError("pure_symbol operator 用の記号が不足しています。")
        selected = rng.choice(candidates)
        operator_map[operator] = selected
        used_symbols.add(selected)
    return operator_map


def _symbolize_text(
    text: str,
    *,
    digit_symbol_map: dict[str, str],
    operator_symbol_map: dict[str, str],
) -> str:
    """numeric expression/output 文字列を pure_symbol 文字列へ変換する。"""

    return "".join(digit_symbol_map.get(char, operator_symbol_map.get(char, char)) for char in text)


def _hidden_problem_text_values(hidden_problem: EquationTransformationNumericProblem) -> tuple[str, ...]:
    """digit map を作るために hidden problem 内の全 text 値を返す。"""

    values: list[str] = [hidden_problem.query_expression, hidden_problem.answer]
    for expression, output in hidden_problem.examples:
        values.extend([expression, output])
    return tuple(values)


def _generate_single_problem(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    rng: random.Random,
    target_difficulty: str,
    required_query_group: str | None = None,
    required_query_operator_in_examples: bool | None = None,
) -> EquationTransformationNumericProblem | None:
    """1 回ぶんの sampler / render / verify をまとめる。"""

    blueprint = _sample_problem_blueprint(
        prior=prior,
        rng=rng,
        target_difficulty=target_difficulty,
        required_query_group=required_query_group,
        required_query_operator_in_examples=required_query_operator_in_examples,
    )
    if blueprint is None:
        return None

    example_operator_sequence = _build_example_operator_sequence(
        prompt_order=blueprint.prompt_order,
        query_operator=blueprint.query_operator,
        example_count=blueprint.skeleton.example_count,
        query_operator_in_examples=blueprint.skeleton.query_operator_in_examples,
        same_operator_example_count=blueprint.skeleton.same_operator_example_count,
        rng=rng,
    )
    if example_operator_sequence is None:
        return None

    assignment_by_operator = {assignment.operator: assignment for assignment in blueprint.assignments}
    used_expressions: set[str] = set()
    query_examples, query_expression, answer = _generate_query_bundle(
        operator=blueprint.query_operator,
        rule_name=blueprint.query_rule_name,
        mode_name=blueprint.mode_name,
        query_group=blueprint.query_group,
        target_difficulty=blueprint.difficulty_bucket,
        query_operator_in_examples=blueprint.skeleton.query_operator_in_examples,
        same_operator_example_count=blueprint.skeleton.same_operator_example_count,
        used_expressions=used_expressions,
        rng=rng,
    )
    if query_expression is None or answer is None:
        return None
    used_expressions.add(query_expression)
    for expression, _output in query_examples:
        used_expressions.add(expression)

    ordered_examples = _materialize_examples(
        example_operator_sequence=example_operator_sequence,
        query_operator=blueprint.query_operator,
        query_examples=query_examples,
        assignments_by_operator=assignment_by_operator,
        used_expressions=used_expressions,
        rng=rng,
    )
    if ordered_examples is None:
        return None

    problem = EquationTransformationNumericProblem(
        difficulty_bucket=blueprint.difficulty_bucket,
        skeleton=blueprint.skeleton,
        mode_name=blueprint.mode_name,
        query_operator=blueprint.query_operator,
        query_group=blueprint.query_group,
        query_rule_name=blueprint.query_rule_name,
        prompt_order=blueprint.prompt_order,
        assignments=blueprint.assignments,
        examples=ordered_examples,
        query_expression=query_expression,
        answer=answer,
        signature=problem_signature(query_expression=query_expression, examples=ordered_examples),
    )
    if not _verify_problem(problem):
        return None
    return problem


def _sample_problem_blueprint(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    rng: random.Random,
    target_difficulty: str,
    required_query_group: str | None = None,
    required_query_operator_in_examples: bool | None = None,
) -> _SampledBlueprint | None:
    """rule assignment だけを先にサンプルする。"""

    skeleton = _sample_skeleton(
        prior=prior,
        difficulty_bucket=target_difficulty,
        rng=rng,
        required_query_operator_in_examples=required_query_operator_in_examples,
    )
    mode_name = _sample_mode(prior=prior, difficulty_bucket=target_difficulty, rng=rng)
    if skeleton is None or mode_name is None:
        return None

    query_operator = _sample_query_operator(
        prior=prior,
        difficulty_bucket=target_difficulty,
        mode_name=mode_name,
        rng=rng,
    )
    if query_operator is None:
        return None
    query_group = _sample_query_group(
        prior=prior,
        difficulty_bucket=target_difficulty,
        mode_name=mode_name,
        query_operator=query_operator,
        rng=rng,
    )
    if query_group is None:
        return None
    if required_query_group is not None and query_group != required_query_group:
        return None
    prompt_order = _sample_prompt_order(
        prior=prior,
        difficulty_bucket=target_difficulty,
        mode_name=mode_name,
        query_operator=query_operator,
        distinct_operator_count=skeleton.distinct_operator_count,
        query_operator_in_examples=skeleton.query_operator_in_examples,
        rng=rng,
    )
    if prompt_order is None:
        return None
    query_rule_name = _sample_rule_name(
        prior=prior,
        mode_name=mode_name,
        operator=query_operator,
        semantic_group=query_group,
        rng=rng,
    )
    if query_rule_name is None:
        return None
    assignments = _sample_assignments(
        prior=prior,
        difficulty_bucket=target_difficulty,
        skeleton=skeleton,
        mode_name=mode_name,
        prompt_order=prompt_order,
        query_operator=query_operator,
        query_group=query_group,
        query_rule_name=query_rule_name,
        rng=rng,
    )
    if assignments is None:
        return None
    return _SampledBlueprint(
        difficulty_bucket=target_difficulty,
        skeleton=skeleton,
        mode_name=mode_name,
        query_operator=query_operator,
        query_group=query_group,
        query_rule_name=query_rule_name,
        prompt_order=prompt_order,
        assignments=assignments,
    )


def _sample_assignments(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    skeleton: EquationTransformationNumericSkeleton,
    mode_name: str,
    prompt_order: tuple[str, ...],
    query_operator: str,
    query_group: str,
    query_rule_name: str,
    rng: random.Random,
) -> tuple[EquationTransformationNumericAssignment, ...] | None:
    """prompt order に沿って operator assignment を作る。"""

    non_query_operators = tuple(operator for operator in prompt_order if operator != query_operator)
    non_query_groups = _sample_non_query_group_profile(
        prior=prior,
        difficulty_bucket=difficulty_bucket,
        mode_name=mode_name,
        distinct_operator_count=skeleton.distinct_operator_count,
        query_group=query_group,
        non_query_operators=non_query_operators,
        rng=rng,
    )
    non_query_group_map = _assign_non_query_groups_to_operators(
        prior=prior,
        mode_name=mode_name,
        query_group=query_group,
        non_query_operators=non_query_operators,
        non_query_groups=non_query_groups,
        rng=rng,
    )
    if non_query_group_map is None:
        return None

    assignments: list[EquationTransformationNumericAssignment] = []
    for operator in prompt_order:
        if operator == query_operator:
            assignments.append(
                EquationTransformationNumericAssignment(
                    operator=operator,
                    semantic_group=query_group,
                    rule_name=query_rule_name,
                    is_query_operator=True,
                )
            )
            continue
        assignment = _sample_non_query_assignment(
            prior=prior,
            mode_name=mode_name,
            operator=operator,
            semantic_group=non_query_group_map.get(operator),
            rng=rng,
        )
        if assignment is None:
            return None
        assignments.append(assignment)
    return tuple(assignments)


def _sample_non_query_assignment(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    mode_name: str,
    operator: str,
    semantic_group: str | None,
    rng: random.Random,
) -> EquationTransformationNumericAssignment | None:
    """query 以外の operator 1 個ぶんの assignment を引く。"""

    if semantic_group is None:
        return None
    rule_name = _sample_rule_name(
        prior=prior,
        mode_name=mode_name,
        operator=operator,
        semantic_group=semantic_group,
        rng=rng,
    )
    if rule_name is None:
        return None
    return EquationTransformationNumericAssignment(
        operator=operator,
        semantic_group=semantic_group,
        rule_name=rule_name,
        is_query_operator=False,
    )


def _materialize_examples(
    *,
    example_operator_sequence: tuple[str, ...],
    query_operator: str,
    query_examples: list[tuple[str, str]],
    assignments_by_operator: dict[str, EquationTransformationNumericAssignment],
    used_expressions: set[str],
    rng: random.Random,
) -> tuple[tuple[str, str], ...] | None:
    """operator 列に従って ordered examples を組み立てる。"""

    operator_counts = Counter(example_operator_sequence)
    examples_by_operator: dict[str, list[tuple[str, str]]] = {query_operator: list(query_examples)}
    for operator, count in operator_counts.items():
        if operator == query_operator:
            continue
        assignment = assignments_by_operator[operator]
        examples = _generate_examples_for_operator(
            operator=operator,
            rule_name=assignment.rule_name,
            count=count,
            used_expressions=used_expressions,
            rng=rng,
        )
        if examples is None:
            return None
        examples_by_operator[operator] = list(examples)
        for expression, _output in examples:
            used_expressions.add(expression)

    ordered_examples: list[tuple[str, str]] = []
    for operator in example_operator_sequence:
        bucket = examples_by_operator.get(operator)
        if not bucket:
            return None
        ordered_examples.append(bucket.pop(0))
    return tuple(ordered_examples)


def _sample_skeleton(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    rng: random.Random,
    required_query_operator_in_examples: bool | None = None,
) -> EquationTransformationNumericSkeleton | None:
    profiles = prior.skeleton_profiles_by_difficulty.get(difficulty_bucket, [])
    if required_query_operator_in_examples is not None:
        profiles = [
            profile
            for profile in profiles
            if bool(profile["query_operator_in_examples"]) is required_query_operator_in_examples
        ]
    if not profiles:
        return None
    selected = _sample_weighted_profile(profiles, rng)
    return EquationTransformationNumericSkeleton(
        example_count=int(selected["example_count"]),
        distinct_operator_count=int(selected["distinct_operator_count"]),
        query_operator_in_examples=bool(selected["query_operator_in_examples"]),
        same_operator_example_count=int(selected["same_operator_example_count"]),
    )


def _sample_mode(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    rng: random.Random,
) -> str | None:
    weights = prior.mode_weights_by_difficulty.get(difficulty_bucket, {})
    if not weights:
        return None
    return _sample_weighted_key(weights, rng)


def _sample_query_operator(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    mode_name: str,
    rng: random.Random,
) -> str | None:
    weights = prior.query_operator_weights_by_difficulty_mode.get(difficulty_bucket, {}).get(mode_name, {})
    if not weights:
        return None
    return _sample_weighted_key(weights, rng)


def _sample_query_group(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    mode_name: str,
    query_operator: str,
    rng: random.Random,
) -> str | None:
    weights = prior.query_group_weights_by_difficulty_mode_operator.get(difficulty_bucket, {}).get(mode_name, {}).get(
        query_operator,
        {},
    )
    if weights:
        return _sample_weighted_key(weights, rng)

    fallback = prior.group_weights_by_mode_operator.get(mode_name, {}).get(query_operator, {})
    if fallback:
        return _sample_weighted_key(fallback, rng)
    return None


def _sample_prompt_order(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    mode_name: str,
    query_operator: str,
    distinct_operator_count: int,
    query_operator_in_examples: bool,
    rng: random.Random,
) -> tuple[str, ...] | None:
    raw_weights = prior.prompt_order_weights_by_difficulty_mode.get(difficulty_bucket, {}).get(mode_name, {})
    candidate_weights: dict[tuple[str, ...], int] = {}
    for raw_order, weight in raw_weights.items():
        order = tuple(part for part in str(raw_order).split("|") if part)
        if len(order) != distinct_operator_count:
            continue
        if query_operator not in order:
            continue
        if not query_operator_in_examples and order[-1] != query_operator:
            continue
        candidate_weights[order] = int(weight)
    if candidate_weights:
        return _sample_weighted_key(candidate_weights, rng)
    return _fallback_prompt_order(
        prior=prior,
        mode_name=mode_name,
        query_operator=query_operator,
        distinct_operator_count=distinct_operator_count,
        query_operator_in_examples=query_operator_in_examples,
        rng=rng,
    )


def _fallback_prompt_order(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    mode_name: str,
    query_operator: str,
    distinct_operator_count: int,
    query_operator_in_examples: bool,
    rng: random.Random,
) -> tuple[str, ...] | None:
    available_weights = {
        operator: sum(int(weight) for weight in group_weights.values())
        for operator, group_weights in prior.group_weights_by_mode_operator.get(mode_name, {}).items()
        if operator != query_operator
    }
    for operator in FALLBACK_OPERATOR_SYMBOLS:
        available_weights.setdefault(operator, 1)
    remaining = dict(available_weights)
    sampled_non_query: list[str] = []
    while len(sampled_non_query) < distinct_operator_count - 1:
        if not remaining:
            return None
        selected = _sample_weighted_key(remaining, rng)
        sampled_non_query.append(selected)
        remaining.pop(selected, None)
    if query_operator_in_examples:
        return tuple([query_operator, *sampled_non_query])
    return tuple([*sampled_non_query, query_operator])


def _sample_non_query_group_profile(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    difficulty_bucket: str,
    mode_name: str,
    distinct_operator_count: int,
    query_group: str,
    non_query_operators: tuple[str, ...],
    rng: random.Random,
) -> tuple[str, ...]:
    if not non_query_operators:
        return ()

    raw_weights = (
        prior.non_query_group_profile_weights_by_context.get(difficulty_bucket, {})
        .get(mode_name, {})
        .get(distinct_operator_count, {})
        .get(query_group, {})
    )
    if raw_weights:
        selected = _sample_weighted_key(raw_weights, rng)
        parts = tuple(part for part in str(selected).split("|") if part)
        if len(parts) == len(non_query_operators):
            return parts

    used_non_join_groups = {query_group} if query_group != "join_like" else set()
    sampled_groups: list[str] = []
    for operator in non_query_operators:
        group_weights = prior.group_weights_by_mode_operator.get(mode_name, {}).get(operator, {})
        candidates = {
            group: int(weight)
            for group, weight in group_weights.items()
            if group == "join_like" or group not in used_non_join_groups
        }
        if not candidates:
            candidates = {
                group: 1
                for group in ("add_like", "mul_like", "sub_or_mod_like", "join_like")
                if group == "join_like" or group not in used_non_join_groups
            }
        selected_group = _sample_weighted_key(candidates, rng)
        sampled_groups.append(selected_group)
        if selected_group != "join_like":
            used_non_join_groups.add(selected_group)
    return tuple(sorted(sampled_groups))


def _assign_non_query_groups_to_operators(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    mode_name: str,
    query_group: str,
    non_query_operators: tuple[str, ...],
    non_query_groups: tuple[str, ...],
    rng: random.Random,
) -> dict[str, str] | None:
    if not non_query_operators:
        return {}
    if len(non_query_operators) != len(non_query_groups):
        return None

    weighted_candidates: list[tuple[dict[str, str], int]] = []
    for candidate_groups in sorted(set(permutations(non_query_groups)), key=lambda item: tuple(item)):
        used_non_join_groups = {query_group} if query_group != "join_like" else set()
        mapping: dict[str, str] = {}
        total_weight = 1
        is_valid = True
        for operator, group in zip(non_query_operators, candidate_groups, strict=True):
            if group != "join_like" and group in used_non_join_groups:
                is_valid = False
                break
            rule_weights = _rule_weights_for_operator_group(
                prior=prior,
                mode_name=mode_name,
                operator=operator,
                semantic_group=group,
            )
            if not rule_weights:
                is_valid = False
                break
            operator_group_weight = (
                prior.group_weights_by_mode_operator.get(mode_name, {}).get(operator, {}).get(group, 0)
            )
            total_weight *= max(1, int(operator_group_weight))
            mapping[operator] = group
            if group != "join_like":
                used_non_join_groups.add(group)
        if is_valid:
            weighted_candidates.append((mapping, total_weight))

    if not weighted_candidates:
        return None
    selected = rng.choices(
        [mapping for mapping, _weight in weighted_candidates],
        weights=[weight for _mapping, weight in weighted_candidates],
        k=1,
    )[0]
    return dict(selected)


def _sample_rule_name(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    mode_name: str,
    operator: str,
    semantic_group: str,
    rng: random.Random,
) -> str | None:
    weights = _rule_weights_for_operator_group(
        prior=prior,
        mode_name=mode_name,
        operator=operator,
        semantic_group=semantic_group,
    )
    if not weights:
        return None
    return _sample_weighted_key(weights, rng)


def _rule_weights_for_operator_group(
    *,
    prior: EquationTransformationNumericGenerationPrior,
    mode_name: str,
    operator: str,
    semantic_group: str,
) -> dict[str, int]:
    direct = (
        prior.rule_weights_by_mode_operator_group.get(mode_name, {})
        .get(operator, {})
        .get(semantic_group, {})
    )
    if direct:
        return {str(rule_name): int(weight) for rule_name, weight in direct.items()}

    aggregated: Counter[str] = Counter()
    for operator_rules in prior.rule_weights_by_mode_operator_group.get(mode_name, {}).values():
        for rule_name, weight in operator_rules.get(semantic_group, {}).items():
            aggregated[str(rule_name)] += int(weight)
    if aggregated:
        return {rule_name: aggregated[rule_name] for rule_name in sorted(aggregated)}

    fallback_rule_names = _available_rule_names(mode_name=mode_name, semantic_group=semantic_group)
    return {rule_name: 1 for rule_name in fallback_rule_names}


def _available_rule_names(*, mode_name: str, semantic_group: str) -> tuple[str, ...]:
    rule_names = []
    for rule_name in RULE_SPEC_BY_NAME:
        family = _rule_family(rule_name)
        group = _semantic_group(rule_name)
        if group != semantic_group:
            continue
        if semantic_group == "join_like":
            if family == "join":
                rule_names.append(rule_name)
            continue
        if family == mode_name:
            rule_names.append(rule_name)
    return tuple(sorted(rule_names))


def _build_example_operator_sequence(
    *,
    prompt_order: tuple[str, ...],
    query_operator: str,
    example_count: int,
    query_operator_in_examples: bool,
    same_operator_example_count: int,
    rng: random.Random,
) -> tuple[str, ...] | None:
    if query_operator_in_examples:
        example_distinct_order = list(prompt_order)
    else:
        example_distinct_order = [operator for operator in prompt_order if operator != query_operator]

    if not example_distinct_order:
        return None

    counts = {operator: 1 for operator in example_distinct_order}
    if query_operator_in_examples:
        if same_operator_example_count <= 0:
            return None
        counts[query_operator] = same_operator_example_count

    minimum_count = sum(counts.values())
    if minimum_count > example_count:
        return None

    for _ in range(example_count - minimum_count):
        selected_operator = rng.choice(example_distinct_order)
        counts[selected_operator] += 1

    sequence = list(example_distinct_order)
    tail: list[str] = []
    for operator in example_distinct_order:
        tail.extend([operator] * (counts[operator] - 1))
    rng.shuffle(tail)
    return tuple(sequence + tail)


def _generate_query_bundle(
    *,
    operator: str,
    rule_name: str,
    mode_name: str,
    query_group: str,
    target_difficulty: str,
    query_operator_in_examples: bool,
    same_operator_example_count: int,
    used_expressions: set[str],
    rng: random.Random,
) -> tuple[list[tuple[str, str]], str | None, str | None]:
    if not query_operator_in_examples:
        return _sample_query_without_examples(
            operator=operator,
            rule_name=rule_name,
            used_expressions=used_expressions,
            rng=rng,
        )

    for _ in range(LOCAL_BUNDLE_MAX_ATTEMPTS):
        local_bundle = _sample_local_query_candidate(
            operator=operator,
            rule_name=rule_name,
            same_operator_example_count=same_operator_example_count,
            used_expressions=used_expressions,
            rng=rng,
        )
        if local_bundle is None:
            continue
        local_examples, sampled_query = local_bundle
        if _local_query_bundle_is_valid(
            operator=operator,
            rule_name=rule_name,
            mode_name=mode_name,
            query_group=query_group,
            target_difficulty=target_difficulty,
            local_examples=local_examples,
            sampled_query=sampled_query,
        ):
            return local_examples, sampled_query.expression, sampled_query.output
    return [], None, None


def _sample_query_without_examples(
    *,
    operator: str,
    rule_name: str,
    used_expressions: set[str],
    rng: random.Random,
) -> tuple[list[tuple[str, str]], str | None, str | None]:
    sampled_query = _sample_expression_for_rule(
        operator=operator,
        rule_name=rule_name,
        used_expressions=used_expressions,
        rng=rng,
    )
    if sampled_query is None:
        return [], None, None
    return [], sampled_query.expression, sampled_query.output


def _sample_local_query_candidate(
    *,
    operator: str,
    rule_name: str,
    same_operator_example_count: int,
    used_expressions: set[str],
    rng: random.Random,
) -> tuple[list[tuple[str, str]], _SampledExpression] | None:
    local_used_expressions = set(used_expressions)
    sampled_query = _sample_expression_for_rule(
        operator=operator,
        rule_name=rule_name,
        used_expressions=local_used_expressions,
        rng=rng,
    )
    if sampled_query is None:
        return None
    local_used_expressions.add(sampled_query.expression)

    local_examples: list[tuple[str, str]] = []
    for _example_index in range(same_operator_example_count):
        sampled_example = _sample_expression_for_rule(
            operator=operator,
            rule_name=rule_name,
            used_expressions=local_used_expressions,
            rng=rng,
        )
        if sampled_example is None:
            return None
        local_examples.append((sampled_example.expression, sampled_example.output))
        local_used_expressions.add(sampled_example.expression)
    return local_examples, sampled_query


def _local_query_bundle_is_valid(
    *,
    operator: str,
    rule_name: str,
    mode_name: str,
    query_group: str,
    target_difficulty: str,
    local_examples: list[tuple[str, str]],
    sampled_query: _SampledExpression,
) -> bool:
    prompt = "\n".join(
        [
            PROMPT_HEADER,
            *[f"{expression} = {output}" for expression, output in local_examples],
            f"Now, determine the result for: {sampled_query.expression}",
        ]
    )
    analyzed = analyze_equation_transformation_problem(prompt=prompt, answer=sampled_query.output)
    if analyzed["parse_status"] != "ok":
        return False
    if analyzed["difficulty_bucket"] != target_difficulty:
        return False
    resolution = resolve_numeric_24_prompt(prompt=prompt, answer=sampled_query.output)
    if resolution is None:
        return False
    mode_matches = (resolution.mode_name or "") == mode_name
    # join_like は query operator だけの local prompt では mode を特定できず、
    # full prompt になって初めて normal/flip が確定する。
    if query_group == "join_like":
        mode_matches = True
    return (
        mode_matches
        and resolution.query_operator == operator
        and resolution.selected_query_candidate.rule_name == rule_name
        and resolution.selected_query_candidate.semantic_group == query_group
    )


def _generate_examples_for_operator(
    *,
    operator: str,
    rule_name: str,
    count: int,
    used_expressions: set[str],
    rng: random.Random,
) -> tuple[tuple[str, str], ...] | None:
    examples: list[tuple[str, str]] = []
    local_used_expressions = set(used_expressions)
    for _ in range(count):
        sampled = _sample_expression_for_rule(
            operator=operator,
            rule_name=rule_name,
            used_expressions=local_used_expressions,
            rng=rng,
        )
        if sampled is None:
            return None
        examples.append((sampled.expression, sampled.output))
        local_used_expressions.add(sampled.expression)
    return tuple(examples)


def _sample_expression_for_rule(
    *,
    operator: str,
    rule_name: str,
    used_expressions: set[str],
    rng: random.Random,
) -> _SampledExpression | None:
    rule_spec = RULE_SPEC_BY_NAME[rule_name]
    for _ in range(MAX_EXPRESSION_SAMPLE_ATTEMPTS):
        left = f"{rng.randrange(100):02d}"
        right = f"{rng.randrange(100):02d}"
        expression = f"{left}{operator}{right}"
        if expression in used_expressions:
            continue
        output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=rule_spec.parse_name,
            operation_name=rule_spec.operation_name,
            format_name=rule_spec.format_name,
        )
        if output is None:
            continue
        return _SampledExpression(expression=expression, output=output)
    return None


def _verify_problem(problem: EquationTransformationNumericProblem) -> bool:
    prompt = render_equation_transformation_numeric_prompt(problem)
    analyzed = analyze_equation_transformation_problem(prompt=prompt, answer=problem.answer)
    if not _analysis_matches_problem(problem, analyzed):
        return False

    resolution = resolve_numeric_24_prompt(prompt=prompt, answer=problem.answer)
    if resolution is None:
        return False
    return _resolution_matches_problem(problem, resolution)


def _analysis_matches_problem(
    problem: EquationTransformationNumericProblem,
    analyzed: dict[str, object],
) -> bool:
    if analyzed["parse_status"] != "ok":
        return False
    return (
        analyzed["difficulty_bucket"] == problem.difficulty_bucket
        and int(analyzed["example_count"]) == problem.skeleton.example_count
        and int(analyzed["distinct_operator_count"]) == problem.skeleton.distinct_operator_count
        and bool(analyzed["query_operator_in_examples"]) == problem.skeleton.query_operator_in_examples
        and int(analyzed["same_operator_example_count"]) == problem.skeleton.same_operator_example_count
    )


def _resolution_matches_problem(problem: EquationTransformationNumericProblem, resolution: object) -> bool:
    if (resolution.mode_name or "") != problem.mode_name:
        return False
    if resolution.query_operator != problem.query_operator:
        return False
    if tuple(resolution.prompt_order) != problem.prompt_order:
        return False
    if resolution.selected_query_candidate.rule_name != problem.query_rule_name:
        return False
    if resolution.selected_query_candidate.semantic_group != problem.query_group:
        return False
    expected_assignments = {
        assignment.operator: (assignment.semantic_group, assignment.rule_name)
        for assignment in problem.assignments
    }
    actual_assignments = {
        candidate.target_operator: (candidate.semantic_group, candidate.rule_name)
        for candidate in resolution.selected_assignment.selected_candidates
    }
    return expected_assignments == actual_assignments


def _sample_weighted_profile(
    profiles: list[dict[str, object]],
    rng: random.Random,
) -> dict[str, object]:
    return rng.choices(
        profiles,
        weights=[int(profile["weight"]) for profile in profiles],
        k=1,
    )[0]


def _sample_weighted_key(
    weights_by_key: dict[object, int],
    rng: random.Random,
) -> object:
    normalized_items = [
        (key, int(weight))
        for key, weight in sorted(weights_by_key.items(), key=lambda item: str(item[0]))
        if int(weight) > 0
    ]
    if not normalized_items:
        raise ValueError("重み付きサンプリング候補が空です。")
    keys = [key for key, _weight in normalized_items]
    weights = [weight for _key, weight in normalized_items]
    return rng.choices(keys, weights=weights, k=1)[0]


__all__ = [
    "EquationTransformationNumericAssignment",
    "EquationTransformationNumericProblem",
    "EquationTransformationNumericSkeleton",
    "generate_equation_transformation_numeric_problem",
    "load_equation_transformation_numeric_generation_prior",
    "load_train_equation_transformation_problem_signatures",
    "problem_signature",
    "render_equation_transformation_numeric_prompt",
    "sample_equation_transformation_numeric_difficulty",
]
