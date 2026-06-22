from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

QUERY_PREFIX = "Now, determine the result for:"
NUMERIC_EXPRESSION_PATTERN = re.compile(r"^\d{2}[^\d]\d{2}$")


@dataclass(frozen=True)
class NumericDslExpression:
    """numeric expression 1 個分の分解結果を保持する。"""

    text: str
    operator: str
    left_text: str
    right_text: str


@dataclass(frozen=True)
class NumericDslOperands:
    """parse 後の左右オペランドを保持する。"""

    left_text: str
    right_text: str

    @property
    def left_value(self) -> int:
        return int(self.left_text)

    @property
    def right_value(self) -> int:
        return int(self.right_text)


@dataclass(frozen=True)
class NumericDslParse:
    """parse 軸 1 個分を表す。"""

    name: str
    apply: Callable[[NumericDslExpression], NumericDslOperands]


@dataclass(frozen=True)
class NumericDslOperation:
    """operation 軸 1 個分を表す。"""

    name: str
    apply: Callable[[NumericDslOperands], int | str | None]


@dataclass(frozen=True)
class NumericDslFormat:
    """format 軸 1 個分を表す。"""

    name: str
    render: Callable[[int | str, str], str | None]


@dataclass(frozen=True)
class NumericDslSolution:
    """1 つの prompt に対して整合した DSL 解を表す。"""

    parse_name: str
    operation_name: str
    format_name: str
    query_output: str

    @property
    def solution_key(self) -> str:
        return f"{self.parse_name}|{self.operation_name}|{self.format_name}"


@dataclass(frozen=True)
class NumericDslPromptAnalysis:
    """prompt 1 件ぶんの解析結果を保持する。"""

    prompt: str
    answer: str | None
    query_expression: str
    query_operator: str
    same_operator_example_count: int
    same_operator_example_expressions: tuple[str, ...]
    solutions: tuple[NumericDslSolution, ...]


@dataclass(frozen=True)
class NumericDslDatasetAnalysis:
    """dataset 全体の解析結果をまとめる。"""

    results_frame: pd.DataFrame
    solutions_frame: pd.DataFrame
    unresolved_frame: pd.DataFrame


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


def parse_numeric_expression(expression: str) -> NumericDslExpression:
    """`AB⊕CD` 形式の expression を分解する。"""

    if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is None:
        raise ValueError(f"numeric expression ではありません: {expression}")
    return NumericDslExpression(
        text=expression,
        operator=expression[2],
        left_text=expression[:2],
        right_text=expression[3:],
    )


def is_equation_transformation_numeric_prompt(prompt: str) -> bool:
    """equation_transformation の numeric family かどうかを返す。"""

    prompt_lower = prompt.lower()
    if "equation" not in prompt_lower and "solve for" not in prompt_lower:
        return False
    parsed = _parse_prompt(prompt)
    if parsed is None:
        return False
    examples, _query = parsed
    if not examples:
        return False
    first_lhs = examples[0][0]
    if not first_lhs:
        return False
    return first_lhs[0].isdigit()


def _build_parses() -> tuple[NumericDslParse, ...]:
    return (
        NumericDslParse(
            name="AB_CD",
            apply=lambda expression: NumericDslOperands(
                left_text=expression.left_text,
                right_text=expression.right_text,
            ),
        ),
        NumericDslParse(
            name="AB_DC",
            apply=lambda expression: NumericDslOperands(
                left_text=expression.left_text,
                right_text=expression.right_text[::-1],
            ),
        ),
        NumericDslParse(
            name="BA_CD",
            apply=lambda expression: NumericDslOperands(
                left_text=expression.left_text[::-1],
                right_text=expression.right_text,
            ),
        ),
        NumericDslParse(
            name="BA_DC",
            apply=lambda expression: NumericDslOperands(
                left_text=expression.left_text[::-1],
                right_text=expression.right_text[::-1],
            ),
        ),
    )


def _build_operations() -> tuple[NumericDslOperation, ...]:
    return (
        NumericDslOperation(
            name="concat_lr",
            apply=lambda operands: operands.left_text + operands.right_text,
        ),
        NumericDslOperation(
            name="concat_rl",
            apply=lambda operands: operands.right_text + operands.left_text,
        ),
        NumericDslOperation(
            name="add",
            apply=lambda operands: operands.left_value + operands.right_value,
        ),
        NumericDslOperation(
            name="add_p1",
            apply=lambda operands: operands.left_value + operands.right_value + 1,
        ),
        NumericDslOperation(
            name="add_m1",
            apply=lambda operands: operands.left_value + operands.right_value - 1,
        ),
        NumericDslOperation(
            name="sub_lr",
            apply=lambda operands: operands.left_value - operands.right_value,
        ),
        NumericDslOperation(
            name="sub_rl",
            apply=lambda operands: operands.right_value - operands.left_value,
        ),
        NumericDslOperation(
            name="abs_sub",
            apply=lambda operands: abs(operands.left_value - operands.right_value),
        ),
        NumericDslOperation(
            name="mul",
            apply=lambda operands: operands.left_value * operands.right_value,
        ),
        NumericDslOperation(
            name="mul_p1",
            apply=lambda operands: operands.left_value * operands.right_value + 1,
        ),
        NumericDslOperation(
            name="mul_m1",
            apply=lambda operands: operands.left_value * operands.right_value - 1,
        ),
        NumericDslOperation(
            name="mod",
            apply=lambda operands: (
                None
                if operands.right_value == 0
                else operands.left_value % operands.right_value
            ),
        ),
        NumericDslOperation(
            name="max_mod_min",
            apply=lambda operands: (
                None
                if min(operands.left_value, operands.right_value) == 0
                else max(operands.left_value, operands.right_value)
                % min(operands.left_value, operands.right_value)
            ),
        ),
    )


def _negative_sign_token(operator: str) -> str:
    """負値の符号として出す文字を返す。"""

    return "-" if operator == "-" else operator


def _render_raw(value: int | str, operator: str) -> str:
    """値をそのまま文字列化する。負値は operator を符号として使う。"""

    if not isinstance(value, int):
        return str(value)
    if value >= 0:
        return str(value)
    return f"{_negative_sign_token(operator)}{abs(value)}"


def _render_rev(value: int | str, _operator: str) -> str | None:
    """非負整数の数字列を反転する。"""

    if not isinstance(value, int) or value < 0:
        return None
    return str(value)[::-1]


def _render_sign_prefix_rev(value: int | str, operator: str) -> str | None:
    """整数の絶対値だけを反転し、負値の符号位置は前置のまま保つ。"""

    if not isinstance(value, int):
        return None
    if value >= 0:
        return str(value)[::-1]
    return f"{_negative_sign_token(operator)}{str(abs(value))[::-1]}"


def _render_zpad2(value: int | str, operator: str) -> str | None:
    """整数結果を 2 桁ゼロ埋めする。負値は operator を符号として使う。"""

    if not isinstance(value, int):
        return None
    if value < 0:
        return f"{_negative_sign_token(operator)}{abs(value):02d}"
    return f"{value:02d}"


def _render_neg_prefix_rev(value: int | str, operator: str) -> str | None:
    """負整数の絶対値を反転し、符号位置には operator を使う。"""

    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    if value > 0:
        return None
    return f"{_negative_sign_token(operator)}{str(abs(value))[::-1]}"


def _render_always_prefix_rev(value: int | str, operator: str) -> str | None:
    """整数の符号に関係なく、反転した絶対値へ符号トークンを前置する。"""

    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{_negative_sign_token(operator)}{str(abs(value))[::-1]}"


def _render_sign_prefix_raw(value: int | str, operator: str) -> str | None:
    """非ゼロ整数の絶対値へ operator prefix を付ける。ゼロは符号なし。"""

    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{operator}{abs(value)}"


def _render_sign_prefix_zpad2(value: int | str, operator: str) -> str | None:
    """非ゼロ整数の絶対値へ operator prefix と 2 桁ゼロ埋めを適用する。"""

    if not isinstance(value, int):
        return None
    if value == 0:
        return "00"
    return f"{operator}{str(abs(value)).zfill(2)}"


def _render_neg_suffix_rev(value: int | str, operator: str) -> str | None:
    """非ゼロ整数の絶対値を反転し、その後ろへ operator を付ける。ゼロは符号なし。"""

    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{str(abs(value))[::-1]}{operator}"


def _render_always_suffix_rev(value: int | str, operator: str) -> str | None:
    """整数の符号に関係なく、反転した絶対値の後ろへ operator を付ける。"""

    if not isinstance(value, int):
        return None
    if value == 0:
        return "0"
    return f"{str(abs(value))[::-1]}{operator}"


def _render_rev_or_neg_suffix(value: int | str, operator: str) -> str | None:
    """非負なら反転だけ、負なら反転した絶対値の後ろへ operator を付ける。"""

    if not isinstance(value, int):
        return None
    if value >= 0:
        return str(value)[::-1]
    return f"{str(abs(value))[::-1]}{operator}"


def _build_formats() -> tuple[NumericDslFormat, ...]:
    return (
        NumericDslFormat(name="raw", render=_render_raw),
        NumericDslFormat(name="rev", render=_render_rev),
        NumericDslFormat(name="sign_prefix_rev", render=_render_sign_prefix_rev),
        NumericDslFormat(name="zpad2", render=_render_zpad2),
        NumericDslFormat(name="neg_prefix_rev", render=_render_neg_prefix_rev),
        NumericDslFormat(name="always_prefix_rev", render=_render_always_prefix_rev),
        NumericDslFormat(name="sign_prefix_raw", render=_render_sign_prefix_raw),
        NumericDslFormat(name="sign_prefix_zpad2", render=_render_sign_prefix_zpad2),
        NumericDslFormat(name="neg_suffix_rev", render=_render_neg_suffix_rev),
        NumericDslFormat(name="always_suffix_rev", render=_render_always_suffix_rev),
        NumericDslFormat(name="rev_or_neg_suffix", render=_render_rev_or_neg_suffix),
    )


PARSE_SPECS = _build_parses()
OPERATION_SPECS = _build_operations()
FORMAT_SPECS = _build_formats()


def evaluate_numeric_dsl_combo(
    expression: str,
    *,
    parse_name: str,
    operation_name: str,
    format_name: str,
) -> str | None:
    """単一 expression に DSL 組合せを適用する。"""

    parsed_expression = parse_numeric_expression(expression)
    parse_spec = next(spec for spec in PARSE_SPECS if spec.name == parse_name)
    operation_spec = next(spec for spec in OPERATION_SPECS if spec.name == operation_name)
    format_spec = next(spec for spec in FORMAT_SPECS if spec.name == format_name)

    operands = parse_spec.apply(parsed_expression)
    operation_value = operation_spec.apply(operands)
    if operation_value is None:
        return None
    return format_spec.render(operation_value, parsed_expression.operator)


def analyze_numeric_dsl_prompt(prompt: str, answer: str | None = None) -> NumericDslPromptAnalysis:
    """prompt 1 件に対して整合する全 DSL 解を列挙する。"""

    parsed = _parse_prompt(prompt)
    if parsed is None:
        raise ValueError("prompt から例題と query を抽出できません。")
    examples, query_expression = parsed
    query = parse_numeric_expression(query_expression)
    same_operator_examples = tuple(
        expression
        for expression, _output in examples
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == query.operator
    )
    same_operator_pairs = tuple(
        (expression, output)
        for expression, output in examples
        if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == query.operator
    )

    solutions: list[NumericDslSolution] = []
    for parse_spec in PARSE_SPECS:
        for operation_spec in OPERATION_SPECS:
            for format_spec in FORMAT_SPECS:
                ok = True
                for expression, expected_output in same_operator_pairs:
                    actual_output = evaluate_numeric_dsl_combo(
                        expression,
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                    )
                    if actual_output != expected_output:
                        ok = False
                        break
                if not ok:
                    continue
                query_output = evaluate_numeric_dsl_combo(
                    query_expression,
                    parse_name=parse_spec.name,
                    operation_name=operation_spec.name,
                    format_name=format_spec.name,
                )
                if query_output is None:
                    continue
                if answer is not None and query_output != answer:
                    continue
                solutions.append(
                    NumericDslSolution(
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                        query_output=query_output,
                    )
                )

    solutions.sort(
        key=lambda solution: (
            solution.parse_name,
            solution.operation_name,
            solution.format_name,
            solution.query_output,
        )
    )
    return NumericDslPromptAnalysis(
        prompt=prompt,
        answer=answer,
        query_expression=query_expression,
        query_operator=query.operator,
        same_operator_example_count=len(same_operator_examples),
        same_operator_example_expressions=same_operator_examples,
        solutions=tuple(solutions),
    )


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


def _build_operator_solution_records(
    *,
    row_id: object,
    analysis: NumericDslPromptAnalysis,
    examples: list[tuple[str, str]],
    answer: str | None,
) -> list[dict[str, object]]:
    """1 問ぶんの operator 別 solution records を組み立てる。"""

    query_expression = analysis.query_expression
    query = parse_numeric_expression(query_expression)
    solution_records: list[dict[str, object]] = []

    for target_operator in _ordered_prompt_operators(examples, query.operator):
        operator_example_pairs = [
            (expression, output)
            for expression, output in examples
            if NUMERIC_EXPRESSION_PATTERN.fullmatch(expression) is not None and expression[2] == target_operator
        ]
        row_pairs = list(operator_example_pairs)
        validation_pairs = list(operator_example_pairs)
        if query.operator == target_operator:
            row_pairs.append((query_expression, answer))
            if answer is not None:
                validation_pairs.append((query_expression, answer))

        for parse_spec in PARSE_SPECS:
            for operation_spec in OPERATION_SPECS:
                for format_spec in FORMAT_SPECS:
                    if not _is_compatible_operator_solution(
                        validation_pairs=validation_pairs,
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                    ):
                        continue
                    predicted_outputs = _predict_operator_outputs(
                        row_pairs=row_pairs,
                        parse_name=parse_spec.name,
                        operation_name=operation_spec.name,
                        format_name=format_spec.name,
                    )
                    if predicted_outputs is None:
                        continue
                    solution_records.append(
                        {
                            "id": row_id,
                            "target_operator": target_operator,
                            "expressions": [expression for expression, _output in row_pairs],
                            "outputs": predicted_outputs,
                            "parse_name": parse_spec.name,
                            "operation_name": operation_spec.name,
                            "format_name": format_spec.name,
                            "solution_key": f"{parse_spec.name}|{operation_spec.name}|{format_spec.name}",
                            "target_operator_example_count": len(operator_example_pairs),
                        }
                    )
    return solution_records


def _is_compatible_operator_solution(
    *,
    validation_pairs: list[tuple[str, str | None]],
    parse_name: str,
    operation_name: str,
    format_name: str,
) -> bool:
    """与えた式集合に整合する組合せかどうかを返す。"""

    for expression, expected_output in validation_pairs:
        actual_output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=parse_name,
            operation_name=operation_name,
            format_name=format_name,
        )
        if actual_output != expected_output:
            return False
    return True


def _predict_operator_outputs(
    *,
    row_pairs: list[tuple[str, str | None]],
    parse_name: str,
    operation_name: str,
    format_name: str,
) -> list[str] | None:
    """row に載せる式列に対する予測出力を返す。"""

    predicted_outputs: list[str] = []
    for expression, _expected_output in row_pairs:
        predicted_output = evaluate_numeric_dsl_combo(
            expression,
            parse_name=parse_name,
            operation_name=operation_name,
            format_name=format_name,
        )
        if predicted_output is None:
            return None
        predicted_outputs.append(predicted_output)
    return predicted_outputs


def analyze_numeric_dsl_problem_frame(problem_frame: pd.DataFrame) -> NumericDslDatasetAnalysis:
    """DataFrame 全体に対して numeric DSL 解析を実行する。"""

    result_records: list[dict[str, object]] = []
    solution_records: list[dict[str, object]] = []
    unresolved_records: list[dict[str, object]] = []
    unresolved_columns = [
        "id",
        "prompt",
        "answer",
        "query_expression",
        "query_operator",
        "same_operator_example_count",
        "same_operator_example_expressions",
    ]

    for row in problem_frame.to_dict(orient="records"):
        prompt = str(row["prompt"])
        if not is_equation_transformation_numeric_prompt(prompt):
            continue
        parsed_prompt = _parse_prompt(prompt)
        if parsed_prompt is None:
            continue
        examples, _query_expression = parsed_prompt
        answer_value = row.get("answer")
        answer = None if answer_value is None or pd.isna(answer_value) else str(answer_value)
        analysis = analyze_numeric_dsl_prompt(prompt=prompt, answer=answer)
        query_outputs = sorted({solution.query_output for solution in analysis.solutions})
        result_record = {
            "id": row.get("id"),
            "prompt": prompt,
            "answer": answer,
            "query_expression": analysis.query_expression,
            "query_operator": analysis.query_operator,
            "same_operator_example_count": analysis.same_operator_example_count,
            "same_operator_example_expressions": list(analysis.same_operator_example_expressions),
            "num_solutions": len(analysis.solutions),
            "solution_keys": [solution.solution_key for solution in analysis.solutions],
            "query_outputs": query_outputs,
        }
        result_records.append(result_record)
        solution_records.extend(
            _build_operator_solution_records(
                row_id=row.get("id"),
                analysis=analysis,
                examples=examples,
                answer=answer,
            )
        )
        if not analysis.solutions:
            unresolved_records.append(result_record)

    results_frame = pd.DataFrame(result_records)
    solutions_frame = pd.DataFrame(solution_records)
    unresolved_frame = pd.DataFrame(unresolved_records, columns=unresolved_columns)
    return NumericDslDatasetAnalysis(
        results_frame=results_frame,
        solutions_frame=solutions_frame,
        unresolved_frame=unresolved_frame,
    )


def load_problem_frame(problem_path: str | Path) -> pd.DataFrame:
    """問題 CSV を DataFrame として読む。"""

    return pd.read_csv(Path(problem_path))


__all__ = [
    "FORMAT_SPECS",
    "OPERATION_SPECS",
    "PARSE_SPECS",
    "NumericDslDatasetAnalysis",
    "NumericDslPromptAnalysis",
    "NumericDslSolution",
    "analyze_numeric_dsl_problem_frame",
    "analyze_numeric_dsl_prompt",
    "evaluate_numeric_dsl_combo",
    "is_equation_transformation_numeric_prompt",
    "load_problem_frame",
    "parse_numeric_expression",
]
