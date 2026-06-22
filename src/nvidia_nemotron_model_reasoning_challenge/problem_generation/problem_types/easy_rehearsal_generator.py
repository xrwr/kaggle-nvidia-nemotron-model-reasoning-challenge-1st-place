from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from nvidia_nemotron_model_reasoning_challenge.solver import (
    classify_puzzle,
    solve_physics_gravity,
    solve_roman_numeral,
    solve_unit_conversion,
)
from nvidia_nemotron_model_reasoning_challenge.solver.roman_numeral import ROMAN_TABLE


@dataclass(frozen=True, slots=True)
class EasyRehearsalGenerationPrior:
    """easy rehearsal generator が使う empirical prior。"""

    source_path: Path
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True, slots=True)
class EasyRehearsalProblem:
    """easy rehearsal family の生成済み問題。"""

    problem_type: str
    prompt: str
    answer: str
    signature: str
    example_count: int
    metadata: dict[str, object]


def load_easy_rehearsal_generation_prior(path: Path) -> EasyRehearsalGenerationPrior:
    """record_stats.csv を empirical prior として読み込む。"""

    with path.open(newline="", encoding="utf-8") as file:
        rows = tuple(dict(row) for row in csv.DictReader(file))
    if not rows:
        raise ValueError(f"easy rehearsal prior が空です: {path}")
    return EasyRehearsalGenerationPrior(source_path=path, rows=rows)


def generate_unit_conversion_problem(
    *,
    prior: EasyRehearsalGenerationPrior,
    random_seed: int,
    index: int,
) -> EasyRehearsalProblem:
    """unit_conversion の synthetic 問題を生成する。"""

    rng = random.Random(random_seed + index * 1009)
    row = dict(rng.choice(prior.rows))
    example_count = int(row["example_count"])
    factor = Decimal(row["factor_median"])
    input_places = _load_places_distribution(row["example_input_decimal_places_json"])
    output_places = _load_places_distribution(row["example_output_decimal_places_json"])
    query_places = int(row["query_decimal_places"])

    examples: list[tuple[str, str]] = []
    used_inputs: set[str] = set()
    for _ in range(example_count):
        input_value = _sample_unique_decimal(
            rng=rng,
            low=Decimal("5.00"),
            high=Decimal("49.99"),
            decimal_places=_sample_weighted_int(input_places, rng),
            used_values=used_inputs,
        )
        output_value = _quantize_decimal(
            input_value * factor,
            decimal_places=_sample_weighted_int(output_places, rng),
        )
        examples.append((_format_decimal(input_value), _format_decimal(output_value)))

    query_value = _sample_unique_decimal(
        rng=rng,
        low=Decimal("5.00"),
        high=Decimal("49.99"),
        decimal_places=query_places,
        used_values=used_inputs,
    )
    draft = EasyRehearsalProblem(
        problem_type="unit_conversion",
        prompt="",
        answer="",
        signature="",
        example_count=example_count,
        metadata={
            "factor": float(factor),
            "source_id": row.get("source_id", ""),
            "query_value": _format_decimal(query_value),
        },
    )
    prompt = render_unit_conversion_prompt_with_values(examples=examples, query_value=_format_decimal(query_value))
    answer = solve_unit_conversion(prompt)
    if answer is None:
        raise ValueError("生成した unit_conversion prompt を solver が解けません。")
    return _replace_problem(draft, prompt=prompt, answer=answer, signature=_signature("unit_conversion", examples, query_value))


def generate_physics_gravity_problem(
    *,
    prior: EasyRehearsalGenerationPrior,
    random_seed: int,
    index: int,
) -> EasyRehearsalProblem:
    """physics_gravity の synthetic 問題を生成する。"""

    rng = random.Random(random_seed + index * 1009)
    row = dict(rng.choice(prior.rows))
    example_count = int(row["example_count"])
    k_value = Decimal(row["k_median"])
    time_places = _load_places_distribution(row["example_time_decimal_places_json"])
    distance_places = _load_places_distribution(row["example_distance_decimal_places_json"])
    query_places = int(row["query_decimal_places"])

    examples: list[tuple[str, str]] = []
    used_times: set[str] = set()
    for _ in range(example_count):
        time_value = _sample_unique_decimal(
            rng=rng,
            low=Decimal("1.00"),
            high=Decimal("5.00"),
            decimal_places=_sample_weighted_int(time_places, rng),
            used_values=used_times,
        )
        distance_value = _quantize_decimal(
            k_value * time_value * time_value,
            decimal_places=_sample_weighted_int(distance_places, rng),
        )
        examples.append((_format_decimal(time_value), _format_decimal(distance_value)))

    query_value = _sample_unique_decimal(
        rng=rng,
        low=Decimal("1.00"),
        high=Decimal("5.00"),
        decimal_places=query_places,
        used_values=used_times,
    )
    draft = EasyRehearsalProblem(
        problem_type="physics_gravity",
        prompt="",
        answer="",
        signature="",
        example_count=example_count,
        metadata={
            "k": float(k_value),
            "g": float(k_value * Decimal("2")),
            "source_id": row.get("source_id", ""),
            "query_value": _format_decimal(query_value),
        },
    )
    prompt = render_physics_gravity_prompt_with_values(examples=examples, query_value=_format_decimal(query_value))
    answer = solve_physics_gravity(prompt)
    if answer is None:
        raise ValueError("生成した physics_gravity prompt を solver が解けません。")
    return _replace_problem(draft, prompt=prompt, answer=answer, signature=_signature("physics_gravity", examples, query_value))


def generate_numeral_system_problem(
    *,
    prior: EasyRehearsalGenerationPrior,
    random_seed: int,
    index: int,
) -> EasyRehearsalProblem:
    """numeral_system の synthetic 問題を生成する。"""

    rng = random.Random(random_seed + index * 1009)
    row = dict(rng.choice(prior.rows))
    example_count = int(row["example_count"])
    query_number = _sample_number_for_bucket(str(row["query_number_bucket"]), rng)
    answer = to_roman(query_number)
    candidates = [number for number in range(1, 101) if number != query_number]
    example_numbers = rng.sample(candidates, example_count)
    examples = [(number, to_roman(number)) for number in example_numbers]
    prompt = render_numeral_system_prompt_with_values(examples=examples, query_number=query_number)
    solver_answer = solve_roman_numeral(prompt)
    if solver_answer != answer:
        raise ValueError("生成した numeral_system prompt を solver が解けません。")
    signature = f"numeral_system|{query_number}|{'|'.join(str(number) for number in sorted(example_numbers))}"
    return EasyRehearsalProblem(
        problem_type="numeral_system",
        prompt=prompt,
        answer=answer,
        signature=signature,
        example_count=example_count,
        metadata={
            "source_id": row.get("source_id", ""),
            "query_value": str(query_number),
            "example_values_json": json.dumps(example_numbers, ensure_ascii=False),
            "example_outputs_json": json.dumps([numeral for _number, numeral in examples], ensure_ascii=False),
            "query_number_bucket": row["query_number_bucket"],
        },
    )


def render_unit_conversion_prompt(problem: EasyRehearsalProblem) -> str:
    """unit_conversion 問題の prompt を返す。"""

    return problem.prompt


def render_physics_gravity_prompt(problem: EasyRehearsalProblem) -> str:
    """physics_gravity 問題の prompt を返す。"""

    return problem.prompt


def render_unit_conversion_prompt_with_values(*, examples: list[tuple[str, str]], query_value: str) -> str:
    """値の組から unit_conversion prompt を組み立てる。"""

    lines = [
        "In Alice's Wonderland, a secret unit conversion is applied to measurements. For example:",
        *(f"{input_value} m becomes {output_value}" for input_value, output_value in examples),
        f"Now, convert the following measurement: {query_value} m",
    ]
    return "\n".join(lines) + "\n"


def render_physics_gravity_prompt_with_values(*, examples: list[tuple[str, str]], query_value: str) -> str:
    """値の組から physics_gravity prompt を組み立てる。"""

    lines = [
        "In Alice's Wonderland, the gravitational constant has been secretly changed. Here are some example observations:",
        *(f"For t = {time_value}s, distance = {distance_value} m" for time_value, distance_value in examples),
        f"Now, determine the falling distance for t = {query_value}s given d = 0.5*g*t^2.",
    ]
    return "\n".join(lines) + "\n"


def render_numeral_system_prompt_with_values(*, examples: list[tuple[int, str]], query_number: int) -> str:
    """値の組から numeral_system prompt を組み立てる。"""

    lines = [
        "In Alice's Wonderland, numbers are secretly converted into a different numeral system. Some examples are given below:",
        *(f"{number} -> {numeral}" for number, numeral in examples),
        f"Now, write the number {query_number} in the Wonderland numeral system.",
    ]
    return "\n".join(lines) + "\n"


def to_roman(number: int) -> str:
    """1 以上の整数を Roman numeral に変換する。"""

    if number <= 0:
        raise ValueError(f"Roman numeral に変換できない値です: {number}")
    pieces: list[str] = []
    remaining = number
    for value, symbol in ROMAN_TABLE:
        while remaining >= value:
            pieces.append(symbol)
            remaining -= value
    return "".join(pieces)


def load_train_easy_rehearsal_problem_signatures(train_source_file: Path, *, problem_type: str) -> set[str]:
    """train.csv から easy family の prompt signature を作る。"""

    signatures: set[str] = set()
    if not train_source_file.exists():
        return signatures
    with train_source_file.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            prompt = row.get("prompt", "")
            if classify_puzzle(prompt) != problem_type:
                continue
            signatures.add(prompt.strip())
    return signatures


def _replace_problem(problem: EasyRehearsalProblem, *, prompt: str, answer: str, signature: str) -> EasyRehearsalProblem:
    """frozen dataclass の一部を差し替えた problem を返す。"""

    return EasyRehearsalProblem(
        problem_type=problem.problem_type,
        prompt=prompt,
        answer=answer,
        signature=signature,
        example_count=problem.example_count,
        metadata=problem.metadata,
    )


def _load_places_distribution(raw_json: str) -> dict[int, int]:
    """小数桁分布 JSON を int dict として読む。"""

    raw = json.loads(raw_json)
    return {int(key): int(value) for key, value in raw.items() if int(value) > 0}


def _sample_weighted_int(weights: dict[int, int], rng: random.Random) -> int:
    """重み付きで int key をサンプルする。"""

    total = sum(weights.values())
    threshold = rng.randint(1, total)
    cumulative = 0
    for key, weight in sorted(weights.items()):
        cumulative += weight
        if threshold <= cumulative:
            return key
    raise RuntimeError("重み付きサンプルに失敗しました。")


def _sample_unique_decimal(
    *,
    rng: random.Random,
    low: Decimal,
    high: Decimal,
    decimal_places: int,
    used_values: set[str],
) -> Decimal:
    """指定範囲から未使用 Decimal をサンプルする。"""

    for _ in range(128):
        value = _sample_decimal(rng=rng, low=low, high=high, decimal_places=decimal_places)
        text = _format_decimal(value)
        if text not in used_values:
            used_values.add(text)
            return value
    raise ValueError("未使用の Decimal 値をサンプルできません。")


def _sample_decimal(*, rng: random.Random, low: Decimal, high: Decimal, decimal_places: int) -> Decimal:
    """小数桁数を固定して Decimal をサンプルする。"""

    scale = Decimal(10) ** decimal_places
    low_int = int((low * scale).to_integral_value(rounding=ROUND_HALF_UP))
    high_int = int((high * scale).to_integral_value(rounding=ROUND_HALF_UP))
    return Decimal(rng.randint(low_int, high_int)) / scale


def _quantize_decimal(value: Decimal, *, decimal_places: int) -> Decimal:
    """指定小数桁へ四捨五入する。"""

    quantum = Decimal(1).scaleb(-decimal_places)
    return value.quantize(quantum, rounding=ROUND_HALF_UP)


def _format_decimal(value: Decimal) -> str:
    """Decimal を通常の小数表記へ変換する。"""

    return format(value, "f")


def _signature(problem_type: str, examples: list[tuple[str, str]], query_value: Decimal) -> str:
    """numeric easy family の signature を返す。"""

    return f"{problem_type}|{_format_decimal(query_value)}|{'|'.join(f'{left}->{right}' for left, right in sorted(examples))}"


def _sample_number_for_bucket(bucket: str, rng: random.Random) -> int:
    """query_number_bucket から数値をサンプルする。"""

    ranges = {
        "1_9": (1, 9),
        "10_39": (10, 39),
        "40_49": (40, 49),
        "50_89": (50, 89),
        "90_100": (90, 100),
    }
    low, high = ranges.get(bucket, (1, 100))
    return rng.randint(low, high)


__all__ = [
    "EasyRehearsalGenerationPrior",
    "EasyRehearsalProblem",
    "generate_numeral_system_problem",
    "generate_physics_gravity_problem",
    "generate_unit_conversion_problem",
    "load_easy_rehearsal_generation_prior",
    "load_train_easy_rehearsal_problem_signatures",
    "render_numeral_system_prompt_with_values",
    "render_physics_gravity_prompt",
    "render_physics_gravity_prompt_with_values",
    "render_unit_conversion_prompt",
    "render_unit_conversion_prompt_with_values",
    "to_roman",
]
