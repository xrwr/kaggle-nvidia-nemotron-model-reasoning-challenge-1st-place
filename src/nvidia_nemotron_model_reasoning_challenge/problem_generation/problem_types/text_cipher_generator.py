from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from string import ascii_lowercase

import yaml


@dataclass(frozen=True, slots=True)
class TextCipherTemplatePrior:
    """text cipher の文型 prior を保持する。"""

    name: str
    pattern: tuple[str, ...]
    weight: int
    slot_word_weights: dict[int, dict[str, int]]


@dataclass(frozen=True, slots=True)
class TextCipherDifficultyPrior:
    """difficulty bucket の prior を保持する。"""

    example_count_weights: dict[int, int]
    direct_lookup_word_count_weights: dict[int, int]
    unresolved_query_char_count_weights: dict[int, int]


@dataclass(frozen=True, slots=True)
class TextCipherGenerationPrior:
    """text cipher generator が使う固定 prior。"""

    version: str
    lexicon_by_class: dict[str, tuple[str, ...]]
    query_templates: dict[str, TextCipherTemplatePrior]
    example_templates: dict[str, TextCipherTemplatePrior]
    difficulty: TextCipherDifficultyPrior


@dataclass(frozen=True, slots=True)
class TextCipherPlainSentence:
    """暗号化前の 1 文を保持する。"""

    template_name: str
    words: tuple[str, ...]

    @property
    def text(self) -> str:
        """空白区切りの plain 文を返す。"""

        return " ".join(self.words)


@dataclass(frozen=True, slots=True)
class TextCipherExampleCandidateFeatures:
    """example 候補 1 文に関する query 依存特徴量。"""

    sentence: TextCipherPlainSentence
    direct_lookup_positions: frozenset[int]
    covered_query_characters: frozenset[str]
    signature: str


@dataclass(frozen=True, slots=True)
class TextCipherDifficultyMeasurement:
    """plain 側で測った difficulty 指標。"""

    example_count: int
    direct_lookup_word_count: int
    unresolved_query_char_count: int


@dataclass(frozen=True, slots=True)
class TextCipherPlainProblem:
    """暗号化前の query/examples と difficulty をまとめる。"""

    query: TextCipherPlainSentence
    examples: tuple[TextCipherPlainSentence, ...]
    difficulty: TextCipherDifficultyMeasurement
    signature: str


@dataclass(frozen=True, slots=True)
class RenderedTextCipherProblem:
    """換字済み prompt と正解文を保持する。"""

    prompt: str
    answer: str
    substitution_map: dict[str, str]


def load_text_cipher_generation_prior(path: str | Path) -> TextCipherGenerationPrior:
    """固定化した text cipher generator prior を読み込む。"""

    prior_path = Path(path)
    raw = yaml.safe_load(prior_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("text cipher prior YAML の root は mapping である必要があります。")

    return TextCipherGenerationPrior(
        version=str(raw["version"]),
        lexicon_by_class={
            str(class_name): tuple(str(word) for word in words)
            for class_name, words in raw["lexicon_by_class"].items()
        },
        query_templates=_load_template_priors(raw["query_templates"]),
        example_templates=_load_template_priors(raw["example_templates"]),
        difficulty=TextCipherDifficultyPrior(
            example_count_weights=_load_int_dict(raw["difficulty"]["example_count_weights"]),
            direct_lookup_word_count_weights=_load_int_dict(raw["difficulty"]["direct_lookup_word_count_weights"]),
            unresolved_query_char_count_weights=_load_int_dict(raw["difficulty"]["unresolved_query_char_count_weights"]),
        ),
    )


def _load_template_priors(raw_templates: dict[object, object]) -> dict[str, TextCipherTemplatePrior]:
    """template prior 群を dataclass へ変換する。"""

    templates: dict[str, TextCipherTemplatePrior] = {}
    for template_name, raw_template in raw_templates.items():
        if not isinstance(raw_template, dict):
            raise TypeError(f"template prior の型が不正です: {template_name!r}")
        templates[str(template_name)] = TextCipherTemplatePrior(
            name=str(template_name),
            pattern=tuple(str(token) for token in raw_template["pattern"]),
            weight=int(raw_template["weight"]),
            slot_word_weights={
                int(slot_index): {str(word): int(weight) for word, weight in word_weights.items()}
                for slot_index, word_weights in raw_template["slot_word_weights"].items()
            },
        )
    return templates


def _load_int_dict(raw_mapping: dict[object, object]) -> dict[int, int]:
    """int key / int value の mapping を読み込む。"""

    return {int(key): int(value) for key, value in raw_mapping.items()}


def sample_query_plain(
    prior: TextCipherGenerationPrior,
    rng: random.Random,
) -> TextCipherPlainSentence:
    """query 用 prior から 1 文サンプルする。"""

    template = _sample_template_prior(prior.query_templates, rng)
    return sample_plain_sentence_for_template(template, rng)


def sample_plain_sentence_for_template(
    template: TextCipherTemplatePrior,
    rng: random.Random,
) -> TextCipherPlainSentence:
    """指定文型の slot 分布だけを使って plain 文をサンプルする。"""

    words = tuple(
        _sample_weighted_word(template.slot_word_weights[index], rng)
        for index in range(len(template.pattern))
    )
    return TextCipherPlainSentence(template_name=template.name, words=words)


def sample_example_plain(
    prior: TextCipherGenerationPrior,
    rng: random.Random,
) -> TextCipherPlainSentence:
    """example 用 prior から 1 文サンプルする。"""

    template = _sample_template_prior(prior.example_templates, rng)
    return sample_plain_sentence_for_template(template, rng)


def _sample_template_prior(
    templates: dict[str, TextCipherTemplatePrior],
    rng: random.Random,
) -> TextCipherTemplatePrior:
    """文型 weight に従って template prior を 1 つ引く。"""

    names = tuple(templates)
    weights = [templates[name].weight for name in names]
    selected_name = rng.choices(names, weights=weights, k=1)[0]
    return templates[selected_name]


def _sample_weighted_word(
    word_weights: dict[str, int],
    rng: random.Random,
) -> str:
    """slot 内の語頻度に従って 1 語引く。"""

    words = tuple(word_weights)
    weights = [word_weights[word] for word in words]
    return str(rng.choices(words, weights=weights, k=1)[0])


def sample_text_cipher_difficulty(
    prior: TextCipherGenerationPrior,
    rng: random.Random,
) -> TextCipherDifficultyMeasurement:
    """difficulty prior から target difficulty を 1 つ引く。"""

    return TextCipherDifficultyMeasurement(
        example_count=_sample_weighted_int(prior.difficulty.example_count_weights, rng),
        direct_lookup_word_count=_sample_weighted_int(prior.difficulty.direct_lookup_word_count_weights, rng),
        unresolved_query_char_count=_sample_weighted_int(
            prior.difficulty.unresolved_query_char_count_weights,
            rng,
        ),
    )


def build_example_candidate_features(
    *,
    query: TextCipherPlainSentence,
    candidate: TextCipherPlainSentence,
) -> TextCipherExampleCandidateFeatures:
    """query に対する example 候補の特徴量を抽出する。"""

    candidate_words = set(candidate.words)
    direct_lookup_positions = frozenset(
        index for index, word in enumerate(query.words) if word in candidate_words
    )
    query_characters = {character for character in query.text if character.isalpha()}
    candidate_characters = {character for character in candidate.text if character.isalpha()}
    covered_query_characters = frozenset(query_characters & candidate_characters)
    return TextCipherExampleCandidateFeatures(
        sentence=candidate,
        direct_lookup_positions=direct_lookup_positions,
        covered_query_characters=covered_query_characters,
        signature=candidate.text,
    )


def measure_plain_problem_difficulty(
    *,
    query: TextCipherPlainSentence,
    candidates: list[TextCipherExampleCandidateFeatures],
) -> TextCipherDifficultyMeasurement:
    """選択済み example 集合から plain difficulty を測る。"""

    direct_lookup_positions: set[int] = set()
    covered_query_characters: set[str] = set()
    for candidate in candidates:
        direct_lookup_positions.update(candidate.direct_lookup_positions)
        covered_query_characters.update(candidate.covered_query_characters)

    unresolved_query_char_count = sum(
        1
        for character in query.text
        if character.isalpha() and character not in covered_query_characters
    )
    return TextCipherDifficultyMeasurement(
        example_count=len(candidates),
        direct_lookup_word_count=len(direct_lookup_positions),
        unresolved_query_char_count=unresolved_query_char_count,
    )


def select_example_set_greedy(
    *,
    query: TextCipherPlainSentence,
    candidates: list[TextCipherExampleCandidateFeatures],
    target_example_count: int,
    target_direct_lookup_word_count: int,
    target_unresolved_query_char_count: int,
) -> list[TextCipherExampleCandidateFeatures]:
    """target difficulty に近づくよう greedily example を選ぶ。"""

    remaining = list(candidates)
    selected: list[TextCipherExampleCandidateFeatures] = []
    while remaining and len(selected) < target_example_count:
        best_index = min(
            range(len(remaining)),
            key=lambda index: _greedy_candidate_key(
                query=query,
                selected=selected,
                candidate=remaining[index],
                target_direct_lookup_word_count=target_direct_lookup_word_count,
                target_unresolved_query_char_count=target_unresolved_query_char_count,
            ),
        )
        selected.append(remaining.pop(best_index))
    return selected


def _greedy_candidate_key(
    *,
    query: TextCipherPlainSentence,
    selected: list[TextCipherExampleCandidateFeatures],
    candidate: TextCipherExampleCandidateFeatures,
    target_direct_lookup_word_count: int,
    target_unresolved_query_char_count: int,
) -> tuple[int, int, int, str]:
    """候補を 1 つ追加したときの greedily 比較する key。"""

    difficulty = measure_plain_problem_difficulty(query=query, candidates=[*selected, candidate])
    direct_error = abs(difficulty.direct_lookup_word_count - target_direct_lookup_word_count)
    unresolved_error = abs(difficulty.unresolved_query_char_count - target_unresolved_query_char_count)
    total_error = direct_error + unresolved_error
    return total_error, unresolved_error, direct_error, candidate.signature


def problem_signature(
    *,
    query: TextCipherPlainSentence,
    examples: list[TextCipherPlainSentence] | tuple[TextCipherPlainSentence, ...],
) -> str:
    """query と examples から exact dedup 用 canonical signature を作る。"""

    example_texts = sorted(example.text for example in examples)
    return "||".join([query.text, *example_texts])


def generate_text_cipher_problem(
    *,
    prior: TextCipherGenerationPrior,
    rng: random.Random,
    target_difficulty: TextCipherDifficultyMeasurement,
    generated_problem_signatures: set[str],
    train_problem_signatures: set[str],
    max_attempts: int = 32,
    example_candidate_pool_size: int = 64,
    query_sampler: Callable[[TextCipherGenerationPrior, random.Random], TextCipherPlainSentence] = sample_query_plain,
    example_sampler: Callable[[TextCipherGenerationPrior, random.Random], TextCipherPlainSentence] = sample_example_plain,
) -> TextCipherPlainProblem:
    """difficulty と dedup 制約を満たす plain problem を生成する。"""

    for _ in range(max_attempts):
        query = query_sampler(prior, rng)
        candidates = [
            build_example_candidate_features(query=query, candidate=example_sampler(prior, rng))
            for _ in range(example_candidate_pool_size)
        ]
        selected_features = select_example_set_greedy(
            query=query,
            candidates=candidates,
            target_example_count=target_difficulty.example_count,
            target_direct_lookup_word_count=target_difficulty.direct_lookup_word_count,
            target_unresolved_query_char_count=target_difficulty.unresolved_query_char_count,
        )
        examples = tuple(feature.sentence for feature in selected_features)
        if len(examples) != target_difficulty.example_count:
            continue
        if _has_internal_duplicates(query=query, examples=examples):
            continue

        difficulty = measure_plain_problem_difficulty(query=query, candidates=selected_features)
        if difficulty != target_difficulty:
            continue

        signature = problem_signature(query=query, examples=examples)
        if signature in generated_problem_signatures or signature in train_problem_signatures:
            continue
        generated_problem_signatures.add(signature)
        return TextCipherPlainProblem(
            query=query,
            examples=examples,
            difficulty=difficulty,
            signature=signature,
        )
    raise RuntimeError("target difficulty と dedup 制約を満たす text cipher problem を生成できませんでした。")


def _has_internal_duplicates(
    *,
    query: TextCipherPlainSentence,
    examples: tuple[TextCipherPlainSentence, ...],
) -> bool:
    """問題内で exact duplicate が起きていないか確認する。"""

    example_texts = [example.text for example in examples]
    if query.text in example_texts:
        return True
    return len(example_texts) != len(set(example_texts))


def sample_substitution_map(rng: random.Random) -> dict[str, str]:
    """plain 文字から cipher 文字への 1 対 1 換字表をサンプルする。"""

    shuffled_characters = list(ascii_lowercase)
    rng.shuffle(shuffled_characters)
    return dict(zip(ascii_lowercase, shuffled_characters, strict=True))


def apply_substitution(text: str, substitution_map: dict[str, str]) -> str:
    """plain 文へ換字表を適用する。"""

    characters: list[str] = []
    for character in text:
        if character.isalpha():
            characters.append(substitution_map[character])
            continue
        characters.append(character)
    return "".join(characters)


def render_text_cipher_prompt(
    *,
    problem: TextCipherPlainProblem,
    substitution_map: dict[str, str] | None = None,
    rng: random.Random | None = None,
) -> RenderedTextCipherProblem:
    """plain problem を train 互換の text_cipher prompt へ変換する。"""

    resolved_substitution_map = substitution_map
    if resolved_substitution_map is None:
        if rng is None:
            raise ValueError("substitution_map か rng のどちらかが必要です。")
        resolved_substitution_map = sample_substitution_map(rng)

    example_lines = [
        f"{apply_substitution(example.text, resolved_substitution_map)} -> {example.text}"
        for example in problem.examples
    ]
    query_cipher = apply_substitution(problem.query.text, resolved_substitution_map)
    prompt = "\n".join(
        [
            "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:",
            *example_lines,
            f"Now, decrypt the following text: {query_cipher}",
        ]
    )
    return RenderedTextCipherProblem(
        prompt=prompt,
        answer=problem.query.text,
        substitution_map=dict(resolved_substitution_map),
    )


def load_train_text_cipher_problem_signatures(path: str | Path) -> set[str]:
    """train corpus から text_cipher の exact signature 集合を作る。"""

    import pandas as pd

    from nvidia_nemotron_model_reasoning_challenge.solver import classify_puzzle
    from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import _extract_example_pairs

    source_path = Path(path)
    frame = pd.read_csv(source_path, dtype="string").fillna("")
    signatures: set[str] = set()
    for row in frame.itertuples(index=False):
        prompt = str(row.prompt)
        if classify_puzzle(prompt) != "text_cipher":
            continue
        query = TextCipherPlainSentence(template_name="QUERY", words=tuple(str(row.answer).split()))
        examples = tuple(
            TextCipherPlainSentence(template_name="EXAMPLE", words=tuple(plain.split()))
            for _, plain in _extract_example_pairs(prompt)
        )
        signatures.add(problem_signature(query=query, examples=examples))
    return signatures


def _sample_weighted_int(weights_by_value: dict[int, int], rng: random.Random) -> int:
    """整数値の重み付き分布から 1 つ引く。"""

    values = tuple(weights_by_value)
    weights = [weights_by_value[value] for value in values]
    return int(rng.choices(values, weights=weights, k=1)[0])
