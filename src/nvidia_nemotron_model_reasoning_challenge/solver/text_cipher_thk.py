from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from string import ascii_lowercase

from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import (
    TEXT_CIPHER_FIXED_VOCABULARY,
    TEXT_CIPHER_QUERY_PATTERN,
    _extract_example_pairs,
)


@dataclass(frozen=True)
class TextCipherThkSolveDetails:
    """THK 由来 text cipher solver の詳細結果を保持する。"""

    prediction: str | None
    trace_lines: tuple[str, ...]


@cache
def _load_wonderland_words() -> tuple[str, ...]:
    """THK solver が使う固定語彙を返す。"""

    return tuple(sorted(TEXT_CIPHER_FIXED_VOCABULARY))


def _word_pattern(word: str) -> tuple[int, ...]:
    seen: dict[str, int] = {}
    pattern: list[int] = []
    for character in word:
        if character not in seen:
            seen[character] = len(seen)
        pattern.append(seen[character])
    return tuple(pattern)


def _candidate_words_for_partial(
    partial: str,
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    cipher_word: str,
) -> list[str]:
    """部分復号と両立する wonderland 語彙候補を返す。"""

    del plain_to_cipher

    candidates: list[str] = []
    target_length = len(partial)
    target_pattern = _word_pattern(cipher_word)

    for word in _load_wonderland_words():
        if len(word) != target_length:
            continue
        if _word_pattern(word) != target_pattern:
            continue
        if any(partial_character != "?" and partial_character != word_character for partial_character, word_character in zip(partial, word, strict=True)):
            continue
        consistent = True
        for cipher_character, word_character in zip(cipher_word, word, strict=True):
            if cipher_character in cipher_to_plain and cipher_to_plain[cipher_character] != word_character:
                consistent = False
                break
        if consistent:
            candidates.append(word)

    candidates.sort()
    return candidates


def _parse_text_cipher_thk_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    """THK solver 用に prompt から例題列と query を抽出する。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return None
    example_pairs = _extract_example_pairs(prompt)
    query_text = query_match.group(1).strip()
    return example_pairs, query_text


def solve_text_cipher_thk(prompt: str) -> str | None:
    """Tong Hui Kang 由来の text cipher solver を実行する。"""

    return solve_text_cipher_thk_details(prompt).prediction


def solve_text_cipher_thk_details(prompt: str) -> TextCipherThkSolveDetails:
    """Tong Hui Kang 由来 solver の詳細結果を返す。"""

    parsed_prompt = _parse_text_cipher_thk_prompt(prompt)
    if parsed_prompt is None:
        return TextCipherThkSolveDetails(prediction=None, trace_lines=tuple())

    example_pairs, query_text = parsed_prompt
    dash = "–"
    lines: list[str] = []
    lines.append(
        "We need to find the encryption mapping from the examples. "
        "It looks like a substitution cipher."
    )
    lines.append("I will put my final answer inside \\boxed{}.")

    lines.append("")
    lines.append("Listing the input words:")
    for cipher_text, _plain_text in example_pairs:
        cipher_words = cipher_text.split()
        lines.append("")
        lines.append(f"【{cipher_text}】")
        for word_index, word in enumerate(cipher_words):
            lines.append(f"{'' if word_index == 0 else ' '}{word}")
    question_words_list = query_text.split()
    lines.append("")
    lines.append(f"【 {query_text}】")
    for word in question_words_list:
        lines.append(f" {word}")

    lines.append("")
    lines.append("Breaking down into characters:")
    for cipher_text, _plain_text in example_pairs:
        lines.append("")
        lines.append(f"【{cipher_text}】")
        for word in cipher_text.split():
            lines.append(f"{dash.join(word)}")
    lines.append("")
    lines.append(f"【 {query_text}】")
    for word in question_words_list:
        lines.append(f"{dash.join(word)}")

    wonderland_words = _load_wonderland_words()
    cipher_to_plain: dict[str, str] = {}
    for cipher_text, plain_text in example_pairs:
        cipher_words = cipher_text.split()
        plain_words = plain_text.split()
        if len(cipher_words) != len(plain_words):
            continue

        lines.append("")
        lines.append("")
        plain_quoted = " ".join(f"【{word}】" for word in plain_words)
        lines.append(f"【{cipher_text}】 -> 【{plain_text}】 / {plain_quoted}:")
        lines.append("")

        for word_index, (cipher_word, plain_word) in enumerate(zip(cipher_words, plain_words, strict=True)):
            if len(cipher_word) != len(plain_word):
                continue
            word_mappings: list[str] = []
            for cipher_character, plain_character in zip(cipher_word, plain_word, strict=True):
                if cipher_character not in cipher_to_plain:
                    cipher_to_plain[cipher_character] = plain_character
                word_mappings.append(f"{cipher_character}->{plain_character}")
            display_cipher_word = f" {cipher_word}" if word_index > 0 else cipher_word
            cipher_dashed = dash.join(cipher_word)
            plain_dashed = dash.join(plain_word)
            newline_mappings = "\n".join(word_mappings)
            if word_index > 0:
                lines.append("")
            lines.append(
                f"【{display_cipher_word}】->【{plain_word}】\n"
                f"{cipher_dashed}->{plain_dashed}\n"
                f"{newline_mappings}"
            )

    lines.append("")
    all_mappings = "\n".join(f"{character}->{cipher_to_plain.get(character, '?')}" for character in ascii_lowercase)
    lines.append(f"Mapping so far\n{all_mappings}")
    plain_to_cipher_all = {value: key for key, value in cipher_to_plain.items()}
    inverse_mappings = "\n".join(
        f"{character}->{plain_to_cipher_all.get(character, '?')}" for character in ascii_lowercase
    )
    lines.append(f"Inverse mapping\n{inverse_mappings}")
    unknown_mapping_characters = [character for character in ascii_lowercase if character not in cipher_to_plain]
    mapped_targets = set(cipher_to_plain.values())
    unmapped_targets = sorted(character for character in ascii_lowercase if character not in mapped_targets)
    lines.append(f"Unknown characters\n{'\n'.join(unknown_mapping_characters)}")
    lines.append(f"Unmapped target letters\n{'\n'.join(unmapped_targets)}")

    lines.append("")
    question_words = query_text.split()
    lines.append(f"Now decrypting 【 {query_text}】:")
    plain_to_cipher: dict[str, str] = {value: key for key, value in cipher_to_plain.items()}
    decoded_words: list[str] = [""] * len(question_words)
    unknown_words: list[tuple[int, str, str, str, str]] = []

    for word_index, cipher_word in enumerate(question_words):
        decrypted_characters: list[str] = []
        display_characters: list[str] = []
        mapping_steps: list[str] = []
        has_unknown = False
        for cipher_character in cipher_word:
            if cipher_character in cipher_to_plain:
                plain_character = cipher_to_plain[cipher_character]
                decrypted_characters.append(plain_character)
                display_characters.append(plain_character)
                mapping_steps.append(f"{cipher_character}->{plain_character}")
            else:
                decrypted_characters.append("?")
                display_characters.append(f"({cipher_character})")
                mapping_steps.append(f"{cipher_character}->?")
                has_unknown = True

        partial = "".join(decrypted_characters)
        plain_dashed = dash.join(display_characters)
        step_string = "\n".join(mapping_steps)
        cipher_dashed = dash.join(cipher_word)
        if word_index > 0:
            lines.append("")
        if has_unknown:
            lines.append(
                f"【 {cipher_word}】\n"
                f"{cipher_dashed}\n"
                f"{step_string}\n"
                f"{plain_dashed}->【{plain_dashed}】-> {plain_dashed}"
            )
            unknown_words.append((word_index, cipher_word, partial, "".join(display_characters), plain_dashed))
        else:
            lines.append(
                f"【 {cipher_word}】\n"
                f"{cipher_dashed}\n"
                f"{step_string}\n"
                f"{plain_dashed}->【{partial}】-> {partial}"
            )
            decoded_words[word_index] = partial

    all_unknown_characters: set[str] = set()
    for _word_index, cipher_word, _partial, _display_partial, _orig_dashed in unknown_words:
        for cipher_character in cipher_word:
            if cipher_character not in cipher_to_plain:
                all_unknown_characters.add(cipher_character)

    sentence_parts: list[str] = []
    for word_index, cipher_word in enumerate(question_words):
        if decoded_words[word_index]:
            sentence_parts.append(decoded_words[word_index])
        else:
            sentence_parts.append(
                dash.join(
                    f"({cipher_character})" if cipher_character not in cipher_to_plain else cipher_to_plain[cipher_character]
                    for cipher_character in cipher_word
                )
            )
    lines.append("")
    lines.append("The sentence currently is")
    lines.append(" ".join(sentence_parts))

    lines.append("")
    if all_unknown_characters:
        iter_parts = "\n".join(
            f"{character} {'yes' if character in all_unknown_characters else 'no'}"
            for character in sorted(unknown_mapping_characters)
        )
        lines.append(f"Iterating over the unknown letters to see if they are in the question\n{iter_parts}")
        lines.append("")
        lines.append(f"The unknown letters\n{'\n'.join(sorted(all_unknown_characters))}")
        lines.append("")
        lines.append("Let me find the best matching wonderland words:")
    else:
        lines.append("Iterating over the unknown letters to see if they are in the question: no unknown letters")

    if unknown_words:
        wonderland_set = set(wonderland_words)

        for word_index, cipher_word, _partial_orig, _display_partial, original_dashed in unknown_words:
            partial = "".join(cipher_to_plain[cipher_character] if cipher_character in cipher_to_plain else "?" for cipher_character in cipher_word)
            display_candidates = sorted(
                _candidate_words_for_partial(
                    partial,
                    cipher_to_plain,
                    plain_to_cipher,
                    cipher_word,
                )
            )
            if not display_candidates:
                return TextCipherThkSolveDetails(prediction=None, trace_lines=tuple())

            display_dashed = dash.join(
                f"({cipher_character})" if cipher_character not in cipher_to_plain else cipher_to_plain[cipher_character]
                for cipher_character in cipher_word
            )
            new_from_previous: list[str] = []
            seen_characters: set[str] = set()
            for cipher_character in cipher_word:
                if (
                    cipher_character not in seen_characters
                    and f"({cipher_character})" in original_dashed
                    and cipher_character in cipher_to_plain
                ):
                    new_from_previous.append(f"【({cipher_character})】->【{cipher_to_plain[cipher_character]}】")
                    seen_characters.add(cipher_character)
            lines.append("")
            lines.append(f"【{original_dashed}】")
            if new_from_previous:
                lines.append(f"New mappings: {', '.join(new_from_previous)}")
            else:
                lines.append("New mappings: none")
            lines.append(f"【{display_dashed}】")

            target_length = len(cipher_word)
            lines.append(f"The length of the word is {target_length}.")
            for word in wonderland_words:
                word_length = len(word)
                if word_length != target_length:
                    lines.append(f"{word} {word_length} length")
                    continue
                word_dashed = dash.join(word)
                comparisons: list[str] = []
                mismatch_found = False
                for position, (word_character, cipher_character) in enumerate(zip(word, cipher_word, strict=True)):
                    if cipher_character in cipher_to_plain:
                        plain_character = cipher_to_plain[cipher_character]
                        if word_character == plain_character:
                            comparisons.append(f"{position}【{word_character}】【{plain_character}】match")
                        else:
                            comparisons.append(f"{position}【{plain_character}】【{word_character}】mismatch")
                            mismatch_found = True
                            break
                    else:
                        comparisons.append(f"{position}【{word_character}】【({cipher_character})】match")
                comparison_string = " , ".join(comparisons)
                if not mismatch_found:
                    comparison_string += f", {len(cipher_word)} all match"
                lines.append(f"{word} {word_length} 【{word_dashed}】, {comparison_string}")

            unmapped = {character for character in ascii_lowercase if character not in cipher_to_plain.values()}
            remaining: list[str] = []
            for candidate in display_candidates:
                bad = False
                for cipher_character, word_character in zip(cipher_word, candidate, strict=True):
                    if cipher_character not in cipher_to_plain and word_character not in unmapped:
                        bad = True
                        break
                if not bad:
                    remaining.append(candidate)

            wonderland_remaining = [candidate for candidate in remaining if candidate in wonderland_set]
            if wonderland_remaining:
                chosen = wonderland_remaining[0]
            elif remaining:
                chosen = remaining[0]
            else:
                return TextCipherThkSolveDetails(prediction=None, trace_lines=tuple())

            lines.append(f"Best match: 【{chosen}】")
            decoded_words[word_index] = chosen
            resolved_dashed = dash.join(chosen)
            lines.append(f"【{display_dashed}】->【{resolved_dashed}】")

            new_mappings: list[str] = []
            pending_mappings: list[tuple[str, str]] = []
            for cipher_character, plain_character in zip(cipher_word, chosen, strict=True):
                if cipher_character in cipher_to_plain:
                    known_plain = cipher_to_plain[cipher_character]
                    lines.append(f"【{known_plain}】->【{plain_character}】same")
                else:
                    lines.append(f"【({cipher_character})】->【{plain_character}】 new")
                    if (cipher_character, plain_character) not in pending_mappings:
                        pending_mappings.append((cipher_character, plain_character))
                        new_mappings.append(f"【({cipher_character})】->【{plain_character}】")
            for cipher_character, plain_character in pending_mappings:
                cipher_to_plain[cipher_character] = plain_character
                plain_to_cipher[plain_character] = cipher_character
            if new_mappings:
                lines.append(f"New mappings\n{'\n'.join(new_mappings)}")

    if any(word == "" for word in decoded_words):
        return TextCipherThkSolveDetails(prediction=None, trace_lines=tuple())

    prediction = " ".join(decoded_words)
    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{prediction}}}")
    return TextCipherThkSolveDetails(prediction=prediction, trace_lines=tuple(lines))


__all__ = [
    "TextCipherThkSolveDetails",
    "solve_text_cipher_thk",
    "solve_text_cipher_thk_details",
]
