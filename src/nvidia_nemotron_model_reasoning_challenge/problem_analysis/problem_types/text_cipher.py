from __future__ import annotations

from typing import Any

from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import (
    TEXT_CIPHER_QUERY_PATTERN,
    _build_partial_substitution_maps,
    _extract_example_pairs,
)


def analyze_text_cipher_problem(*, prompt: str, answer: str = "") -> dict[str, Any]:
    """text cipher 1 問から generator 設計用の統計量を抽出する。"""

    example_pairs = _extract_example_pairs(prompt)
    example_cipher_words: list[str] = []
    example_plain_words: list[str] = []
    direct_word_map: dict[str, str] = {}
    for cipher_text, plain_text in example_pairs:
        cipher_words = [word for word in cipher_text.split() if word]
        plain_words = [word for word in plain_text.split() if word]
        example_cipher_words.extend(cipher_words)
        example_plain_words.extend(plain_words)
        if len(cipher_words) != len(plain_words):
            continue
        for cipher_word, plain_word in zip(cipher_words, plain_words, strict=True):
            existing = direct_word_map.get(cipher_word)
            if existing is not None and existing != plain_word:
                raise ValueError(f"text_cipher の直接単語対応が衝突しました: {cipher_word}")
            direct_word_map[cipher_word] = plain_word

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return {
            "parse_status": "query_not_found",
            "mapping_status": "query_not_found",
            "example_count": len(example_pairs),
            "example_cipher_word_count": len(example_cipher_words),
            "example_plain_word_count": len(example_plain_words),
            "query_word_count": 0,
            "query_unique_word_count": 0,
            "query_character_count": 0,
            "direct_lookup_word_count": 0,
            "direct_lookup_unique_word_count": 0,
            "unresolved_query_char_count": 0,
            "unresolved_query_unique_char_count": 0,
            "unresolved_query_characters": "",
            "query_partial_plaintext": "",
            "example_cipher_words": example_cipher_words,
            "example_plain_words": example_plain_words,
            "query_cipher_words": [],
            "query_plain_words": [],
        }

    query_text = query_match.group(1).strip()
    query_cipher_words = [word for word in query_text.split() if word]
    query_plain_words = [word for word in str(answer).strip().split() if word]
    cipher_to_plain, _ = _build_partial_substitution_maps(prompt)
    unresolved_query_characters: list[str] = []
    partial_plaintext_characters: list[str] = []
    for character in query_text:
        if not character.isalpha():
            partial_plaintext_characters.append(character)
            continue
        mapped_character = None if cipher_to_plain is None else cipher_to_plain.get(character)
        if mapped_character is None:
            unresolved_query_characters.append(character)
            partial_plaintext_characters.append("?")
            continue
        partial_plaintext_characters.append(mapped_character)

    direct_lookup_words = [word for word in query_cipher_words if direct_word_map.get(word) is not None]
    return {
        "parse_status": "ok",
        "mapping_status": "ok" if cipher_to_plain is not None else "inconsistent_examples",
        "example_count": len(example_pairs),
        "example_cipher_word_count": len(example_cipher_words),
        "example_plain_word_count": len(example_plain_words),
        "query_word_count": len(query_cipher_words),
        "query_unique_word_count": len(set(query_cipher_words)),
        "query_character_count": sum(1 for character in query_text if character.isalpha()),
        "direct_lookup_word_count": len(direct_lookup_words),
        "direct_lookup_unique_word_count": len(set(direct_lookup_words)),
        "unresolved_query_char_count": len(unresolved_query_characters),
        "unresolved_query_unique_char_count": len(set(unresolved_query_characters)),
        "unresolved_query_characters": ",".join(sorted(set(unresolved_query_characters))),
        "query_partial_plaintext": "".join(partial_plaintext_characters),
        "example_cipher_words": example_cipher_words,
        "example_plain_words": example_plain_words,
        "query_cipher_words": query_cipher_words,
        "query_plain_words": query_plain_words,
    }


__all__ = ["analyze_text_cipher_problem"]
