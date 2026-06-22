from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from string import ascii_lowercase

from wordfreq import top_n_list, zipf_frequency

TEXT_CIPHER_QUERY_PATTERN = re.compile(r"Now, decrypt the following text: (.+)")
COMMON_ENGLISH_WORD_LIMIT = 50_000
MAX_TEXT_CIPHER_CANDIDATES = 32
TEXT_CIPHER_HIGH_FREQUENCY_THRESHOLD = 5.5
TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ = "wordfreq"
TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY = "fixed_vocabulary"
TEXT_CIPHER_FIXED_VOCABULARY = (
    "above",
    "alice",
    "ancient",
    "around",
    "beyond",
    "bird",
    "book",
    "bright",
    "castle",
    "cat",
    "cave",
    "chases",
    "clever",
    "colorful",
    "creates",
    "crystal",
    "curious",
    "dark",
    "discovers",
    "door",
    "dragon",
    "draws",
    "dreams",
    "explores",
    "follows",
    "forest",
    "found",
    "garden",
    "golden",
    "hatter",
    "hidden",
    "imagines",
    "in",
    "inside",
    "island",
    "key",
    "king",
    "knight",
    "library",
    "magical",
    "map",
    "message",
    "mirror",
    "mountain",
    "mouse",
    "mysterious",
    "near",
    "ocean",
    "palace",
    "potion",
    "princess",
    "puzzle",
    "queen",
    "rabbit",
    "reads",
    "school",
    "secret",
    "sees",
    "silver",
    "story",
    "strange",
    "student",
    "studies",
    "teacher",
    "the",
    "through",
    "tower",
    "treasure",
    "turtle",
    "under",
    "valley",
    "village",
    "watches",
    "wise",
    "wizard",
    "wonderland",
    "writes",
)
TEXT_CIPHER_FIXED_VOCABULARY_INDEX = {
    word: index for index, word in enumerate(TEXT_CIPHER_FIXED_VOCABULARY)
}
TEXT_CIPHER_FUNCTION_WORDS = frozenset({"may", "few"})
TEXT_CIPHER_NOUN_PREFIX_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "near",
        "under",
        "inside",
        "around",
        "through",
        "in",
        "into",
        "onto",
        "over",
        "beside",
        "behind",
        "before",
        "after",
        "between",
        "across",
        "within",
        "without",
        "secret",
        "magical",
        "ancient",
        "hidden",
        "wise",
        "golden",
        "curious",
        "mysterious",
        "clever",
        "silver",
        "colorful",
        "strange",
        "dark",
    }
)
TEXT_CIPHER_IRREGULAR_VERB_WORDS = frozenset(
    {"came", "went", "found", "made", "told", "held", "left", "felt", "wrote", "saw"}
)


@dataclass(frozen=True)
class TextCipherSolveDetails:
    """text cipher solver の予測と trace 行を保持する。"""

    prediction: str | None
    trace_lines: tuple[str, ...]
    reasoning_attempts: tuple[dict[str, object], ...] = field(default_factory=tuple)


def solve_text_cipher(
    prompt: str,
    *,
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> str | None:
    """汎用英単語辞書と換字制約の backtracking で text cipher を解く。"""

    return solve_text_cipher_details(prompt, candidate_source=candidate_source).prediction


def _normalize_candidate_source(candidate_source: str) -> str:
    """候補語ソース指定を検証して正規化する。"""

    if candidate_source in {
        TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
        TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY,
    }:
        return candidate_source
    raise ValueError(f"未知の text_cipher candidate_source です: {candidate_source}")


@cache
def build_text_cipher_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """正解文を基準にした text cipher narrative event を返す。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_words = query_match.group(1).strip().split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    cipher_to_plain, plain_to_cipher, reasoning_attempts = _build_fixed_mapping_reasoning_attempts(prompt)
    if cipher_to_plain is None or plain_to_cipher is None:
        return tuple(reasoning_attempts)

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    assignments, resolved_cipher_to_plain, resolved_plain_to_cipher, selection = _resolve_deterministic_query_words(
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=dict(cipher_to_plain),
        plain_to_cipher=dict(plain_to_cipher),
        reasoning_attempts=reasoning_attempts,
    )

    while selection is not None:
        target_cipher_word, target_candidates = selection
        chosen_word = final_assignment.get(target_cipher_word)
        if chosen_word is None:
            raise ValueError(f"text_cipher の最終 assignment に query 語がありません: {target_cipher_word}")
        if chosen_word not in target_candidates:
            raise ValueError(
                f"text_cipher の正解語が候補集合に存在しません: {target_cipher_word} -> {chosen_word}"
            )

        _append_candidate_reasoning_attempts(
            reasoning_attempts=reasoning_attempts,
            cipher_word=target_cipher_word,
            plain_candidates=target_candidates,
            cipher_to_plain=resolved_cipher_to_plain,
            plain_to_cipher=resolved_plain_to_cipher,
        )

        for plain_word in target_candidates:
            branch_cipher_to_plain = dict(resolved_cipher_to_plain)
            branch_plain_to_cipher = dict(resolved_plain_to_cipher)
            branch_assignments = dict(assignments)
            branch_used_plain_words = set(branch_assignments.values())
            new_pairs: list[tuple[str, str]] = []

            conflict_reason = _describe_extension_conflict(
                cipher_text=target_cipher_word,
                plain_text=plain_word,
                cipher_to_plain=branch_cipher_to_plain,
                plain_to_cipher=branch_plain_to_cipher,
            )
            if conflict_reason is not None:
                reasoning_attempts.append(
                    {
                        "kind": "branch_test",
                        "cipher_word": target_cipher_word,
                        "plain_word": plain_word,
                        "result": "failure",
                        "reason": conflict_reason,
                    }
                )
                continue

            _extend_substitution_maps(
                cipher_text=target_cipher_word,
                plain_text=plain_word,
                cipher_to_plain=branch_cipher_to_plain,
                plain_to_cipher=branch_plain_to_cipher,
                new_pairs=new_pairs,
            )
            branch_assignments[target_cipher_word] = plain_word
            branch_used_plain_words.add(plain_word)
            branch_completed = _collect_query_assignments_from_state(
                unique_cipher_words=unique_cipher_words,
                prompt_example_words=prompt_example_words,
                cipher_to_plain=branch_cipher_to_plain,
                plain_to_cipher=branch_plain_to_cipher,
                assignments=branch_assignments,
                used_plain_words=branch_used_plain_words,
            )
            if not branch_completed:
                reasoning_attempts.append(
                    {
                        "kind": "branch_test",
                        "cipher_word": target_cipher_word,
                        "plain_word": plain_word,
                        "result": "failure",
                        "reason": "no complete assignment remains downstream",
                    }
                )
                continue

            sentence = _render_assignment_sentence(branch_completed[0], query_words)
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "full_assignment",
                    "sentence": sentence,
                }
            )

        new_pairs = []
        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=chosen_word,
            cipher_to_plain=resolved_cipher_to_plain,
            plain_to_cipher=resolved_plain_to_cipher,
            new_pairs=new_pairs,
        )
        assignments[target_cipher_word] = chosen_word
        selection = _select_next_cipher_word(
            unique_cipher_words=unique_cipher_words,
            assignments=assignments,
            used_plain_words=set(assignments.values()),
            prompt_example_words=prompt_example_words,
            cipher_to_plain=resolved_cipher_to_plain,
            plain_to_cipher=resolved_plain_to_cipher,
        )

    reasoning_attempts.append(
        {
            "kind": "final_choice",
            "sentence": " ".join(answer_words),
        }
    )
    return tuple(reasoning_attempts)


@cache
def build_text_cipher_word_by_word_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """query を逐語的に追う text cipher narrative event を返す。"""

    return _build_text_cipher_query_reasoning_attempts_from_answer(
        prompt,
        answer,
        fixed_mapping_builder=_build_fixed_mapping_reasoning_attempts,
    )


@cache
def build_text_cipher_mapping_step_by_step_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """例題の換字抽出も段階的に追う text cipher narrative event を返す。"""

    return _build_text_cipher_query_reasoning_attempts_from_answer(
        prompt,
        answer,
        fixed_mapping_builder=_build_detailed_fixed_mapping_reasoning_attempts,
    )


@cache
def build_text_cipher_confirmed_map_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """confirmed map だけを使う text cipher narrative event を返す。"""

    return _build_text_cipher_confirmed_map_reasoning_attempts_from_answer(
        prompt,
        answer,
        compact=False,
    )


@cache
def build_text_cipher_confirmed_map_compact_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """confirmed map の compact 版 narrative event を返す。"""

    return _build_text_cipher_confirmed_map_reasoning_attempts_from_answer(
        prompt,
        answer,
        compact=True,
    )


@cache
def build_text_cipher_confirmed_map_branching_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """confirmed map の branching 版 narrative event を返す。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_text = query_match.group(1).strip()
    query_words = query_text.split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    query_metadata = _build_query_metadata(query_text, query_words)
    cipher_to_plain, plain_to_cipher, reasoning_attempts = _build_detailed_fixed_mapping_reasoning_attempts(prompt)
    reasoning_attempts[0] = {"kind": "task_setup", **query_metadata}
    if cipher_to_plain is None or plain_to_cipher is None:
        return tuple(reasoning_attempts)

    reasoning_attempts.append({"kind": "query_restatement", **query_metadata})
    reasoning_attempts.append(
        {
            "kind": "target_constraints",
            "word_count": query_metadata["word_count"],
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    reasoning_attempts.append(
        {
            "kind": "query_application_intro",
            "query_text": query_text,
        }
    )
    reasoning_attempts.append({"kind": "target_pattern"})

    confirmed_assignments: dict[str, str] = {}
    resolved_words: list[str] = []
    unresolved_words: list[tuple[int, str]] = []
    decoded_words: list[str] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = _render_word_from_char_steps(char_steps)
        is_fully_resolved = "?" not in result_word
        reasoning_attempts.append(
            {
                "kind": "decoded_word",
                "word_index": word_index,
                "cipher_word": cipher_word,
                "pattern_or_word": result_word,
                "result_word": result_word,
                "char_steps": char_steps,
                "is_fully_resolved": is_fully_resolved,
            }
        )
        decoded_words.append(result_word)
        if is_fully_resolved:
            confirmed_assignments.setdefault(cipher_word, result_word)
            resolved_words.append(result_word)
        else:
            unresolved_words.append((word_index, cipher_word))

    query_pattern = " ".join(decoded_words)
    reasoning_attempts.append(
        {
            "kind": "decoded_target_summary",
            "pattern": query_pattern,
        }
    )

    if not unresolved_words:
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": " ".join(answer_words),
                "is_fully_determined": True,
            }
        )
        return tuple(reasoning_attempts)

    if resolved_words:
        reasoning_attempts.append(
            {
                "kind": "fixed_words",
                "words": list(dict.fromkeys(resolved_words)),
            }
        )
    if len(unresolved_words) == 1:
        unresolved_index, unresolved_cipher_word = unresolved_words[0]
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"word {unresolved_index} (`{unresolved_cipher_word}`)",
            }
        )
    else:
        reasoning_attempts.append(
            {
                "kind": "unresolved_words_summary",
                "words": [decoded_words[word_index - 1] for word_index, _ in unresolved_words],
            }
        )

    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    used_plain_words = set(confirmed_assignments.values())
    selection = _select_next_cipher_word_for_confirmed_map_reasoning(
        unique_cipher_words=unique_cipher_words,
        assignments=confirmed_assignments,
        used_plain_words=used_plain_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=cipher_to_plain,
        plain_to_cipher=plain_to_cipher,
    )
    if selection is None:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    target_cipher_word, target_candidates = selection
    target_word_index = next(
        word_index for word_index, unresolved_cipher_word in unresolved_words if unresolved_cipher_word == target_cipher_word
    )
    reasoning_attempts.append(
        {
            "kind": "choose_unresolved_word",
            "word_index": target_word_index,
            "cipher_word": target_cipher_word,
        }
    )

    unused_letters = _unused_plain_letters(plain_to_cipher)
    if unused_letters:
        reasoning_attempts.append(
            {
                "kind": "unused_plain_letters",
                "letters": unused_letters,
            }
        )

    preview_candidates = _build_partial_pattern_candidate_preview(
        cipher_word=target_cipher_word,
        used_plain_words=used_plain_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=cipher_to_plain,
        required_words=target_candidates,
    )
    reasoning_attempts.append(
        {
            "kind": "candidate_search",
            "cipher_word": target_cipher_word,
            "pattern": _render_partial_word_pattern(target_cipher_word, cipher_to_plain),
            "candidates": list(preview_candidates),
            "limit": 5,
        }
    )

    candidate_checks, _ = _build_candidate_check_results(
        cipher_word=target_cipher_word,
        plain_candidates=preview_candidates,
        cipher_to_plain=cipher_to_plain,
        plain_to_cipher=plain_to_cipher,
    )
    if candidate_checks:
        reasoning_attempts.append(
            {
                "kind": "candidate_check",
                "checks": candidate_checks,
                "limit": 5,
            }
        )
    reasoning_attempts.append(
        {
            "kind": "candidate_survivors",
            "cipher_word": target_cipher_word,
            "candidates": list(target_candidates),
        }
    )
    if not target_candidates:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    branch_outcomes: dict[str, dict[str, object]] = {}
    completed_assignments: list[dict[str, str]] = []
    for plain_word in target_candidates:
        branch_cipher_to_plain = dict(cipher_to_plain)
        branch_plain_to_cipher = dict(plain_to_cipher)
        branch_assignments = dict(confirmed_assignments)
        branch_used_plain_words = set(used_plain_words)
        new_pairs: list[tuple[str, str]] = []

        conflict_reason = _describe_extension_conflict(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
        )
        if conflict_reason is not None:
            branch_outcomes[plain_word] = {
                "entries": [],
                "updated_decode": query_pattern,
                "redecoded_events": [],
                "remaining_unresolved_words": [decoded_words[word_index - 1] for word_index, _ in unresolved_words],
                "next_selection": selection,
                "completed_assignments": [],
            }
            continue

        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            new_pairs=new_pairs,
        )
        branch_assignments[target_cipher_word] = plain_word
        branch_used_plain_words.add(plain_word)

        updated_decode = _render_query_pattern_from_state(query_words, branch_assignments, branch_cipher_to_plain)
        redecoded_events: list[dict[str, object]] = []
        remaining_unresolved_patterns: list[str] = []
        for word_index, cipher_word in unresolved_words:
            if cipher_word == target_cipher_word:
                continue
            redecoded_char_steps = _build_char_steps_for_word(cipher_word, branch_cipher_to_plain)
            redecoded_word = _render_word_from_char_steps(redecoded_char_steps)
            redecoded_events.append(
                {
                    "kind": "redecoded_word",
                    "word_index": word_index,
                    "cipher_word": cipher_word,
                    "char_steps": redecoded_char_steps,
                    "result_word": redecoded_word,
                    "pattern_or_word": redecoded_word,
                }
            )
            if "?" in redecoded_word:
                remaining_unresolved_patterns.append(redecoded_word)

        next_selection = _select_next_cipher_word_for_confirmed_map_reasoning(
            unique_cipher_words=unique_cipher_words,
            assignments=branch_assignments,
            used_plain_words=branch_used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
        )
        branch_completed = _collect_query_assignments_from_state(
            unique_cipher_words=unique_cipher_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            assignments=branch_assignments,
            used_plain_words=branch_used_plain_words,
        )
        completed_assignments.extend(branch_completed)
        branch_outcomes[plain_word] = {
            "entries": _mapping_entries_from_pairs(new_pairs),
            "updated_decode": updated_decode,
            "redecoded_events": redecoded_events,
            "remaining_unresolved_words": remaining_unresolved_patterns,
            "next_selection": next_selection,
            "completed_assignments": branch_completed,
        }

    narrated_candidates: list[str] = []
    rejected_candidate = next(
        (
            plain_word
            for plain_word in target_candidates
            if plain_word != final_assignment[target_cipher_word]
            and not branch_outcomes[plain_word]["completed_assignments"]
        ),
        None,
    )
    if rejected_candidate is not None:
        narrated_candidates.append(rejected_candidate)
    chosen_plain_word = final_assignment[target_cipher_word]
    if chosen_plain_word not in narrated_candidates:
        narrated_candidates.append(chosen_plain_word)

    for plain_word in narrated_candidates:
        outcome = branch_outcomes[plain_word]
        reasoning_attempts.append(
            {
                "kind": "try_candidate",
                "cipher_word": target_cipher_word,
                "plain_word": plain_word,
            }
        )
        entries = outcome["entries"]
        if entries:
            reasoning_attempts.append(
                {
                    "kind": "mapping_extension_from_candidate",
                    "entries": entries,
                }
            )
        reasoning_attempts.append(
            {
                "kind": "updated_decode",
                "sentence": outcome["updated_decode"],
                "pattern": outcome["updated_decode"],
            }
        )

        if len(unresolved_words) > 1:
            reasoning_attempts.append({"kind": "redecode_remaining_intro"})
            for redecoded_event in outcome["redecoded_events"]:
                reasoning_attempts.append(redecoded_event)
            reasoning_attempts.append(
                {
                    "kind": "remaining_unresolved_summary",
                    "words": outcome["remaining_unresolved_words"],
                }
            )
            next_selection = outcome["next_selection"]
            if next_selection is not None:
                next_cipher_word, _ = next_selection
                reasoning_attempts.append(
                    {
                        "kind": "next_unresolved_word",
                        "word_index": query_words.index(next_cipher_word) + 1,
                        "cipher_word": next_cipher_word,
                    }
                )

        if not outcome["completed_assignments"]:
            reasoning_attempts.append(
                {
                    "kind": "reject_candidate",
                    "plain_word": plain_word,
                }
            )
            continue
        if outcome["next_selection"] is not None:
            reasoning_attempts.append({"kind": "accept_candidate"})

    if not completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    selected_assignment, rerank_reason = _select_best_assignment_with_trace(
        candidate_assignments=completed_assignments,
        cipher_words=query_words,
    )
    final_choice_event: dict[str, object] = {
        "kind": "final_choice",
        "sentence": _render_assignment_sentence(selected_assignment, query_words),
        "is_fully_determined": False,
    }
    if rerank_reason is not None:
        final_choice_event["reason"] = rerank_reason
    reasoning_attempts.append(final_choice_event)
    return tuple(reasoning_attempts)


@cache
def build_text_cipher_confirmed_map_branching_fixed_vocabulary_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """固定語彙制約つき confirmed map branching trace を返す。"""

    return _build_text_cipher_confirmed_map_branching_fixed_vocabulary_like_reasoning_attempts_from_answer(
        prompt,
        answer,
        include_vocabulary_inventory=False,
    )


@cache
def build_text_cipher_confirmed_map_branching_explicit_vocabulary_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """固定語彙一覧と full branching を明示する confirmed map trace を返す。"""

    return build_text_cipher_confirmed_map_branching_explicit_vocabulary_full_branching_reasoning_attempts_from_answer(
        prompt,
        answer,
    )


@cache
def build_text_cipher_confirmed_map_branching_explicit_vocabulary_full_branching_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """固定語彙一覧と full branching を明示する confirmed map trace を返す。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_text = query_match.group(1).strip()
    query_words = query_text.split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    query_metadata = _build_query_metadata(query_text, query_words)
    cipher_to_plain, plain_to_cipher, reasoning_attempts = _build_detailed_fixed_mapping_reasoning_attempts(prompt)
    reasoning_attempts[0] = {"kind": "task_setup", **query_metadata}
    if cipher_to_plain is None or plain_to_cipher is None:
        return tuple(reasoning_attempts)

    reasoning_attempts.append({"kind": "query_restatement", **query_metadata})
    reasoning_attempts.append(
        {
            "kind": "target_constraints",
            "word_count": query_metadata["word_count"],
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    reasoning_attempts.append(
        {
            "kind": "query_application_intro",
            "query_text": query_text,
        }
    )
    reasoning_attempts.append({"kind": "target_pattern"})
    reasoning_attempts.append(
        {
            "kind": "fixed_vocabulary_inventory",
            "words": list(TEXT_CIPHER_FIXED_VOCABULARY),
        }
    )

    confirmed_assignments: dict[str, str] = {}
    resolved_words: list[str] = []
    unresolved_words: list[tuple[int, str]] = []
    decoded_words: list[str] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = _render_word_from_char_steps(char_steps)
        is_fully_resolved = "?" not in result_word
        reasoning_attempts.append(
            {
                "kind": "decoded_word",
                "word_index": word_index,
                "cipher_word": cipher_word,
                "pattern_or_word": result_word,
                "result_word": result_word,
                "char_steps": char_steps,
                "is_fully_resolved": is_fully_resolved,
            }
        )
        decoded_words.append(result_word)
        if is_fully_resolved:
            confirmed_assignments.setdefault(cipher_word, result_word)
            resolved_words.append(result_word)
        else:
            unresolved_words.append((word_index, cipher_word))

    query_pattern = " ".join(decoded_words)
    reasoning_attempts.append(
        {
            "kind": "decoded_target_summary",
            "pattern": query_pattern,
        }
    )

    if not unresolved_words:
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": " ".join(answer_words),
                "is_fully_determined": True,
            }
        )
        return tuple(reasoning_attempts)

    if resolved_words:
        reasoning_attempts.append(
            {
                "kind": "fixed_words",
                "words": list(dict.fromkeys(resolved_words)),
            }
        )
    if len(unresolved_words) == 1:
        unresolved_index, unresolved_cipher_word = unresolved_words[0]
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"word {unresolved_index} (`{unresolved_cipher_word}`)",
            }
        )
    else:
        reasoning_attempts.append(
            {
                "kind": "unresolved_words_summary",
                "words": [decoded_words[word_index - 1] for word_index, _ in unresolved_words],
            }
        )

    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    current_assignments = dict(confirmed_assignments)
    current_cipher_to_plain = dict(cipher_to_plain)
    current_plain_to_cipher = dict(plain_to_cipher)
    current_used_plain_words = set(confirmed_assignments.values())

    completed_assignments = _append_explicit_vocabulary_full_branching_resolution_attempts(
        reasoning_attempts=reasoning_attempts,
        query_words=query_words,
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        current_assignments=current_assignments,
        current_cipher_to_plain=current_cipher_to_plain,
        current_plain_to_cipher=current_plain_to_cipher,
        current_used_plain_words=current_used_plain_words,
        final_assignment=final_assignment,
        intro_kind="choose_unresolved_word",
        branch_plain_word=None,
    )
    if not completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    if final_assignment not in completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    unique_completed_sentences = {
        _render_assignment_sentence(assignment, query_words) for assignment in completed_assignments
    }
    final_choice_event: dict[str, object] = {
        "kind": "final_choice",
        "sentence": " ".join(answer_words),
        "is_fully_determined": len(unique_completed_sentences) == 1,
    }
    if len(unique_completed_sentences) > 1:
        final_choice_event["reason"] = (
            "Multiple complete assignments remain compatible with the mapping, so the mapping alone does not decide the final answer."
        )
    reasoning_attempts.append(final_choice_event)
    return tuple(reasoning_attempts)


def _build_text_cipher_confirmed_map_branching_fixed_vocabulary_like_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
    *,
    include_vocabulary_inventory: bool,
) -> tuple[dict[str, object], ...]:
    """固定語彙制約系 confirmed map branching trace の共通本体。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_text = query_match.group(1).strip()
    query_words = query_text.split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    query_metadata = _build_query_metadata(query_text, query_words)
    cipher_to_plain, plain_to_cipher, reasoning_attempts = _build_detailed_fixed_mapping_reasoning_attempts(prompt)
    reasoning_attempts[0] = {"kind": "task_setup", **query_metadata}
    if cipher_to_plain is None or plain_to_cipher is None:
        return tuple(reasoning_attempts)

    reasoning_attempts.append({"kind": "query_restatement", **query_metadata})
    reasoning_attempts.append(
        {
            "kind": "target_constraints",
            "word_count": query_metadata["word_count"],
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    reasoning_attempts.append(
        {
            "kind": "query_application_intro",
            "query_text": query_text,
        }
    )
    reasoning_attempts.append({"kind": "target_pattern"})
    if include_vocabulary_inventory:
        reasoning_attempts.append(
            {
                "kind": "fixed_vocabulary_inventory",
                "words": list(TEXT_CIPHER_FIXED_VOCABULARY),
            }
        )

    confirmed_assignments: dict[str, str] = {}
    resolved_words: list[str] = []
    unresolved_words: list[tuple[int, str]] = []
    decoded_words: list[str] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = _render_word_from_char_steps(char_steps)
        is_fully_resolved = "?" not in result_word
        reasoning_attempts.append(
            {
                "kind": "decoded_word",
                "word_index": word_index,
                "cipher_word": cipher_word,
                "pattern_or_word": result_word,
                "result_word": result_word,
                "char_steps": char_steps,
                "is_fully_resolved": is_fully_resolved,
            }
        )
        decoded_words.append(result_word)
        if is_fully_resolved:
            confirmed_assignments.setdefault(cipher_word, result_word)
            resolved_words.append(result_word)
        else:
            unresolved_words.append((word_index, cipher_word))

    query_pattern = " ".join(decoded_words)
    reasoning_attempts.append(
        {
            "kind": "decoded_target_summary",
            "pattern": query_pattern,
        }
    )

    if not unresolved_words:
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": " ".join(answer_words),
                "is_fully_determined": True,
            }
        )
        return tuple(reasoning_attempts)

    if resolved_words:
        reasoning_attempts.append(
            {
                "kind": "fixed_words",
                "words": list(dict.fromkeys(resolved_words)),
            }
        )
    if len(unresolved_words) == 1:
        unresolved_index, unresolved_cipher_word = unresolved_words[0]
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"word {unresolved_index} (`{unresolved_cipher_word}`)",
            }
        )
    else:
        reasoning_attempts.append(
            {
                "kind": "unresolved_words_summary",
                "words": [decoded_words[word_index - 1] for word_index, _ in unresolved_words],
            }
        )

    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    current_assignments = dict(confirmed_assignments)
    current_cipher_to_plain = dict(cipher_to_plain)
    current_plain_to_cipher = dict(plain_to_cipher)
    current_used_plain_words = set(confirmed_assignments.values())
    is_first_resolution = True

    while True:
        remaining_unresolved_details = _collect_unresolved_query_word_details(
            query_words=query_words,
            assignments=current_assignments,
            cipher_to_plain=current_cipher_to_plain,
        )
        if not remaining_unresolved_details:
            break

        selection = _select_next_cipher_word_for_confirmed_map_reasoning(
            unique_cipher_words=unique_cipher_words,
            assignments=current_assignments,
            used_plain_words=current_used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
            candidate_source=TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY,
        )
        if selection is None:
            reasoning_attempts.append({"kind": "no_full_assignment"})
            return tuple(reasoning_attempts)

        target_cipher_word, target_candidates = selection
        chosen_plain_word = final_assignment[target_cipher_word]
        if chosen_plain_word not in target_candidates:
            reasoning_attempts.append({"kind": "no_full_assignment"})
            return tuple(reasoning_attempts)

        target_word_index = query_words.index(target_cipher_word) + 1
        reasoning_attempts.append(
            {
                "kind": "choose_unresolved_word" if is_first_resolution else "next_unresolved_word",
                "word_index": target_word_index,
                "cipher_word": target_cipher_word,
            }
        )
        reasoning_attempts.append(
            {
                "kind": "candidate_pattern",
                "cipher_word": target_cipher_word,
                "pattern": _render_partial_word_pattern(target_cipher_word, current_cipher_to_plain),
            }
        )
        reasoning_attempts.append({"kind": "fixed_vocabulary_notice"})

        unused_letters = _unused_plain_letters(current_plain_to_cipher)
        if unused_letters:
            reasoning_attempts.append(
                {
                    "kind": "unused_plain_letters",
                    "letters": unused_letters,
                }
            )

        preview_candidates = _build_partial_pattern_candidate_preview(
            cipher_word=target_cipher_word,
            used_plain_words=current_used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=current_cipher_to_plain,
            required_words=target_candidates,
            candidate_source=TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY,
        )
        reasoning_attempts.append(
            {
                "kind": "candidate_search",
                "cipher_word": target_cipher_word,
                "pattern": _render_partial_word_pattern(target_cipher_word, current_cipher_to_plain),
                "candidates": list(preview_candidates),
            }
        )

        candidate_checks, _ = _build_candidate_check_results(
            cipher_word=target_cipher_word,
            plain_candidates=preview_candidates,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
        )
        if len(preview_candidates) > 1 and candidate_checks:
            reasoning_attempts.append(
                {
                    "kind": "candidate_check",
                    "checks": candidate_checks,
                }
            )

        reasoning_attempts.append(
            {
                "kind": "best_match",
                "plain_word": chosen_plain_word,
            }
        )

        new_pairs: list[tuple[str, str]] = []
        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=chosen_plain_word,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
            new_pairs=new_pairs,
        )
        current_assignments[target_cipher_word] = chosen_plain_word
        current_used_plain_words.add(chosen_plain_word)

        entries = _mapping_entries_from_pairs(new_pairs)
        if entries:
            reasoning_attempts.append(
                {
                    "kind": "mapping_extension_from_candidate",
                    "entries": entries,
                }
            )
        updated_decode = _render_query_pattern_from_state(
            query_words=query_words,
            assignments=current_assignments,
            cipher_to_plain=current_cipher_to_plain,
        )
        reasoning_attempts.append(
            {
                "kind": "updated_decode",
                "sentence": updated_decode,
                "pattern": updated_decode,
            }
        )

        remaining_unresolved_details = _collect_unresolved_query_word_details(
            query_words=query_words,
            assignments=current_assignments,
            cipher_to_plain=current_cipher_to_plain,
        )
        _append_redecoded_remaining_unresolved_reasoning_attempts(
            reasoning_attempts=reasoning_attempts,
            unresolved_details=remaining_unresolved_details,
        )
        is_first_resolution = False

    reasoning_attempts.append(
        {
            "kind": "final_choice",
            "sentence": " ".join(answer_words),
            "is_fully_determined": True,
        }
    )
    return tuple(reasoning_attempts)


def _append_explicit_vocabulary_full_branching_resolution_attempts(
    *,
    reasoning_attempts: list[dict[str, object]],
    query_words: list[str],
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    current_assignments: dict[str, str],
    current_cipher_to_plain: dict[str, str],
    current_plain_to_cipher: dict[str, str],
    current_used_plain_words: set[str],
    final_assignment: dict[str, str],
    intro_kind: str,
    branch_plain_word: str | None,
) -> list[dict[str, str]]:
    """現在 state から explicit-vocabulary full branching trace を追加する。"""

    while True:
        selection = _select_next_cipher_word_for_confirmed_map_reasoning(
            unique_cipher_words=unique_cipher_words,
            assignments=current_assignments,
            used_plain_words=current_used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
            candidate_source=TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY,
        )
        if selection is None:
            return [current_assignments.copy()]

        target_cipher_word, target_candidates = selection
        if branch_plain_word is None and final_assignment[target_cipher_word] not in target_candidates:
            return []

        target_word_index = query_words.index(target_cipher_word) + 1
        reasoning_attempts.append(
            {
                "kind": intro_kind,
                "word_index": target_word_index,
                "cipher_word": target_cipher_word,
            }
        )
        pattern = _render_partial_word_pattern(target_cipher_word, current_cipher_to_plain)
        reasoning_attempts.append(
            {
                "kind": "candidate_pattern",
                "cipher_word": target_cipher_word,
                "pattern": pattern,
            }
        )
        reasoning_attempts.append({"kind": "fixed_vocabulary_notice"})

        unused_letters = _unused_plain_letters(current_plain_to_cipher)
        if unused_letters:
            reasoning_attempts.append(
                {
                    "kind": "unused_plain_letters",
                    "letters": unused_letters,
                }
            )

        preview_candidates = _build_partial_pattern_candidate_preview(
            cipher_word=target_cipher_word,
            used_plain_words=current_used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=current_cipher_to_plain,
            required_words=target_candidates,
            candidate_source=TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY,
        )
        reasoning_attempts.append(
            {
                "kind": "candidate_search",
                "cipher_word": target_cipher_word,
                "pattern": pattern,
                "candidates": list(preview_candidates),
            }
        )

        candidate_checks, surviving_candidates = _build_candidate_check_results(
            cipher_word=target_cipher_word,
            plain_candidates=preview_candidates,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
        )
        if candidate_checks:
            reasoning_attempts.append(
                {
                    "kind": "candidate_check",
                    "checks": candidate_checks,
                }
            )

        if not surviving_candidates:
            if branch_plain_word is not None:
                reasoning_attempts.append(
                    {
                        "kind": "branch_reject",
                        "plain_word": branch_plain_word,
                        "reason": _describe_vocabulary_dead_end(
                            pattern=pattern,
                            preview_candidates=preview_candidates,
                        ),
                    }
                )
            return []

        if len(surviving_candidates) == 1:
            chosen_plain_word = surviving_candidates[0]
            reasoning_attempts.append(
                {
                    "kind": "best_match",
                    "plain_word": chosen_plain_word,
                }
            )
            _apply_explicit_vocabulary_candidate_to_trace_state(
                reasoning_attempts=reasoning_attempts,
                query_words=query_words,
                current_assignments=current_assignments,
                current_cipher_to_plain=current_cipher_to_plain,
                current_plain_to_cipher=current_plain_to_cipher,
                current_used_plain_words=current_used_plain_words,
                cipher_word=target_cipher_word,
                plain_word=chosen_plain_word,
            )
            remaining_unresolved_details = _collect_pending_query_word_details(
                query_words=query_words,
                assignments=current_assignments,
                cipher_to_plain=current_cipher_to_plain,
            )
            if not remaining_unresolved_details:
                if branch_plain_word is not None:
                    reasoning_attempts.append(
                        {
                            "kind": "remaining_unresolved_summary",
                            "words": [],
                        }
                    )
                    reasoning_attempts.append({"kind": "branch_complete"})
                return [current_assignments.copy()]

            _append_redecoded_remaining_unresolved_reasoning_attempts(
                reasoning_attempts=reasoning_attempts,
                unresolved_details=remaining_unresolved_details,
            )
            intro_kind = "next_unresolved_word"
            continue

        completed_assignments: list[dict[str, str]] = []
        for plain_word in surviving_candidates:
            completed_assignments.extend(
                _append_explicit_vocabulary_branch_candidate_attempts(
                    reasoning_attempts=reasoning_attempts,
                    query_words=query_words,
                    unique_cipher_words=unique_cipher_words,
                    prompt_example_words=prompt_example_words,
                    current_assignments=current_assignments,
                    current_cipher_to_plain=current_cipher_to_plain,
                    current_plain_to_cipher=current_plain_to_cipher,
                    current_used_plain_words=current_used_plain_words,
                    target_cipher_word=target_cipher_word,
                    plain_word=plain_word,
                    final_assignment=final_assignment,
                )
            )

        if branch_plain_word is None:
            reasoning_attempts.append(
                {
                    "kind": "best_match",
                    "plain_word": final_assignment[target_cipher_word],
                }
            )
        elif not completed_assignments:
            reasoning_attempts.append(
                {
                    "kind": "branch_reject",
                    "plain_word": branch_plain_word,
                    "reason": "every compatible continuation fails downstream",
                }
            )
        return completed_assignments


def _append_explicit_vocabulary_branch_candidate_attempts(
    *,
    reasoning_attempts: list[dict[str, object]],
    query_words: list[str],
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    current_assignments: dict[str, str],
    current_cipher_to_plain: dict[str, str],
    current_plain_to_cipher: dict[str, str],
    current_used_plain_words: set[str],
    target_cipher_word: str,
    plain_word: str,
    final_assignment: dict[str, str],
) -> list[dict[str, str]]:
    """1 候補ぶんの branch trace を最後まで展開する。"""

    reasoning_attempts.append(
        {
            "kind": "branch_test",
            "cipher_word": target_cipher_word,
            "plain_word": plain_word,
        }
    )

    branch_assignments = dict(current_assignments)
    branch_cipher_to_plain = dict(current_cipher_to_plain)
    branch_plain_to_cipher = dict(current_plain_to_cipher)
    branch_used_plain_words = set(current_used_plain_words)
    _apply_explicit_vocabulary_candidate_to_trace_state(
        reasoning_attempts=reasoning_attempts,
        query_words=query_words,
        current_assignments=branch_assignments,
        current_cipher_to_plain=branch_cipher_to_plain,
        current_plain_to_cipher=branch_plain_to_cipher,
        current_used_plain_words=branch_used_plain_words,
        cipher_word=target_cipher_word,
        plain_word=plain_word,
    )

    remaining_unresolved_details = _collect_pending_query_word_details(
        query_words=query_words,
        assignments=branch_assignments,
        cipher_to_plain=branch_cipher_to_plain,
    )
    if not remaining_unresolved_details:
        reasoning_attempts.append(
            {
                "kind": "remaining_unresolved_summary",
                "words": [],
            }
        )
        reasoning_attempts.append({"kind": "branch_complete"})
        return [branch_assignments.copy()]

    _append_redecoded_remaining_unresolved_reasoning_attempts(
        reasoning_attempts=reasoning_attempts,
        unresolved_details=remaining_unresolved_details,
    )
    return _append_explicit_vocabulary_full_branching_resolution_attempts(
        reasoning_attempts=reasoning_attempts,
        query_words=query_words,
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        current_assignments=branch_assignments,
        current_cipher_to_plain=branch_cipher_to_plain,
        current_plain_to_cipher=branch_plain_to_cipher,
        current_used_plain_words=branch_used_plain_words,
        final_assignment=final_assignment,
        intro_kind="next_unresolved_word",
        branch_plain_word=plain_word,
    )


def _apply_explicit_vocabulary_candidate_to_trace_state(
    *,
    reasoning_attempts: list[dict[str, object]],
    query_words: list[str],
    current_assignments: dict[str, str],
    current_cipher_to_plain: dict[str, str],
    current_plain_to_cipher: dict[str, str],
    current_used_plain_words: set[str],
    cipher_word: str,
    plain_word: str,
) -> None:
    """候補語を現在 state に適用し、更新 event を追加する。"""

    new_pairs: list[tuple[str, str]] = []
    _extend_substitution_maps(
        cipher_text=cipher_word,
        plain_text=plain_word,
        cipher_to_plain=current_cipher_to_plain,
        plain_to_cipher=current_plain_to_cipher,
        new_pairs=new_pairs,
    )
    current_assignments[cipher_word] = plain_word
    current_used_plain_words.add(plain_word)

    entries = _mapping_entries_from_pairs(new_pairs)
    if entries:
        reasoning_attempts.append(
            {
                "kind": "mapping_extension_from_candidate",
                "entries": entries,
            }
        )

    updated_decode = _render_query_pattern_from_state(
        query_words=query_words,
        assignments=current_assignments,
        cipher_to_plain=current_cipher_to_plain,
    )
    reasoning_attempts.append(
        {
            "kind": "updated_decode",
            "sentence": updated_decode,
            "pattern": updated_decode,
        }
    )


def _describe_vocabulary_dead_end(
    *,
    pattern: str,
    preview_candidates: tuple[str, ...],
) -> str:
    """固定語彙探索が詰んだ理由を短く返す。"""

    if not preview_candidates:
        return f"no vocabulary word matches the remaining pattern `{pattern}`"
    return f"every vocabulary word matching `{pattern}` conflicts with the current mapping"


def _collect_pending_query_word_details(
    *,
    query_words: list[str],
    assignments: dict[str, str],
    cipher_to_plain: dict[str, str],
) -> list[dict[str, object]]:
    """未 assign の query 語を、`?` の有無に関係なく返す。"""

    pending_details: list[dict[str, object]] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        if cipher_word in assignments:
            continue
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = _render_word_from_char_steps(char_steps)
        pending_details.append(
            {
                "word_index": word_index,
                "cipher_word": cipher_word,
                "char_steps": char_steps,
                "result_word": result_word,
            }
        )
    return pending_details


@cache
def build_text_cipher_confirmed_map_branching_hybrid_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
) -> tuple[dict[str, object], ...]:
    """032/036 hybrid 方針の text cipher trace event を返す。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_text = query_match.group(1).strip()
    query_words = query_text.split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    example_pairs = _extract_example_pairs(prompt)
    reasoning_attempts: list[dict[str, object]] = [
        {
            "kind": "hybrid_intro",
            "query_text": query_text,
        },
        {
            "kind": "section",
            "title": "Source Copy",
        },
        {
            "kind": "source_copy",
            "blocks": [
                {
                    "text": text,
                    "words": text.split(),
                }
                for text in [*(cipher_text for cipher_text, _ in example_pairs), query_text]
            ],
        },
        {
            "kind": "section",
            "title": "Confirmed Map From Examples",
        },
    ]

    cipher_to_plain: dict[str, str] = {}
    plain_to_cipher: dict[str, str] = {}
    for example_index, (cipher_text, plain_text) in enumerate(example_pairs, start=1):
        reasoning_attempts.append(
            {
                "kind": "example_heading",
                "example_index": example_index,
                "cipher_text": cipher_text,
                "plain_text": plain_text,
            }
        )
        cipher_words = cipher_text.split()
        plain_words = plain_text.split()
        if len(cipher_words) != len(plain_words):
            reasoning_attempts.append({"kind": "mapping_contradiction"})
            return tuple(reasoning_attempts)

        for cipher_word, plain_word in zip(cipher_words, plain_words, strict=True):
            reasoning_attempts.append(
                {
                    "kind": "example_word_intro",
                    "cipher_word": cipher_word,
                    "plain_word": plain_word,
                }
            )
            (
                char_steps,
                word_new_pairs,
                word_confirmed_pairs,
                word_conflict_pairs,
                has_conflict,
            ) = _build_example_word_alignment_reasoning(
                cipher_word=cipher_word,
                plain_word=plain_word,
                cipher_to_plain=cipher_to_plain,
                plain_to_cipher=plain_to_cipher,
            )
            reasoning_attempts.append(
                {
                    "kind": "example_word_char_steps",
                    "steps": char_steps,
                }
            )

            word_update_event: dict[str, object] = {"kind": "example_word_mapping_update"}
            if word_new_pairs:
                word_update_event["new_entries"] = _mapping_entries_from_pairs(word_new_pairs)
            if word_confirmed_pairs:
                word_update_event["confirmed_entries"] = _mapping_entries_from_pairs(word_confirmed_pairs)
            if word_conflict_pairs:
                word_update_event["conflict_entries"] = _mapping_entries_from_pairs(word_conflict_pairs)
            if len(word_update_event) > 1:
                reasoning_attempts.append(word_update_event)

            if has_conflict:
                reasoning_attempts.append({"kind": "mapping_contradiction"})
                return tuple(reasoning_attempts)

        reasoning_attempts.append(
            {
                "kind": "example_mapping_snapshot",
                "example_index": example_index,
                "entries": _mapping_entries_from_dict(cipher_to_plain),
            }
        )

    reasoning_attempts.append(
        {
            "kind": "mapping_status",
            "entries": _mapping_entries_from_dict(cipher_to_plain),
            "inverse_entries": _inverse_mapping_entries_from_dict(plain_to_cipher),
            "unknown_characters": [letter for letter in ascii_lowercase if letter not in cipher_to_plain],
            "unmapped_target_letters": _unused_plain_letters(plain_to_cipher),
        }
    )

    reasoning_attempts.append(
        {
            "kind": "section",
            "title": "Initial Query Decode",
        }
    )

    current_assignments: dict[str, str] = {}
    resolved_words: list[str] = []
    unresolved_patterns: list[str] = []
    decoded_words: list[str] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = _render_word_from_char_steps(char_steps)
        reasoning_attempts.append(
            {
                "kind": "hybrid_decoded_word",
                "word_index": word_index,
                "cipher_word": cipher_word,
                "char_steps": char_steps,
                "result_word": result_word,
            }
        )
        decoded_words.append(result_word)
        if "?" not in result_word:
            current_assignments.setdefault(cipher_word, result_word)
            resolved_words.append(result_word)
        else:
            unresolved_patterns.append(result_word)

    current_decode = " ".join(decoded_words)
    reasoning_attempts.append(
        {
            "kind": "hybrid_decode_summary",
            "current_decode": current_decode,
            "fixed_words": list(dict.fromkeys(resolved_words)),
            "unresolved_words": unresolved_patterns,
        }
    )

    if not unresolved_patterns:
        reasoning_attempts.append(
            {
                "kind": "section",
                "title": "Finalize",
            }
        )
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": " ".join(answer_words),
            }
        )
        return tuple(reasoning_attempts)

    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    completed_assignments = _append_hybrid_resolution_attempts(
        reasoning_attempts=reasoning_attempts,
        query_words=query_words,
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        current_assignments=current_assignments,
        current_cipher_to_plain=dict(cipher_to_plain),
        current_plain_to_cipher=dict(plain_to_cipher),
        current_used_plain_words=set(resolved_words),
        final_assignment=final_assignment,
        branch_plain_word=None,
    )
    if not completed_assignments or final_assignment not in completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    reasoning_attempts.append(
        {
            "kind": "final_choice",
            "sentence": " ".join(answer_words),
        }
    )
    return tuple(reasoning_attempts)


def _append_hybrid_resolution_attempts(
    *,
    reasoning_attempts: list[dict[str, object]],
    query_words: list[str],
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    current_assignments: dict[str, str],
    current_cipher_to_plain: dict[str, str],
    current_plain_to_cipher: dict[str, str],
    current_used_plain_words: set[str],
    final_assignment: dict[str, str],
    branch_plain_word: str | None,
) -> list[dict[str, str]]:
    """現在 state から hybrid trace の未解決語処理を追加する。"""

    while True:
        selection = _select_next_cipher_word_for_confirmed_map_reasoning(
            unique_cipher_words=unique_cipher_words,
            assignments=current_assignments,
            used_plain_words=current_used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
            candidate_source=TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY,
        )
        if selection is None:
            return [current_assignments.copy()]

        target_cipher_word, target_candidates = selection
        target_word_index = query_words.index(target_cipher_word) + 1
        pattern = _render_partial_word_pattern(target_cipher_word, current_cipher_to_plain)
        scan_records, pattern_matches = _build_hybrid_fixed_vocabulary_scan(
            cipher_word=target_cipher_word,
            pattern=pattern,
            used_plain_words=current_used_plain_words,
        )
        reasoning_attempts.append(
            {
                "kind": "section",
                "title": f"Resolve Unresolved Word: {target_cipher_word} -> {pattern}",
            }
        )
        reasoning_attempts.append(
            {
                "kind": "hybrid_candidate_pattern",
                "word_index": target_word_index,
                "cipher_word": target_cipher_word,
                "pattern": pattern,
            }
        )
        reasoning_attempts.append(
            {
                "kind": "hybrid_vocabulary_scan",
                "records": scan_records,
            }
        )
        reasoning_attempts.append(
            {
                "kind": "candidate_search_plain",
                "candidates": list(pattern_matches),
            }
        )

        candidate_checks, surviving_candidates = _build_candidate_check_results(
            cipher_word=target_cipher_word,
            plain_candidates=pattern_matches,
            cipher_to_plain=current_cipher_to_plain,
            plain_to_cipher=current_plain_to_cipher,
        )
        if candidate_checks:
            reasoning_attempts.append(
                {
                    "kind": "candidate_check",
                    "checks": candidate_checks,
                }
            )

        if not surviving_candidates:
            if branch_plain_word is not None:
                reasoning_attempts.append(
                    {
                        "kind": "branch_reject",
                        "plain_word": branch_plain_word,
                        "reason": _describe_vocabulary_dead_end(
                            pattern=pattern,
                            preview_candidates=pattern_matches,
                        ),
                    }
                )
            return []

        if branch_plain_word is None and final_assignment[target_cipher_word] not in surviving_candidates:
            return []

        if len(surviving_candidates) == 1:
            chosen_plain_word = surviving_candidates[0]
            reasoning_attempts.append(
                {
                    "kind": "best_match",
                    "plain_word": chosen_plain_word,
                }
            )
            is_final_step = len(current_assignments) + 1 == len(unique_cipher_words)
            _apply_hybrid_candidate_to_trace_state(
                reasoning_attempts=reasoning_attempts,
                query_words=query_words,
                current_assignments=current_assignments,
                current_cipher_to_plain=current_cipher_to_plain,
                current_plain_to_cipher=current_plain_to_cipher,
                current_used_plain_words=current_used_plain_words,
                cipher_word=target_cipher_word,
                plain_word=chosen_plain_word,
                section_title="Finalize" if is_final_step else "Apply New Mapping And Re-decode",
                include_redecode=not is_final_step,
            )
            if is_final_step:
                return [current_assignments.copy()]
            continue

        completed_assignments: list[dict[str, str]] = []
        for plain_word in surviving_candidates:
            completed_assignments.extend(
                _append_hybrid_branch_candidate_attempts(
                    reasoning_attempts=reasoning_attempts,
                    query_words=query_words,
                    unique_cipher_words=unique_cipher_words,
                    prompt_example_words=prompt_example_words,
                    current_assignments=current_assignments,
                    current_cipher_to_plain=current_cipher_to_plain,
                    current_plain_to_cipher=current_plain_to_cipher,
                    current_used_plain_words=current_used_plain_words,
                    target_cipher_word=target_cipher_word,
                    plain_word=plain_word,
                    final_assignment=final_assignment,
                )
            )

        if branch_plain_word is None:
            chosen_plain_word = final_assignment[target_cipher_word]
            reasoning_attempts.append(
                {
                    "kind": "best_match",
                    "plain_word": chosen_plain_word,
                }
            )
            is_final_step = len(current_assignments) + 1 == len(unique_cipher_words)
            _apply_hybrid_candidate_to_trace_state(
                reasoning_attempts=reasoning_attempts,
                query_words=query_words,
                current_assignments=current_assignments,
                current_cipher_to_plain=current_cipher_to_plain,
                current_plain_to_cipher=current_plain_to_cipher,
                current_used_plain_words=current_used_plain_words,
                cipher_word=target_cipher_word,
                plain_word=chosen_plain_word,
                section_title="Finalize" if is_final_step else "Apply New Mapping And Re-decode",
                include_redecode=not is_final_step,
            )
            if is_final_step:
                return completed_assignments or [current_assignments.copy()]
            continue

        if not completed_assignments:
            reasoning_attempts.append(
                {
                    "kind": "branch_reject",
                    "plain_word": branch_plain_word,
                    "reason": "every compatible continuation fails downstream",
                }
            )
        return completed_assignments


def _append_hybrid_branch_candidate_attempts(
    *,
    reasoning_attempts: list[dict[str, object]],
    query_words: list[str],
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    current_assignments: dict[str, str],
    current_cipher_to_plain: dict[str, str],
    current_plain_to_cipher: dict[str, str],
    current_used_plain_words: set[str],
    target_cipher_word: str,
    plain_word: str,
    final_assignment: dict[str, str],
) -> list[dict[str, str]]:
    """1 候補ぶんの branch trace を最後まで展開する。"""

    reasoning_attempts.append(
        {
            "kind": "branch_test",
            "cipher_word": target_cipher_word,
            "plain_word": plain_word,
        }
    )

    branch_assignments = dict(current_assignments)
    branch_cipher_to_plain = dict(current_cipher_to_plain)
    branch_plain_to_cipher = dict(current_plain_to_cipher)
    branch_used_plain_words = set(current_used_plain_words)
    is_final_step = len(branch_assignments) + 1 == len(unique_cipher_words)
    _apply_hybrid_candidate_to_trace_state(
        reasoning_attempts=reasoning_attempts,
        query_words=query_words,
        current_assignments=branch_assignments,
        current_cipher_to_plain=branch_cipher_to_plain,
        current_plain_to_cipher=branch_plain_to_cipher,
        current_used_plain_words=branch_used_plain_words,
        cipher_word=target_cipher_word,
        plain_word=plain_word,
        section_title=None,
        include_redecode=not is_final_step,
    )
    if is_final_step:
        return [branch_assignments.copy()]

    completed_assignments = _append_hybrid_resolution_attempts(
        reasoning_attempts=reasoning_attempts,
        query_words=query_words,
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        current_assignments=branch_assignments,
        current_cipher_to_plain=branch_cipher_to_plain,
        current_plain_to_cipher=branch_plain_to_cipher,
        current_used_plain_words=branch_used_plain_words,
        final_assignment=final_assignment,
        branch_plain_word=plain_word,
    )
    return completed_assignments


def _apply_hybrid_candidate_to_trace_state(
    *,
    reasoning_attempts: list[dict[str, object]],
    query_words: list[str],
    current_assignments: dict[str, str],
    current_cipher_to_plain: dict[str, str],
    current_plain_to_cipher: dict[str, str],
    current_used_plain_words: set[str],
    cipher_word: str,
    plain_word: str,
    section_title: str | None,
    include_redecode: bool,
) -> None:
    """候補語を state に適用し、hybrid 向けの更新 event を追加する。"""

    if section_title is not None:
        reasoning_attempts.append(
            {
                "kind": "section",
                "title": section_title,
            }
        )

    new_pairs: list[tuple[str, str]] = []
    _extend_substitution_maps(
        cipher_text=cipher_word,
        plain_text=plain_word,
        cipher_to_plain=current_cipher_to_plain,
        plain_to_cipher=current_plain_to_cipher,
        new_pairs=new_pairs,
    )
    current_assignments[cipher_word] = plain_word
    current_used_plain_words.add(plain_word)

    reasoning_attempts.append(
        {
            "kind": "hybrid_new_mapping",
            "entries": _mapping_entries_from_pairs(new_pairs),
        }
    )
    updated_decode = _render_query_pattern_from_state(
        query_words=query_words,
        assignments=current_assignments,
        cipher_to_plain=current_cipher_to_plain,
    )

    if include_redecode:
        pending_details = _collect_pending_query_word_details(
            query_words=query_words,
            assignments=current_assignments,
            cipher_to_plain=current_cipher_to_plain,
        )
        for word_index, cipher_query_word in enumerate(query_words, start=1):
            decoded_word = current_assignments.get(
                cipher_query_word,
                _render_partial_word_pattern(cipher_query_word, current_cipher_to_plain),
            )
            reasoning_attempts.append(
                {
                    "kind": "hybrid_redecoded_word",
                    "word_index": word_index,
                    "result_word": decoded_word,
                }
            )
        reasoning_attempts.append(
            {
                "kind": "hybrid_decode_summary",
                "current_decode": updated_decode,
                "fixed_words": list(dict.fromkeys(current_assignments[word] for word in query_words if word in current_assignments)),
                "unresolved_words": [str(detail["result_word"]) for detail in pending_details],
            }
        )
        return

    reasoning_attempts.append(
        {
            "kind": "updated_decode",
            "sentence": updated_decode,
        }
    )


def _build_hybrid_fixed_vocabulary_scan(
    *,
    cipher_word: str,
    pattern: str,
    used_plain_words: set[str],
) -> tuple[list[dict[str, object]], tuple[str, ...]]:
    """固定語彙 77 語を順に照合した比較表を返す。"""

    scan_records: list[dict[str, object]] = []
    matching_words: list[str] = []
    for plain_word in TEXT_CIPHER_FIXED_VOCABULARY:
        record: dict[str, object] = {
            "candidate": plain_word,
            "word_length": len(plain_word),
        }
        if len(plain_word) != len(cipher_word):
            record["result"] = "length_mismatch"
            scan_records.append(record)
            continue

        record["candidate_characters"] = list(plain_word)
        comparisons: list[dict[str, object]] = []
        has_mismatch = False
        for index, (candidate_character, pattern_character) in enumerate(zip(plain_word, pattern, strict=True)):
            comparison: dict[str, object] = {
                "index": index,
                "candidate_character": candidate_character,
                "pattern_character": pattern_character,
            }
            if pattern_character == "?":
                comparison["result"] = "new"
            elif candidate_character == pattern_character:
                comparison["result"] = "match"
            else:
                comparison["result"] = "mismatch"
                has_mismatch = True
                comparisons.append(comparison)
                break
            comparisons.append(comparison)
        record["comparisons"] = comparisons
        if has_mismatch:
            record["result"] = "pattern_mismatch"
            scan_records.append(record)
            continue
        record["result"] = "pattern_match"
        if plain_word in used_plain_words:
            record["note"] = "already fixed"
        else:
            matching_words.append(plain_word)
        scan_records.append(record)

    return scan_records, tuple(matching_words)


def _inverse_mapping_entries_from_dict(plain_to_cipher: dict[str, str]) -> list[dict[str, str]]:
    """平文->暗号の逆対応を template 用の辞書列へ変換する。"""

    return [
        {
            "plain_character": plain_character,
            "cipher_character": plain_to_cipher.get(plain_character, "?"),
        }
        for plain_character in ascii_lowercase
    ]


def _build_text_cipher_confirmed_map_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
    *,
    compact: bool,
) -> tuple[dict[str, object], ...]:
    """confirmed map 系 template 向け event を組み立てる。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_text = query_match.group(1).strip()
    query_words = query_text.split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    query_metadata = _build_query_metadata(query_text, query_words)
    cipher_to_plain, plain_to_cipher, reasoning_attempts = _build_detailed_fixed_mapping_reasoning_attempts(prompt)
    reasoning_attempts[0] = {"kind": "task_setup", **query_metadata}
    if cipher_to_plain is None or plain_to_cipher is None:
        return tuple(reasoning_attempts)

    reasoning_attempts.append({"kind": "query_restatement", **query_metadata})
    reasoning_attempts.append(
        {
            "kind": "target_constraints",
            "word_count": query_metadata["word_count"],
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    reasoning_attempts.append(
        {
            "kind": "query_application_intro",
            "query_text": query_text,
        }
    )
    reasoning_attempts.append({"kind": "target_pattern"})

    confirmed_assignments: dict[str, str] = {}
    resolved_words: list[str] = []
    unresolved_words: list[tuple[int, str]] = []
    decoded_words: list[str] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = _render_word_from_char_steps(char_steps)
        is_fully_resolved = "?" not in result_word
        reasoning_attempts.append(
            {
                "kind": "decoded_word",
                "word_index": word_index,
                "cipher_word": cipher_word,
                "cipher_chars": list(cipher_word),
                "pattern_or_word": result_word,
                "result_word": result_word,
                "relevant_entries": _mapping_entries_for_word(cipher_word, cipher_to_plain),
                "char_steps": char_steps,
                "is_fully_resolved": is_fully_resolved,
            }
        )
        decoded_words.append(result_word)
        if is_fully_resolved:
            confirmed_assignments.setdefault(cipher_word, result_word)
            resolved_words.append(result_word)
        else:
            unresolved_words.append((word_index, cipher_word))

    query_pattern = " ".join(decoded_words)
    reasoning_attempts.append(
        {
            "kind": "decoded_target_summary",
            "pattern": query_pattern,
        }
    )

    if not unresolved_words:
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": " ".join(answer_words),
                "is_fully_determined": True,
            }
        )
        reasoning_attempts.append(
            {
                "kind": "final_sanity_check",
                "word_lengths": query_metadata["word_lengths"],
            }
        )
        return tuple(reasoning_attempts)

    if resolved_words:
        reasoning_attempts.append(
            {
                "kind": "fixed_words",
                "words": list(dict.fromkeys(resolved_words)),
            }
        )
    if len(unresolved_words) == 1:
        unresolved_index, unresolved_cipher_word = unresolved_words[0]
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"word {unresolved_index} (`{unresolved_cipher_word}`)",
            }
        )
    elif compact:
        reasoning_attempts.append(
            {
                "kind": "unresolved_words_summary",
                "words": [decoded_words[word_index - 1] for word_index, _ in unresolved_words],
            }
        )
    else:
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"{len(unresolved_words)} unresolved words in the query",
            }
        )

    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    used_plain_words = set(confirmed_assignments.values())
    selection = _select_next_cipher_word_for_confirmed_map_reasoning(
        unique_cipher_words=unique_cipher_words,
        assignments=confirmed_assignments,
        used_plain_words=used_plain_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=cipher_to_plain,
        plain_to_cipher=plain_to_cipher,
    )
    if selection is None:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    target_cipher_word, target_candidates = selection
    unused_letters = _unused_plain_letters(plain_to_cipher)
    if unused_letters:
        reasoning_attempts.append(
            {
                "kind": "unused_plain_letters",
                "letters": unused_letters,
            }
        )

    preview_candidates = _build_partial_pattern_candidate_preview(
        cipher_word=target_cipher_word,
        used_plain_words=used_plain_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=cipher_to_plain,
        required_words=target_candidates,
    )
    reasoning_attempts.append(
        {
            "kind": "candidate_search",
            "cipher_word": target_cipher_word,
            "pattern": _render_partial_word_pattern(target_cipher_word, cipher_to_plain),
            "candidates": list(preview_candidates),
        }
    )

    candidate_checks, surviving_candidates = _build_candidate_check_results(
        cipher_word=target_cipher_word,
        plain_candidates=preview_candidates,
        cipher_to_plain=cipher_to_plain,
        plain_to_cipher=plain_to_cipher,
    )
    if candidate_checks:
        reasoning_attempts.append(
            {
                "kind": "candidate_check",
                "checks": candidate_checks,
            }
        )
    if surviving_candidates:
        reasoning_attempts.append(
            {
                "kind": "candidate_survivors",
                "cipher_word": target_cipher_word,
                "candidates": surviving_candidates,
            }
        )

    completed_assignments: list[dict[str, str]] = []
    for plain_word in target_candidates:
        branch_cipher_to_plain = dict(cipher_to_plain)
        branch_plain_to_cipher = dict(plain_to_cipher)
        branch_assignments = dict(confirmed_assignments)
        branch_used_plain_words = set(used_plain_words)
        new_pairs: list[tuple[str, str]] = []

        conflict_reason = _describe_extension_conflict(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
        )
        if conflict_reason is not None:
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "failure",
                    "reason": conflict_reason,
                }
            )
            continue

        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            new_pairs=new_pairs,
        )
        branch_assignments[target_cipher_word] = plain_word
        branch_used_plain_words.add(plain_word)
        branch_completed = _collect_query_assignments_from_state(
            unique_cipher_words=unique_cipher_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            assignments=branch_assignments,
            used_plain_words=branch_used_plain_words,
        )
        if not branch_completed:
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "failure",
                    "reason": "no complete assignment remains downstream",
                }
            )
            continue

        completed_assignments.extend(branch_completed)
        reasoning_attempts.append(
            {
                "kind": "branch_test",
                "cipher_word": target_cipher_word,
                "plain_word": plain_word,
                "result": "full_assignment",
                "sentence": _render_assignment_sentence(branch_completed[0], query_words),
            }
        )

    if not completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    if compact and len(unresolved_words) > 1:
        chosen_plain_word = final_assignment[target_cipher_word]
        chosen_new_pairs = _collect_induced_pairs_for_candidate(
            target_cipher_word,
            chosen_plain_word,
            cipher_to_plain,
        )
        if chosen_new_pairs:
            reasoning_attempts.append(
                {
                    "kind": "mapping_extension_from_candidate",
                    "entries": _mapping_entries_from_pairs(chosen_new_pairs),
                }
            )

        redecode_cipher_to_plain = dict(cipher_to_plain)
        redecode_plain_to_cipher = dict(plain_to_cipher)
        redecode_new_pairs: list[tuple[str, str]] = []
        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=chosen_plain_word,
            cipher_to_plain=redecode_cipher_to_plain,
            plain_to_cipher=redecode_plain_to_cipher,
            new_pairs=redecode_new_pairs,
        )
        reasoning_attempts.append({"kind": "redecode_remaining_intro"})

        remaining_unresolved_words: list[str] = []
        for word_index, cipher_word in unresolved_words:
            if cipher_word == target_cipher_word:
                continue
            redecoded_char_steps = _build_char_steps_for_word(cipher_word, redecode_cipher_to_plain)
            redecoded_word = _render_word_from_char_steps(redecoded_char_steps)
            reasoning_attempts.append(
                {
                    "kind": "redecoded_word",
                    "word_index": word_index,
                    "cipher_word": cipher_word,
                    "char_steps": redecoded_char_steps,
                    "result_word": redecoded_word,
                    "pattern_or_word": redecoded_word,
                }
            )
            if "?" in redecoded_word:
                remaining_unresolved_words.append(redecoded_word)
        if remaining_unresolved_words:
            reasoning_attempts.append(
                {
                    "kind": "remaining_unresolved_summary",
                    "words": remaining_unresolved_words,
                }
            )

    selected_assignment, rerank_reason = _select_best_assignment_with_trace(
        candidate_assignments=completed_assignments,
        cipher_words=query_words,
    )
    final_choice_event: dict[str, object] = {
        "kind": "final_choice",
        "sentence": _render_assignment_sentence(selected_assignment, query_words),
        "is_fully_determined": False,
    }
    if rerank_reason is not None:
        final_choice_event["reason"] = rerank_reason
    reasoning_attempts.append(final_choice_event)
    reasoning_attempts.append(
        {
            "kind": "final_sanity_check",
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    return tuple(reasoning_attempts)


def _build_text_cipher_query_reasoning_attempts_from_answer(
    prompt: str,
    answer: str,
    *,
    fixed_mapping_builder,
) -> tuple[dict[str, object], ...]:
    """固定換字表 builder を切り替えながら query 側の event を組み立てる。"""

    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return ({"kind": "parse_failure"},)

    query_text = query_match.group(1).strip()
    query_words = query_text.split()
    answer_words = str(answer).strip().split()
    if len(query_words) != len(answer_words):
        raise ValueError("text_cipher の query と answer の語数が一致しません。")

    query_metadata = _build_query_metadata(query_text, query_words)
    cipher_to_plain, plain_to_cipher, reasoning_attempts = fixed_mapping_builder(prompt)
    reasoning_attempts[0] = {"kind": "task_setup", **query_metadata}
    if cipher_to_plain is None or plain_to_cipher is None:
        return tuple(reasoning_attempts)

    reasoning_attempts.append({"kind": "query_restatement", **query_metadata})
    reasoning_attempts.append(
        {
            "kind": "target_constraints",
            "word_count": query_metadata["word_count"],
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    reasoning_attempts.append(
        {
            "kind": "query_application_intro",
            "query_text": query_text,
        }
    )

    final_assignment = _build_final_text_cipher_assignment(query_words, answer_words)
    prompt_example_words = _extract_prompt_example_words(prompt)
    unique_cipher_words = list(dict.fromkeys(query_words))
    assignments, resolved_cipher_to_plain, resolved_plain_to_cipher, selection = _resolve_deterministic_query_words(
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=dict(cipher_to_plain),
        plain_to_cipher=dict(plain_to_cipher),
        reasoning_attempts=None,
    )

    query_pattern = _render_query_pattern_from_state(query_words, assignments, resolved_cipher_to_plain)
    reasoning_attempts.append(
        {
            "kind": "target_pattern",
            "cipher_text": query_text,
            "pattern": query_pattern,
        }
    )

    resolved_words: list[str] = []
    unresolved_words: list[tuple[int, str]] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        result_word = assignments.get(cipher_word, _render_partial_word_pattern(cipher_word, resolved_cipher_to_plain))
        is_fully_resolved = "?" not in result_word
        reasoning_attempts.append(
            {
                "kind": "decoded_word",
                "word_index": word_index,
                "cipher_word": cipher_word,
                "pattern_or_word": result_word,
                "result_word": result_word,
                "relevant_entries": _mapping_entries_for_word(cipher_word, resolved_cipher_to_plain),
                "char_steps": _build_char_steps_for_word(cipher_word, resolved_cipher_to_plain),
                "is_fully_resolved": is_fully_resolved,
            }
        )
        if is_fully_resolved:
            resolved_words.append(result_word)
        else:
            unresolved_words.append((word_index, cipher_word))

    reasoning_attempts.append(
        {
            "kind": "decoded_target_summary",
            "pattern": query_pattern,
        }
    )

    if selection is None:
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": " ".join(answer_words),
                "is_fully_determined": True,
            }
        )
        reasoning_attempts.append(
            {
                "kind": "final_sanity_check",
                "word_lengths": query_metadata["word_lengths"],
            }
        )
        return tuple(reasoning_attempts)

    if resolved_words:
        reasoning_attempts.append(
            {
                "kind": "fixed_words",
                "words": list(dict.fromkeys(resolved_words)),
            }
        )
    if len(unresolved_words) == 1:
        unresolved_index, unresolved_cipher_word = unresolved_words[0]
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"word {unresolved_index} (`{unresolved_cipher_word}`)",
            }
        )
    elif unresolved_words:
        reasoning_attempts.append(
            {
                "kind": "unresolved_scope",
                "scope": f"{len(unresolved_words)} unresolved words in the query",
            }
        )

    target_cipher_word, target_candidates = selection
    unused_letters = _unused_plain_letters(resolved_plain_to_cipher)
    if unused_letters:
        reasoning_attempts.append(
            {
                "kind": "unused_plain_letters",
                "letters": unused_letters,
            }
        )
    reasoning_attempts.append(
        {
            "kind": "candidate_search",
            "cipher_word": target_cipher_word,
            "pattern": _render_partial_word_pattern(target_cipher_word, resolved_cipher_to_plain),
            "candidates": list(target_candidates),
        }
    )

    completed_assignments: list[dict[str, str]] = []
    for plain_word in target_candidates:
        branch_cipher_to_plain = dict(resolved_cipher_to_plain)
        branch_plain_to_cipher = dict(resolved_plain_to_cipher)
        branch_assignments = dict(assignments)
        branch_used_plain_words = set(branch_assignments.values())
        new_pairs: list[tuple[str, str]] = []

        conflict_reason = _describe_extension_conflict(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
        )
        if conflict_reason is not None:
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "failure",
                    "reason": conflict_reason,
                }
            )
            continue

        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            new_pairs=new_pairs,
        )
        branch_assignments[target_cipher_word] = plain_word
        branch_used_plain_words.add(plain_word)
        branch_completed = _collect_query_assignments_from_state(
            unique_cipher_words=unique_cipher_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            assignments=branch_assignments,
            used_plain_words=branch_used_plain_words,
        )
        if not branch_completed:
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "failure",
                    "reason": "no complete assignment remains downstream",
                }
            )
            continue

        completed_assignments.extend(branch_completed)
        reasoning_attempts.append(
            {
                "kind": "branch_test",
                "cipher_word": target_cipher_word,
                "plain_word": plain_word,
                "result": "full_assignment",
                "sentence": _render_assignment_sentence(branch_completed[0], query_words),
            }
        )

    if not completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        return tuple(reasoning_attempts)

    selected_assignment, rerank_reason = _select_best_assignment_with_trace(
        candidate_assignments=completed_assignments,
        cipher_words=query_words,
    )
    final_choice_event: dict[str, object] = {
        "kind": "final_choice",
        "sentence": _render_assignment_sentence(selected_assignment, query_words),
        "is_fully_determined": False,
    }
    if rerank_reason is not None:
        final_choice_event["reason"] = rerank_reason
    reasoning_attempts.append(final_choice_event)
    reasoning_attempts.append(
        {
            "kind": "final_sanity_check",
            "word_lengths": query_metadata["word_lengths"],
        }
    )
    return tuple(reasoning_attempts)


@cache
def solve_text_cipher_details(
    prompt: str,
    *,
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> TextCipherSolveDetails:
    """text cipher solver の詳細 trace つき結果を返す。"""

    normalized_candidate_source = _normalize_candidate_source(candidate_source)
    query_match = TEXT_CIPHER_QUERY_PATTERN.search(prompt)
    if query_match is None:
        return TextCipherSolveDetails(
            prediction=None,
            trace_lines=("Attempt 1: Parse the query text. Failed to read a valid cipher task.",),
            reasoning_attempts=({"kind": "parse_failure"},),
        )

    query_text = query_match.group(1).strip()
    cipher_to_plain, plain_to_cipher, reasoning_attempts = _build_fixed_mapping_reasoning_attempts(prompt)
    if cipher_to_plain is None or plain_to_cipher is None:
        return TextCipherSolveDetails(
            prediction=None,
            trace_lines=(
                "Attempt 1: Build a partial substitution map from the examples. Failed because the fixed mappings contradict each other.",
            ),
            reasoning_attempts=tuple(reasoning_attempts),
        )

    cipher_words = query_text.split()
    unique_cipher_words = list(dict.fromkeys(cipher_words))
    prompt_example_words = _extract_prompt_example_words(prompt)
    trace_lines = [
        f"Attempt 1: Build a partial substitution map from the examples: {_format_substitution_map(cipher_to_plain)}.",
    ]
    attempt_number = 2

    assignments, resolved_cipher_to_plain, resolved_plain_to_cipher, selection = _resolve_deterministic_query_words(
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=dict(cipher_to_plain),
        plain_to_cipher=dict(plain_to_cipher),
        reasoning_attempts=reasoning_attempts,
        candidate_source=normalized_candidate_source,
    )
    if assignments:
        assignment_text = ", ".join(f"{cipher_word}->{plain_word}" for cipher_word, plain_word in assignments.items())
        if selection is None:
            trace_lines.append(
                f"Attempt {attempt_number}: In the current candidate vocabulary, each query word "
                f"has exactly one whole-word match: {assignment_text}."
            )
        else:
            trace_lines.append(
                f"Attempt {attempt_number}: In the current candidate vocabulary, "
                f"{_format_small_count(len(assignments)).lower()} query words already have exactly one "
                f"whole-word match: {assignment_text}."
            )
        attempt_number += 1

    if selection is None:
        prediction = _render_assignment_sentence(assignments, cipher_words)
        reasoning_attempts.append(
            {
                "kind": "final_choice",
                "sentence": prediction,
            }
        )
        return TextCipherSolveDetails(
            prediction=prediction,
            trace_lines=tuple(trace_lines),
            reasoning_attempts=tuple(reasoning_attempts),
        )

    target_cipher_word, target_candidates = selection
    _append_candidate_reasoning_attempts(
        reasoning_attempts=reasoning_attempts,
        cipher_word=target_cipher_word,
        plain_candidates=target_candidates,
        cipher_to_plain=resolved_cipher_to_plain,
        plain_to_cipher=resolved_plain_to_cipher,
    )
    trace_lines.append(
        f"Attempt {attempt_number}: Select {target_cipher_word} by MRV. Found {len(target_candidates)} candidates: {', '.join(target_candidates)}."
    )
    attempt_number += 1

    completed_assignments: list[dict[str, str]] = []
    for plain_word in target_candidates:
        branch_cipher_to_plain = dict(resolved_cipher_to_plain)
        branch_plain_to_cipher = dict(resolved_plain_to_cipher)
        branch_assignments = dict(assignments)
        branch_used_plain_words = set(branch_assignments.values())
        new_pairs: list[tuple[str, str]] = []

        conflict_reason = _describe_extension_conflict(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
        )
        if conflict_reason is not None:
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "failure",
                    "reason": conflict_reason,
                }
            )
            trace_lines.append(
                f"Attempt {attempt_number}: Test {target_cipher_word} -> {plain_word}. Failed because {conflict_reason}."
            )
            attempt_number += 1
            continue

        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            new_pairs=new_pairs,
        )
        branch_assignments[target_cipher_word] = plain_word
        branch_used_plain_words.add(plain_word)

        branch_completed = _collect_query_assignments_from_state(
            unique_cipher_words=unique_cipher_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=branch_cipher_to_plain,
            plain_to_cipher=branch_plain_to_cipher,
            assignments=branch_assignments,
            used_plain_words=branch_used_plain_words,
            candidate_source=normalized_candidate_source,
        )
        if not branch_completed:
            reasoning_attempts.append(
                {
                    "kind": "branch_test",
                    "cipher_word": target_cipher_word,
                    "plain_word": plain_word,
                    "result": "failure",
                    "reason": "no complete assignment remains downstream",
                }
            )
            trace_lines.append(
                f"Attempt {attempt_number}: Test {target_cipher_word} -> {plain_word}. Failed because no complete assignment remains downstream."
            )
            attempt_number += 1
            continue

        completed_assignments.extend(branch_completed)
        sentence = _render_assignment_sentence(branch_completed[0], cipher_words)
        reasoning_attempts.append(
            {
                "kind": "branch_test",
                "cipher_word": target_cipher_word,
                "plain_word": plain_word,
                "result": "full_assignment",
                "sentence": sentence,
            }
        )
        trace_lines.append(
            f"Attempt {attempt_number}: Test {target_cipher_word} -> {plain_word}. This produces a full assignment: {sentence}."
        )
        attempt_number += 1

    if not completed_assignments:
        reasoning_attempts.append({"kind": "no_full_assignment"})
        trace_lines.append("No tested candidate assignment produced a full sentence.")
        return TextCipherSolveDetails(
            prediction=None,
            trace_lines=tuple(trace_lines),
            reasoning_attempts=tuple(reasoning_attempts),
        )

    if len(completed_assignments) > 1:
        trace_lines.append(f"Attempt {attempt_number}: Completed {len(completed_assignments)} full sentence assignments.")
        attempt_number += 1

    selected_assignment, rerank_reason = _select_best_assignment_with_trace(
        candidate_assignments=completed_assignments,
        cipher_words=cipher_words,
    )
    if rerank_reason is not None:
        trace_lines.append(f"Attempt {attempt_number}: {rerank_reason}")

    prediction = _render_assignment_sentence(selected_assignment, cipher_words)
    reasoning_attempts.append(
        {
            "kind": "final_choice",
            "sentence": prediction,
        }
    )
    return TextCipherSolveDetails(
        prediction=prediction,
        trace_lines=tuple(trace_lines),
        reasoning_attempts=tuple(reasoning_attempts),
    )


def _format_substitution_map(cipher_to_plain: dict[str, str]) -> str:
    """固定換字表を安定順で整形する。"""

    return ", ".join(
        f"{cipher_character}->{plain_character}"
        for cipher_character, plain_character in sorted(cipher_to_plain.items())
    )


def _format_small_count(count: int) -> str:
    """小さな件数を英単語つきで整形する。"""

    small_number_words = {
        0: "Zero",
        1: "One",
        2: "Two",
        3: "Three",
        4: "Four",
        5: "Five",
        6: "Six",
        7: "Seven",
        8: "Eight",
        9: "Nine",
        10: "Ten",
    }
    return small_number_words.get(count, str(count))


def _render_assignment_sentence(assignments: dict[str, str], cipher_words: list[str]) -> str:
    """暗号語列を assignment で復号した文へ変換する。"""

    return " ".join(assignments[cipher_word] for cipher_word in cipher_words)


def _build_final_text_cipher_assignment(
    query_words: list[str],
    answer_words: list[str],
) -> dict[str, str]:
    """query 語と answer 語の対応を一意な assignment へまとめる。"""

    assignment: dict[str, str] = {}
    for cipher_word, plain_word in zip(query_words, answer_words, strict=True):
        existing = assignment.get(cipher_word)
        if existing is not None and existing != plain_word:
            raise ValueError(f"text_cipher の最終 assignment が一意に定まりません: {cipher_word}")
        assignment[cipher_word] = plain_word
    return assignment


def _build_query_metadata(query_text: str, query_words: list[str]) -> dict[str, object]:
    """query の構造情報を template 用にまとめる。"""

    return {
        "query_text": query_text,
        "query_words": list(query_words),
        "word_count": len(query_words),
        "word_lengths": [str(len(word)) for word in query_words],
    }


def _mapping_entries_for_word(
    cipher_word: str,
    cipher_to_plain: dict[str, str],
) -> list[dict[str, str]]:
    """単語で実際に使う既知換字だけを出現順で返す。"""

    entries: list[dict[str, str]] = []
    seen_cipher_characters: set[str] = set()
    for cipher_character in cipher_word:
        if cipher_character in seen_cipher_characters:
            continue
        plain_character = cipher_to_plain.get(cipher_character)
        if plain_character is None:
            continue
        seen_cipher_characters.add(cipher_character)
        entries.append(
            {
                "cipher_character": cipher_character,
                "plain_character": plain_character,
            }
        )
    return entries


def _build_char_steps_for_word(
    cipher_word: str,
    cipher_to_plain: dict[str, str],
) -> list[dict[str, object]]:
    """単語を左から読んだ文字単位の変換列を返す。"""

    return [
        {
            "position": position,
            "cipher_character": cipher_character,
            "plain_character": cipher_to_plain.get(cipher_character, "?"),
        }
        for position, cipher_character in enumerate(cipher_word, start=1)
    ]


def _render_word_from_char_steps(char_steps: list[dict[str, object]]) -> str:
    """文字変換列から単語文字列を組み立てる。"""

    return "".join(str(step["plain_character"]) for step in char_steps)


def _render_query_pattern_from_state(
    query_words: list[str],
    assignments: dict[str, str],
    cipher_to_plain: dict[str, str],
) -> str:
    """現在状態から query 全体の部分復号パターンを返す。"""

    rendered_words = [
        assignments.get(cipher_word, _render_partial_word_pattern(cipher_word, cipher_to_plain))
        for cipher_word in query_words
    ]
    return " ".join(rendered_words)


def _collect_unresolved_query_word_details(
    query_words: list[str],
    assignments: dict[str, str],
    cipher_to_plain: dict[str, str],
) -> list[dict[str, object]]:
    """現在状態でまだ `?` を含む query 語の詳細を順番どおり返す。"""

    unresolved_details: list[dict[str, object]] = []
    for word_index, cipher_word in enumerate(query_words, start=1):
        assigned_word = assignments.get(cipher_word)
        char_steps = _build_char_steps_for_word(cipher_word, cipher_to_plain)
        result_word = assigned_word if assigned_word is not None else _render_word_from_char_steps(char_steps)
        if "?" not in result_word:
            continue
        unresolved_details.append(
            {
                "word_index": word_index,
                "cipher_word": cipher_word,
                "char_steps": char_steps,
                "result_word": result_word,
            }
        )
    return unresolved_details


def _append_redecoded_remaining_unresolved_reasoning_attempts(
    reasoning_attempts: list[dict[str, object]],
    unresolved_details: list[dict[str, object]],
) -> None:
    """残り未解決語の再 decode event を追加する。"""

    if not unresolved_details:
        return

    reasoning_attempts.append({"kind": "redecode_remaining_intro"})
    for detail in unresolved_details:
        reasoning_attempts.append(
            {
                "kind": "redecoded_word",
                "word_index": detail["word_index"],
                "cipher_word": detail["cipher_word"],
                "char_steps": detail["char_steps"],
                "result_word": detail["result_word"],
                "pattern_or_word": detail["result_word"],
            }
        )
    reasoning_attempts.append(
        {
            "kind": "remaining_unresolved_summary",
            "words": [str(detail["result_word"]) for detail in unresolved_details],
        }
    )


def _build_fixed_mapping_reasoning_attempts(
    prompt: str,
) -> tuple[dict[str, str] | None, dict[str, str] | None, list[dict[str, object]]]:
    """例題由来の固定換字表と narrative 用 event を同時に構築する。"""

    reasoning_attempts: list[dict[str, object]] = [{"kind": "task_setup"}]
    example_pairs = _extract_example_pairs(prompt)
    if example_pairs:
        reasoning_attempts.append({"kind": "example_overview"})

    cipher_to_plain: dict[str, str] = {}
    plain_to_cipher: dict[str, str] = {}
    for cipher_text, plain_text in example_pairs:
        trial_cipher_to_plain = dict(cipher_to_plain)
        trial_plain_to_cipher = dict(plain_to_cipher)
        new_pairs: list[tuple[str, str]] = []
        if not _add_fixed_mapping(
            cipher_text,
            plain_text,
            trial_cipher_to_plain,
            trial_plain_to_cipher,
            new_pairs=new_pairs,
        ):
            reasoning_attempts.append({"kind": "mapping_contradiction"})
            return None, None, reasoning_attempts

        reasoning_attempts.append(
            {
                "kind": "example_check",
                "cipher_text": cipher_text,
                "plain_text": plain_text,
                "observation": _build_example_observation(new_pairs),
            }
        )
        if new_pairs:
            reasoning_attempts.append(
                {
                    "kind": "partial_substitution_map",
                    "entries": _mapping_entries_from_pairs(new_pairs),
                }
            )
        cipher_to_plain = trial_cipher_to_plain
        plain_to_cipher = trial_plain_to_cipher

    if cipher_to_plain:
        reasoning_attempts.append(
            {
                "kind": "mapping_snapshot",
                "entries": _mapping_entries_from_dict(cipher_to_plain),
            }
        )

    return cipher_to_plain, plain_to_cipher, reasoning_attempts


def _build_detailed_fixed_mapping_reasoning_attempts(
    prompt: str,
) -> tuple[dict[str, str] | None, dict[str, str] | None, list[dict[str, object]]]:
    """例題の換字抽出を単語・文字単位で説明する fixed mapping builder。"""

    reasoning_attempts: list[dict[str, object]] = [{"kind": "task_setup"}]
    example_pairs = _extract_example_pairs(prompt)
    if example_pairs:
        reasoning_attempts.append({"kind": "example_overview"})

    cipher_to_plain: dict[str, str] = {}
    plain_to_cipher: dict[str, str] = {}
    for cipher_text, plain_text in example_pairs:
        preview_cipher_to_plain = dict(cipher_to_plain)
        preview_plain_to_cipher = dict(plain_to_cipher)
        preview_new_pairs: list[tuple[str, str]] = []
        if not _add_fixed_mapping(
            cipher_text,
            plain_text,
            preview_cipher_to_plain,
            preview_plain_to_cipher,
            new_pairs=preview_new_pairs,
        ):
            reasoning_attempts.append(
                {
                    "kind": "example_check",
                    "cipher_text": cipher_text,
                    "plain_text": plain_text,
                    "observation": "This alignment cannot be accepted unless every character pair stays consistent.",
                }
            )
            reasoning_attempts.append({"kind": "mapping_contradiction"})
            return None, None, reasoning_attempts

        reasoning_attempts.append(
            {
                "kind": "example_check",
                "cipher_text": cipher_text,
                "plain_text": plain_text,
                "observation": _build_example_observation(preview_new_pairs),
            }
        )

        example_cipher_words = cipher_text.split()
        example_plain_words = plain_text.split()
        if len(example_cipher_words) != len(example_plain_words):
            reasoning_attempts.append({"kind": "mapping_contradiction"})
            return None, None, reasoning_attempts

        trial_cipher_to_plain = dict(cipher_to_plain)
        trial_plain_to_cipher = dict(plain_to_cipher)
        example_new_pairs: list[tuple[str, str]] = []
        for cipher_word, plain_word in zip(example_cipher_words, example_plain_words, strict=True):
            reasoning_attempts.append(
                {
                    "kind": "example_word_intro",
                    "cipher_word": cipher_word,
                    "plain_word": plain_word,
                }
            )
            (
                char_steps,
                word_new_pairs,
                word_confirmed_pairs,
                word_conflict_pairs,
                has_conflict,
            ) = _build_example_word_alignment_reasoning(
                cipher_word=cipher_word,
                plain_word=plain_word,
                cipher_to_plain=trial_cipher_to_plain,
                plain_to_cipher=trial_plain_to_cipher,
            )
            reasoning_attempts.append(
                {
                    "kind": "example_word_char_steps",
                    "cipher_word": cipher_word,
                    "plain_word": plain_word,
                    "steps": char_steps,
                }
            )

            word_update_event: dict[str, object] = {"kind": "example_word_mapping_update"}
            if word_new_pairs:
                word_update_event["new_entries"] = _mapping_entries_from_pairs(word_new_pairs)
                example_new_pairs.extend(word_new_pairs)
            if word_confirmed_pairs:
                word_update_event["confirmed_entries"] = _mapping_entries_from_pairs(word_confirmed_pairs)
            if word_conflict_pairs:
                word_update_event["conflict_entries"] = _mapping_entries_from_pairs(word_conflict_pairs)
            if len(word_update_event) > 1:
                reasoning_attempts.append(word_update_event)

            if has_conflict:
                reasoning_attempts.append({"kind": "mapping_contradiction"})
                return None, None, reasoning_attempts

        reasoning_attempts.append({"kind": "mapping_consistency_check"})
        if example_new_pairs:
            reasoning_attempts.append(
                {
                    "kind": "partial_substitution_map",
                    "entries": _mapping_entries_from_pairs(example_new_pairs),
                }
            )

        cipher_to_plain = trial_cipher_to_plain
        plain_to_cipher = trial_plain_to_cipher

    if cipher_to_plain:
        reasoning_attempts.append(
            {
                "kind": "mapping_snapshot",
                "entries": _mapping_entries_from_dict(cipher_to_plain),
            }
        )

    return cipher_to_plain, plain_to_cipher, reasoning_attempts


def _build_example_word_alignment_reasoning(
    *,
    cipher_word: str,
    plain_word: str,
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
) -> tuple[
    list[dict[str, object]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    bool,
]:
    """例題 1 単語の文字対応と mapping 更新内容を返す。"""

    if len(cipher_word) != len(plain_word):
        return ([], [], [], [], True)

    word_start_cipher_to_plain = dict(cipher_to_plain)
    seen_pairs_in_word: set[tuple[str, str]] = set()
    new_pairs: list[tuple[str, str]] = []
    confirmed_pairs: list[tuple[str, str]] = []
    conflict_pairs: list[tuple[str, str]] = []
    char_steps: list[dict[str, object]] = []

    for position, (cipher_character, plain_character) in enumerate(zip(cipher_word, plain_word, strict=True), start=1):
        mapped_plain = cipher_to_plain.get(cipher_character)
        mapped_cipher = plain_to_cipher.get(plain_character)
        step: dict[str, object] = {
            "position": position,
            "cipher_character": cipher_character,
            "plain_character": plain_character,
        }

        if mapped_plain is None and mapped_cipher is None:
            step["status"] = "new"
            cipher_to_plain[cipher_character] = plain_character
            plain_to_cipher[plain_character] = cipher_character
            if (cipher_character, plain_character) not in new_pairs:
                new_pairs.append((cipher_character, plain_character))
        elif mapped_plain == plain_character and (mapped_cipher is None or mapped_cipher == cipher_character):
            step["status"] = "confirm"
            if (cipher_character, plain_character) in seen_pairs_in_word:
                step["note"] = "same repeated letter"
            elif (
                word_start_cipher_to_plain.get(cipher_character) == plain_character
                and (cipher_character, plain_character) not in confirmed_pairs
            ):
                confirmed_pairs.append((cipher_character, plain_character))

            cipher_to_plain[cipher_character] = plain_character
            plain_to_cipher[plain_character] = cipher_character
        else:
            step["status"] = "conflict"
            if mapped_plain is not None and mapped_plain != plain_character:
                step["note"] = f"expected `{mapped_plain}` from the earlier mapping"
            elif mapped_cipher is not None and mapped_cipher != cipher_character:
                step["note"] = f"`{plain_character}` is already assigned to `{mapped_cipher}`"
            if (cipher_character, plain_character) not in conflict_pairs:
                conflict_pairs.append((cipher_character, plain_character))
            char_steps.append(step)
            return char_steps, new_pairs, confirmed_pairs, conflict_pairs, True

        char_steps.append(step)
        seen_pairs_in_word.add((cipher_character, plain_character))

    return char_steps, new_pairs, confirmed_pairs, conflict_pairs, False


def _build_example_observation(new_pairs: list[tuple[str, str]]) -> str:
    """例題比較から得た簡潔な観察文を返す。"""

    if not new_pairs:
        return "Every position stays consistent with the mappings already collected."
    if len(new_pairs) == 1:
        return "This pins down one new letter pairing without creating any conflict."
    return "This pins down several new letter pairings, and repeated letters stay consistent."


def _mapping_entries_from_pairs(new_pairs: list[tuple[str, str]]) -> list[dict[str, str]]:
    """追加された換字対を template 用の辞書列へ変換する。"""

    return [
        {
            "cipher_character": cipher_character,
            "plain_character": plain_character,
        }
        for cipher_character, plain_character in new_pairs
    ]


def _mapping_entries_from_dict(cipher_to_plain: dict[str, str]) -> list[dict[str, str]]:
    """固定換字表を template 用の辞書列へ変換する。"""

    return [
        {
            "cipher_character": cipher_character,
            "plain_character": plain_character,
        }
        for cipher_character, plain_character in sorted(cipher_to_plain.items())
    ]


def _render_partial_word_pattern(cipher_word: str, cipher_to_plain: dict[str, str]) -> str:
    """既知換字だけ適用した部分復号パターンを返す。"""

    return "".join(cipher_to_plain.get(character, "?") for character in cipher_word)


def _build_partial_pattern_candidate_preview(
    *,
    cipher_word: str,
    used_plain_words: set[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    required_words: tuple[str, ...],
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
    limit: int = 20,
) -> tuple[str, ...]:
    """部分パターンだけ一致する候補 preview を返す。"""

    pattern = _render_partial_word_pattern(cipher_word, cipher_to_plain)
    preview_words: list[str] = []
    seen_words: set[str] = set()
    for plain_word in _word_candidate_pool(
        cipher_word,
        prompt_example_words,
        candidate_source=candidate_source,
    ):
        if plain_word in used_plain_words or plain_word in seen_words:
            continue
        if not _plain_word_matches_partial_pattern(plain_word, pattern):
            continue
        preview_words.append(plain_word)
        seen_words.add(plain_word)
        if len(preview_words) >= limit:
            break

    for plain_word in required_words:
        if plain_word in used_plain_words or plain_word in seen_words:
            continue
        preview_words.append(plain_word)
        seen_words.add(plain_word)
    return tuple(preview_words)


def _plain_word_matches_partial_pattern(plain_word: str, pattern: str) -> bool:
    """`?` を含む部分パターンに平文単語が一致するかを返す。"""

    if len(plain_word) != len(pattern):
        return False
    return all(expected == "?" or expected == actual for expected, actual in zip(pattern, plain_word, strict=True))


def _build_candidate_check_results(
    *,
    cipher_word: str,
    plain_candidates: tuple[str, ...],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
) -> tuple[list[dict[str, object]], list[str]]:
    """候補ごとの map 整合チェック結果と surviving 候補を返す。"""

    checks: list[dict[str, object]] = []
    survivors: list[str] = []
    for plain_word in plain_candidates:
        induced_pairs = _collect_induced_pairs_for_candidate(cipher_word, plain_word, cipher_to_plain)
        conflict_reason = _describe_extension_conflict(
            cipher_text=cipher_word,
            plain_text=plain_word,
            cipher_to_plain=dict(cipher_to_plain),
            plain_to_cipher=dict(plain_to_cipher),
        )
        check: dict[str, object] = {"candidate": plain_word}
        if induced_pairs:
            check["induced_entries"] = _mapping_entries_from_pairs(induced_pairs)
        if conflict_reason is None:
            check["result"] = "compatible"
            survivors.append(plain_word)
        else:
            check["result"] = "conflict"
            check["reason"] = conflict_reason
        checks.append(check)
    return checks, survivors


def _collect_induced_pairs_for_candidate(
    cipher_word: str,
    plain_word: str,
    cipher_to_plain: dict[str, str],
) -> list[tuple[str, str]]:
    """候補語が現在 map に新しく要求する pair を返す。"""

    induced_pairs: list[tuple[str, str]] = []
    seen_cipher_characters: set[str] = set()
    for cipher_character, plain_character in zip(cipher_word, plain_word, strict=True):
        if cipher_character in seen_cipher_characters:
            continue
        seen_cipher_characters.add(cipher_character)
        if cipher_to_plain.get(cipher_character) is None:
            induced_pairs.append((cipher_character, plain_character))
    return induced_pairs


def _unused_plain_letters(plain_to_cipher: dict[str, str]) -> list[str]:
    """まだ使われていない平文文字を昇順で返す。"""

    used_letters = set(plain_to_cipher)
    return [letter for letter in ascii_lowercase if letter not in used_letters]


def _append_candidate_reasoning_attempts(
    reasoning_attempts: list[dict[str, object]],
    *,
    cipher_word: str,
    plain_candidates: tuple[str, ...],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
) -> None:
    """未確定文字を含む候補探索の説明 event を追加する。"""

    pattern = _render_partial_word_pattern(cipher_word, cipher_to_plain)
    if "?" not in pattern:
        return
    reasoning_attempts.append(
        {
            "kind": "target_pattern",
            "cipher_text": cipher_word,
            "pattern": pattern,
        }
    )
    unused_letters = _unused_plain_letters(plain_to_cipher)
    if unused_letters:
        reasoning_attempts.append(
            {
                "kind": "unused_plain_letters",
                "letters": unused_letters,
            }
        )
    reasoning_attempts.append(
        {
            "kind": "candidate_search",
            "cipher_word": cipher_word,
            "pattern": pattern,
            "candidates": list(plain_candidates),
        }
    )


def _resolve_deterministic_query_words(
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    reasoning_attempts: list[dict[str, object]] | None = None,
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], tuple[str, tuple[str, ...]] | None]:
    """候補が 1 つだけの query 単語を先に確定して、最初の曖昧点まで進める。"""

    assignments: dict[str, str] = {}
    used_plain_words: set[str] = set()
    while True:
        selection = _select_next_cipher_word(
            unique_cipher_words=unique_cipher_words,
            assignments=assignments,
            used_plain_words=used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
            candidate_source=candidate_source,
        )
        if selection is None:
            return assignments, cipher_to_plain, plain_to_cipher, None

        target_cipher_word, target_candidates = selection
        if len(target_candidates) != 1:
            return assignments, cipher_to_plain, plain_to_cipher, selection

        if reasoning_attempts is not None:
            _append_candidate_reasoning_attempts(
                reasoning_attempts,
                cipher_word=target_cipher_word,
                plain_candidates=target_candidates,
                cipher_to_plain=cipher_to_plain,
                plain_to_cipher=plain_to_cipher,
            )

        plain_word = target_candidates[0]
        new_pairs: list[tuple[str, str]] = []
        _extend_substitution_maps(
            cipher_text=target_cipher_word,
            plain_text=plain_word,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
            new_pairs=new_pairs,
        )
        assignments[target_cipher_word] = plain_word
        used_plain_words.add(plain_word)


def _select_best_assignment_with_trace(
    candidate_assignments: list[dict[str, str]],
    cipher_words: list[str],
) -> tuple[dict[str, str], str | None]:
    """最終 assignment と rerank の説明文を返す。"""

    if len(candidate_assignments) == 1:
        return candidate_assignments[0], None

    candidate_sentences = [
        _render_assignment_sentence(candidate_assignments[index], cipher_words)
        for index in range(len(candidate_assignments))
    ]
    if not _should_rerank_final_word_candidates(candidate_sentences):
        return candidate_assignments[0], None
    if not _should_apply_safe_final_word_rerank(candidate_sentences[0]):
        return candidate_assignments[0], None

    best_index = min(
        range(len(candidate_sentences)),
        key=lambda index: _safe_final_word_rerank_key(candidate_sentences[index]),
    )
    chosen_sentence = candidate_sentences[best_index]
    final_words = [sentence.split()[-1] for sentence in candidate_sentences]
    previous_word = candidate_sentences[0].split()[-2]
    chosen_final_word = chosen_sentence.split()[-1]
    rejected_function_words = [
        final_word
        for final_word in final_words
        if final_word != chosen_final_word and final_word in TEXT_CIPHER_FUNCTION_WORDS
    ]
    remaining_rejected = [
        final_word
        for final_word in final_words
        if final_word != chosen_final_word and final_word not in TEXT_CIPHER_FUNCTION_WORDS
    ]
    reason_parts: list[str] = [f"Rerank final-word alternatives after {previous_word}."]
    if rejected_function_words:
        verb = "it behaves" if len(rejected_function_words) == 1 else "they behave"
        reason_parts.append(
            f"Rejected {', '.join(rejected_function_words)} because {verb} like a function word here."
        )
    if remaining_rejected:
        if len(remaining_rejected) == 1:
            reason_parts.append(f"Selected {chosen_final_word} over {remaining_rejected[0]}.")
        else:
            reason_parts.append(
                f"Selected {chosen_final_word} over {', '.join(remaining_rejected[:-1])} and {remaining_rejected[-1]}."
            )
    else:
        reason_parts.append(f"Selected {chosen_final_word}.")
    return candidate_assignments[best_index], " ".join(reason_parts)


def _describe_extension_conflict(
    cipher_text: str,
    plain_text: str,
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
) -> str | None:
    """候補単語の追加時に最初に起きる換字衝突を説明する。"""

    for cipher_character, plain_character in zip(cipher_text, plain_text, strict=True):
        mapped_plain = cipher_to_plain.get(cipher_character)
        mapped_cipher = plain_to_cipher.get(plain_character)
        if mapped_plain is not None and mapped_plain != plain_character:
            return (
                f"{cipher_character} would map to {plain_character} here, but the examples already fix {cipher_character} -> {mapped_plain}"
            )
        if mapped_cipher is not None and mapped_cipher != cipher_character:
            return (
                f"{plain_character} is already assigned to {mapped_cipher}, so it cannot also decode {cipher_character}"
            )
    return None


def _collect_query_assignments(
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> list[dict[str, str]]:
    """query の暗号単語列に対する平文割当候補を収集する。"""

    return _collect_query_assignments_from_state(
        unique_cipher_words=unique_cipher_words,
        prompt_example_words=prompt_example_words,
        cipher_to_plain=cipher_to_plain,
        plain_to_cipher=plain_to_cipher,
        assignments={},
        used_plain_words=set(),
        candidate_source=candidate_source,
    )


def _collect_query_assignments_from_state(
    unique_cipher_words: list[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    assignments: dict[str, str],
    used_plain_words: set[str],
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> list[dict[str, str]]:
    """任意の途中状態から完了 assignment を収集する。"""

    completed_assignments: list[dict[str, str]] = []

    def backtrack() -> None:
        if len(completed_assignments) >= MAX_TEXT_CIPHER_CANDIDATES:
            return
        selection = _select_next_cipher_word(
            unique_cipher_words=unique_cipher_words,
            assignments=assignments,
            used_plain_words=used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
            candidate_source=candidate_source,
        )
        if selection is None:
            completed_assignments.append(assignments.copy())
            return

        target_cipher_word, target_candidates = selection
        if not target_candidates:
            return

        for plain_word in target_candidates:
            if len(completed_assignments) >= MAX_TEXT_CIPHER_CANDIDATES:
                return
            new_pairs: list[tuple[str, str]] = []
            if not _extend_substitution_maps(
                cipher_text=target_cipher_word,
                plain_text=plain_word,
                cipher_to_plain=cipher_to_plain,
                plain_to_cipher=plain_to_cipher,
                new_pairs=new_pairs,
            ):
                _rollback_new_pairs(new_pairs, cipher_to_plain, plain_to_cipher)
                continue

            assignments[target_cipher_word] = plain_word
            used_plain_words.add(plain_word)
            backtrack()
            used_plain_words.remove(plain_word)
            del assignments[target_cipher_word]
            _rollback_new_pairs(new_pairs, cipher_to_plain, plain_to_cipher)

    backtrack()
    return completed_assignments


def _select_next_cipher_word(
    unique_cipher_words: list[str],
    assignments: dict[str, str],
    used_plain_words: set[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> tuple[str, tuple[str, ...]] | None:
    """MRV で次に確定すべき暗号単語と候補列を返す。"""

    target_cipher_word: str | None = None
    target_candidates: tuple[str, ...] | None = None
    for cipher_word in unique_cipher_words:
        if cipher_word in assignments:
            continue
        candidates = _candidate_plain_words(
            cipher_word=cipher_word,
            used_plain_words=used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
            candidate_source=candidate_source,
        )
        if target_candidates is None or len(candidates) < len(target_candidates):
            target_cipher_word = cipher_word
            target_candidates = candidates

    if target_cipher_word is None or target_candidates is None:
        return None
    return target_cipher_word, target_candidates


def _select_next_cipher_word_for_confirmed_map_reasoning(
    unique_cipher_words: list[str],
    assignments: dict[str, str],
    used_plain_words: set[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> tuple[str, tuple[str, ...]] | None:
    """confirmed map trace では、まず曖昧な未解決語を優先して選ぶ。"""

    fallback_target: str | None = None
    fallback_candidates: tuple[str, ...] | None = None
    ambiguous_target: str | None = None
    ambiguous_candidates: tuple[str, ...] | None = None
    for cipher_word in unique_cipher_words:
        if cipher_word in assignments:
            continue
        candidates = _candidate_plain_words(
            cipher_word=cipher_word,
            used_plain_words=used_plain_words,
            prompt_example_words=prompt_example_words,
            cipher_to_plain=cipher_to_plain,
            plain_to_cipher=plain_to_cipher,
            candidate_source=candidate_source,
        )
        if fallback_candidates is None or len(candidates) < len(fallback_candidates):
            fallback_target = cipher_word
            fallback_candidates = candidates
        if len(candidates) <= 1:
            continue
        if ambiguous_candidates is None or len(candidates) < len(ambiguous_candidates):
            ambiguous_target = cipher_word
            ambiguous_candidates = candidates

    if ambiguous_target is not None and ambiguous_candidates is not None:
        return ambiguous_target, ambiguous_candidates
    if fallback_target is None or fallback_candidates is None:
        return None
    return fallback_target, fallback_candidates


def _candidate_plain_words(
    cipher_word: str,
    used_plain_words: set[str],
    prompt_example_words: set[str],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> tuple[str, ...]:
    """現在の部分換字表と整合する候補平文単語を列挙する。"""

    candidates: list[str] = []
    seen_words: set[str] = set()
    for plain_word in _word_candidate_pool(
        cipher_word,
        prompt_example_words,
        candidate_source=candidate_source,
    ):
        if plain_word in used_plain_words or plain_word in seen_words:
            continue
        seen_words.add(plain_word)
        if _is_candidate_word_consistent(cipher_word, plain_word, cipher_to_plain, plain_to_cipher):
            candidates.append(plain_word)
    return tuple(candidates)


def _word_candidate_pool(
    cipher_word: str,
    prompt_example_words: set[str],
    *,
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> tuple[str, ...]:
    """指定した候補語ソースからパターン一致する単語候補を返す。"""

    normalized_candidate_source = _normalize_candidate_source(candidate_source)
    key = (len(cipher_word), _word_pattern(cipher_word))
    if normalized_candidate_source == TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY:
        del prompt_example_words
        return _pattern_index(candidate_source=normalized_candidate_source).get(key, ())

    prompt_words = sorted(
        [
            word
            for word in prompt_example_words
            if len(word) == len(cipher_word) and _word_pattern(word) == key[1]
        ],
        key=lambda word: _candidate_word_priority(word, candidate_source=normalized_candidate_source),
    )
    prompt_word_set = set(prompt_words)
    generic_words = [
        word
        for word in _pattern_index(candidate_source=normalized_candidate_source).get(key, ())
        if word not in prompt_word_set
    ]
    return tuple([*prompt_words, *generic_words])


def _candidate_word_priority(
    word: str,
    *,
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> tuple[float | int, str]:
    """候補語ソースごとの安定した優先度を返す。"""

    normalized_candidate_source = _normalize_candidate_source(candidate_source)
    if normalized_candidate_source == TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY:
        return TEXT_CIPHER_FIXED_VOCABULARY_INDEX.get(word, len(TEXT_CIPHER_FIXED_VOCABULARY)), word
    return (-_english_word_score(word), word)


def _is_candidate_word_consistent(
    cipher_word: str,
    plain_word: str,
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
) -> bool:
    """候補単語が既知の換字制約と両立するかを判定する。"""

    for cipher_character, plain_character in zip(cipher_word, plain_word, strict=True):
        mapped_plain = cipher_to_plain.get(cipher_character)
        mapped_cipher = plain_to_cipher.get(plain_character)
        if mapped_plain is not None and mapped_plain != plain_character:
            return False
        if mapped_cipher is not None and mapped_cipher != cipher_character:
            return False
    return True


def _build_partial_substitution_maps(prompt: str) -> tuple[dict[str, str] | None, dict[str, str] | None]:
    """例題から部分換字表を構築する。"""

    cipher_to_plain: dict[str, str] = {}
    plain_to_cipher: dict[str, str] = {}
    for cipher_text, plain_text in _extract_example_pairs(prompt):
        if not _add_fixed_mapping(cipher_text, plain_text, cipher_to_plain, plain_to_cipher):
            return None, None
    return cipher_to_plain, plain_to_cipher


def _extract_example_pairs(prompt: str) -> list[tuple[str, str]]:
    """prompt 内の `cipher -> plain` 例題行を順番どおり抽出する。"""

    example_pairs: list[tuple[str, str]] = []
    for line in (line.strip() for line in prompt.split("\n") if "->" in line):
        parts = [part.strip() for part in line.split("->", maxsplit=1)]
        if len(parts) != 2:
            continue
        example_pairs.append((parts[0], parts[1]))
    return example_pairs


def _add_fixed_mapping(
    cipher_text: str,
    plain_text: str,
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    new_pairs: list[tuple[str, str]] | None = None,
) -> bool:
    """例題由来の固定対応を換字表へ追加する。"""

    if len(cipher_text) != len(plain_text):
        return False
    for cipher_character, plain_character in zip(cipher_text, plain_text, strict=True):
        if cipher_character == " " and plain_character == " ":
            continue
        if cipher_character == " " or plain_character == " ":
            return False
        old_plain = cipher_to_plain.get(cipher_character)
        old_cipher = plain_to_cipher.get(plain_character)
        if old_plain is not None and old_plain != plain_character:
            return False
        if old_cipher is not None and old_cipher != cipher_character:
            return False
        if old_plain is None and new_pairs is not None:
            new_pairs.append((cipher_character, plain_character))
        cipher_to_plain[cipher_character] = plain_character
        plain_to_cipher[plain_character] = cipher_character
    return True


def _extend_substitution_maps(
    cipher_text: str,
    plain_text: str,
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
    new_pairs: list[tuple[str, str]],
) -> bool:
    """候補単語を仮置きで換字表へ追加する。"""

    for cipher_character, plain_character in zip(cipher_text, plain_text, strict=True):
        mapped_plain = cipher_to_plain.get(cipher_character)
        mapped_cipher = plain_to_cipher.get(plain_character)
        if mapped_plain is not None and mapped_plain != plain_character:
            return False
        if mapped_cipher is not None and mapped_cipher != cipher_character:
            return False
        if mapped_plain is None:
            cipher_to_plain[cipher_character] = plain_character
            new_pairs.append((cipher_character, plain_character))
        if mapped_cipher is None:
            plain_to_cipher[plain_character] = cipher_character
    return True


def _rollback_new_pairs(
    new_pairs: list[tuple[str, str]],
    cipher_to_plain: dict[str, str],
    plain_to_cipher: dict[str, str],
) -> None:
    """仮置きした換字を元に戻す。"""

    for cipher_character, plain_character in reversed(new_pairs):
        if cipher_to_plain.get(cipher_character) == plain_character:
            del cipher_to_plain[cipher_character]
        if plain_to_cipher.get(plain_character) == cipher_character:
            del plain_to_cipher[plain_character]


def _should_rerank_final_word_candidates(candidate_sentences: list[str]) -> bool:
    """候補差分が文末 1 語だけなら安全に再ランキングしてよい。"""

    split_sentences = [sentence.split() for sentence in candidate_sentences]
    if not split_sentences:
        return False
    varying_positions = {
        index
        for index in range(len(split_sentences[0]))
        if len({words[index] for words in split_sentences}) > 1
    }
    return varying_positions == {len(split_sentences[0]) - 1}


def _should_apply_safe_final_word_rerank(sentence: str) -> bool:
    """末尾 1 語が露骨に怪しいときだけ限定的な補正を入れる。"""

    words = sentence.split()
    if len(words) < 2:
        return False

    previous_word = words[-2]
    final_word = words[-1]
    if previous_word not in TEXT_CIPHER_NOUN_PREFIX_WORDS:
        return False
    return (
        final_word in TEXT_CIPHER_FUNCTION_WORDS
        or final_word in TEXT_CIPHER_IRREGULAR_VERB_WORDS
        or _english_word_score(final_word) >= TEXT_CIPHER_HIGH_FREQUENCY_THRESHOLD
    )


def _safe_final_word_rerank_key(sentence: str) -> tuple[int, float, str]:
    """安全策として文末 1 語だけを軽く補正する順位キーを返す。"""

    words = sentence.split()
    final_word = words[-1]
    previous_word = words[-2] if len(words) > 1 else ""

    penalty = 0
    if previous_word in TEXT_CIPHER_NOUN_PREFIX_WORDS and final_word in TEXT_CIPHER_FUNCTION_WORDS:
        penalty += 3
    if previous_word in TEXT_CIPHER_NOUN_PREFIX_WORDS and final_word in TEXT_CIPHER_IRREGULAR_VERB_WORDS:
        penalty += 2
    if (
        previous_word in TEXT_CIPHER_NOUN_PREFIX_WORDS
        and _english_word_score(final_word) >= TEXT_CIPHER_HIGH_FREQUENCY_THRESHOLD
    ):
        penalty += 1
    return penalty, -_english_word_score(final_word), sentence


def _extract_prompt_example_words(prompt: str) -> set[str]:
    """同一 prompt の例題平文単語集合を返す。"""

    example_words: set[str] = set()
    for line in (line.strip() for line in prompt.split("\n") if "->" in line):
        _, plain_text = [part.strip() for part in line.split("->", maxsplit=1)]
        example_words.update(word for word in plain_text.split() if word.isalpha() and word.islower())
    return example_words


def _word_pattern(word: str) -> tuple[int, ...]:
    """文字の再出現パターンを整数列で表現する。"""

    seen: dict[str, int] = {}
    pattern: list[int] = []
    next_index = 0
    for character in word:
        if character not in seen:
            seen[character] = next_index
            next_index += 1
        pattern.append(seen[character])
    return tuple(pattern)


@cache
def _common_english_words() -> tuple[str, ...]:
    """汎用英単語辞書を返す。"""

    return tuple(word for word in top_n_list("en", COMMON_ENGLISH_WORD_LIMIT) if word.isalpha() and word.islower())


@cache
def _pattern_index(
    candidate_source: str = TEXT_CIPHER_CANDIDATE_SOURCE_WORDFREQ,
) -> dict[tuple[int, tuple[int, ...]], tuple[str, ...]]:
    """長さと重複パターンごとの候補語 index を構築する。"""

    normalized_candidate_source = _normalize_candidate_source(candidate_source)
    pattern_index: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
    source_words = (
        TEXT_CIPHER_FIXED_VOCABULARY
        if normalized_candidate_source == TEXT_CIPHER_CANDIDATE_SOURCE_FIXED_VOCABULARY
        else _common_english_words()
    )
    for word in source_words:
        pattern_index[(len(word), _word_pattern(word))].append(word)
    return {
        key: tuple(
            sorted(
                words,
                key=lambda word: _candidate_word_priority(word, candidate_source=normalized_candidate_source),
            )
        )
        for key, words in pattern_index.items()
    }


@cache
def _english_word_score(word: str) -> float:
    """汎用英単語頻度スコアを返す。"""

    return zipf_frequency(word, "en")
