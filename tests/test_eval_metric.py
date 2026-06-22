from nvidia_nemotron_model_reasoning_challenge.eval.metric import (
    extract_final_answer,
    verify,
)


def test_extract_final_answer_prefers_last_boxed_answer() -> None:
    text = r"途中です \boxed{41} さらに考える \boxed{42}"
    assert extract_final_answer(text) == "42"


def test_extract_final_answer_uses_structured_and_fallback_patterns() -> None:
    assert extract_final_answer("The final answer is: 3.14") == "3.14"
    assert extract_final_answer("numbers 10 and 20") == "20"
    assert extract_final_answer("alpha\nbeta") == "beta"
    assert extract_final_answer(None) == "NOT_FOUND"


def test_extract_final_answer_recovers_malformed_boxed_answer_starting_with_closing_brace() -> None:
    assert extract_final_answer(r"\boxed{}/@}") == "}/@"
    assert extract_final_answer(r"\boxed{}}}") == "}}"


def test_extract_final_answer_allows_closing_brace_inside_boxed_answer() -> None:
    assert extract_final_answer(r"\boxed{A}B}") == "A}B"
    assert extract_final_answer(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"


def test_verify_handles_binary_numeric_and_text_answers() -> None:
    assert verify("10011000", "10011000")
    assert not verify("10011000", "00011000")
    assert verify("24.64", "24.6401")
    assert verify("XLVII", "xlvii")
