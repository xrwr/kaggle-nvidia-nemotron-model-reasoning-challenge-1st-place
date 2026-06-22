from __future__ import annotations

import math
import re


def extract_final_answer(text: str | None) -> str:
    r"""公式 metric に合わせて最終回答を抽出する。"""

    if text is None:
        return "NOT_FOUND"

    boxed_starts = list(re.finditer(r"\\boxed\{", text))
    boxed_matches = []
    for index, match in enumerate(boxed_starts):
        start = match.end()
        end = boxed_starts[index + 1].start() if index + 1 < len(boxed_starts) else len(text)
        segment = text[start:end]
        last_brace = segment.rfind("}")
        boxed_matches.append(segment[:last_brace] if last_brace != -1 else segment)
    if boxed_matches:
        non_empty_matches = [match.strip() for match in boxed_matches if match.strip()]
        if non_empty_matches:
            return non_empty_matches[-1]
        return boxed_matches[-1].strip()

    patterns = [
        r"The final answer is:\s*([^\n]+)",
        r"Final answer is:\s*([^\n]+)",
        r"Final answer\s*[:：]\s*([^\n]+)",
        r"final answer\s*[:：]\s*([^\n]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    numeric_matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if numeric_matches:
        return numeric_matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "NOT_FOUND"


def verify(stored_answer: str, predicted: str) -> bool:
    """公式 metric に合わせて正誤を判定する。"""

    stored_text = stored_answer.strip()
    predicted_text = predicted.strip()
    if not stored_text or not predicted_text:
        return False

    if re.fullmatch(r"[01]+", stored_text):
        return predicted_text.lower() == stored_text.lower()

    try:
        stored_number = float(stored_text)
        predicted_number = float(predicted_text)
        return math.isclose(stored_number, predicted_number, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted_text.lower() == stored_text.lower()
