from __future__ import annotations

import re

ROMAN_QUERY_PATTERN = re.compile(r"Now, write the number (\d+) in the Wonderland numeral system\.")

ROMAN_TABLE: list[tuple[int, str]] = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]


def solve_roman_numeral(prompt: str) -> str | None:
    """ローマ数字変換 puzzle を解く。"""

    match = ROMAN_QUERY_PATTERN.search(prompt)
    if match is None:
        return None

    number = int(match.group(1))
    pieces: list[str] = []
    for value, symbol in ROMAN_TABLE:
        count, number = divmod(number, value)
        if count:
            pieces.append(symbol * count)
    return "".join(pieces)
