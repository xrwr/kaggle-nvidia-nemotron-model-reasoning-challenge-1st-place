from decimal import Decimal

import pytest

from nvidia_nemotron_model_reasoning_challenge.solver import (
    RULE_SOLVERS,
    classify_puzzle,
    solve_bit_manipulation,
    solve_bit_manipulation_details,
    solve_equation_transformation,
    solve_physics_gravity,
    solve_prompt,
    solve_prompt_with_solver_key,
    solve_prompts,
    solve_roman_numeral,
    solve_text_cipher,
    solve_unit_conversion,
)
from nvidia_nemotron_model_reasoning_challenge.solver import (
    bit_manipulation as bit_manipulation_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver import (
    equation_transformation as equation_transformation_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    solve_bit_manipulation as solve_bit_manipulation_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.bit_manipulation import (
    solve_bit_manipulation_details as solve_bit_manipulation_details_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation import (
    solve_equation_transformation as solve_equation_transformation_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.equation_transformation_numeric_24 import (
    Numeric24SolveResult,
)
from nvidia_nemotron_model_reasoning_challenge.solver.physics_gravity import (
    solve_physics_gravity as solve_physics_gravity_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.roman_numeral import (
    solve_roman_numeral as solve_roman_numeral_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.text_cipher import (
    solve_text_cipher as solve_text_cipher_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.unit_conversion import (
    solve_unit_conversion as solve_unit_conversion_from_module,
)
from nvidia_nemotron_model_reasoning_challenge.solver.utils import format_fixed_two_decimals

ROMAN_PROMPT = """In Alice's Wonderland, numbers are secretly converted into a different numeral system. Some examples are given below:
11 -> XI
15 -> XV
94 -> XCIV
19 -> XIX
Now, write the number 38 in the Wonderland numeral system.
"""


PHYSICS_PROMPT = """In Alice's Wonderland, the gravitational constant has been secretly changed. Here are some example observations:
For t = 1.37s, distance = 14.92 m
For t = 4.27s, distance = 144.96 m
For t = 3.28s, distance = 85.54 m
For t = 3.67s, distance = 107.09 m
For t = 1.78s, distance = 25.19 m
Now, determine the falling distance for t = 4.41s given d = 0.5*g*t^2.
"""


PHYSICS_INTEGER_PRODUCT_PROMPT = """In Alice's Wonderland, the gravitational constant has been secretly changed. Here are some example observations:
For t = 1s, distance = 1 m
For t = 2s, distance = 4 m
For t = 3s, distance = 9 m
Now, determine the falling distance for t = 2s given d = 0.5*g*t^2.
"""


UNIT_PROMPT = """In Alice's Wonderland, a secret unit conversion is applied to measurements. For example:
10.08 m becomes 6.69
17.83 m becomes 11.83
35.85 m becomes 23.79
17.06 m becomes 11.32
31.54 m becomes 20.93
Now, convert the following measurement: 25.09 m
"""


UNIT_INTEGER_PRODUCT_PROMPT = """In Alice's Wonderland, a secret unit conversion is applied to measurements. For example:
17.11 m becomes 17.12
5.78 m becomes 5.78
37.63 m becomes 37.66
18.83 m becomes 18.84
29.53 m becomes 29.55
Now, convert the following measurement: 23 m
"""


TEXT_CIPHER_PROMPT = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
wkgqa lsrqaq wneeke -> mouse chases mirror
wkgqa nwrjnvaq nv brmrla -> mouse imagines in palace
srppae oerhq gvoae wkgvprnv -> hatter draws under mountain
psa qaleap hncreo onqlkzaeq -> the secret wizard discovers
psa hnqa xneo earoq -> the wise bird reads
Now, decrypt the following text: hncreo learpaq qaleap
"""


TEXT_CIPHER_BACKTRACKING_PROMPT = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley
pqrsfv pqorzg wvgwpo trgbjo -> dragon dreams inside castle
gbcpovb tqorbog bxo zrswtrj pffq -> student creates the magical door
bxo sfjpov pqrsfv dfjjfig -> the golden dragon follows
nqwvtogg qorpg bxo zegboqwfcg gotqob -> princess reads the mysterious secret
Now, decrypt the following text: trb wzrswvog hffk
"""


TEXT_CIPHER_GENERIC_VOCAB_PROMPT = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
rncpgv tgcfu agnnqy -> planet reads yellow
iwkvct ejcugu ykpfqy -> guitar chases window
rgpekn hkpfu qtcpig -> pencil finds orange
dtkfig rckpvu uknxgt -> bridge paints silver
Now, decrypt the following text: vtcxgn iwctfu ykpfqy
"""


TEXT_CIPHER_RERANK_CAVE_PROMPT = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
zxltwxd twlnxn ibbd -> teacher chases door
zwx nxtdxz dlppjz dxlin -> the secret rabbit reads
pjdi vbqqbun kxg -> bird follows key
crxxe udjzxn mrooqx -> queen writes puzzle
wlzzxd twlnxn je qjpdldg -> hatter chases in library
Now, decrypt the following text: ujoldi nxxn exld tlsx
"""


TEXT_CIPHER_RERANK_MAP_PROMPT = """In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:
ypi cylbdni yslyzi xlibyic -> the strange turtle creates
ypi xslrwsc erdn rtbnrdic -> the curious king imagines
erdn vlryic ypi xwzwlosz cixliy -> king writes the colorful secret
Now, decrypt the following text: lbffry qlibtc ypi prqqid tbg
"""


BIT_PROMPT_UNARY = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
00000000 -> 00000000
11001011 -> 11110010
11110010 -> 10111100
01001000 -> 00010010
01101000 -> 00011010
01011101 -> 01010111
10111001 -> 01101110
11011111 -> 11110111
11110101 -> 01111101
01111001 -> 01011110

Now, determine the output for: 11010000
"""


BIT_PROMPT_BINARY = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
10101001 -> 01100010
00110011 -> 10010100
00100111 -> 00110001
11011100 -> 11010111
01110010 -> 10001100
01010001 -> 10011100
00100101 -> 00100001
00100001 -> 00000000
10011111 -> 11011111

Now, determine the output for: 01111110
"""


BIT_PROMPT_TERNARY = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
10001110 -> 00100110
10011001 -> 01000100
01100100 -> 00010001
10000010 -> 00001010
00011011 -> 01001100
00111010 -> 10011100
01101111 -> 00110111
10010110 -> 01011010
00001010 -> 00101100

Now, determine the output for: 11100000
"""


BIT_PROMPT_PUBLIC_XOR_MASK = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
11100110 -> 11001011
10010011 -> 10111110
10001100 -> 10100001
01010000 -> 01111101
01010110 -> 01111011
10101111 -> 10000010
10010010 -> 10111111
00011101 -> 00110000

Now, determine the output for: 01000000
"""


BIT_PROMPT_PUBLIC_NOT_RIGHT_SHIFT = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
11101100 -> 11111100
10111101 -> 11111101
00110001 -> 11111111
11101000 -> 11111100
11111111 -> 11111100
00001001 -> 11111111
11011101 -> 11111100

Now, determine the output for: 10111110
"""


BIT_PROMPT_PUBLIC_NESTED_ROTATION = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
01100000 -> 00110000
00011010 -> 00001101
01110111 -> 10111011
10011001 -> 11001100
01110001 -> 10111000
10110000 -> 01011000
01101110 -> 00110111

Now, determine the output for: 11000100
"""


BIT_PROMPT_PUBLIC_DEPTH2_BINARY = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
00010101 -> 10101100
11110010 -> 01001011
11010100 -> 01101101
00101010 -> 10010011
10110111 -> 00001110
01000001 -> 11111000
00101100 -> 10010101
01001110 -> 11110111
10011101 -> 00100100

Now, determine the output for: 00110111
"""


BIT_PROMPT_SEARCH_ORDER = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
01101001 -> 00001101
01111111 -> 10001111
10000001 -> 00010000
00111111 -> 10000111
10011100 -> 00010011
11011100 -> 00011011
10001110 -> 00010001
01110100 -> 00001110

Now, determine the output for: 00111001
"""


BIT_PROMPT_PER_BIT_PAR3 = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
11000101 -> 01100000
11010111 -> 11000110
00010100 -> 10011100
10000100 -> 10101001
11111000 -> 11001110
11001111 -> 00101110
10011011 -> 01110000
11110100 -> 10111010
10110111 -> 01100101
01101111 -> 11001010

Now, determine the output for: 10100110
"""


BIT_PROMPT_PER_BIT_MIXED = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
11000101 -> 10001010
11010111 -> 11000011
00010100 -> 11010101
10000100 -> 10000101
11111000 -> 11111110
11001111 -> 10010010
10011011 -> 11110010
11110100 -> 11001110
10110111 -> 11000111
01101111 -> 10000110

Now, determine the output for: 01101101
"""


BIT_PROMPT_PER_BIT_ADVANCED_GATES = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
01000111 -> 00001011
01111100 -> 10000010
00001100 -> 00110000
11100100 -> 11101010
01011110 -> 01001110
00111101 -> 01000010
10110000 -> 11100000
00101000 -> 00001000
01110110 -> 10111010
10001001 -> 00101010

Now, determine the output for: 10101110
"""

BIT_PROMPT_SOURCE_CORE_WRAP = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
11100001 -> 00111111
11001001 -> 11111001
01001001 -> 11111001
01101110 -> 11001101
00011101 -> 00010111
01111111 -> 11111111
11101010 -> 10011101
01000111 -> 00001101

Now, determine the output for: 01000000
"""


BIT_PROMPT_CONST_WRAP = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
10010001 -> 11100101
01011010 -> 11011100
00110111 -> 11010101
11001100 -> 10001000
00010010 -> 11001001
11100111 -> 01101100
01101000 -> 10011110
00101101 -> 01000100

Now, determine the output for: 10100011
"""


BIT_PROMPT_SELECTOR_NAND_XNOR = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
00011001 -> 10101111
11001001 -> 01111010
01001010 -> 01010011
10000011 -> 11110100
01011001 -> 00111111
11100011 -> 10111100
00100011 -> 00111101
01000000 -> 01111111
10100101 -> 00101001
00110110 -> 01000111

Now, determine the output for: 10111011
"""


BIT_PROMPT_AMBIGUOUS_MIN_COST = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
00001001 -> 00010010
00100010 -> 01000100
00110100 -> 01101000
01000001 -> 10000010
01011000 -> 10110000
01100011 -> 11000110
01110100 -> 11101000
01111010 -> 11110100

Now, determine the output for: 10000001
"""


EQUATION_TRANSFORMATION_PURE_PROMPT = r"""In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
%|*"| = %|"|
\(*[^ = \([^
(%+[@ = (%[@
|[*([ = |[([
[^-[( = -^
Now, determine the result for: \(*[#
"""


EQUATION_TRANSFORMATION_RETRIEVAL_PROMPT = r"""In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
\/*!] = /)/#
!/*)/ = /)#(
!]-]] = -\"
(]-)] = -!"
Now, determine the result for: (\+#%
"""


PURE_SYMBOL_NUMERIC24_DIGIT_TO_SYMBOL = {
    "0": "q",
    "1": "w",
    "2": "e",
    "3": "r",
    "4": "t",
    "5": "y",
    "6": "u",
    "7": "i",
    "8": "o",
    "9": "p",
}


def _symbolize_numeric24_text(text: str) -> str:
    return "".join(PURE_SYMBOL_NUMERIC24_DIGIT_TO_SYMBOL.get(char, char) for char in text)


def _symbolize_numeric24_prompt(prompt: str) -> str:
    lines = prompt.splitlines()
    symbolized = "\n".join(_symbolize_numeric24_text(line) for line in lines)
    if prompt.endswith("\n"):
        return symbolized + "\n"
    return symbolized


NUMERIC_EQUATION_TRANSFORMATION_ADDITION_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
93'85 = 178
72&34 = 2447
17-77 = 9
41'71 = 112
Now, determine the result for: 26'35
"""

NUMERIC_EQUATION_TRANSFORMATION_FAMILY_BY_EXAMPLE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
93'85 = 178
72&34 = 2447
17-77 = 9
41'71 = 112
Now, determine the result for: ab+cd
"""


PURE_SYMBOL_NUMERIC24_JOIN_SWAP_SOURCE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
11$22 = 2211
22$11 = 1122
12$21 = 2112
Now, determine the result for: 21$12
"""


PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT = _symbolize_numeric24_prompt(
    PURE_SYMBOL_NUMERIC24_JOIN_SWAP_SOURCE_PROMPT
)
PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER = _symbolize_numeric24_text("1221")


PURE_SYMBOL_NUMERIC24_SUB_PREFIX_SOURCE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
11#22 = #11
12#22 = #10
10#21 = #11
Now, determine the result for: 10#22
"""


PURE_SYMBOL_NUMERIC24_SUB_PREFIX_PROMPT = _symbolize_numeric24_prompt(
    PURE_SYMBOL_NUMERIC24_SUB_PREFIX_SOURCE_PROMPT
)
PURE_SYMBOL_NUMERIC24_SUB_PREFIX_ANSWER = _symbolize_numeric24_text("#12")


PURE_SYMBOL_NUMERIC24_JOIN_PRUNED_SOURCE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
33$44 = 4433
11#22 = #11
12#22 = #10
10#21 = #11
Now, determine the result for: 10#22
"""


PURE_SYMBOL_NUMERIC24_JOIN_PRUNED_PROMPT = _symbolize_numeric24_prompt(
    PURE_SYMBOL_NUMERIC24_JOIN_PRUNED_SOURCE_PROMPT
)
PURE_SYMBOL_NUMERIC24_JOIN_PRUNED_ANSWER = _symbolize_numeric24_text("#12")


PURE_SYMBOL_NUMERIC24_MULTI_OPERATOR_SOURCE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
11$00 = 11
10#01 = 1001
Now, determine the result for: 01$10
"""


PURE_SYMBOL_NUMERIC24_MULTI_OPERATOR_PROMPT = _symbolize_numeric24_prompt(
    PURE_SYMBOL_NUMERIC24_MULTI_OPERATOR_SOURCE_PROMPT
)
PURE_SYMBOL_NUMERIC24_MULTI_OPERATOR_ANSWER = _symbolize_numeric24_text("11")


EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_UNKNOWN_PROMPT = r"""In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
`!*[{ = '"[`
\'*'> = ![@
\'-!` = \\
`!*\& = '@'{
Now, determine the result for: [[-!'
"""


NUMERIC_EQUATION_TRANSFORMATION_FEATURE_TEMPLATE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
28(26 = 02
51(95 = (44
88"85 = 8588
42"28 = 2842
Now, determine the result for: 85"51
"""


NUMERIC_EQUATION_TRANSFORMATION_MISSING_OPERATOR_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
79-12 = 67
27-05 = 22
65-21 = 44
65?19 = 5905
Now, determine the result for: 06@77
"""


EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
55`39 = 16
61\\65 = 126
42>23 = 4223
17\\21 = 38
Now, determine the result for: 81`20
"""


EQUATION_TRANSFORMATION_NUMERIC_MULTIPLICATION_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
96$54 = 5184
50$41 = 2050
51$95 = 4845
89$47 = 4183
Now, determine the result for: 59$49
"""


EQUATION_TRANSFORMATION_NUMERIC_CONCAT_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
19)37 = 18
15$20 = 1520
30)14 = 16
Now, determine the result for: 25$96
"""


EQUATION_TRANSFORMATION_NUMERIC_BLOCK_REORDER_PLUS_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
13-48 = -35
63-75 = -12
99+93 = 9399
25-47 = -22
08-67 = 4
Now, determine the result for: 21+68
"""


EQUATION_TRANSFORMATION_NUMERIC_BLOCK_REORDER_LEADING_ZERO_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
07+04 = 0407
62-71 = 9
44-43 = 01
Now, determine the result for: 35+19
"""


EQUATION_TRANSFORMATION_NUMERIC_BLOCK_REORDER_MIXED_OPERATOR_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
44+54 = 98
75-06 = -3
93*77 = 7793
Now, determine the result for: 74*42
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ADD_REVERSE_RESULT_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
52{43 = 9
31*15 = 46
37{26 = 11
17{92 = 24
Now, determine the result for: 75*97
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_SUB_REVERSE_RESULT_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
61@52 = 3172
87`56 = 31
68@72 = 4896
54]53 = 108
Now, determine the result for: 44`54
"""


EQUATION_TRANSFORMATION_NUMERIC_MAX_MOD_MIN_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
36)32 = 4
33{82 = 2705
79)80 = 1
Now, determine the result for: 83)40
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MUL_REVERSE_RESULT_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
64-65 = 201
28-68 = 861
82/15 = 8241
Now, determine the result for: 85/77
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MAX_MOD_REVERSE_MIN_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
06*79 = 0285
75-72 = 3
88-32 = 91
Now, determine the result for: 54-68
"""


EQUATION_TRANSFORMATION_NUMERIC_NEGATIVE_REVERSE_ABS_SUB_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
76-68 = -91
16-61 = -54
39-02 = -37
36+88 = 151
85+12 = 97
Now, determine the result for: 54-89
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ADD_REVERSE_RESULT_PLUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
82*77 = 6512
87+18 = 061
06+02 = 18
86+39 = 261
48*15 = 4824
Now, determine the result for: 57+82
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ADD_REVERSE_RESULT_MINUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
67-47 = 2
89+97 = 671
14-72 = 41
18+79 = 771
Now, determine the result for: 79+44
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MUL_REVERSE_RESULT_PLUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
09*42 = 1612
88+98 = 871
14-52 = 61
08*18 = 1846
01-01 = 0
Now, determine the result for: 05*19
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MUL_REVERSE_RESULT_MINUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
68+31 = 99
14*54 = 4481
28+87 = 061
93*84 = 1781
Now, determine the result for: 94*14
"""


EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ABS_SUB_REVERSE_RESULT_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
33-91 = 41
32-33 = 01
31*13 = 204
82*28 = 5922
Now, determine the result for: 75-38
"""


EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
26#12 = #14
13#18 = #5
Now, determine the result for: 77#25
"""


EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
14#19 = #05
73#77 = #04
Now, determine the result for: 08#17
"""


EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
11:92 = 81:
68:06 = 62:
Now, determine the result for: 24:88
"""


EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_ZERO_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
14/75 = 7332
25/82 = 6541
96<62 = 59
37!64 = 72!
62/37 = 8981
Now, determine the result for: 65!68
"""


EQUATION_TRANSFORMATION_NUMERIC_STRING_RESIDUAL_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
34/44 = 1
41/32 = 9
34|25 = 69
87\\64 = 8853
Now, determine the result for: 69/52
"""


EQUATION_TRANSFORMATION_NUMERIC_ADD_MINUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
48"09 = 56
26"11 = 36
Now, determine the result for: 55"43
"""


EQUATION_TRANSFORMATION_NUMERIC_ADD_PLUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
24/63 = 88
22/92 = 115
50/81 = 132
Now, determine the result for: 41/85
"""


EQUATION_TRANSFORMATION_NUMERIC_MUL_PLUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
70<39 = 2731
12<11 = 133
Now, determine the result for: 78<79
"""


EQUATION_TRANSFORMATION_NUMERIC_MUL_MINUS_ONE_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
38-68 = 2583
57-16 = 911
51-33 = 1682
Now, determine the result for: 20-75
"""


EQUATION_TRANSFORMATION_NUMERIC_SUB_PLUS_99_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
17-95 = 21
08-36 = 71
Now, determine the result for: 08-53
"""


EQUATION_TRANSFORMATION_NUMERIC_LEADING_ZERO_SUBTRACTION_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
49`94 = 9449
67`98 = 9867
03$01 = 02
37+35 = 621
59`76 = 7659
Now, determine the result for: 51$37
"""


EQUATION_TRANSFORMATION_NUMERIC_EXACT_NEGATIVE_ZERO_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
43*33 = 3343
78-45 = 33
76+78 = 7876
67+69 = 6967
25*43 = 4325
Now, determine the result for: 42-44
"""


EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
29-17 = 12
31-12 = -8
84*22 = 8484
Now, determine the result for: 20-75
"""


EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_CARRYWISE_ADD_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
54*39 = 6814
75+51 = 27
73-26 = -52
68+37 = 951
87+28 = 061
Now, determine the result for: 86+83
"""


EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_CARRYWISE_ADD_TRAIN_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
44+02 = 46
79+53 = 231
83*13 = 9711
27+32 = 59
Now, determine the result for: 86+28
"""


EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_BORROWWISE_SUB_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
58-85 = 72
88*95 = 9588
19*31 = 3119
Now, determine the result for: 16-22
"""


EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_SUM_CHUNK_CONCAT_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
17^54 = 611
76*83 = 92
16-15 = 1113
Now, determine the result for: 41^42
"""


def test_solve_roman_numeral() -> None:
    assert solve_roman_numeral(ROMAN_PROMPT) == "XXXVIII"


def test_solve_physics_gravity() -> None:
    assert solve_physics_gravity(PHYSICS_PROMPT) == "154.631"


def test_solve_physics_gravity_with_integer_query_product() -> None:
    assert solve_physics_gravity(PHYSICS_INTEGER_PRODUCT_PROMPT) == "4.000"


def test_solve_unit_conversion() -> None:
    assert solve_unit_conversion(UNIT_PROMPT) == "16.634"


def test_solve_unit_conversion_with_integer_query_product() -> None:
    assert solve_unit_conversion(UNIT_INTEGER_PRODUCT_PROMPT) == "23.000"


def test_solve_text_cipher() -> None:
    assert solve_text_cipher(TEXT_CIPHER_PROMPT) == "wizard creates secret"


def test_solve_text_cipher_with_backtracking() -> None:
    assert solve_text_cipher(TEXT_CIPHER_BACKTRACKING_PROMPT) == "cat imagines book"


def test_solve_text_cipher_with_generic_vocabulary() -> None:
    assert solve_text_cipher(TEXT_CIPHER_GENERIC_VOCAB_PROMPT) == "travel guards window"


def test_solve_text_cipher_returns_none_for_out_of_vocabulary_prompt_when_fixed_vocabulary_is_requested() -> None:
    assert solve_text_cipher(TEXT_CIPHER_GENERIC_VOCAB_PROMPT, candidate_source="fixed_vocabulary") is None


def test_solve_text_cipher_prefers_cave_over_irregular_verb_in_noun_slot() -> None:
    assert solve_text_cipher(TEXT_CIPHER_RERANK_CAVE_PROMPT) == "wizard sees near cave"


def test_solve_text_cipher_prefers_map_over_may() -> None:
    assert solve_text_cipher(TEXT_CIPHER_RERANK_MAP_PROMPT) == "rabbit dreams the hidden map"


def test_solve_text_cipher_with_thk_solver_key() -> None:
    assert (
        solve_prompt_with_solver_key(
            TEXT_CIPHER_BACKTRACKING_PROMPT,
            solver_key="text_cipher_thk",
        )
        == "cat imagines book"
    )


def test_solve_bit_manipulation_with_unary_rule() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_UNARY) == "00110100"


def test_solve_thk_bit_manipulation_with_solver_key() -> None:
    assert (
        solve_prompt_with_solver_key(
            BIT_PROMPT_UNARY,
            solver_key="bit_manipulation_thk",
        )
        == "00110100"
    )


def test_solve_legacy_nemotron_bit_manipulation_solver_key_alias_is_rejected() -> None:
    with pytest.raises(ValueError, match="未知の solver_key"):
        solve_prompt_with_solver_key(
            BIT_PROMPT_UNARY,
            solver_key="bit_manipulation_nemotron",
        )


def test_solve_thk_extended_bit_manipulation_with_solver_key() -> None:
    assert (
        solve_prompt_with_solver_key(
            BIT_PROMPT_UNARY,
            solver_key="bit_manipulation_thk_extended",
        )
        == "00110100"
    )


def test_solve_bit_manipulation_with_binary_rule() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_BINARY) == "11101111"


def test_solve_bit_manipulation_with_ternary_rule() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_TERNARY) == "01000011"


def test_solve_bit_manipulation_with_constant_xor_mask() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_PUBLIC_XOR_MASK) == "01101101"


def test_solve_bit_manipulation_with_unary_over_composite() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_PUBLIC_NOT_RIGHT_SHIFT) == "11111101"


def test_solve_bit_manipulation_with_nested_rotations() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_PUBLIC_NESTED_ROTATION) == "01100010"


def test_solve_bit_manipulation_with_depth2_binary_fallback() -> None:
    assert solve_bit_manipulation(BIT_PROMPT_PUBLIC_DEPTH2_BINARY) == "10001110"


def test_solve_bit_manipulation_does_not_break_ties_by_search_order() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_SEARCH_ORDER)

    assert result.prediction is None
    assert result.status == "ambiguous"
    assert result.expr_repr is None


def test_solve_bit_manipulation_with_source_core_wrap() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_SOURCE_CORE_WRAP)

    assert result.prediction == "01111011"
    assert result.status == "solved_unique"
    assert result.expr_repr is not None
    assert not result.expr_repr.startswith("per_bit(")


def test_solve_bit_manipulation_requires_min_cost_consensus() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_AMBIGUOUS_MIN_COST)

    assert result.prediction is None
    assert result.status == "ambiguous"
    assert result.expr_repr is None


def test_solve_bit_manipulation_with_const_wrap() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_CONST_WRAP)

    assert result.prediction == "10100100"
    assert result.status == "solved_unique"
    assert result.expr_repr is not None
    assert "const(" in result.expr_repr
    assert not result.expr_repr.startswith("per_bit(")


def test_solve_bit_manipulation_with_selector_nand_xnor_family() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_SELECTOR_NAND_XNOR)

    assert result.prediction == "01001010"
    assert result.status == "solved_unique"
    assert result.expr_repr is not None
    assert "sel_nand_xnor(" in result.expr_repr


def test_solve_bit_manipulation_does_not_use_per_bit_fallback_by_default() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_SOURCE_CORE_WRAP)

    assert result.expr_repr is not None
    assert not result.expr_repr.startswith("per_bit(")


def test_solve_bit_manipulation_details_reports_expression() -> None:
    result = solve_bit_manipulation_details(BIT_PROMPT_UNARY)
    assert result.prediction == "00110100"
    assert result.status == "solved_unique"
    assert result.expr_repr == "rol6(x)"


def test_evaluate_per_bit_gate_family_semantics() -> None:
    assert bit_manipulation_module._evaluate_per_bit_gate("xnor", (1, 0)) == 0
    assert bit_manipulation_module._evaluate_per_bit_gate("andn", (1, 0)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("andn_rev", (0, 1)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("orn", (0, 0)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("orn_rev", (1, 0)) == 0
    assert bit_manipulation_module._evaluate_per_bit_gate("par3", (1, 0, 1)) == 0
    assert bit_manipulation_module._evaluate_per_bit_gate("ao", (1, 1, 0)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("oa", (1, 0, 1)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("ax", (1, 1, 1)) == 0
    assert bit_manipulation_module._evaluate_per_bit_gate("ox", (0, 1, 1)) == 0
    assert bit_manipulation_module._evaluate_per_bit_gate("xa", (1, 0, 1)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("xo", (1, 0, 0)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("aoa", (1, 1, 0, 1)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("oao", (1, 0, 1, 0)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("par4", (1, 0, 1, 1)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("xx", (1, 1, 0, 1)) == 1
    assert bit_manipulation_module._evaluate_per_bit_gate("axa", (1, 1, 1, 1)) == 0


def test_solve_per_bit_gate_fallback_with_par3_rule() -> None:
    parsed = bit_manipulation_module.parse_bit_manipulation_prompt(BIT_PROMPT_PER_BIT_PAR3)

    assert parsed is not None
    examples, query_input = parsed
    result = bit_manipulation_module._solve_per_bit_gate_fallback(examples, query_input)

    assert result is not None
    assert result.prediction == "11011110"
    assert "per_bit(" in result.expr_repr
    assert "par3(" in result.expr_repr


def test_solve_per_bit_gate_fallback_with_mixed_rules() -> None:
    parsed = bit_manipulation_module.parse_bit_manipulation_prompt(BIT_PROMPT_PER_BIT_MIXED)

    assert parsed is not None
    examples, query_input = parsed
    result = bit_manipulation_module._solve_per_bit_gate_fallback(examples, query_input)

    assert result is not None
    assert result.prediction == "10001110"
    assert "per_bit(" in result.expr_repr
    assert "xnor(" in result.expr_repr
    assert "andn(" in result.expr_repr
    assert "orn(" in result.expr_repr
    assert "par4(" in result.expr_repr


def test_solve_per_bit_gate_fallback_with_advanced_gate_rules() -> None:
    parsed = bit_manipulation_module.parse_bit_manipulation_prompt(BIT_PROMPT_PER_BIT_ADVANCED_GATES)

    assert parsed is not None
    examples, query_input = parsed
    result = bit_manipulation_module._solve_per_bit_gate_fallback(examples, query_input)

    assert result is not None
    assert result.prediction == "10011100"
    assert "per_bit(" in result.expr_repr
    assert "ax(" in result.expr_repr
    assert "ox(" in result.expr_repr
    assert "xa(" in result.expr_repr
    assert "xo(" in result.expr_repr


def test_solve_equation_transformation_pure_symbol() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_PURE_PROMPT) == r"\([#"


def test_solve_equation_transformation_with_retrieval_fallback() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_RETRIEVAL_PROMPT) == r"(\#%"


def test_solve_numeric_equation_transformation_addition() -> None:
    assert solve_equation_transformation(NUMERIC_EQUATION_TRANSFORMATION_ADDITION_PROMPT) == "61"


def test_equation_transformation_family_detection_prefers_example_first_character() -> None:
    parsed = equation_transformation_module._parse_prompt(NUMERIC_EQUATION_TRANSFORMATION_FAMILY_BY_EXAMPLE_PROMPT)
    assert parsed is not None
    examples, query = parsed

    assert equation_transformation_module._is_numeric_problem(examples, query)
    assert not equation_transformation_module._is_pure_symbol_problem(examples, query)


def test_solve_equation_transformation_details_handles_invalid_numeric_query_shape() -> None:
    details = equation_transformation_module.solve_equation_transformation_details(
        NUMERIC_EQUATION_TRANSFORMATION_FAMILY_BY_EXAMPLE_PROMPT
    )

    assert details.prediction is None
    assert details.trace_lines == (
        "Attempt 1: Select the numeric branch from example shape. Failed because query ab+cd is not a valid numeric expression.",
    )


def test_format_template_describes_copy_positions_for_humans() -> None:
    template = equation_transformation_module.Template(
        slots=(
            equation_transformation_module.Slot(kind="identity", source_index=0),
            equation_transformation_module.Slot(kind="identity", source_index=0),
            equation_transformation_module.Slot(kind="identity", source_index=0),
            equation_transformation_module.Slot(kind="identity", source_index=0),
        )
    )

    assert equation_transformation_module._format_template(template) == "repeat input position 1 four times"


def test_format_template_describes_single_kept_position_for_humans() -> None:
    template = equation_transformation_module.Template(
        slots=(equation_transformation_module.Slot(kind="identity", source_index=0),)
    )

    assert equation_transformation_module._format_template(template) == "keep only input position 1"


def test_format_template_describes_copy_positions_in_order_for_humans() -> None:
    template = equation_transformation_module.Template(
        slots=(
            equation_transformation_module.Slot(kind="identity", source_index=0),
            equation_transformation_module.Slot(kind="identity", source_index=1),
            equation_transformation_module.Slot(kind="identity", source_index=3),
            equation_transformation_module.Slot(kind="identity", source_index=4),
        )
    )

    assert equation_transformation_module._format_template(template) == "drop input position 3 and keep the other 4 characters in order"


def test_describe_template_failure_explains_length_mismatch_for_humans() -> None:
    template = equation_transformation_module.Template(
        slots=(equation_transformation_module.Slot(kind="identity", source_index=0),)
    )

    assert (
        equation_transformation_module._describe_template_failure(
            template,
            examples=[("ab+cd", "xy")],
            query="ef+gh",
        )
        == "Failed on example 1 because this rule emits 1 character, but the example output has 2 characters."
    )


def test_solve_equation_transformation_pure_symbol_numeric24_join_swap_bridge() -> None:
    assert solve_equation_transformation(PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT) == PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER


def test_solve_equation_transformation_join_only_solver_key_solves_join_prompt() -> None:
    assert (
        solve_prompt_with_solver_key(
            EQUATION_TRANSFORMATION_PURE_PROMPT,
            solver_key="equation_transformation_pure_join_only",
        )
        == r"\([#"
    )


def test_solve_equation_transformation_join_only_solver_key_solves_join_swap_prompt() -> None:
    assert (
        solve_prompt_with_solver_key(
            PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT,
            solver_key="equation_transformation_pure_join_only",
        )
        == PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER
    )


def test_solve_equation_transformation_join_only_solver_key_returns_none_for_non_join_prompt() -> None:
    assert (
        solve_prompt_with_solver_key(
            EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_UNKNOWN_PROMPT,
            solver_key="equation_transformation_pure_join_only",
        )
        is None
    )


def test_solve_equation_transformation_pure_symbol_numeric24_join_swap_bridge_skips_numeric24_solver(
    monkeypatch,
) -> None:
    def fail_solve_numeric_24_prompt(prompt: str, answer: str | None = None):
        del prompt, answer
        raise AssertionError("join query は numeric24 solver を呼ばない想定")

    monkeypatch.setattr(equation_transformation_module, "solve_numeric_24_prompt", fail_solve_numeric_24_prompt)

    assert solve_equation_transformation(PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT) == PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER


def test_solve_equation_transformation_pure_symbol_numeric24_sub_prefix_bridge() -> None:
    assert (
        solve_equation_transformation(PURE_SYMBOL_NUMERIC24_SUB_PREFIX_PROMPT)
        == PURE_SYMBOL_NUMERIC24_SUB_PREFIX_ANSWER
    )


def test_solve_equation_transformation_pure_symbol_numeric24_prunes_join_only_symbols_from_assignments(
    monkeypatch,
) -> None:
    expected_numeric_prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
11#22 = #11
12#22 = #10
10#21 = #11
Now, determine the result for: 10#22"""
    observed_prompts: list[str] = []

    def fake_solve_numeric_24_prompt(prompt: str, answer: str | None = None):
        del answer
        observed_prompts.append(prompt)
        if prompt == expected_numeric_prompt:
            return Numeric24SolveResult(
                rule_name="sub",
                legacy_solution_key="AB_CD|sub_lr|raw",
                query_output="#12",
                support_size=161,
                priority_rank=8,
                mode_name=None,
                provisional_rule_name="sub",
            )
        return None

    monkeypatch.setattr(equation_transformation_module, "solve_numeric_24_prompt", fake_solve_numeric_24_prompt)

    assert (
        solve_equation_transformation(PURE_SYMBOL_NUMERIC24_JOIN_PRUNED_PROMPT)
        == PURE_SYMBOL_NUMERIC24_JOIN_PRUNED_ANSWER
    )
    assert len(observed_prompts) == 720
    assert expected_numeric_prompt in observed_prompts


def test_solve_equation_transformation_pure_symbol_numeric24_multi_operator_bridge_exhaustively_checks_assignments(
    monkeypatch,
) -> None:
    expected_numeric_prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
11$00 = 11
Now, determine the result for: 01$10"""
    observed_prompts: list[str] = []

    def fake_solve_numeric_24_prompt(prompt: str, answer: str | None = None):
        del answer
        observed_prompts.append(prompt)
        if prompt == expected_numeric_prompt:
            return Numeric24SolveResult(
                rule_name="add",
                legacy_solution_key="AB_CD|add|raw",
                query_output="11",
                support_size=79,
                priority_rank=14,
                mode_name=None,
                provisional_rule_name="add",
            )
        return None

    monkeypatch.setattr(equation_transformation_module, "solve_numeric_24_prompt", fake_solve_numeric_24_prompt)

    assert (
        solve_equation_transformation(PURE_SYMBOL_NUMERIC24_MULTI_OPERATOR_PROMPT)
        == PURE_SYMBOL_NUMERIC24_MULTI_OPERATOR_ANSWER
    )
    assert len(observed_prompts) == 90
    assert expected_numeric_prompt in observed_prompts


def test_solve_numeric_equation_transformation_feature_template() -> None:
    assert solve_equation_transformation(NUMERIC_EQUATION_TRANSFORMATION_FEATURE_TEMPLATE_PROMPT) == "5185"


def test_solve_numeric_equation_transformation_returns_none_without_query_operator_examples() -> None:
    assert solve_equation_transformation(NUMERIC_EQUATION_TRANSFORMATION_MISSING_OPERATOR_PROMPT) is None


def test_solve_equation_transformation_with_similar_retrieval_fallback(monkeypatch) -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_RETRIEVAL_PROMPT)
    assert parsed is not None
    examples, query = parsed
    key, inverse = equation_transformation_module._build_full_prompt_canonical_key(examples, query)
    flat_key = tuple(item for part in key for item in part)
    similar_key = list(flat_key)
    similar_key[-1] = "S999"
    answer_tokens = equation_transformation_module._canonicalize_answer(r"(\#%", inverse)
    assert answer_tokens is not None

    monkeypatch.setattr(equation_transformation_module, "_lookup_retrieval_fallback", lambda *_args: None)
    monkeypatch.setattr(
        equation_transformation_module,
        "_build_similar_retrieval_index",
        lambda: {
            query[2]: [
                equation_transformation_module.SimilarRetrievalCandidate(
                    flat_key=tuple(similar_key),
                    answer_tokens=answer_tokens,
                )
            ]
        },
    )

    assert solve_equation_transformation(EQUATION_TRANSFORMATION_RETRIEVAL_PROMPT) == r"(\#%"


def test_solve_equation_transformation_numeric_subtraction_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT) == "61"
    assert solve_prompt(EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT) == "61"


def test_solve_equation_transformation_numeric_multiplication_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_MULTIPLICATION_PROMPT) == "2891"


def test_solve_equation_transformation_numeric_concat_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_CONCAT_PROMPT) == "2596"


def test_solve_equation_transformation_numeric_block_reorder_plus_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_BLOCK_REORDER_PLUS_PROMPT) == "6821"


def test_solve_equation_transformation_numeric_block_reorder_leading_zero_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_BLOCK_REORDER_LEADING_ZERO_PROMPT) == "1935"


def test_solve_equation_transformation_numeric_block_reorder_mixed_operator_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_BLOCK_REORDER_MIXED_OPERATOR_PROMPT) == "4274"


def test_solve_equation_transformation_numeric_reverse_add_reverse_result_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ADD_REVERSE_RESULT_PROMPT) == "631"


def test_equation_transformation_numeric_reverse_sub_reverse_result_family_is_available() -> None:
    parsed = equation_transformation_module._parse_prompt(
        EQUATION_TRANSFORMATION_NUMERIC_REVERSE_SUB_REVERSE_RESULT_PROMPT
    )
    assert parsed is not None
    examples, query = parsed
    query_operator, _ = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "rev_sub_rev_str" in match_names


def test_solve_equation_transformation_numeric_max_mod_min_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_MAX_MOD_MIN_PROMPT) == "3"


def test_solve_equation_transformation_numeric_reverse_mul_reverse_result_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MUL_REVERSE_RESULT_PROMPT) == "6644"


def test_solve_equation_transformation_numeric_reverse_max_mod_reverse_min_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MAX_MOD_REVERSE_MIN_PROMPT) == "14"


def test_solve_equation_transformation_numeric_negative_reverse_abs_sub_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_NEGATIVE_REVERSE_ABS_SUB_PROMPT) == "-35"


def test_solve_equation_transformation_numeric_reverse_add_reverse_result_plus_one_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ADD_REVERSE_RESULT_PLUS_ONE_PROMPT) == "401"


def test_solve_equation_transformation_numeric_reverse_add_reverse_result_minus_one_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ADD_REVERSE_RESULT_MINUS_ONE_PROMPT) == "041"


def test_solve_equation_transformation_numeric_reverse_mul_reverse_result_plus_one_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MUL_REVERSE_RESULT_PLUS_ONE_PROMPT) == "1554"


def test_solve_equation_transformation_numeric_reverse_mul_reverse_result_minus_one_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_MUL_REVERSE_RESULT_MINUS_ONE_PROMPT) == "8002"


def test_solve_equation_transformation_numeric_reverse_abs_sub_reverse_result_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_REVERSE_ABS_SUB_REVERSE_RESULT_PROMPT) == "62"


def test_equation_transformation_numeric_neg_abs_sub_revin_revmag_minus_prefix_family_is_available() -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_NUMERIC_NEGATIVE_REVERSE_ABS_SUB_PROMPT)
    assert parsed is not None
    examples, query = parsed
    query_operator, _ = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "neg_abs_sub_revin_revmag_minus_prefix" in match_names


def test_solve_equation_transformation_numeric_string_prefix_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT) == "#52"


def test_equation_transformation_numeric_neg_abs_sub_prefix_op_family_is_available() -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT)
    assert parsed is not None
    examples, query = parsed
    query_operator, _ = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "neg_abs_sub_prefix_op" in match_names


def test_solve_equation_transformation_numeric_string_prefix_zero_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT) == "#09"


def test_equation_transformation_numeric_neg_abs_sub_prefix_op_z2_family_is_available() -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT)
    assert parsed is not None
    examples, query = parsed
    query_operator, _ = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "neg_abs_sub_prefix_op_z2" in match_names


def test_solve_equation_transformation_numeric_string_suffix_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT) == "64:"


def test_equation_transformation_numeric_neg_abs_sub_revin_revmag_op_inside_rev_family_is_available() -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT)
    assert parsed is not None
    examples, query = parsed
    query_operator, _ = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "neg_abs_sub_revin_revmag_op_inside_rev" in match_names


def test_solve_equation_transformation_numeric_string_suffix_zero_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_ZERO_PROMPT) == "03!"


def test_solve_equation_transformation_numeric_string_residual_query_first_string_case() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_STRING_RESIDUAL_PROMPT) is None


def test_solve_equation_transformation_numeric_add_minus_one_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_ADD_MINUS_ONE_PROMPT) == "97"


def test_solve_equation_transformation_numeric_add_plus_one_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_ADD_PLUS_ONE_PROMPT) == "127"


def test_solve_equation_transformation_numeric_mul_plus_one_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_MUL_PLUS_ONE_PROMPT) == "6163"


def test_solve_equation_transformation_numeric_mul_minus_one_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_MUL_MINUS_ONE_PROMPT) == "1499"


def test_solve_equation_transformation_numeric_sub_plus_99_family() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_SUB_PLUS_99_PROMPT) == "54"


def test_equation_transformation_numeric_matcher_requires_exact_leading_zero_outputs() -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_NUMERIC_LEADING_ZERO_SUBTRACTION_PROMPT)
    assert parsed is not None
    examples, query = parsed
    query_operator, _query_operands = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "sub_str" not in match_names
    assert "abs_sub_str" not in match_names
    assert "sub_z2" in match_names
    assert "abs_sub_z2" in match_names


def test_solve_equation_transformation_numeric_exact_negative_zero_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_EXACT_NEGATIVE_ZERO_PROMPT) == "-02"


def test_solve_equation_transformation_numeric_signed_sub_revin_revmag_minus_prefix_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT) == "-55"


def test_equation_transformation_numeric_signed_sub_revin_revmag_minus_prefix_family_is_available() -> None:
    parsed = equation_transformation_module._parse_prompt(EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT)
    assert parsed is not None
    examples, query = parsed
    query_operator, _ = equation_transformation_module._parse_numeric_expression(query)
    query_examples = [
        example
        for example in equation_transformation_module._build_numeric_examples(
            examples,
            allow_non_integer_output=True,
        )
        if example.operator == query_operator
    ]

    matches = equation_transformation_module._find_matching_numeric_operations(
        query_examples,
        query_operator=query_operator,
    )
    match_names = {operation.name for operation in matches}

    assert "signed_sub_revin_revmag_minus_prefix" in match_names


def test_equation_transformation_numeric_operation_priority_prefers_basic_arithmetic() -> None:
    operation_names = [
        operation.name
        for operation in equation_transformation_module._numeric_operations_for_operator("'")
        if operation.name in {"add_str", "sub_str", "abs_sub_str", "mul_str"}
    ]

    assert operation_names == ["add_str", "sub_str", "abs_sub_str", "mul_str"]


def test_equation_transformation_numeric_operation_priority_inserts_reverse_arithmetic() -> None:
    operation_names = [
        operation.name
        for operation in equation_transformation_module._numeric_operations_for_operator("*")
        if operation.name
        in {
            "rev_add_rev_str",
            "add_str",
            "sub_str",
            "abs_sub_str",
            "mul_str",
            "rev_mul_rev_str",
            "rev_sub_rev_str",
        }
    ]

    assert operation_names == [
        "rev_add_rev_str",
        "add_str",
        "sub_str",
        "abs_sub_str",
        "mul_str",
        "rev_mul_rev_str",
        "rev_sub_rev_str",
    ]


def test_equation_transformation_numeric_operation_priority_inserts_negative_reverse_abs_sub() -> None:
    operation_names = [
        operation.name
        for operation in equation_transformation_module._numeric_operations_for_operator("-")
        if operation.name
        in {
            "signed_sub_revin_revmag_minus_prefix",
            "neg_abs_sub_revin_revmag_minus_prefix",
            "sub_str",
            "abs_sub_str",
            "mul_str",
            "rev_sub_rev_str",
        }
    ]

    assert operation_names == [
        "signed_sub_revin_revmag_minus_prefix",
        "neg_abs_sub_revin_revmag_minus_prefix",
        "sub_str",
        "abs_sub_str",
        "mul_str",
        "rev_sub_rev_str",
    ]


def test_solve_equation_transformation_numeric_digitwise_carrywise_add_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_CARRYWISE_ADD_PROMPT) == "601"


def test_solve_equation_transformation_numeric_digitwise_carrywise_add_train_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_CARRYWISE_ADD_TRAIN_PROMPT) == "051"


def test_solve_equation_transformation_numeric_digitwise_borrowwise_sub_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_BORROWWISE_SUB_PROMPT) == "93"


def test_solve_equation_transformation_numeric_digitwise_sum_chunk_concat_prompt() -> None:
    assert solve_equation_transformation(EQUATION_TRANSFORMATION_NUMERIC_DIGITWISE_SUM_CHUNK_CONCAT_PROMPT) == "83"


def test_solve_prompt_dispatch_and_unknown_prompt() -> None:
    assert classify_puzzle(ROMAN_PROMPT) == "numeral_system"
    assert solve_prompt(ROMAN_PROMPT) == "XXXVIII"
    assert classify_puzzle(TEXT_CIPHER_PROMPT) == "text_cipher"
    assert solve_prompt(TEXT_CIPHER_PROMPT) == "wizard creates secret"
    assert classify_puzzle(BIT_PROMPT_UNARY) == "bit_manipulation"
    assert solve_prompt(BIT_PROMPT_UNARY) == "00110100"
    assert classify_puzzle(EQUATION_TRANSFORMATION_PURE_PROMPT) == "equation_transformation"
    assert solve_prompt(EQUATION_TRANSFORMATION_PURE_PROMPT) == r"\([#"
    assert solve_prompt("This prompt does not match any known puzzle type.") is None


def test_solve_prompts_matches_sequential_results_with_parallel_jobs() -> None:
    prompts = [
        ROMAN_PROMPT,
        TEXT_CIPHER_PROMPT,
        BIT_PROMPT_UNARY,
        EQUATION_TRANSFORMATION_PURE_PROMPT,
        "This prompt does not match any known puzzle type.",
    ]

    sequential = [solve_prompt(prompt) for prompt in prompts]
    assert solve_prompts(prompts, n_jobs=1) == sequential
    assert solve_prompts(prompts, n_jobs=2) == sequential


def test_submodule_imports_expose_same_functions() -> None:
    assert RULE_SOLVERS["bit_manipulation"] is solve_bit_manipulation
    assert RULE_SOLVERS["numeral_system"] is solve_roman_numeral
    assert RULE_SOLVERS["equation_transformation"] is solve_equation_transformation
    assert solve_bit_manipulation_from_module(BIT_PROMPT_UNARY) == "00110100"
    assert solve_bit_manipulation_details_from_module(BIT_PROMPT_UNARY).expr_repr == "rol6(x)"
    assert solve_roman_numeral_from_module(ROMAN_PROMPT) == "XXXVIII"
    assert solve_physics_gravity_from_module(PHYSICS_PROMPT) == "154.631"
    assert solve_equation_transformation_from_module(EQUATION_TRANSFORMATION_PURE_PROMPT) == r"\([#"
    assert solve_text_cipher_from_module(TEXT_CIPHER_PROMPT) == "wizard creates secret"
    assert solve_unit_conversion_from_module(UNIT_PROMPT) == "16.634"


def test_utils_module_exposes_numeric_helpers() -> None:
    assert format_fixed_two_decimals(Decimal("16.6")) == "16.60"
