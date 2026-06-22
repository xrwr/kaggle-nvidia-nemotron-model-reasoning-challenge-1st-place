from __future__ import annotations

import json
import runpy
from pathlib import Path

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.eval.rule_solvers import (
    evaluate_rule_solvers,
    write_rule_solver_evaluation,
)

ROMAN_PROMPT = """In Alice's Wonderland, numbers are secretly converted into a different numeral system. Some examples are given below:
11 -> XI
15 -> XV
94 -> XCIV
19 -> XIX
Now, write the number 38 in the Wonderland numeral system.
"""

UNIT_PROMPT = """In Alice's Wonderland, a secret unit conversion is applied to measurements. For example:
10.08 m becomes 6.69
17.83 m becomes 11.83
35.85 m becomes 23.79
17.06 m becomes 11.32
31.54 m becomes 20.93
Now, convert the following measurement: 25.09 m
"""

_TEST_SOLVER_CONTEXT = runpy.run_path("tests/test_solver.py")
BIT_PROMPT_PER_BIT_MIXED = _TEST_SOLVER_CONTEXT["BIT_PROMPT_PER_BIT_MIXED"]
BIT_PROMPT_SEARCH_ORDER = _TEST_SOLVER_CONTEXT["BIT_PROMPT_SEARCH_ORDER"]
EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT"
]
EQUATION_TRANSFORMATION_PURE_PROMPT = _TEST_SOLVER_CONTEXT["EQUATION_TRANSFORMATION_PURE_PROMPT"]
PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT = _TEST_SOLVER_CONTEXT["PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT"]
PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER = _TEST_SOLVER_CONTEXT["PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER"]
EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_UNKNOWN_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_UNKNOWN_PROMPT"
]
EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT"
]
EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT"
]
EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT"
]
EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT"
]
TEXT_CIPHER_BACKTRACKING_PROMPT = _TEST_SOLVER_CONTEXT["TEXT_CIPHER_BACKTRACKING_PROMPT"]


def test_evaluate_rule_solvers_returns_results_and_summary() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"},
            {"id": "0002", "prompt": UNIT_PROMPT, "answer": "16.65"},
            {"id": "0003", "prompt": "This prompt does not match any known puzzle type.", "answer": "UNKNOWN"},
        ]
    )

    result = evaluate_rule_solvers(problem_frame)
    parallel_result = evaluate_rule_solvers(problem_frame, n_jobs=2)

    summary_rows = result.summary.set_index("solver").to_dict(orient="index")
    assert summary_rows["rule_dispatch"]["num_correct"] == 2
    assert summary_rows["rule_dispatch"]["num_predictions"] == 3
    assert list(result.summary["solver"]) == ["rule_dispatch"]

    assert len(result.results) == len(problem_frame)
    assert set(result.results["solver"]) == {"rule_dispatch"}
    indexed_results = result.results.set_index("id")
    assert indexed_results.loc["0001", "prediction"] == "XXXVIII"
    assert bool(indexed_results.loc["0001", "is_correct"])
    assert "Reference table (1-100):" in indexed_results.loc["0001", "raw_output"]
    assert r"The answer in \boxed{–} is \boxed{XXXVIII}" in indexed_results.loc["0001", "raw_output"]
    assert indexed_results.loc["0002", "prediction"] == "16.634"
    assert bool(indexed_results.loc["0002", "is_correct"])
    assert indexed_results.loc["0003", "prediction"] == "UNRESOLVED"
    assert r"Final answer: \boxed{UNRESOLVED}" in indexed_results.loc["0003", "raw_output"]
    pd.testing.assert_frame_equal(result.results, parallel_result.results)
    pd.testing.assert_frame_equal(result.summary, parallel_result.summary)


def test_write_rule_solver_evaluation_writes_viewer_ready_files(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "001_rule_solver"
    problem_path.write_text(
        (
            "id,prompt,answer\n"
            f'0001,"{ROMAN_PROMPT.replace(chr(10), chr(92) + "n")} ",XXXVIII\n'
            f'0002,"{UNIT_PROMPT.replace(chr(10), chr(92) + "n")} ",16.65\n'
        ),
        encoding="utf-8",
    )

    artifact_paths = write_rule_solver_evaluation(problem_path=problem_path, output_dir=output_dir, n_jobs=2)

    results_path = artifact_paths["results"]
    summary_path = artifact_paths["summary"]
    metadata_path = artifact_paths["metadata"]
    assert results_path.exists()
    assert results_path.name == "results.jsonl"
    assert not (output_dir / "results.csv").exists()
    assert summary_path.exists()
    assert metadata_path.exists()

    results_jsonl_records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()]
    summary_frame = pd.read_csv(summary_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert len(results_jsonl_records) == 2
    assert results_jsonl_records[0]["prediction"] == "XXXVIII"
    assert r"The answer in \boxed{–} is \boxed{XXXVIII}" in results_jsonl_records[0]["raw_output"]
    assert summary_frame["solver"].tolist() == ["rule_dispatch"]
    assert metadata["num_problems"] == 2
    assert metadata["num_result_rows"] == 2
    assert metadata["n_jobs"] == 2
    assert metadata["exhaustive_rule_scan"] is True
    assert "selected_rule_name" in results_jsonl_records[0]
    assert "matching_rule_names" in results_jsonl_records[0]
    assert "correct_matching_rule_names" in results_jsonl_records[0]


def test_evaluate_rule_solvers_can_collect_exhaustive_rule_matches() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": BIT_PROMPT_SEARCH_ORDER, "answer": "00000111"},
            {"id": "0002", "prompt": EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT, "answer": "61"},
        ]
    )

    result = evaluate_rule_solvers(problem_frame, exhaustive_rule_scan=True)
    indexed_results = result.results.set_index("id")

    assert indexed_results.loc["0001", "selected_rule_name"] == "ch(shl5(x), shl7(x), rol5(x))"
    assert indexed_results.loc["0001", "matching_rule_names"] == [
        "ch(shl5(x), shl7(x), rol5(x))",
        "ch(shl7(x), shl3(x), shr3(x))",
    ]
    assert indexed_results.loc["0001", "correct_matching_rule_names"] == [
        "ch(shl5(x), shl7(x), rol5(x))",
    ]

    assert indexed_results.loc["0002", "selected_rule_name"] == "sub_str"
    assert indexed_results.loc["0002", "matching_rule_names"] == [
        "sub_str",
        "abs_sub_str",
        "mod_str",
        "abs_sub_z2",
        "sub_z2",
    ]
    assert indexed_results.loc["0002", "correct_matching_rule_names"] == [
        "sub_str",
        "abs_sub_str",
        "abs_sub_z2",
        "sub_z2",
    ]


def test_evaluate_rule_solvers_can_select_solver_key() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT, "answer": "61"},
        ]
    )

    result = evaluate_rule_solvers(
        problem_frame,
        solver_key="rule_dispatch_numeric24",
        exhaustive_rule_scan=True,
    )
    indexed_results = result.results.set_index("id")

    assert result.summary["solver"].tolist() == ["rule_dispatch_numeric24"]
    assert indexed_results.loc["0001", "prediction"] == "61"
    assert indexed_results.loc["0001", "selected_rule_name"] == "sub"


def test_evaluate_rule_solvers_can_select_equation_transformation_join_only_solver_key() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": EQUATION_TRANSFORMATION_PURE_PROMPT, "answer": r"\([#"},
            {"id": "0002", "prompt": PURE_SYMBOL_NUMERIC24_JOIN_SWAP_PROMPT, "answer": PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER},
            {"id": "0003", "prompt": EQUATION_TRANSFORMATION_PURE_JOIN_ONLY_UNKNOWN_PROMPT, "answer": r"\\"},
        ]
    )

    result = evaluate_rule_solvers(
        problem_frame,
        solver_key="equation_transformation_pure_join_only",
        exhaustive_rule_scan=True,
    )
    indexed_results = result.results.set_index("id")

    assert result.summary["solver"].tolist() == ["equation_transformation_pure_join_only"]
    assert indexed_results.loc["0001", "prediction"] == r"\([#"
    assert indexed_results.loc["0001", "selected_rule_name"] == "join"
    assert indexed_results.loc["0001", "matching_rule_names"] == ["join"]
    assert indexed_results.loc["0001", "correct_matching_rule_names"] == ["join"]

    assert indexed_results.loc["0002", "prediction"] == PURE_SYMBOL_NUMERIC24_JOIN_SWAP_ANSWER
    assert indexed_results.loc["0002", "selected_rule_name"] == "join_swap"
    assert indexed_results.loc["0002", "matching_rule_names"] == ["join_swap"]
    assert indexed_results.loc["0002", "correct_matching_rule_names"] == ["join_swap"]

    assert indexed_results.loc["0003", "prediction"] == "UNRESOLVED"
    assert pd.isna(indexed_results.loc["0003", "selected_rule_name"])
    assert indexed_results.loc["0003", "matching_rule_names"] == []
    assert indexed_results.loc["0003", "correct_matching_rule_names"] == []


def test_evaluate_rule_solvers_can_collect_per_bit_fallback_rule_name() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": BIT_PROMPT_PER_BIT_MIXED, "answer": "10001110"},
        ]
    )

    result = evaluate_rule_solvers(problem_frame, exhaustive_rule_scan=True)
    indexed_results = result.results.set_index("id")

    selected_rule_name = indexed_results.loc["0001", "selected_rule_name"]
    assert isinstance(selected_rule_name, str)
    assert selected_rule_name.startswith("per_bit(")
    assert "xnor(" in selected_rule_name
    assert "par4(" in selected_rule_name


def test_evaluate_rule_solvers_can_select_thk_bit_solver() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": _TEST_SOLVER_CONTEXT["BIT_PROMPT_UNARY"], "answer": "00110100"},
        ]
    )

    result = evaluate_rule_solvers(
        problem_frame,
        solver_key="bit_manipulation_thk",
        exhaustive_rule_scan=True,
    )
    indexed_results = result.results.set_index("id")

    assert result.summary["solver"].tolist() == ["bit_manipulation_thk"]
    assert indexed_results.loc["0001", "prediction"] == "00110100"
    assert indexed_results.loc["0001", "selected_rule_name"] == (
        "rule_vector(o0=I6, o1=I7, o2=I0, o3=I1, o4=I2, o5=I3, o6=I4, o7=I5)"
    )


def test_evaluate_rule_solvers_can_select_thk_text_cipher_solver() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": TEXT_CIPHER_BACKTRACKING_PROMPT, "answer": "cat imagines book"},
        ]
    )

    result = evaluate_rule_solvers(
        problem_frame,
        solver_key="text_cipher_thk",
        exhaustive_rule_scan=False,
    )
    indexed_results = result.results.set_index("id")

    assert result.summary["solver"].tolist() == ["text_cipher_thk"]
    assert indexed_results.loc["0001", "prediction"] == "cat imagines book"


def test_evaluate_rule_solvers_exposes_canonical_sub_rule_names() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT, "answer": "#52"},
            {"id": "0002", "prompt": EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT, "answer": "#09"},
            {"id": "0003", "prompt": EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT, "answer": "64:"},
            {"id": "0004", "prompt": EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT, "answer": "-55"},
        ]
    )

    result = evaluate_rule_solvers(problem_frame, exhaustive_rule_scan=True)
    indexed_results = result.results.set_index("id")

    assert indexed_results.loc["0001", "selected_rule_name"] == "neg_abs_sub_prefix_op"
    assert indexed_results.loc["0001", "matching_rule_names"] == ["neg_abs_sub_prefix_op"]
    assert indexed_results.loc["0001", "correct_matching_rule_names"] == ["neg_abs_sub_prefix_op"]

    assert indexed_results.loc["0002", "selected_rule_name"] == "neg_abs_sub_prefix_op_z2"
    assert indexed_results.loc["0002", "matching_rule_names"] == ["neg_abs_sub_prefix_op_z2"]
    assert indexed_results.loc["0002", "correct_matching_rule_names"] == ["neg_abs_sub_prefix_op_z2"]

    assert indexed_results.loc["0003", "selected_rule_name"] == "neg_abs_sub_revin_revmag_op_inside_rev"
    assert indexed_results.loc["0003", "matching_rule_names"] == ["neg_abs_sub_revin_revmag_op_inside_rev"]
    assert indexed_results.loc["0003", "correct_matching_rule_names"] == [
        "neg_abs_sub_revin_revmag_op_inside_rev"
    ]

    assert indexed_results.loc["0004", "selected_rule_name"] == "signed_sub_revin_revmag_minus_prefix"
    assert indexed_results.loc["0004", "matching_rule_names"] == ["signed_sub_revin_revmag_minus_prefix"]
    assert indexed_results.loc["0004", "correct_matching_rule_names"] == [
        "signed_sub_revin_revmag_minus_prefix"
    ]
