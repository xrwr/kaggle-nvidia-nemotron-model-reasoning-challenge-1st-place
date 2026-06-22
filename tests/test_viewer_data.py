from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from nvidia_nemotron_model_reasoning_challenge.viewer_data import (
    build_baseline_compare_problem_frame,
    build_baseline_compare_summary,
    build_problem_status_frame,
    build_solver_summary,
    collapse_result_frame_to_experiment,
    discover_result_files,
    discover_result_directories,
    discover_problem_files,
    load_sft_corpus_frame,
    load_problem_frame,
    load_result_frame,
    paginate_frame,
    resolve_result_file,
    resolve_result_files,
    resolve_problem_files_from_results,
)


def test_discover_problem_files_returns_only_valid_csv_files(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    valid_path = data_root / "train.csv"
    invalid_path = data_root / "notes.csv"

    valid_path.write_text("id,prompt,answer\n0001,Simple prompt,42\n", encoding="utf-8")
    invalid_path.write_text("id,answer\n0002,unused\n", encoding="utf-8")

    discovered_paths = discover_problem_files(data_root)

    assert discovered_paths == [valid_path]
    loaded = load_problem_frame(valid_path)
    assert loaded.loc[0, "id"] == "0001"


def test_load_problem_frame_supports_jsonl_problem_file(tmp_path: Path) -> None:
    problem_path = tmp_path / "current_val.jsonl"
    rows = [
        {
            "id": "0001",
            "prompt": "In Alice's Wonderland, numbers are secretly converted into a different numeral system.",
            "answer": "XXXVIII",
        },
        {
            "id": "0002",
            "prompt": "In Alice's Wonderland, a secret unit conversion is applied to measurements.",
            "answer": "16.65",
        },
    ]
    problem_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    loaded = load_problem_frame(problem_path)

    assert loaded["id"].tolist() == ["0001", "0002"]
    assert loaded["answer"].tolist() == ["XXXVIII", "16.65"]
    assert loaded["puzzle_type"].tolist() == ["numeral_system", "unit_conversion"]


def test_load_problem_frame_sets_equation_transformation_subtype(tmp_path: Path) -> None:
    problem_path = tmp_path / "equation_transformation.jsonl"
    rows = [
        {
            "id": "0001",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                "93'85 = 178\n"
                "72&34 = 2447\n"
                "17-77 = 9\n"
                "41'71 = 112\n"
                "Now, determine the result for: 26+35\n"
            ),
            "answer": "61",
        },
        {
            "id": "0002",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                "93'85 = 178\n"
                "72&34 = 2447\n"
                "17-77 = 9\n"
                "41'71 = 112\n"
                "Now, determine the result for: 26'35\n"
            ),
            "answer": "61",
        },
        {
            "id": "0003",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                '%|*"| = %|"|\n'
                r"\(*[^ = \([^" "\n"
                "(%+[@ = (%[@\n"
                "|[*([ = |([[\n"
                "[^-[( = -^\n"
                r"Now, determine the result for: \(#[@" "\n"
            ),
            "answer": r"\([#",
        },
        {
            "id": "0004",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                '%|*"| = %|"|\n'
                r"\(*[^ = \([^" "\n"
                "(%+[@ = (%[@\n"
                "|[*([ = |([[\n"
                "[^-[( = -^\n"
                r"Now, determine the result for: \(*[#" "\n"
            ),
            "answer": r"\([#",
        },
    ]
    problem_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    loaded = load_problem_frame(problem_path)

    assert loaded["puzzle_type"].tolist() == [
        "equation_transformation",
        "equation_transformation",
        "equation_transformation",
        "equation_transformation",
    ]
    assert loaded["puzzle_subtype"].tolist() == [
        "numeric_guess",
        "numeric_deduce",
        "pure_symbol_guess",
        "pure_symbol_deduce",
    ]


def test_load_result_frame_normalizes_csv_columns_and_derives_solver_name(tmp_path: Path) -> None:
    result_path = tmp_path / "rule_solver.csv"
    result_path.write_text(
        "id,prediction,is_correct,raw_output\n0001,42,true,answer is 42\n0002,17,false,answer is 17\n",
        encoding="utf-8",
    )

    result_frame = load_result_frame(result_path)

    assert result_frame["id"].tolist() == ["0001", "0002"]
    assert result_frame["solver"].tolist() == ["rule_solver", "rule_solver"]
    assert result_frame["prediction"].tolist() == ["42", "17"]
    assert result_frame["is_correct"].tolist() == [True, False]
    assert result_frame["raw_output"].tolist() == ["answer is 42", "answer is 17"]


def test_load_result_frame_supports_jsonl_prediction_aliases(tmp_path: Path) -> None:
    result_path = tmp_path / "llm_eval.jsonl"
    rows = [
        {
            "id": "0001",
            "solver": "ft_llm",
            "extracted_answer": "42",
            "response": "The answer is \\boxed{42}.",
        },
        {
            "id": "0002",
            "solver": "ft_llm",
            "extracted_answer": "18",
            "response": "The answer is \\boxed{18}.",
        },
    ]
    result_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    result_frame = load_result_frame(result_path)

    assert result_frame["solver"].tolist() == ["ft_llm", "ft_llm"]
    assert result_frame["prediction"].tolist() == ["42", "18"]
    assert result_frame["raw_output"].tolist() == [
        "The answer is \\boxed{42}.",
        "The answer is \\boxed{18}.",
    ]


def test_discover_result_files_returns_supported_formats(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    valid_csv = outputs_root / "solver_a.csv"
    valid_jsonl = outputs_root / "solver_b.jsonl"
    ignored_txt = outputs_root / "notes.txt"

    valid_csv.write_text("id,prediction\n0001,42\n", encoding="utf-8")
    valid_jsonl.write_text(json.dumps({"id": "0001", "prediction": "42"}) + "\n", encoding="utf-8")
    ignored_txt.write_text("ignore", encoding="utf-8")

    discovered_paths = discover_result_files([outputs_root])

    assert discovered_paths == [valid_csv, valid_jsonl]


def test_discover_result_files_prefers_results_jsonl_and_ignores_summary_and_metadata(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "001_eval"
    experiment_root.mkdir(parents=True)
    results_path = experiment_root / "results.jsonl"
    summary_path = experiment_root / "summary.csv"
    metadata_path = experiment_root / "metadata.json"
    standalone_path = outputs_root / "standalone.jsonl"

    results_path.write_text(json.dumps({"id": "0001", "prediction": "42"}) + "\n", encoding="utf-8")
    summary_path.write_text("solver,accuracy\nsolver_a,1.0\n", encoding="utf-8")
    metadata_path.write_text(json.dumps({"solver": "solver_a"}) + "\n", encoding="utf-8")
    standalone_path.write_text(json.dumps({"id": "0001", "prediction": "42"}) + "\n", encoding="utf-8")

    discovered_paths = discover_result_files([outputs_root])

    assert discovered_paths == [results_path, standalone_path]


def test_discover_result_directories_returns_run_directories(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    eval_root = outputs_root / "eval"
    experiment_a = eval_root / "001_eval"
    experiment_b = eval_root / "002_compare"
    experiment_a.mkdir(parents=True)
    experiment_b.mkdir(parents=True)

    (experiment_a / "results.jsonl").write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42"}) + "\n",
        encoding="utf-8",
    )
    (experiment_a / "summary.csv").write_text("solver,accuracy\nsolver_a,1.0\n", encoding="utf-8")
    (experiment_a / "metadata.json").write_text(json.dumps({"solver_name": "solver_a"}) + "\n", encoding="utf-8")
    (experiment_b / "results.jsonl").write_text(
        json.dumps({"id": "0001", "solver": "solver_b", "prediction": "41"}) + "\n",
        encoding="utf-8",
    )

    discovered_directories = discover_result_directories([outputs_root])

    assert discovered_directories == [experiment_a, experiment_b]


def test_discover_result_directories_promotes_experiment_root_over_nested_eval_leaf(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "002_unsloth_from_001"
    bit_root = experiment_root / "eval" / "bit_manipulation"
    numeral_root = experiment_root / "eval" / "numeral_system"
    bit_root.mkdir(parents=True)
    numeral_root.mkdir(parents=True)

    (bit_root / "results.jsonl").write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42"}) + "\n",
        encoding="utf-8",
    )
    (numeral_root / "results.jsonl").write_text(
        json.dumps({"id": "0002", "solver": "solver_a", "prediction": "LI"}) + "\n",
        encoding="utf-8",
    )

    discovered_directories = discover_result_directories([outputs_root])

    assert discovered_directories == [experiment_root]


def test_discover_result_directories_ignores_tracking_artifacts_with_identifier_fields(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "001_eval"
    eval_root = experiment_root / "eval"
    wandb_root = experiment_root / "wandb" / "run-abc" / "files"
    eval_root.mkdir(parents=True)
    wandb_root.mkdir(parents=True)

    (eval_root / "results.jsonl").write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42"}) + "\n",
        encoding="utf-8",
    )
    (wandb_root / "wandb-metadata.json").write_text(
        json.dumps({"id": "run-1", "project": "viewer"}),
        encoding="utf-8",
    )

    discovered_directories = discover_result_directories([outputs_root])

    assert discovered_directories == [experiment_root]


def test_discover_result_directories_includes_sft_run_with_only_run_metadata(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "020_running_only"
    experiment_root.mkdir(parents=True)
    (experiment_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": ["/tmp/train.jsonl"],
                "train_dataset_names": ["text_cipher"],
                "source_files": [],
                "source_dataset_names": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    discovered_directories = discover_result_directories([outputs_root])

    assert discovered_directories == [experiment_root]


def test_resolve_result_file_uses_results_jsonl_within_run_directory(tmp_path: Path) -> None:
    experiment_root = tmp_path / "outputs" / "eval" / "001_eval"
    experiment_root.mkdir(parents=True)
    results_path = experiment_root / "results.jsonl"
    results_path.write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42"}) + "\n",
        encoding="utf-8",
    )
    (experiment_root / "summary.csv").write_text("solver,accuracy\nsolver_a,1.0\n", encoding="utf-8")

    resolved_path = resolve_result_file(experiment_root)

    assert resolved_path == results_path


def test_resolve_result_files_collects_nested_eval_results_from_experiment_root(tmp_path: Path) -> None:
    experiment_root = tmp_path / "outputs" / "sft" / "002_unsloth_from_001"
    bit_root = experiment_root / "eval" / "bit_manipulation"
    numeral_root = experiment_root / "eval" / "numeral_system"
    bit_root.mkdir(parents=True)
    numeral_root.mkdir(parents=True)
    bit_results = bit_root / "results.jsonl"
    numeral_results = numeral_root / "results.jsonl"
    bit_results.write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42"}) + "\n",
        encoding="utf-8",
    )
    numeral_results.write_text(
        json.dumps({"id": "0002", "solver": "solver_a", "prediction": "LI"}) + "\n",
        encoding="utf-8",
    )

    resolved_paths = resolve_result_files(experiment_root)

    assert resolved_paths == [bit_results, numeral_results]


def test_resolve_problem_files_from_results_uses_metadata_problem_file(tmp_path: Path) -> None:
    experiment_root = tmp_path / "outputs" / "sft" / "003_answer_only_text_cipher_from_002" / "eval"
    experiment_root.mkdir(parents=True)
    result_path = experiment_root / "results.jsonl"
    problem_path = tmp_path / "outputs" / "sft" / "003_answer_only_text_cipher_from_002" / "eval_inputs" / "current_val" / "text_cipher.jsonl"
    problem_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "answer"}) + "\n",
        encoding="utf-8",
    )
    problem_path.write_text(json.dumps({"id": "0001", "prompt": "cipher prompt", "answer": "answer"}) + "\n", encoding="utf-8")
    (experiment_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(problem_path), "num_problems": 1}) + "\n",
        encoding="utf-8",
    )

    resolved_problem_paths = resolve_problem_files_from_results([result_path])

    assert resolved_problem_paths == [problem_path]


def test_resolve_result_files_excludes_eval_input_problem_jsonl(tmp_path: Path) -> None:
    experiment_root = tmp_path / "outputs" / "sft" / "003_answer_only_text_cipher_from_002"
    eval_root = experiment_root / "eval"
    eval_input_root = experiment_root / "eval_inputs" / "current_val"
    eval_root.mkdir(parents=True)
    eval_input_root.mkdir(parents=True)
    results_path = eval_root / "results.jsonl"
    eval_problem_path = eval_input_root / "text_cipher.jsonl"
    results_path.write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "answer", "is_correct": True}) + "\n",
        encoding="utf-8",
    )
    eval_problem_path.write_text(
        json.dumps({"id": "0001", "prompt": "cipher prompt", "answer": "answer"}) + "\n",
        encoding="utf-8",
    )

    resolved_paths = resolve_result_files(experiment_root)

    assert resolved_paths == [results_path]


def test_paginate_frame_returns_requested_page_slice_and_bounds() -> None:
    frame = pd.DataFrame({"id": [f"{index:04d}" for index in range(45)]})

    page_frame, page_state = paginate_frame(frame, page=3, page_size=20)

    assert page_frame["id"].tolist() == ["0040", "0041", "0042", "0043", "0044"]
    assert page_state == {
        "page": 3,
        "page_count": 3,
        "page_size": 20,
        "total_count": 45,
        "start_index": 41,
        "end_index": 45,
    }

    bounded_frame, bounded_state = paginate_frame(frame, page=99, page_size=20)

    assert bounded_frame["id"].tolist() == ["0040", "0041", "0042", "0043", "0044"]
    assert bounded_state["page"] == 3


def test_load_sft_corpus_frame_reads_train_files_in_metadata_order(tmp_path: Path) -> None:
    run_root = tmp_path / "outputs" / "sft" / "020_demo"
    run_root.mkdir(parents=True)
    train_root = tmp_path / "data" / "generated" / "020_demo" / "train"
    train_root.mkdir(parents=True)
    text_cipher_path = train_root / "text_cipher.jsonl"
    numeral_path = train_root / "numeral_system.jsonl"

    _write_jsonl(
        text_cipher_path,
        [
            {
                "sample_id": "train_001c63cb",
                "problem_type": "text_cipher",
                "messages": [
                    {"role": "user", "content": "cipher prompt"},
                    {
                        "role": "assistant",
                        "reasoning_content": "cipher reasoning",
                        "content": "\\boxed{wizard creates secret}",
                    },
                ],
                "metadata": {"source_id": "001c63cb", "template": "structured_reasoning_en_v1"},
            }
        ],
    )
    _write_jsonl(
        numeral_path,
        [
            {
                "sample_id": "train_001b24c4",
                "problem_type": "numeral_system",
                "messages": [
                    {"role": "user", "content": "numeral prompt"},
                    {
                        "role": "assistant",
                        "reasoning_content": "numeral reasoning",
                        "content": "\\boxed{XLII}",
                    },
                ],
                "metadata": {"source_id": "001b24c4", "template": "simple_reasoning_en_v1"},
            }
        ],
    )
    (run_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": [str(text_cipher_path), str(numeral_path)],
                "train_dataset_names": ["text_cipher", "numeral_system"],
                "source_files": [],
                "source_dataset_names": [],
            }
        ),
        encoding="utf-8",
    )

    corpus_frame = load_sft_corpus_frame(run_root)

    assert corpus_frame["dataset_name"].tolist() == ["text_cipher", "numeral_system"]
    assert corpus_frame["corpus_index"].tolist() == [0, 1]
    assert corpus_frame["source_id"].tolist() == ["001c63cb", "001b24c4"]
    assert corpus_frame["template"].tolist() == ["structured_reasoning_en_v1", "simple_reasoning_en_v1"]
    assert corpus_frame["assistant_reasoning"].tolist() == ["cipher reasoning", "numeral reasoning"]
    assert corpus_frame["assistant_answer"].tolist() == ["\\boxed{wizard creates secret}", "\\boxed{XLII}"]
    assert corpus_frame["answer"].tolist() == ["wizard creates secret", "XLII"]


def test_load_sft_corpus_frame_sets_equation_transformation_subtype(tmp_path: Path) -> None:
    run_root = tmp_path / "outputs" / "sft" / "022_demo"
    run_root.mkdir(parents=True)
    train_root = tmp_path / "data" / "generated" / "022_demo" / "train"
    train_root.mkdir(parents=True)
    equation_path = train_root / "equation_transformation.jsonl"

    _write_jsonl(
        equation_path,
        [
            {
                "sample_id": "train_0001",
                "problem_type": "equation_transformation",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                            "93'85 = 178\n"
                            "72&34 = 2447\n"
                            "17-77 = 9\n"
                            "41'71 = 112\n"
                            "Now, determine the result for: 26+35\n"
                        ),
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "numeric reasoning",
                        "content": "\\boxed{61}",
                    },
                ],
                "metadata": {"source_id": "0001", "template": "structured_reasoning_en_v1"},
            },
            {
                "sample_id": "train_0002",
                "problem_type": "equation_transformation",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                            "93'85 = 178\n"
                            "72&34 = 2447\n"
                            "17-77 = 9\n"
                            "41'71 = 112\n"
                            "Now, determine the result for: 26'35\n"
                        ),
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "numeric reasoning reuse",
                        "content": "\\boxed{61}",
                    },
                ],
                "metadata": {"source_id": "0002", "template": "structured_reasoning_en_v1"},
            },
            {
                "sample_id": "train_0003",
                "problem_type": "equation_transformation",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                            '%|*"| = %|"|\n'
                            r"\(*[^ = \([^" "\n"
                            "(%+[@ = (%[@\n"
                            "|[*([ = |([[\n"
                            "[^-[( = -^\n"
                            r"Now, determine the result for: \(#[@" "\n"
                        ),
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "symbol guess reasoning",
                        "content": r"\boxed{\([#}",
                    },
                ],
                "metadata": {"source_id": "0003", "template": "structured_reasoning_en_v1"},
            },
            {
                "sample_id": "train_0004",
                "problem_type": "equation_transformation",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                            '%|*"| = %|"|\n'
                            r"\(*[^ = \([^" "\n"
                            "(%+[@ = (%[@\n"
                            "|[*([ = |([[\n"
                            "[^-[( = -^\n"
                            r"Now, determine the result for: \(*[#" "\n"
                        ),
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "symbol deduce reasoning",
                        "content": r"\boxed{\([#}",
                    },
                ],
                "metadata": {"source_id": "0004", "template": "structured_reasoning_en_v1"},
            },
        ],
    )
    (run_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": [str(equation_path)],
                "train_dataset_names": ["equation_transformation"],
                "source_files": [],
                "source_dataset_names": [],
            }
        ),
        encoding="utf-8",
    )

    corpus_frame = load_sft_corpus_frame(run_root)

    assert corpus_frame["problem_type"].tolist() == [
        "equation_transformation",
        "equation_transformation",
        "equation_transformation",
        "equation_transformation",
    ]
    assert corpus_frame["problem_subtype"].tolist() == [
        "numeric_guess",
        "numeric_deduce",
        "pure_symbol_guess",
        "pure_symbol_deduce",
    ]


def test_load_sft_corpus_frame_uses_source_files_when_present(tmp_path: Path) -> None:
    run_root = tmp_path / "outputs" / "sft" / "021_demo"
    run_root.mkdir(parents=True)
    split_root = tmp_path / "data" / "split" / "021_demo" / "train"
    source_root = tmp_path / "data" / "generated" / "021_demo"
    split_root.mkdir(parents=True)
    source_root.mkdir(parents=True)
    selection_path = split_root / "bit_manipulation.jsonl"
    source_path = source_root / "bit_manipulation.jsonl"

    _write_jsonl(
        selection_path,
        [
            {
                "id": "bit_train_0",
                "prompt": "raw prompt",
                "answer": "0",
            }
        ],
    )
    _write_jsonl(
        source_path,
        [
            {
                "source_id": "bit_train_0",
                "problem_type": "bit_manipulation",
                "messages": [
                    {
                        "role": "user",
                        "content": "In Alice's Wonderland a secret bit manipulation rule transforms 8-bit binary numbers.",
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "choose the reflected pattern",
                        "content": "\\boxed{0}",
                    },
                ],
                "metadata": {"source_id": "bit_train_0", "template": "nemotron_reasoning_en_v1"},
            }
        ],
    )
    (run_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": [str(selection_path)],
                "train_dataset_names": ["bit_manipulation"],
                "source_files": [str(source_path)],
                "source_dataset_names": ["bit_manipulation"],
            }
        ),
        encoding="utf-8",
    )

    corpus_frame = load_sft_corpus_frame(run_root)

    assert corpus_frame["prompt"].tolist() == [
        "In Alice's Wonderland a secret bit manipulation rule transforms 8-bit binary numbers."
    ]
    assert corpus_frame["assistant_reasoning"].tolist() == ["choose the reflected pattern"]
    assert corpus_frame["template"].tolist() == ["nemotron_reasoning_en_v1"]
    assert corpus_frame["answer"].tolist() == ["0"]


def test_build_solver_summary_and_problem_status_frame() -> None:
    problem_frame = pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": "In Alice's Wonderland, numbers are secretly converted into a different numeral system.",
                "answer": "42",
            },
            {
                "id": "0002",
                "prompt": "In Alice's Wonderland, a secret unit conversion is applied to measurements.",
                "answer": "17.50",
            },
        ]
    )
    result_frame = pd.DataFrame(
        [
            {
                "id": "0001",
                "solver": "rule_solver",
                "prediction": "42",
                "raw_output": "42",
            },
            {
                "id": "0002",
                "solver": "rule_solver",
                "prediction": "17.49",
                "raw_output": "17.49",
            },
            {
                "id": "0002",
                "solver": "ft_llm",
                "prediction": "17.50",
                "raw_output": "\\boxed{17.50}",
            },
        ]
    )

    summary_frame = build_solver_summary(problem_frame, result_frame)
    status_frame = build_problem_status_frame(problem_frame, result_frame)

    summary_rows = summary_frame.set_index("solver").to_dict(orient="index")
    assert summary_rows["rule_solver"]["num_predictions"] == 2
    assert summary_rows["rule_solver"]["num_correct"] == 1
    assert summary_rows["rule_solver"]["coverage"] == 1.0
    assert summary_rows["rule_solver"]["accuracy"] == 0.5
    assert summary_rows["ft_llm"]["num_predictions"] == 1
    assert summary_rows["ft_llm"]["num_correct"] == 1
    assert summary_rows["ft_llm"]["coverage"] == 0.5
    assert summary_rows["ft_llm"]["accuracy"] == 0.5

    status_rows = status_frame.set_index("id").to_dict(orient="index")
    assert status_rows["0001"]["puzzle_type"] == "numeral_system"
    assert status_rows["0001"]["rule_solver"] == "correct"
    assert status_rows["0001"]["ft_llm"] == "missing"
    assert status_rows["0001"]["solved_by_any"] is True
    assert status_rows["0002"]["rule_solver"] == "incorrect"
    assert status_rows["0002"]["ft_llm"] == "correct"
    assert status_rows["0002"]["num_solvers_correct"] == 1


def test_build_problem_status_frame_treats_not_applicable_solver_separately() -> None:
    problem_frame = pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": "In Alice's Wonderland, numbers are secretly converted into a different numeral system.",
                "answer": "42",
            },
        ]
    )
    result_frame = pd.DataFrame(
        [
            {
                "id": "0001",
                "solver": "rule_dispatch",
                "prediction": "42",
                "is_applicable": True,
            },
            {
                "id": "0001",
                "solver": "rule_numeral_system",
                "prediction": "42",
                "is_applicable": True,
            },
            {
                "id": "0001",
                "solver": "rule_bit_manipulation",
                "prediction": pd.NA,
                "is_applicable": False,
            },
        ]
    )

    status_frame = build_problem_status_frame(problem_frame, result_frame)
    status_row = status_frame.iloc[0].to_dict()

    assert status_row["rule_dispatch"] == "correct"
    assert status_row["rule_numeral_system"] == "correct"
    assert status_row["rule_bit_manipulation"] == "not_applicable"
    assert status_row["num_solvers_correct"] == 2
    assert status_row["num_applicable_solvers"] == 2


def test_build_baseline_compare_summary_and_problem_frame() -> None:
    problem_frame = pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": "In Alice's Wonderland, numbers are secretly converted into a different numeral system.",
                "answer": "42",
            },
            {
                "id": "0002",
                "prompt": "In Alice's Wonderland, a secret unit conversion is applied to measurements.",
                "answer": "17.50",
            },
            {
                "id": "0003",
                "prompt": "In Alice's Wonderland, secret encryption rules are used on text.",
                "answer": "cat imagines book",
            },
            {
                "id": "0004",
                "prompt": "In Alice's Wonderland, a secret gravity rule transforms falling objects.",
                "answer": "42",
            },
        ]
    )
    baseline_raw = pd.DataFrame(
        [
            {"id": "0001", "solver": "baseline", "prediction": "42", "raw_output": "\\boxed{42}"},
            {"id": "0002", "solver": "baseline", "prediction": "17.49", "raw_output": "\\boxed{17.49}"},
            {"id": "0003", "solver": "baseline", "prediction": "cat imagines book", "raw_output": "\\boxed{cat imagines book}"},
            {"id": "0004", "solver": "baseline", "prediction": "41", "raw_output": "\\boxed{41}"},
        ]
    )
    target_raw = pd.DataFrame(
        [
            {"id": "0001", "solver": "target", "prediction": "41", "raw_output": "\\boxed{41}"},
            {"id": "0002", "solver": "target", "prediction": "17.50", "raw_output": "\\boxed{17.50}"},
            {"id": "0003", "solver": "target", "prediction": "cat imagines book", "raw_output": "\\boxed{cat imagines book}"},
            {"id": "0004", "solver": "target", "prediction": "40", "raw_output": "\\boxed{40}"},
        ]
    )

    collapsed_baseline = collapse_result_frame_to_experiment(problem_frame, baseline_raw, "001_baseline")
    collapsed_target = collapse_result_frame_to_experiment(problem_frame, target_raw, "002_target")
    status_frame = build_problem_status_frame(
        problem_frame,
        pd.concat([collapsed_baseline, collapsed_target], ignore_index=True),
    )

    compare_summary = build_baseline_compare_summary(status_frame, "001_baseline", ["002_target"])
    compare_frame = build_baseline_compare_problem_frame(status_frame, "001_baseline", "002_target")

    summary_row = compare_summary.iloc[0].to_dict()
    assert summary_row["solver"] == "002_target"
    assert summary_row["num_both_correct"] == 1
    assert summary_row["num_baseline_only_correct"] == 1
    assert summary_row["num_target_only_correct"] == 1
    assert summary_row["num_both_wrong"] == 1
    assert summary_row["accuracy"] == 0.5
    assert summary_row["delta"] == -0.0

    compare_rows = compare_frame.set_index("id").to_dict(orient="index")
    assert compare_rows["0001"]["compare_status"] == "baseline_only_correct"
    assert compare_rows["0002"]["compare_status"] == "target_only_correct"
    assert compare_rows["0003"]["compare_status"] == "both_correct"
    assert compare_rows["0004"]["compare_status"] == "both_wrong"


def test_build_baseline_compare_problem_frame_keeps_missing_target_ids_as_wrong() -> None:
    problem_frame = pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": "In Alice's Wonderland, numbers are secretly converted into a different numeral system.",
                "answer": "42",
            },
            {
                "id": "0002",
                "prompt": "In Alice's Wonderland, a secret unit conversion is applied to measurements.",
                "answer": "17.50",
            },
            {
                "id": "0003",
                "prompt": "In Alice's Wonderland, secret encryption rules are used on text.",
                "answer": "cat imagines book",
            },
        ]
    )
    baseline_raw = pd.DataFrame(
        [
            {"id": "0001", "solver": "baseline", "prediction": "42"},
            {"id": "0002", "solver": "baseline", "prediction": "17.49"},
            {"id": "0003", "solver": "baseline", "prediction": "cat imagines book"},
        ]
    )
    target_raw = pd.DataFrame(
        [
            {"id": "0001", "solver": "target", "prediction": "41"},
            {"id": "0002", "solver": "target", "prediction": "17.50"},
        ]
    )

    status_frame = build_problem_status_frame(
        problem_frame,
        pd.concat(
            [
                collapse_result_frame_to_experiment(problem_frame, baseline_raw, "001_baseline"),
                collapse_result_frame_to_experiment(problem_frame, target_raw, "002_target"),
            ],
            ignore_index=True,
        ),
    )

    compare_frame = build_baseline_compare_problem_frame(status_frame, "001_baseline", "002_target")
    compare_summary = build_baseline_compare_summary(status_frame, "001_baseline", ["002_target"])

    assert compare_frame["id"].tolist() == ["0001", "0002", "0003"]
    summary_row = compare_summary.iloc[0].to_dict()
    assert summary_row["num_both_correct"] == 0
    assert summary_row["num_baseline_only_correct"] == 2
    assert summary_row["num_target_only_correct"] == 1
    assert summary_row["num_both_wrong"] == 0
    assert summary_row["accuracy"] == 1 / 3
    assert summary_row["delta"] == -1 / 3


def test_discover_result_directories_reuses_cached_file_classification(
    tmp_path: Path,
    monkeypatch,
) -> None:
    outputs_root = tmp_path / "outputs"
    eval_root = outputs_root / "eval"
    eval_root.mkdir(parents=True)
    run_root = eval_root / "001_solver_a"
    run_root.mkdir()
    (run_root / "results.jsonl").write_text(json.dumps({"id": "0001", "prediction": "42"}) + "\n", encoding="utf-8")

    call_count = 0
    original = discover_result_directories.__globals__["_is_discoverable_result_file"]

    def counted(path: Path) -> bool:
        nonlocal call_count
        call_count += 1
        return original(path)

    monkeypatch.setitem(discover_result_directories.__globals__, "_is_discoverable_result_file", counted)

    first = discover_result_directories([outputs_root])
    second = discover_result_directories([outputs_root])

    assert first == [run_root]
    assert second == [run_root]
    assert call_count == 1


def test_load_result_frame_cache_invalidates_when_file_changes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    result_path = tmp_path / "results.jsonl"
    result_path.write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42"}) + "\n",
        encoding="utf-8",
    )

    call_count = 0
    original = load_result_frame.__globals__["_read_result_frame"]

    def counted(path: Path) -> pd.DataFrame:
        nonlocal call_count
        call_count += 1
        return original(path)

    monkeypatch.setitem(load_result_frame.__globals__, "_read_result_frame", counted)

    first = load_result_frame(result_path)
    second = load_result_frame(result_path)

    time.sleep(0.01)
    result_path.write_text(
        json.dumps({"id": "0001", "solver": "solver_a", "prediction": "41"}) + "\n",
        encoding="utf-8",
    )
    third = load_result_frame(result_path)

    assert first["prediction"].tolist() == ["42"]
    assert second["prediction"].tolist() == ["42"]
    assert third["prediction"].tolist() == ["41"]
    assert call_count == 2


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
