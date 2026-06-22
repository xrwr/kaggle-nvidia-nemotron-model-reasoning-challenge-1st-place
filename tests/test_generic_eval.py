from __future__ import annotations

import json
import runpy
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

import nvidia_nemotron_model_reasoning_challenge.eval.generic as generic_eval
from nvidia_nemotron_model_reasoning_challenge.eval.generic import (
    FIXED_EVAL_BATCH_SIZE,
    BackendResponse,
    PromptTemplateConfig,
    SolverBackendConfig,
    SolverLogTemplateConfig,
    VllmBackendConfig,
    apply_vllm_chat_template,
    evaluate_solver_backend,
    evaluate_vllm_backend,
    evaluate_with_runner,
    render_prompt_template,
    write_configured_evaluation,
)
from nvidia_nemotron_model_reasoning_challenge.eval.runtime import (
    ResolvedEvalTarget,
    apply_eval_target_defaults_to_backend,
    resolve_dataset_output_dir,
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
BIT_PROMPT_SEARCH_ORDER = _TEST_SOLVER_CONTEXT["BIT_PROMPT_SEARCH_ORDER"]
EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT = _TEST_SOLVER_CONTEXT[
    "EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT"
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
EQUATION_TRANSFORMATION_PURE_PROMPT = _TEST_SOLVER_CONTEXT["EQUATION_TRANSFORMATION_PURE_PROMPT"]
TEXT_CIPHER_BACKTRACKING_PROMPT = _TEST_SOLVER_CONTEXT["TEXT_CIPHER_BACKTRACKING_PROMPT"]
NUMERIC24_MODE_LOCK_PROMPT = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
30?45 = 75
57?67 = 124
40?37 = 77
Now, determine the result for: 73@82
"""


def test_evaluate_with_runner_formats_prompt_and_extracts_prediction() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"},
            {"id": "0002", "prompt": UNIT_PROMPT, "answer": "16.65"},
        ]
    )
    formatted_prompts: list[str] = []

    def run_stub(prompts: list[str]) -> list[BackendResponse]:
        formatted_prompts.extend(prompts)
        return [
            BackendResponse(raw_output=r"途中計算のあと \boxed{XXXVIII}"),
            BackendResponse(raw_output="The final answer is: 16.65"),
        ]

    result = evaluate_with_runner(
        problem_frame,
        solver_name="stub_llm",
        prompt_template=PromptTemplateConfig(template="{{ prompt }}\n\nWrite the final answer in \\boxed{...}."),
        run_batch=run_stub,
    )

    assert formatted_prompts[0].endswith("Write the final answer in \\boxed{...}.")
    assert formatted_prompts[1].endswith("Write the final answer in \\boxed{...}.")
    assert result.results["prediction"].tolist() == ["XXXVIII", "16.65"]
    assert result.results["raw_output"].tolist() == [
        r"途中計算のあと \boxed{XXXVIII}",
        "The final answer is: 16.65",
    ]
    assert result.summary["solver"].tolist() == ["stub_llm"]
    assert result.summary.iloc[0]["num_correct"] == 2


def test_evaluate_with_runner_can_record_preprocessed_prompts() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": "Question: 40 + 2", "answer": "42"},
        ]
    )

    def run_stub(prompts: list[str]) -> list[BackendResponse]:
        assert prompts == ["<chat>Question: 40 + 2</chat><think>"]
        return [BackendResponse(raw_output=r"\boxed{42}")]

    result = evaluate_with_runner(
        problem_frame,
        solver_name="chat_stub",
        prompt_template=PromptTemplateConfig(),
        run_batch=run_stub,
        prepare_prompts=lambda prompts: [f"<chat>{prompt}</chat><think>" for prompt in prompts],
    )

    assert result.results["formatted_prompt"].tolist() == ["<chat>Question: 40 + 2</chat><think>"]


def test_render_prompt_template_uses_jinja2_variables() -> None:
    config = PromptTemplateConfig(
        template="{{ prompt }}{% if add_boxed_instruction %}\n\nWrite the final answer in \\boxed{...}.{% endif %}",
        variables={"add_boxed_instruction": True},
    )

    rendered = render_prompt_template("Question: 40 + 2", config)

    assert rendered == "Question: 40 + 2\n\nWrite the final answer in \\boxed{...}."


def test_apply_vllm_chat_template_wraps_user_message_with_thinking_prefill() -> None:
    class FakeTokenizer:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            enable_thinking: bool,
        ) -> str:
            self.calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>"

    tokenizer = FakeTokenizer()

    prompts = apply_vllm_chat_template(
        ["Question: 40 + 2"],
        tokenizer=tokenizer,
        add_generation_prompt=True,
        enable_thinking=True,
    )

    assert prompts == ["<|im_start|>user\nQuestion: 40 + 2<|im_end|>\n<|im_start|>assistant\n<think>"]
    assert tokenizer.calls == [
        {
            "messages": [{"role": "user", "content": "Question: 40 + 2"}],
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": True,
        }
    ]


def test_hydra_can_instantiate_eval_component_configs() -> None:
    config_dir = str((Path.cwd() / "configs" / "eval").resolve())

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config")

    prompt = instantiate(cfg.prompt)
    log = instantiate(cfg.log)
    backend = instantiate(cfg.backend)

    assert isinstance(prompt, PromptTemplateConfig)
    assert isinstance(log, SolverLogTemplateConfig)
    assert isinstance(backend, VllmBackendConfig)
    assert isinstance(prompt.variables, dict)
    assert log.template_path is None
    assert log.puzzle_type_template_paths["text_cipher"].endswith(
        "configs/eval/log_templates/solver_trace/text_cipher.j2"
    )
    assert backend.apply_chat_template is True
    assert backend.chat_template_enable_thinking is True
    assert backend.enable_prefix_caching is True
    assert backend.enable_chunked_prefill is True
    assert backend.dtype == "auto"
    assert backend.temperature == 0.0
    assert backend.max_tokens == 7680
    assert backend.max_num_seqs == 64
    assert backend.max_model_len == 8192
    assert len(cfg.data.datasets) == 1
    assert cfg.data.datasets[0].name == "train"
    assert cfg.data.datasets[0].problem_file == "data/nvidia-nemotron-model-reasoning-challenge/train.csv"


def test_eval_hydra_can_override_numeric24_priority_profile() -> None:
    config_dir = str((Path.cwd() / "configs" / "eval").resolve())

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        default_cfg = compose(config_name="config", overrides=["experiment=001_rule_solver"])
        hillclimb_cfg = compose(
            config_name="config",
            overrides=[
                "experiment=001_rule_solver",
                "numeric24_priority_profile=hillclimb_train_v001",
            ],
        )

    default_backend = instantiate(default_cfg.backend)
    hillclimb_backend = instantiate(hillclimb_cfg.backend)

    assert isinstance(default_backend, SolverBackendConfig)
    assert isinstance(hillclimb_backend, SolverBackendConfig)
    assert default_backend.numeric24_priority_profile == "default"
    assert hillclimb_backend.numeric24_priority_profile == "hillclimb_train_v001"


def test_eval_hydra_outputs_are_written_under_experiment_dir() -> None:
    config_dir = str((Path.cwd() / "configs" / "eval").resolve())

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=["experiment=003_nemotron"],
            return_hydra_config=True,
        )

    assert cfg.hydra.run.dir == "outputs/eval/003_nemotron"
    assert cfg.hydra.output_subdir == "hydra"
    assert cfg.hydra.job.chdir is False


def test_eval_hydra_outputs_are_written_under_attached_target_dir() -> None:
    config_dir = str((Path.cwd() / "configs" / "eval").resolve())

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=["target=attached", "target.task=sft", "target.experiment=001_baseline"],
            return_hydra_config=True,
        )

    assert cfg.hydra.run.dir == "outputs/sft/001_baseline/eval"
    assert cfg.hydra.output_subdir == "hydra"
    assert cfg.hydra.job.chdir is False


def test_competition_model_defaults_to_non_base_bf16_variant() -> None:
    eval_default_model_config = OmegaConf.load("configs/eval/model/nemotron_30b.yaml")
    eval_base_model_config = OmegaConf.load("configs/eval/model/nemotron_30b_base.yaml")
    sft_model_config = OmegaConf.load("configs/sft/model/nemotron_30b.yaml")

    assert eval_default_model_config.model_name_or_path == "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    assert eval_base_model_config.model_name_or_path == "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
    assert sft_model_config.model_name_or_path == "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"


def test_eval_experiment_config_is_global_override_with_name() -> None:
    config_dir = str((Path.cwd() / "configs" / "eval").resolve())

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        default_cfg = compose(config_name="config")
        solver_cfg = compose(
            config_name="config",
            overrides=["experiment=001_rule_solver"],
        )
        legacy_base_cfg = compose(
            config_name="config",
            overrides=["experiment=002_nemotron_base"],
        )
        official_cfg = compose(
            config_name="config",
            overrides=["experiment=003_nemotron"],
        )
        attached_cfg = compose(
            config_name="config",
            overrides=["target=attached", "target.task=sft", "target.experiment=001_baseline"],
        )
        sample_test_cfg = compose(
            config_name="config",
            overrides=["data=sample_test"],
        )
        all_local_cfg = compose(
            config_name="config",
            overrides=["data=all_local"],
        )

    assert "experiment_name" not in default_cfg
    assert "solver_name" not in default_cfg
    assert default_cfg.target.output_dir == "outputs/eval/_default_eval"
    assert default_cfg.target.label == "_default_eval"
    assert default_cfg.target.artifact_dir is None
    assert default_cfg.model.model_name_or_path == "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    assert len(default_cfg.data.datasets) == 1
    assert default_cfg.data.datasets[0].name == "train"
    assert default_cfg.data.datasets[0].problem_file == "data/nvidia-nemotron-model-reasoning-challenge/train.csv"
    assert solver_cfg.experiment_name == "001_rule_solver"
    assert solver_cfg.backend.kind == "solver"
    assert solver_cfg.backend.solver_key == "rule_dispatch_numeric24"
    assert solver_cfg.backend.exhaustive_rule_scan is True
    assert solver_cfg.backend.n_jobs == -1
    assert solver_cfg.log.template_path is None
    assert solver_cfg.log.puzzle_type_template_paths["numeral_system"] == (
        "configs/eval/log_templates/solver_trace/numeral_system.j2"
    )
    assert "solver_name" not in solver_cfg
    assert solver_cfg.model.model_name_or_path == default_cfg.model.model_name_or_path
    assert legacy_base_cfg.experiment_name == "002_nemotron_base"
    assert legacy_base_cfg.backend.kind == "vllm"
    assert legacy_base_cfg.prompt.template == default_cfg.prompt.template
    assert legacy_base_cfg.model.model_name_or_path == "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
    assert official_cfg.experiment_name == "003_nemotron"
    assert official_cfg.backend.kind == "vllm"
    assert official_cfg.prompt.template == default_cfg.prompt.template
    assert official_cfg.model.model_name_or_path == default_cfg.model.model_name_or_path
    assert official_cfg.target.output_dir == "outputs/eval/003_nemotron"
    assert official_cfg.target.label == "003_nemotron"
    assert official_cfg.target.artifact_dir is None
    assert attached_cfg.target.task == "sft"
    assert attached_cfg.target.experiment == "001_baseline"
    assert attached_cfg.target.output_dir == "outputs/sft/001_baseline/eval"
    assert attached_cfg.target.artifact_dir == "outputs/sft/001_baseline"
    assert attached_cfg.target.label == "001_baseline"
    assert len(sample_test_cfg.data.datasets) == 1
    assert sample_test_cfg.data.datasets[0].name == "sample_test"
    assert sample_test_cfg.data.datasets[0].problem_file == "data/nvidia-nemotron-model-reasoning-challenge/test.csv"
    assert [dataset.name for dataset in all_local_cfg.data.datasets] == ["train", "sample_test"]
    assert default_cfg.output_root_dir == "outputs/eval"
    assert default_cfg.resume is True


def test_apply_eval_target_defaults_sets_adapter_path_for_attached_vllm_target() -> None:
    target = ResolvedEvalTarget(
        output_dir=Path("/tmp/outputs/sft/001_baseline/eval"),
        solver_name="001_baseline",
        artifact_dir=Path("/tmp/outputs/sft/001_baseline"),
    )
    backend = VllmBackendConfig(model_name_or_path="dummy/model")

    resolved_backend = apply_eval_target_defaults_to_backend(backend, target)

    assert resolved_backend.adapter_path == "/tmp/outputs/sft/001_baseline"


def test_apply_eval_target_defaults_preserves_explicit_adapter_path() -> None:
    target = ResolvedEvalTarget(
        output_dir=Path("/tmp/outputs/sft/001_baseline/eval"),
        solver_name="001_baseline",
        artifact_dir=Path("/tmp/outputs/sft/001_baseline"),
    )
    backend = VllmBackendConfig(model_name_or_path="dummy/model", adapter_path="/tmp/manual_adapter")

    resolved_backend = apply_eval_target_defaults_to_backend(backend, target)

    assert resolved_backend.adapter_path == "/tmp/manual_adapter"


def test_resolve_dataset_output_dir_places_multiple_datasets_under_named_subdirectories() -> None:
    output_dir = Path("/tmp/outputs/sft/001_baseline/eval")

    single_dataset_dir = resolve_dataset_output_dir(output_dir, dataset_name="train", num_datasets=1)
    multi_dataset_dir = resolve_dataset_output_dir(output_dir, dataset_name="train", num_datasets=2)

    assert single_dataset_dir == output_dir
    assert multi_dataset_dir == output_dir / "train"


def test_submission_compatible_prompt_appends_official_boxed_suffix() -> None:
    prompt = instantiate(OmegaConf.load("configs/eval/prompt/submission_compatible.yaml"))

    rendered = render_prompt_template("Question: 40 + 2", prompt)

    assert rendered.rstrip().endswith(
        "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
    )


def test_evaluate_solver_backend_supports_dispatch_and_named_solver() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"},
            {"id": "0002", "prompt": UNIT_PROMPT, "answer": "16.65"},
            {"id": "0003", "prompt": "This prompt does not match any known puzzle type.", "answer": "UNKNOWN"},
        ]
    )

    dispatch_result = evaluate_solver_backend(
        problem_frame,
        solver_name="rule_dispatch_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(solver_key="rule_dispatch", n_jobs=2),
    )
    roman_only_result = evaluate_solver_backend(
        problem_frame,
        solver_name="roman_only_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(solver_key="numeral_system", n_jobs=1),
    )

    dispatch_rows = dispatch_result.results.set_index("id")
    roman_rows = roman_only_result.results.set_index("id")

    assert dispatch_rows.loc["0001", "prediction"] == "XXXVIII"
    assert dispatch_rows.loc["0002", "prediction"] == "16.634"
    assert dispatch_rows.loc["0003", "prediction"] == "UNRESOLVED"
    assert bool(dispatch_rows.loc["0001", "is_correct"])
    assert bool(dispatch_rows.loc["0002", "is_correct"])
    assert "Reference table (1-100):" in dispatch_rows.loc["0001", "raw_output"]
    assert r"The answer in \boxed{–} is \boxed{XXXVIII}" in dispatch_rows.loc["0001", "raw_output"]
    assert r"Final answer: \boxed{UNRESOLVED}" in dispatch_rows.loc["0003", "raw_output"]

    assert roman_rows.loc["0001", "prediction"] == "XXXVIII"
    assert bool(roman_rows.loc["0001", "is_applicable"])
    assert pd.isna(roman_rows.loc["0002", "prediction"])
    assert not bool(roman_rows.loc["0002", "is_applicable"])
    assert pd.isna(roman_rows.loc["0003", "prediction"])
    assert not bool(roman_rows.loc["0003", "is_applicable"])


def test_evaluate_solver_backend_supports_numeric24_dispatch_alias() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": NUMERIC24_MODE_LOCK_PROMPT, "answer": "@9"},
        ]
    )

    result = evaluate_solver_backend(
        problem_frame,
        solver_name="rule_dispatch_numeric24_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch_numeric24",
            n_jobs=1,
            exhaustive_rule_scan=True,
        ),
    )

    row = result.results.iloc[0]

    assert row["prediction"] == "@9"
    assert row["selected_rule_name"] == "sub"
    assert row["matching_rule_names"][0] == "sub"
    assert "sub" in row["matching_rule_names"]
    assert "sub" in row["correct_matching_rule_names"]
    assert "Attempt 1:" in row["raw_output"]
    assert r"Final answer: \boxed{@9}" in row["raw_output"]


def test_evaluate_solver_backend_supports_dispatch_solver_overrides() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": NUMERIC24_MODE_LOCK_PROMPT, "answer": "@9"},
        ]
    )

    result = evaluate_solver_backend(
        problem_frame,
        solver_name="rule_dispatch_override_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            dispatch_solver_keys={"equation_transformation": "equation_transformation_numeric24"},
            n_jobs=1,
            exhaustive_rule_scan=True,
        ),
    )

    row = result.results.iloc[0]

    assert row["prediction"] == "@9"
    assert row["selected_rule_name"] == "sub"
    assert "sub" in row["matching_rule_names"]
    assert "sub" in row["correct_matching_rule_names"]
    assert "Attempt 1:" in row["raw_output"]
    assert r"Final answer: \boxed{@9}" in row["raw_output"]


def test_evaluate_solver_backend_supports_numeric24_dispatch_alias_for_pure_symbol_prompt() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": EQUATION_TRANSFORMATION_PURE_PROMPT, "answer": r"\([#"},
        ]
    )

    result = evaluate_solver_backend(
        problem_frame,
        solver_name="rule_dispatch_numeric24_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch_numeric24",
            n_jobs=1,
            exhaustive_rule_scan=True,
        ),
    )

    row = result.results.iloc[0]

    assert row["prediction"] == r"\([#"
    assert pd.isna(row["error_message"])
    assert "Attempt 1: Recognize operator '*' as pure-symbol join from the examples." in row["raw_output"]
    assert r"Attempt 2: Apply join directly to \(*[# -> \([#." in row["raw_output"]
    assert r"Final answer: \boxed{\([#}" in row["raw_output"]


def test_evaluate_vllm_backend_uses_injected_generate_function() -> None:
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": "Question: 40 + 2", "answer": "42"},
            {"id": "0002", "prompt": "Question: 6 * 7", "answer": "42"},
        ]
    )
    captured_prompts: list[str] = []

    def fake_generate(prompts: list[str], _: VllmBackendConfig) -> list[str]:
        captured_prompts.extend(prompts)
        return [
            r"Reasoning... \boxed{42}",
            "Final answer: 42",
        ]

    result = evaluate_vllm_backend(
        problem_frame,
        solver_name="base_model_eval",
        prompt_template=PromptTemplateConfig(
            template="Solve carefully.\n\n{{ prompt }}{% if add_boxed_instruction %}\n\nWrite the final answer in \\boxed{...}.{% endif %}",
            variables={"add_boxed_instruction": False},
        ),
        backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
        generate_texts=fake_generate,
    )

    assert captured_prompts == [
        "Solve carefully.\n\nQuestion: 40 + 2",
        "Solve carefully.\n\nQuestion: 6 * 7",
    ]
    assert result.results["prediction"].tolist() == ["42", "42"]
    assert result.summary.iloc[0]["num_correct"] == 2


def test_write_configured_evaluation_writes_viewer_ready_artifacts(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "001_generic_eval"
    problem_frame = pd.DataFrame(
        [
            {"id": "0001", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"},
            {"id": "0002", "prompt": UNIT_PROMPT, "answer": "16.65"},
        ]
    )
    problem_frame.to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="rule_dispatch_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(solver_key="rule_dispatch", n_jobs=2),
    )

    results_path = Path(artifact_paths["results"])
    results_frame = pd.read_json(results_path, lines=True, dtype=False)
    summary_frame = pd.read_csv(artifact_paths["summary"])
    metadata = json.loads(Path(artifact_paths["metadata"]).read_text(encoding="utf-8"))

    assert {
        "id",
        "solver",
        "prediction",
        "raw_output",
        "raw_output_char_len",
        "raw_output_token_len",
        "is_correct",
        "is_applicable",
    }.issubset(results_frame.columns)
    assert len(results_frame) == 2
    assert results_path.name == "results.jsonl"
    assert not (output_dir / "results.csv").exists()
    assert r"The answer in \boxed{–} is \boxed{XXXVIII}" in results_frame.iloc[0]["raw_output"]
    assert summary_frame["solver"].tolist() == ["rule_dispatch_eval"]
    assert metadata["solver_name"] == "rule_dispatch_eval"
    assert metadata["backend"]["kind"] == "solver"
    assert metadata["backend"]["solver_key"] == "rule_dispatch"
    assert metadata["backend"]["exhaustive_rule_scan"] is True
    assert "selected_rule_name" in results_frame.columns
    assert "matching_rule_names" in results_frame.columns
    assert "correct_matching_rule_names" in results_frame.columns


def test_write_configured_evaluation_accepts_jsonl_problem_file(tmp_path: Path) -> None:
    problem_path = tmp_path / "current_val.jsonl"
    output_dir = tmp_path / "outputs" / "eval" / "jsonl_problem_eval"
    rows = [
        {"id": "0001", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"},
        {"id": "0002", "prompt": UNIT_PROMPT, "answer": "16.65"},
    ]
    problem_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="rule_dispatch_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(solver_key="rule_dispatch", n_jobs=2),
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert results_frame["id"].astype(str).tolist() == ["0001", "0002"]
    assert results_frame["prediction"].astype(str).tolist() == ["XXXVIII", "16.634"]


def test_write_configured_evaluation_records_vllm_metadata(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "002_vllm_eval"
    pd.DataFrame(
        [
            {"id": "0001", "prompt": "Question: 40 + 2", "answer": "42"},
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="base_model_eval",
        prompt_template=PromptTemplateConfig(template="{{ prompt }}", variables={"mode": "raw"}),
        backend_config=VllmBackendConfig(
            model_name_or_path="dummy/model",
            adapter_path="/tmp/dummy_adapter",
        ),
        generate_texts=lambda prompts, _: [r"\boxed{42}" for _ in prompts],
    )

    metadata = json.loads(Path(artifact_paths["metadata"]).read_text(encoding="utf-8"))

    assert metadata["backend"]["kind"] == "vllm"
    assert metadata["backend"]["adapter_path"] == "/tmp/dummy_adapter"
    assert metadata["prompt"]["template"] == "{{ prompt }}"
    assert metadata["prompt"]["variables"]["mode"] == "raw"
    assert metadata["eval_batch_size"] == FIXED_EVAL_BATCH_SIZE


def test_write_configured_evaluation_saves_vllm_logprob_trace(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "002_vllm_logprob_trace"
    pd.DataFrame(
        [
            {"id": "0001", "prompt": "Question: 40 + 2", "answer": "42"},
        ]
    ).to_csv(problem_path, index=False)

    def fake_generate_responses(
        prompts: list[str],
        backend_config: VllmBackendConfig,
    ) -> list[BackendResponse]:
        assert prompts == ["Question: 40 + 2"]
        assert backend_config.save_logprob_trace is True
        return [
            BackendResponse(
                raw_output=r"\boxed{42}",
                prompt_token_ids=[11, 12],
                prompt_token_texts=["Question", ": 40 + 2"],
                completion_token_ids=[101, 102],
                completion_token_texts=[r"\boxed", "{42}"],
                completion_token_logprobs=[-0.25, -1.5],
            )
        ]

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="base_model_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=VllmBackendConfig(
            model_name_or_path="dummy/model",
            save_logprob_trace=True,
        ),
        generate_responses=fake_generate_responses,
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False).set_index("id")
    metadata = json.loads(Path(artifact_paths["metadata"]).read_text(encoding="utf-8"))
    trace_path = output_dir / "raw" / "0001.jsonl"
    trace_records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert results_frame.loc["0001", "completion_token_count"] == 2
    assert results_frame.loc["0001", "completion_avg_logprob"] == pytest.approx(-0.875)
    assert results_frame.loc["0001", "completion_min_logprob"] == pytest.approx(-1.5)
    assert results_frame.loc["0001", "raw_trace_path"] == "raw/0001.jsonl"
    assert metadata["backend"]["save_logprob_trace"] is True
    assert trace_records == [
        {
            "token_index": 0,
            "segment": "prompt",
            "token_id": 11,
            "text": "Question",
            "logprob": None,
        },
        {
            "token_index": 1,
            "segment": "prompt",
            "token_id": 12,
            "text": ": 40 + 2",
            "logprob": None,
        },
        {
            "token_index": 0,
            "segment": "completion",
            "token_id": 101,
            "text": r"\boxed",
            "logprob": -0.25,
        },
        {
            "token_index": 1,
            "segment": "completion",
            "token_id": 102,
            "text": "{42}",
            "logprob": -1.5,
        },
    ]


def test_fixed_eval_batch_size_matches_vllm_concurrency_target() -> None:
    assert FIXED_EVAL_BATCH_SIZE == 64


def test_write_configured_evaluation_records_output_lengths(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "006_output_lengths"
    pd.DataFrame(
        [
            {"id": "0001", "prompt": "Question: 40 + 2", "answer": "42"},
            {"id": "0002", "prompt": "Question: 6 * 7", "answer": "42"},
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="length_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
        generate_texts=lambda prompts, _: [r"\boxed{42}", "Final answer: 42"],
        count_text_tokens=lambda texts, _: [3, 4],
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert results_frame["raw_output_char_len"].tolist() == [10, 16]
    assert results_frame["raw_output_token_len"].tolist() == [3, 4]


def test_write_configured_evaluation_can_resume_from_partial_results(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "003_resume_eval"
    pd.DataFrame(
        [
            {"id": f"{index:04d}", "prompt": f"Question: {index} + {index}", "answer": str(index * 2)}
            for index in range(1, 66)
        ]
    ).to_csv(problem_path, index=False)

    first_run_batches: list[list[str]] = []
    first_run_call_count = 0

    def flaky_generate(prompts: list[str], _: VllmBackendConfig) -> list[str]:
        nonlocal first_run_call_count
        first_run_batches.append(list(prompts))
        first_run_call_count += 1
        if first_run_call_count == 1:
            return [rf"\boxed{{{index * 2}}}" for index in range(1, 65)]
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_configured_evaluation(
            problem_path=problem_path,
            output_dir=output_dir,
            solver_name="resume_eval",
            prompt_template=PromptTemplateConfig(),
            backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
            generate_texts=flaky_generate,
            resume=True,
        )

    partial_results = pd.read_json(output_dir / "results.jsonl", lines=True, dtype=False)
    assert partial_results["id"].astype(str).tolist() == [f"{index:04d}" for index in range(1, 65)]
    assert first_run_batches == [
        [f"Question: {index} + {index}" for index in range(1, 65)],
        ["Question: 65 + 65"],
    ]

    resumed_batches: list[list[str]] = []

    def resume_generate(prompts: list[str], _: VllmBackendConfig) -> list[str]:
        resumed_batches.append(list(prompts))
        return [r"\boxed{130}"]

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="resume_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
        generate_texts=resume_generate,
        resume=True,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert resumed_batches == [["Question: 65 + 65"]]
    assert results_frame["id"].astype(str).tolist() == [f"{index:04d}" for index in range(1, 66)]
    assert results_frame["prediction"].astype(str).tolist() == [str(index * 2) for index in range(1, 66)]


def test_write_configured_evaluation_records_exhaustive_rule_matches(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "007_exhaustive_rule_scan"
    pd.DataFrame(
        [
            {"id": "0001", "prompt": BIT_PROMPT_SEARCH_ORDER, "answer": "00000111"},
            {"id": "0002", "prompt": EQUATION_TRANSFORMATION_NUMERIC_MULTI_OPERATOR_PROMPT, "answer": "61"},
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="rule_dispatch_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=True,
        ),
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False).set_index("id")
    metadata = json.loads(Path(artifact_paths["metadata"]).read_text(encoding="utf-8"))

    assert results_frame.loc["0001", "selected_rule_name"] == "ch(shl5(x), shl7(x), rol5(x))"
    assert results_frame.loc["0001", "correct_matching_rule_names"] == [
        "ch(shl5(x), shl7(x), rol5(x))",
    ]
    assert results_frame.loc["0002", "selected_rule_name"] == "sub_str"
    assert results_frame.loc["0002", "correct_matching_rule_names"] == [
        "sub_str",
        "abs_sub_str",
        "abs_sub_z2",
        "sub_z2",
    ]
    assert metadata["backend"]["exhaustive_rule_scan"] is True


def test_write_configured_evaluation_records_canonical_sub_rule_names(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "008_canonical_sub_rules"
    pd.DataFrame(
        [
            {"id": "0001", "prompt": EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_PROMPT, "answer": "#52"},
            {"id": "0002", "prompt": EQUATION_TRANSFORMATION_NUMERIC_STRING_PREFIX_ZERO_PROMPT, "answer": "#09"},
            {"id": "0003", "prompt": EQUATION_TRANSFORMATION_NUMERIC_STRING_SUFFIX_PROMPT, "answer": "64:"},
            {"id": "0004", "prompt": EQUATION_TRANSFORMATION_NUMERIC_SIGNED_SUB_REVIN_REVMAG_PROMPT, "answer": "-55"},
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="rule_dispatch_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=True,
        ),
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False).set_index("id")

    assert results_frame.loc["0001", "selected_rule_name"] == "neg_abs_sub_prefix_op"
    assert results_frame.loc["0001", "correct_matching_rule_names"] == ["neg_abs_sub_prefix_op"]
    assert results_frame.loc["0002", "selected_rule_name"] == "neg_abs_sub_prefix_op_z2"
    assert results_frame.loc["0002", "correct_matching_rule_names"] == ["neg_abs_sub_prefix_op_z2"]
    assert results_frame.loc["0003", "selected_rule_name"] == "neg_abs_sub_revin_revmag_op_inside_rev"
    assert results_frame.loc["0003", "correct_matching_rule_names"] == [
        "neg_abs_sub_revin_revmag_op_inside_rev"
    ]
    assert results_frame.loc["0004", "selected_rule_name"] == "signed_sub_revin_revmag_minus_prefix"
    assert results_frame.loc["0004", "correct_matching_rule_names"] == [
        "signed_sub_revin_revmag_minus_prefix"
    ]


def test_write_configured_evaluation_can_render_solver_logs_with_custom_template(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "009_solver_log_template"
    roman_template_path = tmp_path / "roman_solver_log.j2"
    roman_template_path.write_text(
        "TYPE={{ puzzle_type }}\nLINES={{ lines | length }}\nANSWER={{ final_answer }}",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"id": "0001", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"},
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="solver_log_eval",
        prompt_template=PromptTemplateConfig(),
        solver_log_template=SolverLogTemplateConfig(
            puzzle_type_template_paths={"numeral_system": str(roman_template_path)},
        ),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=False,
        ),
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)
    metadata = json.loads(Path(artifact_paths["metadata"]).read_text(encoding="utf-8"))

    rendered_lines = str(results_frame.iloc[0]["raw_output"]).splitlines()
    assert rendered_lines[0] == "TYPE=numeral_system"
    assert rendered_lines[1].startswith("LINES=")
    assert int(rendered_lines[1].removeprefix("LINES=")) > 0
    assert rendered_lines[2] == "ANSWER=XXXVIII"
    assert metadata["log"]["template_path"] is None
    assert metadata["log"]["puzzle_type_template_paths"]["numeral_system"] == str(roman_template_path)


def test_write_configured_evaluation_can_render_text_cipher_logs_from_structured_payload(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "010_text_cipher_structured_log"
    text_cipher_template_path = tmp_path / "text_cipher_solver_log.j2"
    text_cipher_template_path.write_text(
        "MAP={% for entry in substitution_map_entries %}{{ entry.cipher_character }}->{{ entry.plain_character }}{% if not loop.last %}, {% endif %}{% endfor %}\n"
        "SCOPE={{ whole_word_match_scope }}\n"
        "MATCHES={% for match in whole_word_matches %}{{ match.cipher_word }}={{ match.plain_word }}{% if not loop.last %}|{% endif %}{% endfor %}\n"
        "ANSWER={{ final_answer }}",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": TEXT_CIPHER_BACKTRACKING_PROMPT,
                "answer": "cat imagines book",
            },
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="solver_log_eval",
        prompt_template=PromptTemplateConfig(),
        solver_log_template=SolverLogTemplateConfig(
            puzzle_type_template_paths={"text_cipher": str(text_cipher_template_path)},
        ),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=False,
        ),
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert results_frame.iloc[0]["raw_output"] == (
        "MAP=b->t, c->u, d->f, e->y, f->o, g->s, i->w, j->l, n->p, o->e, p->d, q->r, r->a, s->g, t->c, u->q, v->n, w->i, x->h, y->v, z->m\n"
        "SCOPE=all\n"
        "MATCHES=trb=cat|wzrswvog=imagines|hffk=book\n"
        "ANSWER=cat imagines book"
    )


def test_write_configured_evaluation_can_render_text_cipher_reasoning_template(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "011_text_cipher_reasoning_log"
    template_path = (
        Path("configs/eval/log_templates/solver_trace/text_cipher_reasoning.j2").resolve()
    )
    pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": TEXT_CIPHER_BACKTRACKING_PROMPT,
                "answer": "cat imagines book",
            },
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="solver_log_eval",
        prompt_template=PromptTemplateConfig(),
        solver_log_template=SolverLogTemplateConfig(
            puzzle_type_template_paths={"text_cipher": str(template_path)},
        ),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=False,
        ),
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)
    raw_output = results_frame.iloc[0]["raw_output"]

    assert raw_output.startswith("<think>\nWe need to decrypt the query from the example pairs.")
    assert "Applying the current map to the target hffk, I get ?oo?." in raw_output
    assert "The plaintext letters that are still unused are b, j, k, x, z." in raw_output
    assert raw_output.endswith("</think>\n\\boxed{cat imagines book}")


def test_write_configured_evaluation_can_render_text_cipher_constraints_template(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "012_text_cipher_constraints_log"
    template_path = (
        Path("configs/eval/log_templates/solver_trace/text_cipher_reasoning_constraints.j2").resolve()
    )
    pd.DataFrame(
        [
            {
                "id": "0001",
                "prompt": TEXT_CIPHER_BACKTRACKING_PROMPT,
                "answer": "cat imagines book",
            },
        ]
    ).to_csv(problem_path, index=False)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="solver_log_eval",
        prompt_template=PromptTemplateConfig(),
        solver_log_template=SolverLogTemplateConfig(
            puzzle_type_template_paths={"text_cipher": str(template_path)},
        ),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=False,
        ),
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)
    raw_output = results_frame.iloc[0]["raw_output"]

    assert raw_output.startswith("<think>\nWe need to decrypt the query from the example pairs.")
    assert (
        "Now I should apply this map directly to the target rather than replace it with a more natural-sounding phrase."
        in raw_output
    )
    assert (
        "Applying the current map to the target hffk, I get ?oo?. This is a direct consequence of the working substitution table, so any final answer must remain compatible with this pattern."
        in raw_output
    )
    assert raw_output.endswith("</think>\n\\boxed{cat imagines book}")


def test_write_configured_evaluation_reuses_solver_backend_across_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "008_solver_reuse"
    pd.DataFrame(
        [
            {"id": f"{index:04d}", "prompt": ROMAN_PROMPT, "answer": "XXXVIII"}
            for index in range(1, FIXED_EVAL_BATCH_SIZE + 2)
        ]
    ).to_csv(problem_path, index=False)

    call_sizes: list[int] = []
    original_evaluate_solver_backend = evaluate_solver_backend

    def wrapped_evaluate_solver_backend(*args, **kwargs):
        problem_frame = args[0] if args else kwargs["problem_frame"]
        call_sizes.append(len(problem_frame))
        return original_evaluate_solver_backend(*args, **kwargs)

    monkeypatch.setattr(
        "nvidia_nemotron_model_reasoning_challenge.eval.generic.evaluate_solver_backend",
        wrapped_evaluate_solver_backend,
    )

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="solver_reuse_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=SolverBackendConfig(
            solver_key="rule_dispatch",
            n_jobs=1,
            exhaustive_rule_scan=False,
        ),
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert call_sizes == [FIXED_EVAL_BATCH_SIZE + 1]
    assert len(results_frame) == FIXED_EVAL_BATCH_SIZE + 1


def test_write_configured_evaluation_rejects_resume_when_metadata_mismatches(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "004_resume_metadata_mismatch"
    pd.DataFrame(
        [
            {"id": "0001", "prompt": "Question: 40 + 2", "answer": "42"},
        ]
    ).to_csv(problem_path, index=False)

    write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="resume_eval",
        prompt_template=PromptTemplateConfig(template="{{ prompt }}"),
        backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
        generate_texts=lambda prompts, _: [r"\boxed{42}" for _ in prompts],
        resume=True,
    )

    with pytest.raises(ValueError, match="resume"):
        write_configured_evaluation(
            problem_path=problem_path,
            output_dir=output_dir,
            solver_name="resume_eval",
            prompt_template=PromptTemplateConfig(template="Solve carefully.\n{{ prompt }}"),
            backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
            generate_texts=lambda prompts, _: [r"\boxed{42}" for _ in prompts],
            resume=True,
        )


def test_write_configured_evaluation_reuses_vllm_generator_across_batches(tmp_path: Path) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "005_vllm_generator_reuse"
    pd.DataFrame(
        [
            {"id": f"{index:04d}", "prompt": f"Question: {index} + {index}", "answer": str(index * 2)}
            for index in range(1, 66)
        ]
    ).to_csv(problem_path, index=False)

    build_calls = 0
    batch_calls: list[list[str]] = []

    def build_generate(_: VllmBackendConfig):
        nonlocal build_calls
        build_calls += 1

        def generate(prompts: list[str]) -> list[str]:
            batch_calls.append(list(prompts))
            outputs: list[str] = []
            for prompt in prompts:
                question = prompt.replace("Question: ", "")
                left, _, right = question.partition(" + ")
                outputs.append(rf"\boxed{{{int(left) + int(right)}}}")
            return outputs

        return generate

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="vllm_reuse_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
        resume=False,
        build_generate_texts=build_generate,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert build_calls == 1
    assert batch_calls == [
        [f"Question: {index} + {index}" for index in range(1, 65)],
        ["Question: 65 + 65"],
    ]
    assert results_frame["prediction"].astype(str).tolist() == [str(index * 2) for index in range(1, 66)]


def test_write_configured_evaluation_builds_default_vllm_generator_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem_path = tmp_path / "train.csv"
    output_dir = tmp_path / "outputs" / "eval" / "006_vllm_default_generator_reuse"
    pd.DataFrame(
        [
            {"id": f"{index:04d}", "prompt": f"Question: {index} + {index}", "answer": str(index * 2)}
            for index in range(1, 66)
        ]
    ).to_csv(problem_path, index=False)

    build_calls = 0
    response_batch_calls: list[list[str]] = []

    class FakeVllmGenerator:
        def generate_responses(self, prompts: list[str]) -> list[BackendResponse]:
            response_batch_calls.append(list(prompts))
            outputs: list[BackendResponse] = []
            for prompt in prompts:
                question = prompt.replace("Question: ", "")
                left, _, right = question.partition(" + ")
                outputs.append(BackendResponse(raw_output=rf"\boxed{{{int(left) + int(right)}}}"))
            return outputs

        def generate(self, prompts: list[str]) -> list[str]:
            raise AssertionError("default vLLM path should not build/use a second text generator")

    def build_generator(_: VllmBackendConfig) -> FakeVllmGenerator:
        nonlocal build_calls
        build_calls += 1
        return FakeVllmGenerator()

    monkeypatch.setattr(generic_eval, "build_vllm_text_generator", build_generator)

    artifact_paths = write_configured_evaluation(
        problem_path=problem_path,
        output_dir=output_dir,
        solver_name="vllm_default_reuse_eval",
        prompt_template=PromptTemplateConfig(),
        backend_config=VllmBackendConfig(model_name_or_path="dummy/model"),
        count_text_tokens=lambda texts, _: [None for _ in texts],
        resume=False,
    )

    results_frame = pd.read_json(artifact_paths["results"], lines=True, dtype=False)

    assert build_calls == 1
    assert response_batch_calls == [
        [f"Question: {index} + {index}" for index in range(1, 65)],
        ["Question: 65 + 65"],
    ]
    assert results_frame["prediction"].astype(str).tolist() == [str(index * 2) for index in range(1, 66)]
