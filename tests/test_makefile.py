from pathlib import Path


def test_makefile_has_viewer_targets() -> None:
    makefile_path = Path("Makefile")
    content = makefile_path.read_text(encoding="utf-8")

    assert "viewer:" in content
    assert "viewer-prod:" in content
    assert "uv run uvicorn app.evaluation_viewer:app" in content
    assert "sync-vllm:" in content
    assert "UV_PROJECT_ENVIRONMENT=$(VLLM_ENV)" not in content
    assert "sync-vllm: sync" in content
    assert "sync-all: sync" in content
    assert "train-sft:" in content
    assert "uv run python scripts/train_sft.py $(SFT_ARGS)" in content
    assert "eval-rule-solvers:" in content
    assert "uv run python scripts/evaluate_rule_solvers.py" in content
    assert "eval-model:" in content
    assert "uv run python scripts/evaluate_model.py $(EVAL_ARGS)" in content


def test_eval_config_has_switchable_backend_and_prompt_settings() -> None:
    config_path = Path("configs/eval/config.yaml")
    content = config_path.read_text(encoding="utf-8")

    assert "defaults:" in content
    assert "- backend: vllm" in content
    assert "- data: train" in content
    assert "- hydra: default" in content
    assert "- model: nemotron_30b" in content
    assert "- prompt: submission_compatible" in content
    assert "- target: standalone" in content
    assert "- experiment: null" in content
    assert "_self_" in content
    assert "output_root_dir: outputs/eval" in content
    assert "solver_name:" not in content
    assert "problem_file:" not in content
    assert "resume: true" in content

    assert Path("configs/eval/backend").is_dir()
    assert Path("configs/eval/data").is_dir()
    assert Path("configs/eval/hydra").is_dir()
    assert Path("configs/eval/model").is_dir()
    assert Path("configs/eval/prompt").is_dir()
    assert Path("configs/eval/target").is_dir()
    assert Path("configs/eval/experiment").is_dir()
    assert Path("configs/eval/backend/vllm.yaml").exists()
    assert Path("configs/eval/data/train.yaml").exists()
    assert Path("configs/eval/data/sample_test.yaml").exists()
    assert Path("configs/eval/data/all_local.yaml").exists()
    assert Path("configs/eval/hydra/default.yaml").exists()
    assert Path("configs/eval/model/nemotron_30b.yaml").exists()
    assert Path("configs/eval/model/nemotron_30b_base.yaml").exists()
    assert Path("configs/eval/prompt/submission_compatible.yaml").exists()
    assert Path("configs/eval/target/standalone.yaml").exists()
    assert Path("configs/eval/target/attached.yaml").exists()
    assert not Path("configs/eval/prompt/base_model_boxed_reference.yaml").exists()
    assert not Path("configs/eval/experiment/default.yaml").exists()
    assert Path("configs/eval/experiment/001_rule_solver.yaml").exists()
    assert Path("configs/eval/experiment/002_nemotron_base.yaml").exists()
    assert Path("configs/eval/experiment/003_nemotron.yaml").exists()
    vllm_backend = Path("configs/eval/backend/vllm.yaml").read_text(encoding="utf-8")
    assert "_target_:" in vllm_backend
    assert "apply_chat_template: true" in vllm_backend
    assert "chat_template_enable_thinking: true" in vllm_backend
    assert "enable_prefix_caching: true" in vllm_backend
    assert "enable_chunked_prefill: true" in vllm_backend
    assert "dtype: auto" in vllm_backend
    assert "temperature: 0.0" in vllm_backend
    assert "max_tokens: 7680" in vllm_backend
    assert "max_num_seqs: 64" in vllm_backend
    assert "max_model_len: 8192" in vllm_backend
    assert "_target_:" in Path("configs/eval/prompt/submission_compatible.yaml").read_text(encoding="utf-8")
    hydra_config = Path("configs/eval/hydra/default.yaml").read_text(encoding="utf-8")
    standalone_target = Path("configs/eval/target/standalone.yaml").read_text(encoding="utf-8")
    attached_target = Path("configs/eval/target/attached.yaml").read_text(encoding="utf-8")
    solver_experiment = Path("configs/eval/experiment/001_rule_solver.yaml").read_text(encoding="utf-8")
    legacy_base_experiment = Path("configs/eval/experiment/002_nemotron_base.yaml").read_text(encoding="utf-8")
    official_experiment = Path("configs/eval/experiment/003_nemotron.yaml").read_text(encoding="utf-8")
    assert "_target_:" not in solver_experiment
    assert "_target_:" not in legacy_base_experiment
    assert "_target_:" not in official_experiment
    assert "@package _global_" in solver_experiment
    assert "@package _global_" in legacy_base_experiment
    assert "@package _global_" in official_experiment
    assert "override /backend: solver" in solver_experiment
    assert "override /prompt" not in solver_experiment
    assert "solver_name:" not in solver_experiment
    assert "override /model: nemotron_30b_base" in legacy_base_experiment
    assert "experiment_name: 002_nemotron_base" in legacy_base_experiment
    assert "defaults:" not in official_experiment
    assert "experiment_name: 003_nemotron" in official_experiment
    train_data = Path("configs/eval/data/train.yaml").read_text(encoding="utf-8")
    sample_test_data = Path("configs/eval/data/sample_test.yaml").read_text(encoding="utf-8")
    all_local_data = Path("configs/eval/data/all_local.yaml").read_text(encoding="utf-8")
    assert "datasets:" in train_data
    assert "name: train" in train_data
    assert "problem_file: data/nvidia-nemotron-model-reasoning-challenge/train.csv" in train_data
    assert "name: sample_test" in sample_test_data
    assert "problem_file: data/nvidia-nemotron-model-reasoning-challenge/test.csv" in sample_test_data
    assert "name: train" in all_local_data
    assert "name: sample_test" in all_local_data
    assert "@package hydra" in hydra_config
    assert "output_subdir: hydra" in hydra_config
    assert "output_dir: ${output_root_dir}" in standalone_target
    assert "artifact_dir: null" in standalone_target
    assert "output_dir: outputs/${.task}/${.experiment}/eval" in attached_target
    assert "artifact_dir: outputs/${.task}/${.experiment}" in attached_target


def test_generate_and_sft_configs_define_hydra_group() -> None:
    generate_config = Path("configs/generate/config.yaml").read_text(encoding="utf-8")
    sft_config = Path("configs/sft/config.yaml").read_text(encoding="utf-8")
    sft_data = Path("configs/sft/data/default.yaml").read_text(encoding="utf-8")
    generate_hydra = Path("configs/generate/hydra/default.yaml").read_text(encoding="utf-8")
    sft_hydra = Path("configs/sft/hydra/default.yaml").read_text(encoding="utf-8")
    sft_eval = Path("configs/sft/eval/default.yaml").read_text(encoding="utf-8")
    sft_experiment = Path("configs/sft/experiment/001_baseline.yaml").read_text(encoding="utf-8")

    assert "- hydra: default" in generate_config
    assert "- experiment: null" in generate_config
    assert "- hydra: default" in sft_config
    assert "- eval: default" in sft_config
    assert "- experiment: null" in sft_config
    assert "@package hydra" in generate_hydra
    assert "@package hydra" in sft_hydra
    assert "output_subdir: hydra" in generate_hydra
    assert "output_subdir: .hydra" in sft_hydra
    assert "outputs/sft/${oc.select:experiment_name,_missing_experiment}" in sft_hydra
    assert "_target_: nvidia_nemotron_model_reasoning_challenge.sft.SftEvalConfig" in sft_eval
    assert "data_name: null" in sft_eval
    assert "train_file: null" in sft_data
    assert "eval_file: null" in sft_data
    assert "train_dir: data/generated/003_structured_reasoning/train" in sft_data
    assert "eval_dir: data/generated/003_structured_reasoning/val" in sft_data
    assert "source_dir: null" in sft_data
    assert "subset_names: null" in sft_data
    assert "validation_size: null" in sft_data
    assert "prompt_template:" not in sft_data
    assert "completion_template:" not in sft_data
    assert "# @package _global_" in sft_experiment
    assert "experiment_name: 001_baseline" in sft_experiment
    assert "name: 001_baseline" in sft_experiment
    assert "output_dir:" not in sft_experiment


def test_split_config_has_hydra_and_experiment_groups() -> None:
    split_config = Path("configs/split/config.yaml").read_text(encoding="utf-8")
    split_hydra = Path("configs/split/hydra/default.yaml").read_text(encoding="utf-8")
    split_data = Path("configs/split/data/train.yaml").read_text(encoding="utf-8")
    split_augmentation_default = Path("configs/split/augmentation/default.yaml").read_text(encoding="utf-8")
    split_augmentation_text_cipher = Path("configs/split/augmentation/text_cipher_plus_pg001.yaml").read_text(
        encoding="utf-8"
    )
    split_subset_default = Path("configs/split/subset/default.yaml").read_text(encoding="utf-8")
    split_subset_half = Path("configs/split/subset/half.yaml").read_text(encoding="utf-8")
    split_subset_quarter = Path("configs/split/subset/quarter.yaml").read_text(encoding="utf-8")
    split_subset_tenth = Path("configs/split/subset/tenth.yaml").read_text(encoding="utf-8")
    split_experiment_build = Path("configs/split/experiment/001_stratified.yaml").read_text(encoding="utf-8")
    split_experiment_augment = Path("configs/split/experiment/002_text_cipher_plus_pg001.yaml").read_text(
        encoding="utf-8"
    )

    assert "- data: train" in split_config
    assert "- hydra: default" in split_config
    assert "- subset: default" in split_config
    assert "- augmentation: default" in split_config
    assert "- experiment: null" in split_config
    assert "_self_" in split_config
    assert "experiment_name:" in split_config
    assert "seed: 42" in split_config
    assert "val_fraction: 0.15" in split_config
    assert "min_stratum_size: 40" in split_config
    assert "split_root_dir: data/splits" in split_config
    assert "source_split_dir: null" in split_config
    assert "output_dir:" not in split_config

    assert Path("configs/split/data").is_dir()
    assert Path("configs/split/hydra").is_dir()
    assert Path("configs/split/augmentation").is_dir()
    assert Path("configs/split/subset").is_dir()
    assert Path("configs/split/experiment").is_dir()
    assert Path("configs/split/augmentation/default.yaml").exists()
    assert Path("configs/split/augmentation/text_cipher_plus_pg001.yaml").exists()
    assert Path("configs/split/subset/half.yaml").exists()
    assert Path("configs/split/subset/quarter.yaml").exists()
    assert Path("configs/split/subset/tenth.yaml").exists()
    assert Path("configs/split/experiment/002_text_cipher_plus_pg001.yaml").exists()
    assert not Path("configs/split/experiment/002_bit_half_from_001.yaml").exists()
    assert not Path("configs/split/experiment/003_half_from_001.yaml").exists()
    assert not Path("configs/split/experiment/004_quarter_from_001.yaml").exists()
    assert not Path("configs/split/experiment/005_tenth_from_001.yaml").exists()
    assert not Path("configs/split/experiment/006_bit_from_001.yaml").exists()
    assert not Path("configs/split/experiment/007_text_cipher_from_001.yaml").exists()
    assert not Path("configs/split/experiment/008_equation_transformation_from_001.yaml").exists()
    assert not Path("configs/split/experiment/009_numeral_system_from_001.yaml").exists()
    assert not Path("configs/split/experiment/010_unit_conversion_from_001.yaml").exists()
    assert not Path("configs/split/experiment/011_physics_gravity_from_001.yaml").exists()

    assert "input_file:" in split_data
    assert "name: default" in split_augmentation_default
    assert "train_extra_problem_files: {}" in split_augmentation_default
    assert "name: text_cipher_plus_pg001" in split_augmentation_text_cipher
    assert "text_cipher:" in split_augmentation_text_cipher
    assert "data/problem_generation/001_text_cipher_generator_baseline/text_cipher.jsonl" in split_augmentation_text_cipher
    assert "name: default" in split_subset_default
    assert "name: half" in split_subset_half
    assert "train_fraction: 0.5" in split_subset_half
    assert "name: quarter" in split_subset_quarter
    assert "train_fraction: 0.25" in split_subset_quarter
    assert "name: tenth" in split_subset_tenth
    assert "train_fraction: 0.1" in split_subset_tenth
    assert "@package hydra" in split_hydra
    assert "output_subdir: hydra" in split_hydra
    assert "@package _global_" in split_experiment_build
    assert "experiment:" not in split_experiment_build
    assert "experiment_name: 001_stratified" in split_experiment_build
    assert "seed:" not in split_experiment_build
    assert "val_fraction:" not in split_experiment_build
    assert "min_stratum_size:" not in split_experiment_build
    assert "output_dir:" not in split_experiment_build
    assert "source_split_dir:" not in split_experiment_build
    assert "experiment:" not in split_experiment_augment
    assert "override /augmentation: text_cipher_plus_pg001" in split_experiment_augment
    assert "experiment_name: 002_text_cipher_plus_pg001" in split_experiment_augment
    assert "source_split_dir: ${split_root_dir}/001_stratified" in split_experiment_augment
    assert "seed:" not in split_experiment_augment
