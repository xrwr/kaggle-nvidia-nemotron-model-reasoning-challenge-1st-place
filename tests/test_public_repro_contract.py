from __future__ import annotations

import json
from pathlib import Path

from hydra import compose, initialize_config_dir

from scripts.tools.prepare_traincsv_trace_sources import (
    DERIVED_BIT_DIR,
    DERIVED_NUMERIC_DIR,
    DERIVED_PURE_SYMBOL_DIR,
    prepare_traincsv_trace_sources,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _compose_config(config_group: str, overrides: list[str]):
    with initialize_config_dir(
        version_base=None,
        config_dir=str(REPO_ROOT / "configs" / config_group),
    ):
        return compose(config_name="config", overrides=overrides)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_readme_reproduction_hydra_configs_compose() -> None:
    split_cfg = _compose_config("split", ["experiment=001_stratified"])
    assert split_cfg.experiment_name == "001_stratified"
    assert split_cfg.pinned_manifest_file == "configs/split/pinned/001_stratified_manifest.csv"

    for experiment in [
        "001_text_cipher_train_stats",
        "002_equation_transformation_numeric_assignment_stats",
        "003_bit_manipulation_family_stats",
        "004_easy_rehearsal_stats",
    ]:
        cfg = _compose_config("problem_analysis", [f"experiment={experiment}"])
        assert cfg.name == experiment

    for experiment in [
        "015_equation_transformation_pure_symbol_unseen20_300k_train_symbols",
        "016_equation_transformation_pure_symbol_unseen20_500k_train_symbols_seed48",
        "017_equation_transformation_pure_symbol_unseen20_500k_train_symbols_seed49",
        "018_equation_transformation_pure_symbol_unseen20_200k_train_symbols_seed50",
        "019_synthetic_non_text_sources_from_006_008",
        "020_text_cipher_20k_from_009",
        "021_text_cipher_24k_from_020",
        "022_sft105_non_text_sources_from_019",
        "023_sft105_pure_symbol_unseen20_300k_train_symbols_seed51",
        "024_sft105_text_cipher_16k_seed47_from_021",
    ]:
        cfg = _compose_config("problem_generation", [f"experiment={experiment}"])
        assert cfg.name == experiment

    for experiment in [
        "020_numeral_system_nemotron_trace_from_003",
        "021_unit_conversion_nemotron_trace_from_003",
        "022_physics_gravity_nemotron_trace_from_003",
        "026_text_cipher_confirmed_map_branching_hybrid_from_023",
        "076_equation_pure_symbol_small_row_residual_trace_v8_traincsv_from_035",
        "077_bit_manipulation_traincsv_trace_consistent_from_033",
        "078_equation_numeric_traincsv_join_last_trace_consistent_from_036",
        "079_equation_pure_symbol_small_row_residual_trace_v8_120k_join5_train_symbols_from_072_073",
        "080_bit_manipulation_catalog_repair_20k_from_074",
        "081_bit_catalog_repair_40k_from_019",
        "082_equation_numeric_join_last_10k_from_019",
        "083_easy_rehearsal_trace_30k_from_019",
        "084_text_cipher_hybrid_20k_from_020",
        "085_text_cipher_hybrid_20k_clean_from_021",
        "086_bit_catalog_repair_50k_from_022",
        "087_equation_numeric_join_last_10k_from_022",
        "088_easy_rehearsal_trace_30k_from_022",
        "089_text_cipher_hybrid_10k_clean_from_024",
        "090_equation_pure_symbol_small_row_residual_trace_v8_40k_join5_from_023",
    ]:
        cfg = _compose_config("generate", [f"experiment={experiment}"])
        assert cfg.experiment.name == experiment

    for experiment in [
        "104_synthetic_mixed_trace_v8_catalog_bit_220k_30b_bs1_ga16_lossnorm_from_103",
        "106_synthetic_continuation_trace_v8_catalog_bit_140k_30b_bs2_lr1e_5_from_104",
    ]:
        cfg = _compose_config("sft", [f"experiment={experiment}"])
        assert cfg.experiment_name == experiment
        assert cfg.model.model_name_or_path
        assert cfg.trainer.max_length == 8192

    eval_cfg = _compose_config(
        "eval",
        [
            "target=attached",
            "target.task=sft",
            "target.experiment=106_synthetic_continuation_trace_v8_catalog_bit_140k_30b_bs2_lr1e_5_from_104",
            "target.artifact_dir=outputs/sft/106_synthetic_continuation_trace_v8_catalog_bit_140k_30b_bs2_lr1e_5_from_104/checkpoints/checkpoint-6500",
            "data=sample_test",
            "prompt=submission_compatible",
        ],
    )
    assert eval_cfg.target.artifact_dir.endswith("checkpoint-6500")
    assert eval_cfg.data.datasets[0].name == "sample_test"


def test_prepare_traincsv_trace_sources_writes_expected_derived_splits(tmp_path: Path) -> None:
    source_split_dir = tmp_path / "split"
    output_root = tmp_path / "derived"

    for split_name in ["train", "val"]:
        _write_jsonl(
            source_split_dir / split_name / "equation_transformation.jsonl",
            [
                {
                    "id": f"{split_name}_numeric",
                    "prompt": "12+34 = 46\n56-12 = 44\nNow, determine the result for: 78+90",
                    "answer": "168",
                },
                {
                    "id": f"{split_name}_symbol",
                    "prompt": "AB+CD = ABCD\nEF+GH = EFGH\nNow, determine the result for: IJ+KL",
                    "answer": "IJKL",
                },
            ],
        )
        _write_jsonl(
            source_split_dir / split_name / "bit_manipulation.jsonl",
            [
                {
                    "id": f"{split_name}_bit",
                    "prompt": "bit prompt",
                    "answer": "00000000",
                }
            ],
        )

    summary = prepare_traincsv_trace_sources(
        source_split_dir=source_split_dir,
        output_root=output_root,
        force=False,
    )

    assert summary["derived_sources"]["pure_symbol"]["splits"]["train"]["selected_count"] == 1
    assert summary["derived_sources"]["numeric"]["splits"]["train"]["selected_count"] == 1
    assert summary["derived_sources"]["bit_manipulation"]["splits"]["train"]["selected_count"] == 1
    assert _read_jsonl(output_root / DERIVED_PURE_SYMBOL_DIR / "train" / "equation_transformation.jsonl")[0][
        "id"
    ] == "train_symbol"
    assert _read_jsonl(output_root / DERIVED_NUMERIC_DIR / "train" / "equation_transformation.jsonl")[0][
        "id"
    ] == "train_numeric"
    assert _read_jsonl(output_root / DERIVED_BIT_DIR / "val" / "bit_manipulation.jsonl")[0]["id"] == "val_bit"
    assert (output_root / "traincsv_trace_sources_summary.json").is_file()
