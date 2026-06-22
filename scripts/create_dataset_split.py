from __future__ import annotations

import re
import shutil
from pathlib import Path

import hydra
import pandas as pd
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from nvidia_nemotron_model_reasoning_challenge.dataset_split import (
    MANIFEST_COLUMNS,
    augment_train_records,
    build_augmented_manifest,
    build_split_manifest,
    materialize_split_records,
    read_materialized_split_dir,
    read_problem_frame,
    read_problem_jsonl,
    read_split_metadata,
    write_materialized_split_files,
    write_split_artifacts,
)


def _require_experiment_name(cfg: DictConfig) -> str:
    """split 実行に必須の experiment 名を返す。"""

    experiment_name = cfg.get("experiment_name")
    if experiment_name in {None, ""}:
        raise ValueError("split では experiment=001_stratified のように experiment override が必要です。")
    return str(experiment_name)


def _require_scalar(cfg: DictConfig, key: str) -> str:
    """必須の scalar config を文字列として返す。"""

    value = cfg.get(key)
    if value is None:
        raise ValueError(f"`{key}` が未設定です。experiment config で明示してください。")
    return str(value)


def _resolve_split_root_dir(cfg: DictConfig) -> Path:
    """split 生成物のルートディレクトリを返す。"""

    return Path(to_absolute_path(_require_scalar(cfg, "split_root_dir"))).resolve()


def _resolve_input_file(cfg: DictConfig) -> Path:
    """入力 CSV の絶対パスを返す。"""

    return Path(to_absolute_path(str(cfg.data.input_file))).resolve()


def _resolve_optional_source_split_dir(cfg: DictConfig) -> Path | None:
    """base split 参照用の source_split_dir を返す。"""

    source_split_dir = cfg.get("source_split_dir")
    if source_split_dir in {None, ""}:
        return None
    return Path(to_absolute_path(str(source_split_dir))).resolve()


def _resolve_optional_pinned_manifest_file(cfg: DictConfig) -> Path | None:
    """固定 split manifest の path を返す。"""

    pinned_manifest_file = cfg.get("pinned_manifest_file")
    if pinned_manifest_file in {None, ""}:
        return None
    return Path(to_absolute_path(str(pinned_manifest_file))).resolve()


def _resolve_experiment_output_dir(cfg: DictConfig) -> Path:
    """experiment 出力先の絶対パスを返す。"""

    experiment_name = _require_experiment_name(cfg)
    return (_resolve_split_root_dir(cfg) / experiment_name).resolve()


def _resolve_base_experiment_name(experiment_name: str) -> str | None:
    """`XXX_name_from_YYY` 形式から親 experiment 名を解決する。"""

    match = re.search(r"_from_(\d{3})$", experiment_name)
    if match is None:
        return None

    base_prefix = match.group(1)
    experiment_dir = Path(__file__).resolve().parents[1] / "configs" / "split" / "experiment"
    matches = sorted(experiment_dir.glob(f"{base_prefix}_*.yaml"))
    if not matches:
        raise ValueError(f"親 experiment `{base_prefix}` に対応する config が見つかりません。")
    if len(matches) > 1:
        match_names = [path.stem for path in matches]
        raise ValueError(f"親 experiment `{base_prefix}` に対応する config が複数あります: {match_names}")
    return matches[0].stem


def _resolve_subset_source_split_dir(cfg: DictConfig) -> Path:
    """subset 元になる split ディレクトリを返す。"""

    experiment_name = _require_experiment_name(cfg)
    base_experiment_name = _resolve_base_experiment_name(experiment_name)
    if base_experiment_name is None:
        raise ValueError(f"`{experiment_name}` には親 split がありません。")
    return (_resolve_split_root_dir(cfg) / base_experiment_name).resolve()


def _resolve_subset_sampling(subset_cfg: DictConfig) -> tuple[float | None, int | None]:
    """Hydra override 後の sampling 指定を `train_count` 優先で正規化する。"""

    train_count = subset_cfg.get("train_count")
    train_fraction = subset_cfg.get("train_fraction")
    if train_count is not None:
        return None, int(train_count)
    if train_fraction is not None:
        return float(train_fraction), None
    return None, None


def _load_train_augmentation_frames(
    cfg: DictConfig,
) -> tuple[dict[str, list[pd.DataFrame]], dict[str, list[str]]]:
    """augmentation config で指定した synthetic 問題を family ごとに読む。"""

    augmentation_cfg = cfg.get("augmentation")
    if augmentation_cfg is None:
        return {}, {}

    raw_mapping = augmentation_cfg.get("train_extra_problem_files")
    if raw_mapping is None:
        return {}, {}

    frames_by_type: dict[str, list[pd.DataFrame]] = {}
    paths_by_type: dict[str, list[str]] = {}
    for puzzle_type, path_values in raw_mapping.items():
        resolved_paths = [
            str(Path(to_absolute_path(str(path_value))).resolve())
            for path_value in path_values
        ]
        if not resolved_paths:
            continue
        frames_by_type[str(puzzle_type)] = [
            read_problem_jsonl(Path(resolved_path))
            for resolved_path in resolved_paths
        ]
        paths_by_type[str(puzzle_type)] = resolved_paths
    return frames_by_type, paths_by_type


def _run_build(cfg: DictConfig) -> int:
    """manifest と default materialized split を作る。"""

    _require_experiment_name(cfg)
    output_dir = _resolve_experiment_output_dir(cfg)
    source_split_dir = _resolve_optional_source_split_dir(cfg)
    pinned_manifest_file = _resolve_optional_pinned_manifest_file(cfg)
    extra_problem_frames_by_type, extra_problem_paths_by_type = _load_train_augmentation_frames(cfg)

    if source_split_dir is not None and pinned_manifest_file is not None:
        raise ValueError("source_split_dir と pinned_manifest_file は同時に指定できません。")

    if source_split_dir is not None:
        source_metadata = read_split_metadata(source_split_dir)
        manifest = pd.read_csv(source_split_dir / "manifest.csv", dtype="string").fillna("")
        train_records = read_materialized_split_dir(source_split_dir / "train")
        val_records = read_materialized_split_dir(source_split_dir / "val")
        if extra_problem_frames_by_type:
            train_records = augment_train_records(
                train_records,
                extra_problem_frames_by_type=extra_problem_frames_by_type,
                shuffle_seed=int(cfg.augmentation.get("shuffle_seed", source_metadata["seed"])),
            )
            manifest = build_augmented_manifest(
                manifest,
                extra_problem_frames_by_type=extra_problem_frames_by_type,
            )
        artifact_paths = write_split_artifacts(
            None,
            manifest,
            output_dir=output_dir,
            input_file=Path(str(source_metadata["input_file"])).resolve(),
            val_fraction=float(source_metadata["val_fraction"]),
            seed=int(source_metadata["seed"]),
            min_stratum_size=int(source_metadata["min_stratum_size"]),
            num_rows=int(len(manifest)),
            train_records=train_records,
            val_records=val_records,
            extra_metadata={
                "source_split_dir": str(source_split_dir),
                "augmentation": {
                    "name": str(cfg.augmentation.get("name", "default")),
                    "shuffle_seed": int(cfg.augmentation.get("shuffle_seed", source_metadata["seed"])),
                    "train_extra_problem_files": extra_problem_paths_by_type,
                    "val_matches_source_split": True,
                },
            },
        )
        shutil.rmtree(artifact_paths["val_dir"])
        shutil.copytree(source_split_dir / "val", artifact_paths["val_dir"])
    else:
        input_file = _resolve_input_file(cfg)
        val_fraction = float(_require_scalar(cfg, "val_fraction"))
        seed = int(_require_scalar(cfg, "seed"))
        min_stratum_size = int(_require_scalar(cfg, "min_stratum_size"))

        frame = read_problem_frame(input_file)
        extra_metadata = None
        if pinned_manifest_file is not None:
            manifest = _read_pinned_manifest(pinned_manifest_file)
            _validate_pinned_manifest_ids(frame, manifest, pinned_manifest_file=pinned_manifest_file)
            extra_metadata = {"pinned_manifest_file": str(pinned_manifest_file)}
        else:
            manifest = build_split_manifest(
                frame,
                val_fraction=val_fraction,
                seed=seed,
                min_stratum_size=min_stratum_size,
            )
        train_records = materialize_split_records(
            frame,
            manifest,
            split="train",
            train_fraction=None,
            train_count=None,
            puzzle_types=None,
        )
        val_records = materialize_split_records(
            frame,
            manifest,
            split="val",
            train_fraction=None,
            train_count=None,
            puzzle_types=None,
        )
        if extra_problem_frames_by_type:
            train_records = augment_train_records(
                train_records,
                extra_problem_frames_by_type=extra_problem_frames_by_type,
                shuffle_seed=int(cfg.augmentation.get("shuffle_seed", seed)),
            )
            manifest = build_augmented_manifest(
                manifest,
                extra_problem_frames_by_type=extra_problem_frames_by_type,
            )
            extra_metadata = {
                **(extra_metadata or {}),
                "augmentation": {
                    "name": str(cfg.augmentation.get("name", "default")),
                    "shuffle_seed": int(cfg.augmentation.get("shuffle_seed", seed)),
                    "train_extra_problem_files": extra_problem_paths_by_type,
                    "val_matches_source_split": False,
                }
            }
        artifact_paths = write_split_artifacts(
            frame,
            manifest,
            output_dir=output_dir,
            input_file=input_file,
            val_fraction=val_fraction,
            seed=seed,
            min_stratum_size=min_stratum_size,
            num_rows=int(len(manifest)),
            train_records=train_records,
            val_records=val_records,
            extra_metadata=extra_metadata,
        )
    print(f"manifest: {artifact_paths['manifest']}")
    print(f"summary: {artifact_paths['summary']}")
    print(f"metadata: {artifact_paths['metadata']}")
    print(f"default_train_dir: {artifact_paths['train_dir']}")
    print(f"default_val_dir: {artifact_paths['val_dir']}")
    return 0


def _read_pinned_manifest(path: Path) -> pd.DataFrame:
    """固定 manifest を読み込み、split materialize に必要な列だけに揃える。"""

    manifest = pd.read_csv(path, dtype="string").fillna("")
    missing_columns = [column for column in MANIFEST_COLUMNS if column not in manifest.columns]
    if missing_columns:
        raise ValueError(f"pinned manifest に必須列が不足しています: {missing_columns} ({path})")
    return manifest.loc[:, MANIFEST_COLUMNS].copy()


def _validate_pinned_manifest_ids(
    frame: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    pinned_manifest_file: Path,
) -> None:
    """入力 train.csv と固定 manifest の id 集合が一致することを確認する。"""

    frame_ids = set(frame["id"].map(lambda value: str(value).strip()))
    manifest_ids = set(manifest["id"].map(lambda value: str(value).strip()))
    missing_from_manifest = sorted(frame_ids - manifest_ids)
    extra_in_manifest = sorted(manifest_ids - frame_ids)
    if missing_from_manifest or extra_in_manifest:
        raise ValueError(
            "入力 train.csv と pinned manifest の id が一致しません: "
            f"missing_from_manifest={missing_from_manifest[:5]}, extra_in_manifest={extra_in_manifest[:5]}, "
            f"manifest={pinned_manifest_file}"
        )


def _run_subset(cfg: DictConfig) -> int:
    """既存 manifest から nested train subset を切り出す。"""

    _require_experiment_name(cfg)
    split_dir = _resolve_subset_source_split_dir(cfg)
    subset_cfg = cfg.subset
    output_dir = _resolve_experiment_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_split_metadata(split_dir)
    configured_input_file = cfg.data.get("input_file")
    input_file = (
        Path(to_absolute_path(str(configured_input_file))).resolve()
        if configured_input_file is not None
        else Path(str(metadata["input_file"])).resolve()
    )
    frame = read_problem_frame(input_file)
    manifest = pd.read_csv(split_dir / "manifest.csv", dtype="string").fillna("")
    train_fraction, train_count = _resolve_subset_sampling(subset_cfg)
    puzzle_types = list(subset_cfg.puzzle_types) if subset_cfg.get("puzzle_types") is not None else None

    train_records = materialize_split_records(
        frame,
        manifest,
        split="train",
        train_fraction=train_fraction,
        train_count=train_count,
        puzzle_types=puzzle_types,
    )
    val_records = materialize_split_records(
        frame,
        manifest,
        split="val",
        train_fraction=None,
        train_count=None,
        puzzle_types=puzzle_types,
    )

    output_paths = write_materialized_split_files(
        output_dir=output_dir,
        train_records=train_records,
        val_records=val_records,
    )
    print(f"train_dir: {output_paths['train_dir']}")
    print(f"val_dir: {output_paths['val_dir']}")
    return 0


@hydra.main(version_base=None, config_path="../configs/split", config_name="config")
def main(cfg: DictConfig) -> int:
    """Hydra config から split build / subset を自動判定して実行する。"""

    if _resolve_base_experiment_name(_require_experiment_name(cfg)) is None:
        return _run_build(cfg)
    return _run_subset(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
