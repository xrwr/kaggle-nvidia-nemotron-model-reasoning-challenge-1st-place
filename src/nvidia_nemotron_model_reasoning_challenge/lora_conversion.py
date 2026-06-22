from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


NATIVE_NEMOTRON_H_PARENT_LIBRARY = "transformers.models.nemotron_h.modeling_nemotron_h"
REMOTE_NEMOTRON_H_PARENT_LIBRARY = (
    "transformers_modules.nvidia."
    "NVIDIA_hyphen_Nemotron_hyphen_3_hyphen_Nano_hyphen_30B_hyphen_A3B_hyphen_BF16."
    "cbd3fa9f933d55ef16a84236559f4ee2a0526848.modeling_nemotron_h"
)

REMOTE_NEMOTRON_H_TARGET_PARAMETERS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
NEMOTRON_H_TOKENIZER_FILES = {
    "README.md",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "training_args.bin",
}

UP_A_RE = re.compile(r"^base_model\.model\.model\.layers\.(?P<layer>\d+)\.mixer\.experts\.base_layer\.lora_A\.weight$")
UP_B_RE = re.compile(r"^base_model\.model\.model\.layers\.(?P<layer>\d+)\.mixer\.experts\.base_layer\.lora_B\.weight$")
DOWN_A_RE = re.compile(r"^base_model\.model\.model\.layers\.(?P<layer>\d+)\.mixer\.experts\.lora_A\.weight$")
DOWN_B_RE = re.compile(r"^base_model\.model\.model\.layers\.(?P<layer>\d+)\.mixer\.experts\.lora_B\.weight$")


@dataclass(frozen=True, slots=True)
class LoraAdapterConversionResult:
    """LoRA adapter 変換結果。"""

    input_dir: Path
    output_dir: Path
    input_tensors: int
    output_tensors: int
    output_parameters: int


def convert_native_nemotron_lora_adapter_to_remote(
    *,
    input_dir: Path,
    output_dir: Path,
    num_experts: int = 128,
    force: bool = False,
) -> LoraAdapterConversionResult:
    """Transformers native Nemotron-H LoRA adapter を remote_code=True 互換形式へ変換する。"""

    if not (input_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter_model.safetensors が見つかりません: {input_dir}")
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"出力先が既に存在します。上書きする場合は force=True を指定してください: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from safetensors.torch import load_file, save_file

    tensors = load_file(input_dir / "adapter_model.safetensors", device="cpu")
    converted = convert_native_nemotron_lora_tensors(tensors=tensors, num_experts=num_experts)
    save_file(converted, output_dir / "adapter_model.safetensors")

    write_remote_nemotron_adapter_config(input_dir=input_dir, output_dir=output_dir)
    copy_nemotron_adapter_sidecar_files(input_dir=input_dir, output_dir=output_dir)
    write_lora_conversion_manifest(
        input_dir=input_dir,
        output_dir=output_dir,
        num_experts=num_experts,
        converted=converted,
    )
    return LoraAdapterConversionResult(
        input_dir=input_dir,
        output_dir=output_dir,
        input_tensors=len(tensors),
        output_tensors=len(converted),
        output_parameters=sum(tensor.numel() for tensor in converted.values()),
    )


def convert_native_nemotron_lora_tensors(
    *,
    tensors: dict[str, "torch.Tensor"],
    num_experts: int,
) -> dict[str, "torch.Tensor"]:
    """native 実装の fused expert LoRA tensor を remote 実装の expert 別 key へ展開する。"""

    import torch

    converted: dict[str, torch.Tensor] = {}
    for key, tensor in tensors.items():
        if match := UP_A_RE.match(key):
            layer = match.group("layer")
            for expert_index, chunk in enumerate(torch.chunk(tensor, num_experts, dim=0)):
                converted[_remote_expert_key(layer, expert_index, "up_proj", "lora_A")] = chunk.contiguous()
            continue
        if match := UP_B_RE.match(key):
            layer = match.group("layer")
            for expert_index, chunk in enumerate(torch.chunk(tensor, num_experts, dim=1)):
                converted[_remote_expert_key(layer, expert_index, "up_proj", "lora_B")] = chunk.contiguous()
            continue
        if match := DOWN_A_RE.match(key):
            layer = match.group("layer")
            for expert_index, chunk in enumerate(torch.chunk(tensor, num_experts, dim=0)):
                converted[_remote_expert_key(layer, expert_index, "down_proj", "lora_A")] = chunk.contiguous()
            continue
        if match := DOWN_B_RE.match(key):
            layer = match.group("layer")
            for expert_index, chunk in enumerate(torch.chunk(tensor, num_experts, dim=1)):
                converted[_remote_expert_key(layer, expert_index, "down_proj", "lora_B")] = chunk.contiguous()
            continue

        converted[_convert_regular_key(key)] = tensor
    return converted


def _remote_expert_key(layer: str, expert_index: int, projection: str, lora_part: str) -> str:
    return (
        f"base_model.model.backbone.layers.{layer}.mixer.experts.{expert_index}."
        f"{projection}.{lora_part}.weight"
    )


def _convert_regular_key(key: str) -> str:
    if key.startswith("base_model.model.model.layers."):
        return key.replace("base_model.model.model.layers.", "base_model.model.backbone.layers.", 1)
    return key


def write_remote_nemotron_adapter_config(*, input_dir: Path, output_dir: Path) -> None:
    """adapter_config.json を remote Nemotron-H 実装向けに書き換える。"""

    config_path = input_dir / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    auto_mapping = dict(config.get("auto_mapping") or {})
    parent_library = auto_mapping.get("parent_library")
    if parent_library != NATIVE_NEMOTRON_H_PARENT_LIBRARY:
        raise ValueError(f"native Nemotron-H adapter ではありません: parent_library={parent_library}")

    auto_mapping["parent_library"] = REMOTE_NEMOTRON_H_PARENT_LIBRARY
    config["auto_mapping"] = auto_mapping
    config["target_parameters"] = REMOTE_NEMOTRON_H_TARGET_PARAMETERS
    config["target_modules"] = sorted(set(config.get("target_modules") or []))
    (output_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def copy_nemotron_adapter_sidecar_files(*, input_dir: Path, output_dir: Path) -> None:
    """tokenizer など adapter と一緒に必要な sidecar file をコピーする。"""

    for file_name in NEMOTRON_H_TOKENIZER_FILES:
        source = input_dir / file_name
        if source.is_file():
            shutil.copy2(source, output_dir / file_name)


def write_lora_conversion_manifest(
    *,
    input_dir: Path,
    output_dir: Path,
    num_experts: int,
    converted: dict[str, Any],
) -> None:
    """変換内容を後から追跡できる manifest を保存する。"""

    payload = {
        "source_adapter_dir": str(input_dir),
        "num_experts": num_experts,
        "target_parent_library": REMOTE_NEMOTRON_H_PARENT_LIBRARY,
        "target_parameters": REMOTE_NEMOTRON_H_TARGET_PARAMETERS,
        "num_tensors": len(converted),
        "num_parameters": sum(tensor.numel() for tensor in converted.values()),
    }
    (output_dir / "conversion_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
