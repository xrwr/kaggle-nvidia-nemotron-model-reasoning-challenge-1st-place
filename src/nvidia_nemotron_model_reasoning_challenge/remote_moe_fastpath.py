from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


_REMOTE_MOE_FASTPATH_TELEMETRY_ENABLED = False
_REMOTE_MOE_FASTPATH_TELEMETRY: dict[str, int | None] = {}
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_ENABLED = False
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH: Path | None = None
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_STEPS: set[int] | None = None
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_MIN_DELTA_MB = 256
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_MAX_RECORDS_PER_STEP = 256
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CURRENT_STEP: int | None = None
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX = 0
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_RECORDS_IN_STEP = 0
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB: int | None = None
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB: int | None = None
_REMOTE_MOE_FASTPATH_MEMORY_PROBE_HOOK_HANDLES_ATTR = "_nm_memory_probe_hook_handles"


class RemoteMoeFastpathUnsupported(RuntimeError):
    """remote MoE fastpath で扱えない module 構造を表す。"""


def set_remote_moe_fastpath_telemetry_enabled(enabled: bool) -> None:
    """remote MoE fastpath の routing telemetry を有効化 / 無効化する。"""

    global _REMOTE_MOE_FASTPATH_TELEMETRY_ENABLED
    _REMOTE_MOE_FASTPATH_TELEMETRY_ENABLED = bool(enabled)
    if _REMOTE_MOE_FASTPATH_TELEMETRY_ENABLED:
        reset_remote_moe_fastpath_telemetry()


def reset_remote_moe_fastpath_telemetry() -> None:
    """現在の optimizer step 用 routing telemetry をリセットする。"""

    _REMOTE_MOE_FASTPATH_TELEMETRY.clear()
    _REMOTE_MOE_FASTPATH_TELEMETRY.update(
        {
            "moe_route_calls": 0,
            "moe_route_rows_sum": 0,
            "moe_route_rows_max": 0,
            "moe_route_active_experts_min": None,
            "moe_route_active_experts_max": 0,
            "moe_route_max_expert_count_max": 0,
            "moe_route_zero_experts_max": 0,
        }
    )


def collect_remote_moe_fastpath_telemetry() -> dict[str, int]:
    """現在の optimizer step で記録された routing telemetry を返す。"""

    if not _REMOTE_MOE_FASTPATH_TELEMETRY:
        reset_remote_moe_fastpath_telemetry()

    stats = dict(_REMOTE_MOE_FASTPATH_TELEMETRY)
    if stats["moe_route_active_experts_min"] is None:
        stats["moe_route_active_experts_min"] = 0
    return {key: int(value) for key, value in stats.items() if value is not None}


def configure_remote_moe_fastpath_memory_probe_from_env() -> None:
    """環境変数で指定された remote MoE memory probe を設定する。"""

    output_path = os.environ.get("NM_REMOTE_MOE_MEMORY_PROBE_PATH")
    if not output_path:
        set_remote_moe_fastpath_memory_probe_enabled(False)
        return

    steps = _parse_int_set_env("NM_REMOTE_MOE_MEMORY_PROBE_STEPS")
    min_delta_mb = int(os.environ.get("NM_REMOTE_MOE_MEMORY_PROBE_MIN_DELTA_MB", "256"))
    max_records_per_step = int(os.environ.get("NM_REMOTE_MOE_MEMORY_PROBE_MAX_RECORDS_PER_STEP", "256"))
    set_remote_moe_fastpath_memory_probe_enabled(
        True,
        output_path=Path(output_path),
        target_steps=steps,
        min_delta_mb=min_delta_mb,
        max_records_per_step=max_records_per_step,
    )


def set_remote_moe_fastpath_memory_probe_enabled(
    enabled: bool,
    *,
    output_path: Path | None = None,
    target_steps: set[int] | None = None,
    min_delta_mb: int = 256,
    max_records_per_step: int = 256,
) -> None:
    """remote MoE fastpath 内の CUDA memory 増分 probe を有効化 / 無効化する。"""

    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_ENABLED
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_STEPS
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MIN_DELTA_MB
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MAX_RECORDS_PER_STEP

    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_ENABLED = bool(enabled)
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH = output_path
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_STEPS = target_steps
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MIN_DELTA_MB = max(0, int(min_delta_mb))
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MAX_RECORDS_PER_STEP = max(1, int(max_records_per_step))

    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_ENABLED:
        if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH is None:
            raise ValueError("memory probe を有効化する場合は output_path が必要です。")
        _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH.write_text("", encoding="utf-8")


def set_remote_moe_fastpath_memory_probe_step(step: int | None) -> None:
    """現在の optimizer step を memory probe に伝える。"""

    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CURRENT_STEP
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_RECORDS_IN_STEP
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB

    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CURRENT_STEP = int(step) if step is not None else None
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX = 0
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_RECORDS_IN_STEP = 0
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB = None
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB = None


def _parse_int_set_env(name: str) -> set[int] | None:
    """カンマ区切り整数の環境変数を set にする。"""

    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return None
    values: set[int] = set()
    for part in raw_value.split(","):
        stripped = part.strip()
        if stripped:
            values.add(int(stripped))
    return values


def install_remote_nemotron_moe_fastpath(
    model: nn.Module,
    *,
    mode: str | None,
    validate: bool = False,
) -> dict[str, Any]:
    """Nemotron-H remote MoE に学習用 fastpath を差し込む。"""

    normalized_mode = _normalize_mode(mode)
    report: dict[str, Any] = {
        "enabled": normalized_mode != "off",
        "mode": normalized_mode,
        "validate": validate,
        "modules": [],
    }
    if normalized_mode == "off":
        return report

    if normalized_mode in {"packed_lora", "packed_lora_shared"} and not hasattr(torch, "_grouped_mm"):
        raise RemoteMoeFastpathUnsupported("torch._grouped_mm がないため packed_lora は使えません。")

    for module_name, module in model.named_modules():
        if type(module).__name__ != "NemotronHMOE":
            continue
        if hasattr(module, "_nm_fastpath_original_moe"):
            continue
        original_moe = module.moe
        if normalized_mode == "routing":
            module.moe = _make_routing_moe(module_name, module, original_moe, validate=validate)
            category = "routing"
        elif normalized_mode in {"packed_lora", "packed_lora_shared"}:
            state = _PackedMoeState(
                module_name=module_name,
                module=module,
                original_moe=original_moe,
                validate=validate,
                pack_trainable_lora=normalized_mode == "packed_lora_shared",
            )
            module.moe = state.make_patched_moe()
            module._nm_fastpath_state = state
            category = normalized_mode
        else:
            raise ValueError(f"未対応の remote_moe_fastpath mode です: {mode!r}")

        module._nm_fastpath_original_moe = original_moe
        report["modules"].append({"name": module_name, "class": type(module).__name__, "category": category})

    hook_report = install_remote_moe_memory_probe_hooks_from_env(model)
    if hook_report["enabled"]:
        report["memory_probe_hooks"] = hook_report

    print("REMOTE_MOE_FASTPATH_INSTALLED " + json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report


def install_remote_moe_memory_probe_hooks_from_env(model: nn.Module) -> dict[str, Any]:
    """環境変数で指定された module 境界 memory probe hook を差し込む。"""

    raw_hooks = os.environ.get("NM_REMOTE_MOE_MEMORY_PROBE_HOOKS")
    if raw_hooks is None or not raw_hooks.strip():
        return {"enabled": False, "hooks": []}

    requested_kinds = _parse_memory_probe_hook_kinds(raw_hooks)
    existing_handles = getattr(model, _REMOTE_MOE_FASTPATH_MEMORY_PROBE_HOOK_HANDLES_ATTR, None)
    if existing_handles:
        return {
            "enabled": True,
            "requested": sorted(requested_kinds),
            "hooks": [],
            "skipped": "already_installed",
        }

    handles = []
    installed: list[dict[str, str]] = []
    for module_name, module in model.named_modules():
        module_kind = _memory_probe_hook_kind(module_name, module)
        if module_kind is None:
            continue
        if "all" not in requested_kinds and module_kind not in requested_kinds:
            continue
        handles.append(module.register_forward_pre_hook(_make_memory_probe_forward_pre_hook(module_name, module_kind)))
        handles.append(module.register_forward_hook(_make_memory_probe_forward_hook(module_name, module_kind)))
        if module_kind == "causal_lm":
            _install_memory_probe_forward_wrapper(module, module_name, module_kind)
        installed.append({"name": module_name, "kind": module_kind, "class": type(module).__name__})

    setattr(model, _REMOTE_MOE_FASTPATH_MEMORY_PROBE_HOOK_HANDLES_ATTR, handles)
    report = {
        "enabled": True,
        "requested": sorted(requested_kinds),
        "hooks": installed,
    }
    print("REMOTE_MOE_MEMORY_PROBE_HOOKS_INSTALLED " + json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report


def _parse_memory_probe_hook_kinds(raw_hooks: str) -> set[str]:
    """hook 指定の別名を正規化する。"""

    aliases = {
        "all": "all",
        "block": "block",
        "blocks": "block",
        "moe": "moe_module",
        "moe_module": "moe_module",
        "moe_forward": "moe_module",
        "shared": "shared_experts",
        "shared_experts": "shared_experts",
        "gate": "gate",
        "router": "gate",
        "head": "lm_head",
        "lm_head": "lm_head",
        "norm": "final_norm",
        "norm_f": "final_norm",
        "final_norm": "final_norm",
        "backbone": "backbone",
        "causal_lm": "causal_lm",
        "model": "causal_lm",
    }
    kinds: set[str] = set()
    for part in raw_hooks.split(","):
        stripped = part.strip().lower()
        if not stripped:
            continue
        if stripped not in aliases:
            raise ValueError(f"未知の NM_REMOTE_MOE_MEMORY_PROBE_HOOKS 指定です: {stripped!r}")
        kinds.add(aliases[stripped])
    if not kinds:
        raise ValueError("NM_REMOTE_MOE_MEMORY_PROBE_HOOKS が空です。")
    return kinds


def _memory_probe_hook_kind(module_name: str, module: nn.Module) -> str | None:
    """probe hook を置く対象 module 種別を返す。"""

    class_name = type(module).__name__
    if class_name == "NemotronHBlock":
        return "block"
    if class_name == "NemotronHMOE":
        return "moe_module"
    if class_name == "NemotronHTopkRouter":
        return "gate"
    if module_name.endswith(".shared_experts") and class_name == "NemotronHMLP":
        return "shared_experts"
    if module_name.endswith(".lm_head") and isinstance(module, nn.Linear):
        return "lm_head"
    if module_name.endswith(".backbone.norm_f") and class_name == "NemotronHRMSNorm":
        return "final_norm"
    if class_name == "NemotronHModel":
        return "backbone"
    if class_name == "NemotronHForCausalLM":
        return "causal_lm"
    return None


def _make_memory_probe_forward_pre_hook(module_name: str, module_kind: str):
    """forward 開始時の probe hook を作る。"""

    def hook(_module: nn.Module, _inputs: tuple[Any, ...]) -> None:
        _record_remote_moe_memory_probe(
            f"{module_kind}_forward_begin",
            module_name=module_name,
            call_index=None,
            input_shape=_first_tensor_shape(_inputs),
            force=True,
        )

    return hook


def _make_memory_probe_forward_hook(module_name: str, module_kind: str):
    """forward 終了時の probe hook を作る。"""

    def hook(_module: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
        _record_remote_moe_memory_probe(
            f"{module_kind}_forward_end",
            module_name=module_name,
            call_index=None,
            input_shape=_first_tensor_shape(_inputs),
            output_shape=_first_tensor_shape(_output),
            force=True,
        )

    return hook


def _install_memory_probe_forward_wrapper(module: nn.Module, module_name: str, module_kind: str) -> None:
    """hook が呼ばれない direct forward 呼び出し用に forward method を包む。"""

    if hasattr(module, "_nm_memory_probe_original_forward"):
        return
    original_forward = module.forward

    def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        _record_remote_moe_memory_probe(
            f"{module_kind}_method_begin",
            module_name=module_name,
            call_index=None,
            input_shape=_first_tensor_shape({"args": args, "kwargs": kwargs}),
            force=True,
        )
        output = original_forward(*args, **kwargs)
        _record_remote_moe_memory_probe(
            f"{module_kind}_method_end",
            module_name=module_name,
            call_index=None,
            input_shape=_first_tensor_shape({"args": args, "kwargs": kwargs}),
            output_shape=_first_tensor_shape(output),
            force=True,
        )
        return output

    module._nm_memory_probe_original_forward = original_forward
    module.forward = wrapped_forward


def _first_tensor_shape(value: Any) -> list[int] | None:
    """入れ子構造から最初の tensor shape を取り出す。"""

    if isinstance(value, torch.Tensor):
        return [int(size) for size in value.shape]
    if isinstance(value, dict):
        for nested_value in value.values():
            shape = _first_tensor_shape(nested_value)
            if shape is not None:
                return shape
        return None
    if isinstance(value, (list, tuple)):
        for nested_value in value:
            shape = _first_tensor_shape(nested_value)
            if shape is not None:
                return shape
        return None
    for attr_name in ("logits", "last_hidden_state", "loss"):
        nested_value = getattr(value, attr_name, None)
        shape = _first_tensor_shape(nested_value)
        if shape is not None:
            return shape
    return None


def _normalize_mode(mode: str | None) -> str:
    if mode is None:
        return "off"
    normalized = str(mode).strip().lower()
    if normalized in {"", "0", "false", "none", "off", "disabled"}:
        return "off"
    if normalized in {"routing", "route", "routing_only"}:
        return "routing"
    if normalized in {"packed", "packed_lora", "grouped_lora", "grouped"}:
        return "packed_lora"
    if normalized in {"packed_lora_shared", "packed_shared", "shared_lora", "shared"}:
        return "packed_lora_shared"
    raise ValueError(f"未知の remote_moe_fastpath mode です: {mode!r}")


def _make_routing_moe(module_name: str, module: Any, original_moe: Any, *, validate: bool):
    def patched_moe(hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor):
        routing = _build_sorted_routing(
            hidden_states=hidden_states,
            topk_indices=topk_indices,
            topk_weights=topk_weights,
            num_experts=len(module.experts),
        )
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        start = 0
        for expert_idx, count_tensor in enumerate(routing.counts):
            count = int(count_tensor.item())
            expert = module.experts[expert_idx]
            end = start + count
            if count > 0:
                token_indices = routing.sorted_token_indices[start:end]
                expert_weights = routing.sorted_weights[start:end]
                expert_input = hidden_states[token_indices]
                expert_output = expert(expert_input)
                final_hidden_states.index_add_(0, token_indices, expert_output * expert_weights.unsqueeze(-1))
            else:
                expert_dtype = expert.down_proj.weight.dtype
                dummy_out = expert(torch.zeros_like(hidden_states[0]).unsqueeze(0).to(expert_dtype))
                final_hidden_states = final_hidden_states + dummy_out
            start = end

        output = final_hidden_states.type(hidden_states.dtype)
        _validate_once(
            enabled=validate,
            module=module,
            module_name=module_name,
            original_moe=original_moe,
            output=output,
            hidden_states=hidden_states,
            topk_indices=topk_indices,
            topk_weights=topk_weights,
        )
        return output

    return patched_moe


@dataclass(slots=True)
class _SortedRouting:
    sorted_token_indices: torch.Tensor
    sorted_weights: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor


def _build_sorted_routing(
    *,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
) -> _SortedRouting:
    top_k = int(topk_indices.shape[-1])
    flat_experts = topk_indices.reshape(-1)
    route_count = int(flat_experts.numel())
    route_ids = torch.arange(route_count, device=hidden_states.device, dtype=torch.long)
    sorted_experts, order = torch.sort(flat_experts)
    sorted_route_ids = route_ids[order]
    sorted_token_indices = torch.div(sorted_route_ids, top_k, rounding_mode="floor")
    counts = torch.bincount(sorted_experts, minlength=num_experts)
    offsets = torch.cumsum(counts, dim=0).to(torch.int32)
    sorted_weights = topk_weights.reshape(-1)[order]
    _record_remote_moe_routing_telemetry(counts=counts, route_count=route_count)
    return _SortedRouting(
        sorted_token_indices=sorted_token_indices,
        sorted_weights=sorted_weights,
        counts=counts,
        offsets=offsets,
    )


def _record_remote_moe_routing_telemetry(*, counts: torch.Tensor, route_count: int) -> None:
    """routing 分布を optimizer step 単位で集計する。診断時のみ有効にする。"""

    if not _REMOTE_MOE_FASTPATH_TELEMETRY_ENABLED:
        return
    if not _REMOTE_MOE_FASTPATH_TELEMETRY:
        reset_remote_moe_fastpath_telemetry()

    with torch.no_grad():
        active_experts = int(torch.count_nonzero(counts).item())
        max_expert_count = int(counts.max().item()) if counts.numel() else 0
    zero_experts = int(counts.numel()) - active_experts

    stats = _REMOTE_MOE_FASTPATH_TELEMETRY
    stats["moe_route_calls"] = int(stats["moe_route_calls"] or 0) + 1
    stats["moe_route_rows_sum"] = int(stats["moe_route_rows_sum"] or 0) + int(route_count)
    stats["moe_route_rows_max"] = max(int(stats["moe_route_rows_max"] or 0), int(route_count))
    previous_min = stats["moe_route_active_experts_min"]
    stats["moe_route_active_experts_min"] = (
        active_experts if previous_min is None else min(int(previous_min), active_experts)
    )
    stats["moe_route_active_experts_max"] = max(int(stats["moe_route_active_experts_max"] or 0), active_experts)
    stats["moe_route_max_expert_count_max"] = max(
        int(stats["moe_route_max_expert_count_max"] or 0),
        max_expert_count,
    )
    stats["moe_route_zero_experts_max"] = max(int(stats["moe_route_zero_experts_max"] or 0), zero_experts)


def _start_remote_moe_memory_probe_call() -> int | None:
    """memory probe 対象 step なら MoE call index を進めて返す。"""

    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX

    if not _is_remote_moe_memory_probe_active():
        return None
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX += 1
    return _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX


def _is_remote_moe_memory_probe_active() -> bool:
    """現在の step が memory probe 記録対象かを返す。"""

    if not _REMOTE_MOE_FASTPATH_MEMORY_PROBE_ENABLED:
        return False
    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH is None:
        return False
    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CURRENT_STEP is None:
        return False
    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_STEPS is None:
        return True
    return _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CURRENT_STEP in _REMOTE_MOE_FASTPATH_MEMORY_PROBE_STEPS


def _record_remote_moe_memory_probe(
    event: str,
    *,
    module_name: str,
    call_index: int | None,
    projection_name: str | None = None,
    route_count: int | None = None,
    rows_max: int | None = None,
    input_shape: list[int] | None = None,
    output_shape: list[int] | None = None,
    force: bool = False,
) -> None:
    """大きな CUDA memory 増分だけを JSONL に記録する。"""

    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_RECORDS_IN_STEP
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB
    global _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB

    if not _is_remote_moe_memory_probe_active():
        return
    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH is None:
        return
    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_RECORDS_IN_STEP >= _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MAX_RECORDS_PER_STEP and not force:
        return
    if not torch.cuda.is_available():
        return

    device_index = int(torch.cuda.current_device())
    allocated_mb = int(round(torch.cuda.memory_allocated(device_index) / 1024 / 1024))
    reserved_mb = int(round(torch.cuda.memory_reserved(device_index) / 1024 / 1024))
    max_allocated_mb = int(round(torch.cuda.max_memory_allocated(device_index) / 1024 / 1024))
    max_reserved_mb = int(round(torch.cuda.max_memory_reserved(device_index) / 1024 / 1024))
    delta_allocated_mb = (
        None
        if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB is None
        else allocated_mb - _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB
    )
    delta_reserved_mb = (
        None
        if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB is None
        else reserved_mb - _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB
    )

    should_record = force
    if delta_reserved_mb is not None and abs(delta_reserved_mb) >= _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MIN_DELTA_MB:
        should_record = True
    if delta_allocated_mb is not None and abs(delta_allocated_mb) >= _REMOTE_MOE_FASTPATH_MEMORY_PROBE_MIN_DELTA_MB:
        should_record = True
    if _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB is None:
        should_record = True

    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_ALLOCATED_MB = allocated_mb
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_LAST_RESERVED_MB = reserved_mb
    if not should_record:
        return

    record = {
        "step": _REMOTE_MOE_FASTPATH_MEMORY_PROBE_CURRENT_STEP,
        "call_index": call_index,
        "event": event,
        "module": module_name,
        "projection": projection_name,
        "route_count": route_count,
        "rows_max": rows_max,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "allocated_mb": allocated_mb,
        "reserved_mb": reserved_mb,
        "max_allocated_mb": max_allocated_mb,
        "max_reserved_mb": max_reserved_mb,
        "delta_allocated_mb": delta_allocated_mb,
        "delta_reserved_mb": delta_reserved_mb,
    }
    with _REMOTE_MOE_FASTPATH_MEMORY_PROBE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    _REMOTE_MOE_FASTPATH_MEMORY_PROBE_RECORDS_IN_STEP += 1


class _PackedMoeState:
    def __init__(
        self,
        *,
        module_name: str,
        module: Any,
        original_moe: Any,
        validate: bool,
        pack_trainable_lora: bool,
    ) -> None:
        self.module_name = module_name
        self.module = module
        self.original_moe = original_moe
        self.validate = validate
        self.pack_trainable_lora = pack_trainable_lora
        self.validated = False
        self.packed = False
        self.up_weight: torch.Tensor | None = None
        self.down_weight: torch.Tensor | None = None
        self.up_bias: torch.Tensor | None = None
        self.down_bias: torch.Tensor | None = None
        self.packed_lora_weights: dict[tuple[str, str], torch.Tensor] = {}
        self.lora_scalings: dict[str, float | torch.Tensor] = {}
        if self.pack_trainable_lora:
            self._pack_trainable_lora_parameters()

    def make_patched_moe(self):
        def patched_moe(hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor):
            if hidden_states.device.type != "cuda":
                raise RemoteMoeFastpathUnsupported("packed_lora は CUDA tensor のみ対応です。")
            call_index = _start_remote_moe_memory_probe_call()
            _record_remote_moe_memory_probe(
                "moe_call_begin",
                module_name=self.module_name,
                call_index=call_index,
                force=call_index == 1,
            )
            self._ensure_packed(hidden_states)
            _record_remote_moe_memory_probe(
                "after_ensure_packed",
                module_name=self.module_name,
                call_index=call_index,
            )
            routing = _build_sorted_routing(
                hidden_states=hidden_states,
                topk_indices=topk_indices,
                topk_weights=topk_weights,
                num_experts=len(self.module.experts),
            )
            route_count = int(routing.sorted_token_indices.numel())
            rows_max = int(routing.counts.max().item()) if _is_remote_moe_memory_probe_active() and routing.counts.numel() else None
            _record_remote_moe_memory_probe(
                "after_build_routing",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            expert_input = hidden_states[routing.sorted_token_indices]
            _record_remote_moe_memory_probe(
                "after_expert_input_gather",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            up_output = self._project("up_proj", expert_input, routing.offsets, routing.counts)
            _record_remote_moe_memory_probe(
                "after_up_project",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            activated = self.module.experts[0].act_fn(up_output)
            _record_remote_moe_memory_probe(
                "after_activation",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            down_output = self._project("down_proj", activated, routing.offsets, routing.counts)
            _record_remote_moe_memory_probe(
                "after_down_project",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            weighted_output = down_output * routing.sorted_weights.unsqueeze(-1)
            _record_remote_moe_memory_probe(
                "after_weighted_output",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
            _record_remote_moe_memory_probe(
                "after_final_hidden_states_alloc",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
            )
            final_hidden_states.index_add_(0, routing.sorted_token_indices, weighted_output)
            output = final_hidden_states.type(hidden_states.dtype)
            _record_remote_moe_memory_probe(
                "moe_call_end",
                module_name=self.module_name,
                call_index=call_index,
                route_count=route_count,
                rows_max=rows_max,
                force=True,
            )
            _validate_once(
                enabled=self.validate and not self.validated,
                module=self.module,
                module_name=self.module_name,
                original_moe=self.original_moe,
                output=output,
                hidden_states=hidden_states,
                topk_indices=topk_indices,
                topk_weights=topk_weights,
            )
            self.validated = True
            return output

        return patched_moe

    def _ensure_packed(self, hidden_states: torch.Tensor) -> None:
        if (
            self.packed
            and self.up_weight is not None
            and self.down_weight is not None
            and self.up_weight.device == hidden_states.device
            and self.down_weight.device == hidden_states.device
        ):
            return

        with torch.no_grad():
            _record_remote_moe_memory_probe("before_pack_base_up", module_name=self.module_name, call_index=None, force=True)
            self.up_weight, self.up_bias = self._pack_base_projection("up_proj")
            _record_remote_moe_memory_probe("after_pack_base_up", module_name=self.module_name, call_index=None, force=True)
            self.down_weight, self.down_bias = self._pack_base_projection("down_proj")
            _record_remote_moe_memory_probe("after_pack_base_down", module_name=self.module_name, call_index=None, force=True)
            self.packed = True

    def _pack_base_projection(self, projection_name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        base_layers = [_base_linear(getattr(expert, projection_name)) for expert in self.module.experts]
        weights = []
        biases = []
        has_bias = base_layers[0].bias is not None
        for expert_idx, base_layer in enumerate(base_layers):
            weight = base_layer.weight
            if weight.requires_grad:
                raise RemoteMoeFastpathUnsupported(
                    f"{self.module_name}.experts.{expert_idx}.{projection_name} の base weight が trainable です。"
                )
            if not weight.is_cuda:
                raise RemoteMoeFastpathUnsupported("packed_lora は CUDA 上で pack してください。")
            weights.append(weight.detach())
            if has_bias:
                if base_layer.bias is None:
                    raise RemoteMoeFastpathUnsupported(f"{projection_name} の bias 有無が expert 間で不一致です。")
                biases.append(base_layer.bias.detach())
            elif base_layer.bias is not None:
                raise RemoteMoeFastpathUnsupported(f"{projection_name} の bias 有無が expert 間で不一致です。")

        packed_weight = torch.stack(weights, dim=0).contiguous()
        packed_bias = torch.stack(biases, dim=0).contiguous() if has_bias else None
        for expert_idx, base_layer in enumerate(base_layers):
            base_layer.weight = nn.Parameter(packed_weight[expert_idx], requires_grad=False)
            if has_bias and packed_bias is not None:
                base_layer.bias = nn.Parameter(packed_bias[expert_idx], requires_grad=False)
        return packed_weight, packed_bias

    def _pack_trainable_lora_parameters(self) -> None:
        """expert LoRA を forward 用の packed Parameter に置き換える。"""

        for projection_name in ("up_proj", "down_proj"):
            lora_pairs = self._require_uniform_lora_pairs(projection_name)
            if lora_pairs is None:
                continue

            scaling_values = [pair.scaling for pair in lora_pairs]
            if all(scaling == scaling_values[0] for scaling in scaling_values):
                self.lora_scalings[projection_name] = scaling_values[0]
            else:
                scaling_tensor = torch.tensor(
                    scaling_values,
                    device=lora_pairs[0].lora_a.device,
                    dtype=torch.float32,
                )
                self.module.register_buffer(
                    f"_nm_expert_scale_{projection_name}",
                    scaling_tensor,
                    persistent=False,
                )
                self.lora_scalings[projection_name] = scaling_tensor

            self._pack_trainable_lora_side(
                projection_name=projection_name,
                side="A",
                weights=[pair.lora_a for pair in lora_pairs],
                modules=[pair.module.lora_A[pair.adapter] for pair in lora_pairs],
            )
            self._pack_trainable_lora_side(
                projection_name=projection_name,
                side="B",
                weights=[pair.lora_b for pair in lora_pairs],
                modules=[pair.module.lora_B[pair.adapter] for pair in lora_pairs],
            )

    def _pack_trainable_lora_side(
        self,
        *,
        projection_name: str,
        side: str,
        weights: list[torch.Tensor],
        modules: list[nn.Linear],
    ) -> None:
        """LoRA A/B の expert 群を 1 つの trainable Parameter として登録する。"""

        packed = nn.Parameter(torch.stack(weights, dim=0).contiguous())
        parameter_name = f"_nm_expert_pack_{projection_name}_{side.lower()}"
        self.module.register_parameter(parameter_name, packed)
        self.packed_lora_weights[(projection_name, side)] = packed

        for expert_idx, lora_module in enumerate(modules):
            # PEFT の保存経路には元の split expert key を見せる必要がある。
            # weight は packed Parameter の view にしておき、optimizer は packed 側だけを更新する。
            lora_module.weight = nn.Parameter(packed[expert_idx], requires_grad=False)

    def _require_uniform_lora_pairs(self, projection_name: str) -> list["_LoraPair"] | None:
        lora_pairs = [_extract_lora_pair(getattr(expert, projection_name)) for expert in self.module.experts]
        if all(pair is None for pair in lora_pairs):
            return None
        if any(pair is None for pair in lora_pairs):
            raise RemoteMoeFastpathUnsupported(f"{projection_name} の LoRA 有無が expert 間で不一致です。")
        return [pair for pair in lora_pairs if pair is not None]

    def _project(
        self,
        projection_name: str,
        input_tensor: torch.Tensor,
        offsets: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        if projection_name == "up_proj":
            weight = self.up_weight
            bias = self.up_bias
        elif projection_name == "down_proj":
            weight = self.down_weight
            bias = self.down_bias
        else:
            raise ValueError(f"未対応の projection です: {projection_name}")
        if weight is None:
            raise RuntimeError(f"{projection_name} が pack されていません。")

        projection_input = input_tensor.to(weight.dtype)
        _record_remote_moe_memory_probe(
            "after_projection_input_cast",
            module_name=self.module_name,
            call_index=_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX,
            projection_name=projection_name,
        )
        output = torch._grouped_mm(projection_input, weight.transpose(1, 2), offsets)
        _record_remote_moe_memory_probe(
            "after_base_grouped_mm",
            module_name=self.module_name,
            call_index=_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX,
            projection_name=projection_name,
        )
        if bias is not None:
            output = output + torch.repeat_interleave(bias, counts.to(torch.long), dim=0)

        lora = self._grouped_lora_delta(
            projection_name,
            input_tensor,
            offsets,
            counts,
            result_dtype=output.dtype,
        )
        if lora is not None:
            output = output + lora
            _record_remote_moe_memory_probe(
                "after_add_lora",
                module_name=self.module_name,
                call_index=_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX,
                projection_name=projection_name,
            )
        return output

    def _grouped_lora_delta(
        self,
        projection_name: str,
        input_tensor: torch.Tensor,
        offsets: torch.Tensor,
        counts: torch.Tensor,
        result_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.pack_trainable_lora:
            lora_a = self.packed_lora_weights.get((projection_name, "A"))
            lora_b = self.packed_lora_weights.get((projection_name, "B"))
            if lora_a is None or lora_b is None:
                return None
            scaling: float | torch.Tensor = self.lora_scalings[projection_name]
        else:
            typed_pairs = self._require_uniform_lora_pairs(projection_name)
            if typed_pairs is None:
                return None
            lora_a = torch.stack([pair.lora_a for pair in typed_pairs], dim=0)
            lora_b = torch.stack([pair.lora_b for pair in typed_pairs], dim=0)
            scaling_values = [pair.scaling for pair in typed_pairs]
            if all(value == scaling_values[0] for value in scaling_values):
                scaling = scaling_values[0]
            else:
                scaling = torch.tensor(scaling_values, device=input_tensor.device, dtype=result_dtype)

        lora_input = input_tensor.to(lora_a.dtype)
        hidden = torch._grouped_mm(lora_input, lora_a.transpose(1, 2), offsets)
        _record_remote_moe_memory_probe(
            "after_lora_a_grouped_mm",
            module_name=self.module_name,
            call_index=_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX,
            projection_name=projection_name,
        )
        delta = torch._grouped_mm(hidden, lora_b.transpose(1, 2), offsets)
        _record_remote_moe_memory_probe(
            "after_lora_b_grouped_mm",
            module_name=self.module_name,
            call_index=_REMOTE_MOE_FASTPATH_MEMORY_PROBE_CALL_INDEX,
            projection_name=projection_name,
        )

        if isinstance(scaling, float):
            delta = delta * scaling
        else:
            scalings = scaling.to(device=input_tensor.device, dtype=delta.dtype)
            delta = delta * torch.repeat_interleave(scalings, counts.to(torch.long), dim=0).unsqueeze(-1)
        return delta.to(result_dtype)


@dataclass(slots=True)
class _LoraPair:
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scaling: float
    module: Any
    adapter: str


def _base_linear(module: Any) -> nn.Linear:
    base_layer = getattr(module, "base_layer", module)
    if not isinstance(base_layer, nn.Linear):
        raise RemoteMoeFastpathUnsupported(f"nn.Linear ではない projection は未対応です: {type(base_layer).__name__}")
    return base_layer


def _extract_lora_pair(module: Any) -> _LoraPair | None:
    if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
        return None
    if getattr(module, "disable_adapters", False):
        return None
    if getattr(module, "merged", False):
        return None

    active_adapters = list(getattr(module, "active_adapters", []))
    lora_a_modules = getattr(module, "lora_A")
    available_adapters = [adapter for adapter in active_adapters if adapter in lora_a_modules]
    if not available_adapters:
        return None
    if len(available_adapters) != 1:
        raise RemoteMoeFastpathUnsupported(f"active adapter が複数あります: {available_adapters}")

    adapter = available_adapters[0]
    lora_variant = getattr(module, "lora_variant", {})
    if adapter in lora_variant:
        raise RemoteMoeFastpathUnsupported("vanilla LoRA 以外の variant は packed_lora 未対応です。")

    dropout = module.lora_dropout[adapter]
    dropout_p = float(getattr(dropout, "p", 0.0))
    if module.training and dropout_p != 0.0:
        raise RemoteMoeFastpathUnsupported("lora_dropout != 0 の training は packed_lora 未対応です。")

    return _LoraPair(
        lora_a=module.lora_A[adapter].weight,
        lora_b=module.lora_B[adapter].weight,
        scaling=float(module.scaling[adapter]),
        module=module,
        adapter=adapter,
    )


def _validate_once(
    *,
    enabled: bool,
    module: Any,
    module_name: str,
    original_moe: Any,
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> None:
    if not enabled:
        return
    with torch.no_grad():
        reference = original_moe(hidden_states.detach(), topk_indices.detach(), topk_weights.detach())
        diff = (reference.detach().float() - output.detach().float()).abs()
        record = {
            "module": module_name,
            "class": type(module).__name__,
            "shape": list(output.shape),
            "max_abs_diff": float(diff.max().item()) if diff.numel() else 0.0,
            "mean_abs_diff": float(diff.mean().item()) if diff.numel() else 0.0,
            "allclose_atol_1e_2_rtol_1e_2": bool(
                torch.allclose(reference.detach().float(), output.detach().float(), atol=1e-2, rtol=1e-2)
            ),
        }
    print("REMOTE_MOE_FASTPATH_VALIDATE " + json.dumps(record, ensure_ascii=False, sort_keys=True))
