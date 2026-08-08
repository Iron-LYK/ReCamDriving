"""Checkpoint loading and one-time legacy key migration."""

from __future__ import annotations

import os
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import torch

LEGACY_COMPONENT_RENAMES = {
    "cam_encoder": "camera_pose_encoder",
    "projector": "self_attention_output_projection",
    "projector_2": "rendering_attention_output_projection",
    "self_attn_2": "rendering_attention",
    "modulation_2": "rendering_attention_gate",
    "norm4": "rendering_condition_norm",
    "frame_emb": "frame_embedding",
}


def load_state_dict(path: str | Path) -> OrderedDict[str, torch.Tensor]:
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if isinstance(payload, Mapping) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(f"checkpoint is not a non-empty state dict: {checkpoint_path}")
    if not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in payload.items()
    ):
        raise ValueError(f"checkpoint contains unsupported entries: {checkpoint_path}")
    return OrderedDict(payload.items())


def uses_legacy_names(state_dict: Mapping[str, torch.Tensor]) -> bool:
    legacy_names = LEGACY_COMPONENT_RENAMES.keys()
    return any(any(part in legacy_names for part in key.split(".")) for key in state_dict)


def migrate_legacy_keys(
    state_dict: Mapping[str, torch.Tensor],
) -> OrderedDict[str, torch.Tensor]:
    """Rename only ReCamDriving-specific components; preserve native Wan keys."""
    migrated: OrderedDict[str, torch.Tensor] = OrderedDict()
    for old_key, tensor in state_dict.items():
        parts = old_key.split(".")
        new_parts = [LEGACY_COMPONENT_RENAMES.get(part, part) for part in parts]
        new_key = ".".join(new_parts)
        if new_key in migrated:
            raise ValueError(f"checkpoint migration produced duplicate key: {new_key}")
        migrated[new_key] = tensor
    return migrated


def convert_checkpoint(
    source: str | Path,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    source_path = Path(source).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    if source_path == destination_path:
        raise ValueError("source and destination checkpoints must differ")
    if destination_path.exists() and not overwrite:
        raise FileExistsError(
            f"destination checkpoint already exists: {destination_path}; "
            "pass --overwrite to replace it"
        )

    state_dict = load_state_dict(source_path)
    if not uses_legacy_names(state_dict):
        raise ValueError("source checkpoint already uses the public parameter names")
    migrated = migrate_legacy_keys(state_dict)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.",
        suffix=".tmp",
        dir=destination_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(migrated, temporary_path)
        os.replace(temporary_path, destination_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination_path
