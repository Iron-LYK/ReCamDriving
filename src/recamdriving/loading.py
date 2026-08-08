"""Memory-conscious model and VAE loading."""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from .checkpoint import load_state_dict, migrate_legacy_keys, uses_legacy_names
from .constants import WAN_VAE_FILENAME, WAN_VAE_REPO_ID, WAN_VAE_REVISION
from .models import ReCamDrivingModel, WanVideoVAE


def resolve_vae_path(path: str | Path | None) -> Path:
    if path is not None:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Wan VAE checkpoint does not exist: {resolved}")
        return resolved
    downloaded = hf_hub_download(
        repo_id=WAN_VAE_REPO_ID,
        filename=WAN_VAE_FILENAME,
        revision=WAN_VAE_REVISION,
    )
    return Path(downloaded)


def load_recamdriving_model(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> ReCamDrivingModel:
    state_dict = load_state_dict(checkpoint_path)
    if uses_legacy_names(state_dict):
        warnings.warn(
            "Loading a legacy checkpoint with in-memory key migration. Publish weights with "
            "the migrated public parameter names.",
            stacklevel=2,
        )
        state_dict = migrate_legacy_keys(state_dict)

    # Parameters are materialized directly from the checkpoint; RoPE buffers are reset below.
    with torch.device("meta"):
        model = ReCamDrivingModel()
    incompatible = model.load_state_dict(state_dict, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict checkpoint load failed: {incompatible}")
    model = model.eval().requires_grad_(False).to(device=device, dtype=dtype)

    # ``Module.to(dtype=...)`` casts complex buffers to real tensors. Rebuild RoPE
    # after the parameter cast so its imaginary component is preserved.
    model.reset_rotary_frequencies(device=device)
    return model


def load_wan_vae(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> WanVideoVAE:
    try:
        payload = torch.load(
            Path(checkpoint_path), map_location="cpu", mmap=True, weights_only=True
        )
    except TypeError:
        payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    converted = WanVideoVAE.state_dict_converter().from_civitai(payload)
    vae = WanVideoVAE()
    incompatible = vae.load_state_dict(converted, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict Wan VAE load failed: {incompatible}")
    return vae.eval().requires_grad_(False).to(device=device, dtype=dtype)
