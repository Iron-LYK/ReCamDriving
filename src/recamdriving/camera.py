"""Camera-condition construction for supported lateral trajectories."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from .constants import FRAME_COUNT, LATENT_FRAMES, TRAINING_OFFSETS_METERS


def validate_lateral_offset(lateral_offset_m: float) -> float:
    """Validate and normalize the signed constant lateral offset."""
    if isinstance(lateral_offset_m, bool):
        raise ValueError("lateral_offset_m must be a finite number, not a boolean")
    try:
        offset = float(lateral_offset_m)
    except (TypeError, ValueError) as error:
        raise ValueError("lateral_offset_m must be a finite number") from error
    if not np.isfinite(offset):
        raise ValueError("lateral_offset_m must be a finite number")
    if offset not in TRAINING_OFFSETS_METERS:
        trained_offsets = ", ".join(f"{value:+g}" for value in TRAINING_OFFSETS_METERS)
        warnings.warn(
            f"The checkpoint was trained at the discrete offsets {{{trained_offsets}}} m; "
            f"{offset:+g} m is out of distribution and may produce unstable results.",
            stacklevel=2,
        )
    return offset


def build_lateral_camera_condition(
    lateral_offset_m: float,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Return target and source poses with shape ``[2 * 31, 12]``.

    The initial public checkpoint supports a constant lateral translation. Positive
    values mean right and negative values mean left. The 3DGS condition must have
    been rendered with the same signed offset.
    """
    lateral_offset_m = validate_lateral_offset(lateral_offset_m)

    target_from_source = np.eye(4, dtype=np.float32)
    target_from_source[0, 3] = lateral_offset_m
    target_pose = torch.from_numpy(target_from_source[:3]).reshape(1, 12)
    target_poses = target_pose.repeat(LATENT_FRAMES, 1)

    source_pose = torch.from_numpy(np.eye(4, dtype=np.float32)[:3]).reshape(1, 12)
    source_poses = source_pose.repeat(LATENT_FRAMES, 1)
    camera_condition = torch.cat((target_poses, source_poses), dim=0)

    expected_pose_frames = len(range(0, FRAME_COUNT, 4))
    if expected_pose_frames != LATENT_FRAMES:
        raise RuntimeError("camera and latent frame counts are inconsistent")
    return camera_condition.to(dtype=dtype)
