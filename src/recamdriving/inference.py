"""Single-sample inference entry point for ReCamDriving."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import torch

from .camera import validate_lateral_offset
from .condition_adapters.gaussianstorm import validate_condition_metadata_offset
from .pipeline import PipelineConfig, ReCamDrivingPipeline
from .video import load_video_tensor, save_video, validate_video_pair

LOGGER = logging.getLogger("recamdriving")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python infer",
        description="Generate a target video with the ReCamDriving checkpoint.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable detailed logs.")
    parser.add_argument(
        "--source-video",
        required=True,
        help="Clean video from the original trajectory.",
    )
    parser.add_argument(
        "--condition-video",
        required=True,
        help="3DGS rendering from the target trajectory.",
    )
    parser.add_argument(
        "--lateral-offset-m",
        required=True,
        type=float,
        help="Signed condition offset in meters: positive is right, negative is left.",
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("RECAMDRIVING_CHECKPOINT"),
        help="Path to ReCamDriving.ckpt (or set RECAMDRIVING_CHECKPOINT).",
    )
    parser.add_argument(
        "--wan-vae",
        default=os.environ.get("RECAMDRIVING_WAN_VAE"),
        help="Path to Wan2.1_VAE.pth. Downloads the pinned file when omitted.",
    )
    parser.add_argument("--output", required=True, help="Output MP4 path.")
    parser.add_argument("--steps", type=int, default=50, help="Denoising steps (default: 50).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an output video that already exists.",
    )
    return parser


def _run_inference(args: argparse.Namespace) -> int:
    if not args.checkpoint:
        raise ValueError("--checkpoint or RECAMDRIVING_CHECKPOINT is required")
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    source_path = Path(args.source_video).expanduser().resolve()
    condition_path = Path(args.condition_video).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    vae_path = Path(args.wan_vae).expanduser().resolve() if args.wan_vae else None
    output_path = Path(args.output).expanduser().resolve()
    offset = validate_lateral_offset(args.lateral_offset_m)

    _validate_inputs(source_path, condition_path, offset)
    _validate_output_path(
        output_path,
        source_path=source_path,
        condition_path=condition_path,
        checkpoint_path=checkpoint_path,
        vae_path=vae_path,
        overwrite=args.overwrite,
    )

    device = _validate_device(args.device)
    LOGGER.info("Loading ReCamDriving checkpoint and Wan VAE")
    pipeline = ReCamDrivingPipeline.from_pretrained(
        checkpoint_path,
        vae_path=vae_path,
        device=device,
    )
    config = PipelineConfig(num_inference_steps=args.steps, seed=args.seed)

    LOGGER.info("Encoding source video: %s", source_path)
    source_latents = pipeline.encode_video(load_video_tensor(source_path))
    LOGGER.info("Encoding rendering condition: %s", condition_path)
    condition_latents = pipeline.encode_video(load_video_tensor(condition_path))
    frames = pipeline.generate_from_latents(
        source_latents,
        condition_latents,
        offset,
        config=config,
    )
    saved_path = save_video(frames, output_path)
    print(f"saved: {saved_path}")
    return 0


def _validate_inputs(source_path: Path, condition_path: Path, offset: float) -> None:
    validate_condition_metadata_offset(condition_path, offset)
    source, condition = validate_video_pair(source_path, condition_path)
    LOGGER.info(
        "source=%d frames %dx%d, condition=%d frames %dx%d, offset=%+.2f m",
        source.frame_count,
        source.width,
        source.height,
        condition.frame_count,
        condition.width,
        condition.height,
        offset,
    )


def _validate_output_path(
    output_path: Path,
    *,
    source_path: Path,
    condition_path: Path,
    checkpoint_path: Path,
    vae_path: Path | None,
    overwrite: bool,
) -> None:
    protected_paths = {source_path, condition_path, checkpoint_path}
    if vae_path is not None:
        protected_paths.add(vae_path)
    if output_path in protected_paths:
        raise ValueError(f"output path collides with an input artifact: {output_path}")
    if output_path.suffix.lower() != ".mp4":
        raise ValueError(f"output video must use the .mp4 suffix: {output_path}")
    if output_path.exists() and not overwrite:
        raise ValueError(f"output already exists; pass --overwrite to replace it: {output_path}")


def _validate_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("inference requires an NVIDIA CUDA device with BF16 support")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device index {device_index} is unavailable; "
            f"visible device count is {torch.cuda.device_count()}"
        )
    with torch.cuda.device(device_index):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"CUDA device {device_index} does not support BF16 inference")
    return device


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    try:
        return _run_inference(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 2
