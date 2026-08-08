"""Video inspection, preprocessing, and export utilities."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from .constants import FRAME_COUNT, HEIGHT, OUTPUT_FPS, WIDTH


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    frame_count: int
    width: int
    height: int
    fps: float | None


def inspect_video(path: str | Path) -> VideoInfo:
    video_path = Path(path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"video does not exist: {video_path}")

    reader = imageio.get_reader(video_path)
    try:
        frame_count = int(reader.count_frames())
        metadata = reader.get_meta_data()
        first_frame = reader.get_data(0)
    except Exception as error:
        raise ValueError(f"failed to inspect video {video_path}: {error}") from error
    finally:
        reader.close()

    fps_value = metadata.get("fps")
    fps = float(fps_value) if fps_value is not None else None
    height, width = first_frame.shape[:2]
    return VideoInfo(video_path, frame_count, width, height, fps)


def validate_video_pair(
    source_path: str | Path, condition_path: str | Path
) -> tuple[VideoInfo, VideoInfo]:
    source = inspect_video(source_path)
    condition = inspect_video(condition_path)
    errors: list[str] = []

    if source.frame_count < FRAME_COUNT:
        errors.append(
            f"source has {source.frame_count} frames; at least {FRAME_COUNT} are required"
        )
    if condition.frame_count < FRAME_COUNT:
        errors.append(
            f"condition has {condition.frame_count} frames; at least {FRAME_COUNT} are required"
        )
    if source.fps and condition.fps and abs(source.fps - condition.fps) > 0.01:
        errors.append(
            f"source and condition FPS differ ({source.fps:g} vs {condition.fps:g}); "
            "the videos must be frame-aligned"
        )
    if errors:
        raise ValueError("invalid inference inputs:\n- " + "\n- ".join(errors))
    return source, condition


def load_video_tensor(path: str | Path, *, start_frame: int = 0) -> torch.Tensor:
    """Load 121 consecutive frames as ``[1, 3, 121, 480, 832]`` in ``[-1, 1]``."""
    if start_frame < 0:
        raise ValueError("start_frame must be non-negative")
    info = inspect_video(path)
    if info.frame_count < start_frame + FRAME_COUNT:
        raise ValueError(
            f"{info.path} has {info.frame_count} frames, but frames "
            f"{start_frame}:{start_frame + FRAME_COUNT} were requested"
        )

    reader = imageio.get_reader(info.path)
    frames: list[torch.Tensor] = []
    try:
        for frame_index in range(start_frame, start_frame + FRAME_COUNT):
            array = reader.get_data(frame_index)
            frames.append(preprocess_frame(Image.fromarray(array)))
    finally:
        reader.close()

    video = torch.stack(frames, dim=1)
    return video.unsqueeze(0)


def preprocess_frame(image: Image.Image) -> torch.Tensor:
    """Apply the resize-and-center-crop operation used during model development."""
    image = image.convert("RGB")
    source_width, source_height = image.size
    scale = max(WIDTH / source_width, HEIGHT / source_height)
    resized_height = round(source_height * scale)
    resized_width = round(source_width * scale)
    image = tvf.resize(
        image,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    image = tvf.center_crop(image, [HEIGHT, WIDTH])
    tensor = tvf.pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)
    return tensor.mul_(2.0).sub_(1.0)


def tensor_to_frames(video: torch.Tensor) -> list[Image.Image]:
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(f"expected [3, T, H, W] tensor, got {tuple(video.shape)}")
    if not torch.isfinite(video).all().item():
        raise ValueError("video tensor contains NaN or infinite values")
    frames = video.permute(1, 2, 3, 0).float()
    arrays = ((frames + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return [Image.fromarray(frame) for frame in arrays]


def save_video(frames: Sequence[Image.Image], path: str | Path, *, fps: int = OUTPUT_FPS) -> Path:
    output_path = Path(path).expanduser().resolve()
    _validate_output_frames(frames)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError(f"output video must use the .mp4 suffix: {output_path}")
    if isinstance(fps, bool) or not isinstance(fps, int | float):
        raise TypeError("fps must be a positive number")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(frame.convert("RGB")) for frame in frames]
    temporary_path = _temporary_video_path(output_path)
    try:
        imageio.mimsave(
            temporary_path,
            arrays,
            format="FFMPEG",
            fps=fps,
            macro_block_size=1,
            quality=5,
        )
        _validate_encoded_video(temporary_path, expected_fps=float(fps))
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path


def _validate_output_frames(frames: Sequence[Image.Image]) -> None:
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"expected {FRAME_COUNT} output frames, got {len(frames)}")

    expected_size = (WIDTH, HEIGHT)
    for index, frame in enumerate(frames):
        if not isinstance(frame, Image.Image):
            raise TypeError(f"output frame {index} must be a PIL image")
        if frame.size != expected_size:
            raise ValueError(
                f"output frame {index} has size {frame.width}x{frame.height}; "
                f"expected {WIDTH}x{HEIGHT}"
            )


def _temporary_video_path(output_path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".mp4",
        dir=output_path.parent,
    )
    os.close(descriptor)
    return Path(name)


def _validate_encoded_video(path: Path, *, expected_fps: float) -> None:
    reader = None
    decoded_frames = 0
    try:
        reader = imageio.get_reader(path)
        metadata = reader.get_meta_data()
        for index, frame in enumerate(reader):
            if frame.ndim != 3 or frame.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(
                    f"encoded frame {index} has shape {frame.shape}; expected {(HEIGHT, WIDTH, 3)}"
                )
            decoded_frames += 1
    except Exception as error:
        raise ValueError(f"failed to validate encoded video {path}: {error}") from error
    finally:
        if reader is not None:
            reader.close()

    if decoded_frames != FRAME_COUNT:
        raise ValueError(f"encoded video has {decoded_frames} frames; expected {FRAME_COUNT}")

    encoded_fps = metadata.get("fps")
    if encoded_fps is None or not np.isfinite(encoded_fps):
        raise ValueError("encoded video does not report a finite FPS")
    if abs(float(encoded_fps) - expected_fps) > 0.05:
        raise ValueError(f"encoded video has FPS {float(encoded_fps):g}; expected {expected_fps:g}")
