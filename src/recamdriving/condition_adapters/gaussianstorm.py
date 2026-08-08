"""Build a ReCamDriving condition from independent GaussianSTORM rollouts.

The adapter consumes only rendered images or videos. GaussianSTORM remains an external
project governed by its own license; this module does not import, vendor, or copy its
source code. Each rollout is described by an explicit list of global frame indices:

.. code-block:: json

    {
      "format_version": 1,
      "lateral_offset_m": 3.0,
      "coordinate_convention": {
        "frame": "source_camera_local",
        "axis": "x",
        "positive_direction": "right",
        "negative_direction": "left",
        "unit": "meter"
      },
      "output": {"start_frame": 0, "frame_count": 121},
      "rollouts": [
        {
          "id": "window-000",
          "path": "rollouts/window-000.mp4",
          "frame_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                            10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        }
      ]
    }

Image directories may additionally provide a ``files`` list. Without it, files must
have decimal stems (for example ``000.png``) so their local order is unambiguous.

Alternatively, a flat aggregate directory can replace ``rollouts`` with
``"assembled_frames": {"path": "frames_shift_+3.0m"}``. In that mode, every direct
child must be a supported image whose decimal stem is its global frame index.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from ..constants import FRAME_COUNT, HEIGHT, OUTPUT_FPS, WIDTH

ROLLOUT_FRAME_COUNT = 20
FORMAT_VERSION = 1
ADAPTER_NAME = "gaussianstorm-condition"
ADAPTER_VERSION = 1
COORDINATE_CONVENTION = {
    "frame": "source_camera_local",
    "axis": "x",
    "positive_direction": "right",
    "negative_direction": "left",
    "unit": "meter",
}
IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})
VIDEO_SUFFIXES = frozenset({".avi", ".mkv", ".mov", ".mp4", ".webm"})
_DECIMAL_STEM = re.compile(r"^[0-9]+$")


class GaussianStormAdapterError(ValueError):
    """Base exception for invalid rollout inputs."""


class GaussianStormMetadataError(GaussianStormAdapterError):
    """Raised when recognized condition metadata is invalid or inconsistent."""


class ManifestError(GaussianStormAdapterError):
    """Raised when the rollout manifest is invalid."""


class AmbiguousFrameError(GaussianStormAdapterError):
    """Raised when frame indices and rendered content disagree."""


class MissingFrameError(GaussianStormAdapterError):
    """Raised when the requested 121-frame range is not complete."""


@dataclass(frozen=True)
class RolloutSpec:
    rollout_id: str
    path: Path
    display_path: str
    frame_indices: tuple[int, ...]
    files: tuple[str, ...] | None = None


@dataclass(frozen=True)
class AssembledFramesSpec:
    path: Path
    display_path: str


@dataclass(frozen=True)
class AssemblySpec:
    manifest_path: Path
    lateral_offset_m: float
    start_frame: int
    rollouts: tuple[RolloutSpec, ...]
    assembled_frames: AssembledFramesSpec | None


@dataclass(frozen=True)
class PreparedRollout:
    spec: RolloutSpec
    kind: str
    files: tuple[Path, ...] = ()


@dataclass(frozen=True)
class PreparedAssembledFrames:
    spec: AssembledFramesSpec
    files: tuple[Path, ...]
    frame_indices: tuple[int, ...]


@dataclass(frozen=True)
class SourceFrame:
    source_id: str
    source_kind: str
    frame_index: int
    source_position: int
    image: Image.Image
    source_file: str | None


@dataclass
class RegisteredFrame:
    frame_index: int
    pixels: np.ndarray
    provenance: list[dict[str, Any]] = field(default_factory=list)


def validate_condition_metadata_offset(
    condition_video: str | Path,
    lateral_offset_m: float,
) -> None:
    """Validate the declared offset against recognized same-stem adapter metadata."""
    video_path = Path(condition_video).expanduser().resolve()
    metadata_path = video_path.with_suffix(".json")
    if not metadata_path.exists():
        return

    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise GaussianStormMetadataError(
            f"failed to read same-stem condition metadata {metadata_path}: {error}"
        ) from error

    if not isinstance(document, dict):
        return
    adapter = document.get("adapter")
    if not isinstance(adapter, dict) or adapter.get("name") != ADAPTER_NAME:
        return

    if (
        type(document.get("format_version")) is not int
        or document["format_version"] != FORMAT_VERSION
    ):
        raise GaussianStormMetadataError(
            f"recognized GaussianSTORM condition metadata {metadata_path} must declare "
            f"format_version: {FORMAT_VERSION}"
        )
    if type(adapter.get("version")) is not int or adapter["version"] != ADAPTER_VERSION:
        raise GaussianStormMetadataError(
            f"recognized GaussianSTORM condition metadata {metadata_path} must declare "
            f"adapter.version: {ADAPTER_VERSION}"
        )
    if document.get("coordinate_convention") != COORDINATE_CONVENTION:
        raise GaussianStormMetadataError(
            f"recognized GaussianSTORM condition metadata {metadata_path} has an invalid "
            "coordinate_convention"
        )

    raw_offset = document.get("lateral_offset_m")
    if isinstance(raw_offset, bool) or not isinstance(raw_offset, int | float):
        raise GaussianStormMetadataError(
            f"recognized GaussianSTORM condition metadata {metadata_path} must declare a finite "
            "lateral_offset_m"
        )
    metadata_offset = float(raw_offset)
    if not math.isfinite(metadata_offset):
        raise GaussianStormMetadataError(
            f"recognized GaussianSTORM condition metadata {metadata_path} must declare a finite "
            "lateral_offset_m"
        )

    requested_offset = float(lateral_offset_m)
    if metadata_offset != requested_offset:
        raise GaussianStormMetadataError(
            f"lateral_offset_m {requested_offset:+g} does not match GaussianSTORM condition "
            f"metadata {metadata_offset:+g} in {metadata_path}"
        )


def load_rollout_manifest(path: str | Path) -> AssemblySpec:
    """Load and validate a GaussianSTORM rollout manifest."""
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise ManifestError(f"manifest does not exist: {manifest_path}")

    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"failed to read manifest {manifest_path}: {error}") from error

    if (
        not isinstance(document, dict)
        or type(document.get("format_version")) is not int
        or document["format_version"] != FORMAT_VERSION
    ):
        raise ManifestError(f"manifest must be a mapping with format_version: {FORMAT_VERSION}")

    raw_offset = document.get("lateral_offset_m")
    if isinstance(raw_offset, bool) or not isinstance(raw_offset, int | float):
        raise ManifestError("manifest.lateral_offset_m must be a finite number")
    lateral_offset_m = float(raw_offset)
    if not math.isfinite(lateral_offset_m):
        raise ManifestError("manifest.lateral_offset_m must be a finite number")
    if document.get("coordinate_convention") != COORDINATE_CONVENTION:
        raise ManifestError(
            "manifest.coordinate_convention must declare source_camera_local x, "
            "positive-right, in meters"
        )

    output = document.get("output")
    if not isinstance(output, dict):
        raise ManifestError("manifest.output must be a mapping")
    start_frame = _strict_int(output.get("start_frame"), "manifest.output.start_frame")
    if start_frame < 0:
        raise ManifestError("manifest.output.start_frame must be non-negative")
    frame_count = _strict_int(output.get("frame_count"), "manifest.output.frame_count")
    if frame_count != FRAME_COUNT:
        raise ManifestError(f"manifest.output.frame_count must be {FRAME_COUNT}, got {frame_count}")

    root = manifest_path.parent
    has_rollouts = "rollouts" in document
    has_assembled_frames = "assembled_frames" in document
    if has_rollouts == has_assembled_frames:
        raise ManifestError("manifest must contain exactly one of rollouts or assembled_frames")

    assembled_frames: AssembledFramesSpec | None = None
    rollout_ids: set[str] = set()
    rollouts: list[RolloutSpec] = []
    if has_assembled_frames:
        item = document["assembled_frames"]
        if not isinstance(item, dict) or set(item) != {"path"}:
            raise ManifestError("manifest.assembled_frames must contain only path")
        raw_path = item["path"]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ManifestError("manifest.assembled_frames.path must be a non-empty string")
        display_path = raw_path.strip()
        assembled_frames = AssembledFramesSpec(
            path=_resolve_assembled_source_path(root, display_path),
            display_path=display_path,
        )
    else:
        rollout_items = document["rollouts"]
        if not isinstance(rollout_items, list) or not rollout_items:
            raise ManifestError("manifest.rollouts must be a non-empty list")
        for rollout_position, item in enumerate(rollout_items):
            label = f"manifest.rollouts[{rollout_position}]"
            if not isinstance(item, dict):
                raise ManifestError(f"{label} must be a mapping")

            rollout_id = item.get("id")
            if not isinstance(rollout_id, str) or not rollout_id.strip():
                raise ManifestError(f"{label}.id must be a non-empty string")
            rollout_id = rollout_id.strip()
            if rollout_id in rollout_ids:
                raise ManifestError(f"duplicate rollout id: {rollout_id!r}")
            rollout_ids.add(rollout_id)

            raw_path = item.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ManifestError(f"{label}.path must be a non-empty string")
            display_path = raw_path.strip()

            raw_indices = item.get("frame_indices")
            if not isinstance(raw_indices, list) or len(raw_indices) != ROLLOUT_FRAME_COUNT:
                raise ManifestError(
                    f"{label}.frame_indices must contain exactly {ROLLOUT_FRAME_COUNT} integers"
                )
            frame_indices = tuple(
                _strict_int(value, f"{label}.frame_indices[{index}]")
                for index, value in enumerate(raw_indices)
            )
            if any(index < 0 for index in frame_indices):
                raise ManifestError(f"{label}.frame_indices must be non-negative")
            if len(set(frame_indices)) != ROLLOUT_FRAME_COUNT:
                raise ManifestError(f"{label}.frame_indices must be unique within a rollout")

            raw_files = item.get("files")
            files: tuple[str, ...] | None = None
            if raw_files is not None:
                if not isinstance(raw_files, list) or len(raw_files) != ROLLOUT_FRAME_COUNT:
                    raise ManifestError(
                        f"{label}.files must contain exactly {ROLLOUT_FRAME_COUNT} paths"
                    )
                parsed_files: list[str] = []
                for file_position, value in enumerate(raw_files):
                    if not isinstance(value, str) or not value.strip():
                        raise ManifestError(f"{label}.files[{file_position}] must be a path string")
                    relative = Path(value.strip())
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ManifestError(
                            f"{label}.files[{file_position}] must stay inside the rollout directory"
                        )
                    parsed_files.append(relative.as_posix())
                if len(set(parsed_files)) != ROLLOUT_FRAME_COUNT:
                    raise ManifestError(f"{label}.files must not contain duplicates")
                files = tuple(parsed_files)

            rollouts.append(
                RolloutSpec(
                    rollout_id=rollout_id,
                    path=_resolve_source_path(root, display_path),
                    display_path=display_path,
                    frame_indices=frame_indices,
                    files=files,
                )
            )

    return AssemblySpec(
        manifest_path=manifest_path,
        lateral_offset_m=lateral_offset_m,
        start_frame=start_frame,
        rollouts=tuple(rollouts),
        assembled_frames=assembled_frames,
    )


def build_condition_video(
    manifest: str | Path,
    output_video: str | Path,
    *,
    metadata_path: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Assemble, validate, and export one 121-frame condition video."""
    spec = load_rollout_manifest(manifest)
    video_path = Path(output_video).expanduser().resolve()
    metadata = (
        Path(metadata_path).expanduser().resolve()
        if metadata_path is not None
        else video_path.with_suffix(".json")
    )
    _validate_output_paths(spec, video_path, metadata, overwrite=overwrite)

    registry: dict[int, RegisteredFrame] = {}
    rollout_metadata: list[dict[str, Any]] = []
    assembled_frames_metadata: dict[str, Any] | None = None
    deduplicated_indices: set[int] = set()

    if spec.assembled_frames is not None:
        prepared_assembled = _prepare_assembled_frames(spec.assembled_frames)
        assembled_frames_metadata = _assembled_frames_metadata(prepared_assembled)
        for source_frame in _iter_assembled_source_frames(prepared_assembled):
            _register_source_frame(
                registry,
                deduplicated_indices,
                source_frame,
            )
    else:
        for rollout_spec in spec.rollouts:
            prepared = _prepare_rollout(rollout_spec)
            rollout_metadata.append(_rollout_metadata(prepared))
            for source_frame in _iter_source_frames(prepared):
                _register_source_frame(
                    registry,
                    deduplicated_indices,
                    source_frame,
                )

    expected_indices = tuple(range(spec.start_frame, spec.start_frame + FRAME_COUNT))
    missing_indices = [index for index in expected_indices if index not in registry]
    if missing_indices:
        raise MissingFrameError(
            "inputs do not cover the requested 121-frame range; missing frame indices: "
            + _summarize_indices(missing_indices)
        )

    selected_frames = [registry[index] for index in expected_indices]
    ignored_indices = sorted(set(registry).difference(expected_indices))
    video_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)

    temporary_video = _temporary_path(video_path, ".tmp.mp4")
    temporary_metadata = _temporary_path(metadata, ".tmp.json")
    try:
        _write_video(selected_frames, temporary_video)
        _validate_encoded_video(temporary_video)
        payload = _build_metadata(
            spec=spec,
            output_video=video_path,
            metadata_path=metadata,
            rollout_metadata=rollout_metadata,
            assembled_frames_metadata=assembled_frames_metadata,
            selected_frames=selected_frames,
            deduplicated_indices=sorted(deduplicated_indices),
            ignored_indices=ignored_indices,
        )
        with temporary_metadata.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")

        os.replace(temporary_video, video_path)
        os.replace(temporary_metadata, metadata)
    finally:
        temporary_video.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)

    return video_path, metadata


def _strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{label} must be an integer")
    return value


def _resolve_source_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _resolve_assembled_source_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    candidate = root / path if not path.is_absolute() else path
    return Path(os.path.abspath(candidate))


def _register_source_frame(
    registry: dict[int, RegisteredFrame],
    deduplicated_indices: set[int],
    source_frame: SourceFrame,
) -> None:
    pixels = _preprocess_image(source_frame.image)
    provenance = {
        "source_id": source_frame.source_id,
        "source_kind": source_frame.source_kind,
        "source_position": source_frame.source_position,
        "source_file": source_frame.source_file,
    }

    existing = registry.get(source_frame.frame_index)
    if existing is not None:
        if not np.array_equal(existing.pixels, pixels):
            previous = existing.provenance[0]
            raise AmbiguousFrameError(
                f"frame index {source_frame.frame_index} has conflicting content from "
                f"sources {previous['source_id']!r} and {source_frame.source_id!r}"
            )
        existing.provenance.append(provenance)
        deduplicated_indices.add(source_frame.frame_index)
        return

    registry[source_frame.frame_index] = RegisteredFrame(
        frame_index=source_frame.frame_index,
        pixels=pixels,
        provenance=[provenance],
    )


def _validate_output_paths(
    spec: AssemblySpec,
    video_path: Path,
    metadata_path: Path,
    *,
    overwrite: bool,
) -> None:
    if video_path.suffix.lower() != ".mp4":
        raise GaussianStormAdapterError("output video must use the .mp4 suffix")
    if metadata_path.suffix.lower() != ".json":
        raise GaussianStormAdapterError("metadata must use the .json suffix")
    if len({spec.manifest_path, video_path, metadata_path}) != 3:
        raise GaussianStormAdapterError("manifest, output video, and metadata paths must differ")

    source_paths = [rollout.path for rollout in spec.rollouts]
    if spec.assembled_frames is not None:
        source_paths.append(spec.assembled_frames.path)
    destinations = (video_path, metadata_path)
    collisions = [
        destination
        for destination in destinations
        for source in source_paths
        if destination == source or (source.is_dir() and destination.is_relative_to(source))
    ]
    if collisions:
        raise GaussianStormAdapterError(
            "output artifacts must not overwrite or be written inside input sources: "
            + ", ".join(str(path) for path in collisions)
        )
    existing = [path for path in (video_path, metadata_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("output already exists: " + ", ".join(str(path) for path in existing))


def _prepare_rollout(spec: RolloutSpec) -> PreparedRollout:
    if spec.path.is_dir():
        files = _resolve_image_files(spec)
        return PreparedRollout(
            spec=spec,
            kind="image_directory",
            files=files,
        )

    if spec.path.is_file():
        if spec.files is not None:
            raise ManifestError(f"rollout {spec.rollout_id!r} uses files with a video source")
        if spec.path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ManifestError(
                f"rollout {spec.rollout_id!r} is not a supported video: {spec.display_path}"
            )
        return PreparedRollout(
            spec=spec,
            kind="video",
        )

    raise ManifestError(f"rollout source does not exist: {spec.display_path}")


def _prepare_assembled_frames(spec: AssembledFramesSpec) -> PreparedAssembledFrames:
    if not spec.path.is_dir() or spec.path.is_symlink():
        raise ManifestError(
            f"assembled_frames source must be a regular directory: {spec.display_path}"
        )

    entries = sorted(spec.path.iterdir(), key=lambda path: path.name)
    if not entries:
        raise ManifestError("assembled_frames directory must not be empty")

    indexed_files: list[tuple[int, Path]] = []
    seen_indices: dict[int, str] = {}
    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise ManifestError(
                "assembled_frames must be a flat directory containing only regular image files; "
                f"invalid entry: {entry.name}"
            )
        if entry.suffix.lower() not in IMAGE_SUFFIXES:
            raise ManifestError(
                "assembled_frames directory contains an unsupported file: " + entry.name
            )
        if not _DECIMAL_STEM.fullmatch(entry.stem):
            raise ManifestError(
                "assembled_frames image stems must be non-negative decimal global indices: "
                + entry.name
            )
        frame_index = int(entry.stem)
        previous = seen_indices.get(frame_index)
        if previous is not None:
            raise ManifestError(
                f"assembled_frames has duplicate numeric frame index {frame_index}: "
                f"{previous}, {entry.name}"
            )
        seen_indices[frame_index] = entry.name
        indexed_files.append((frame_index, entry.resolve()))

    indexed_files.sort(key=lambda item: item[0])
    frame_indices = tuple(item[0] for item in indexed_files)
    files = tuple(item[1] for item in indexed_files)

    return PreparedAssembledFrames(
        spec=spec,
        files=files,
        frame_indices=frame_indices,
    )


def _resolve_image_files(spec: RolloutSpec) -> tuple[Path, ...]:
    discovered = tuple(
        sorted(
            (
                path.resolve()
                for path in spec.path.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda path: path.relative_to(spec.path).as_posix(),
        )
    )
    if len(discovered) != ROLLOUT_FRAME_COUNT:
        raise ManifestError(
            f"rollout {spec.rollout_id!r} directory must contain exactly "
            f"{ROLLOUT_FRAME_COUNT} images, found {len(discovered)}"
        )

    if spec.files is not None:
        selected: list[Path] = []
        for relative in spec.files:
            path = (spec.path / relative).resolve()
            if not path.is_relative_to(spec.path) or not path.is_file():
                raise ManifestError(f"rollout {spec.rollout_id!r} image does not exist: {relative}")
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ManifestError(
                    f"rollout {spec.rollout_id!r} has an unsupported image: {relative}"
                )
            selected.append(path)
        if set(selected) != set(discovered):
            raise ManifestError(
                f"rollout {spec.rollout_id!r}.files must list every image exactly once"
            )
        return tuple(selected)

    invalid_names = [path.name for path in discovered if not _DECIMAL_STEM.fullmatch(path.stem)]
    if invalid_names:
        raise ManifestError(
            f"rollout {spec.rollout_id!r} must provide files because image names are not "
            "decimal frame positions: " + ", ".join(invalid_names[:3])
        )
    return tuple(sorted(discovered, key=lambda path: (int(path.stem), path.name)))


def _iter_source_frames(prepared: PreparedRollout) -> Iterator[SourceFrame]:
    if prepared.kind == "image_directory":
        for position, (path, frame_index) in enumerate(
            zip(
                prepared.files,
                prepared.spec.frame_indices,
                strict=True,
            )
        ):
            try:
                with Image.open(path) as image:
                    rgb = image.convert("RGB").copy()
            except (OSError, ValueError) as error:
                raise ManifestError(f"failed to decode image {path}: {error}") from error
            yield SourceFrame(
                source_id=prepared.spec.rollout_id,
                source_kind=prepared.kind,
                frame_index=frame_index,
                source_position=position,
                image=rgb,
                source_file=path.relative_to(prepared.spec.path).as_posix(),
            )
        return

    try:
        reader = imageio.get_reader(prepared.spec.path)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise ManifestError(
            "FFmpeg video support is unavailable; install the declared imageio-ffmpeg dependency"
        ) from error
    decoded = 0
    try:
        for position, array in enumerate(reader):
            if position >= ROLLOUT_FRAME_COUNT:
                decoded = position + 1
                break
            try:
                image = Image.fromarray(np.asarray(array)).convert("RGB")
            except (TypeError, ValueError) as error:
                raise ManifestError(
                    f"failed to decode frame {position} from {prepared.spec.display_path}: {error}"
                ) from error
            decoded = position + 1
            yield SourceFrame(
                source_id=prepared.spec.rollout_id,
                source_kind=prepared.kind,
                frame_index=prepared.spec.frame_indices[position],
                source_position=position,
                image=image,
                source_file=None,
            )
    except (IndexError, OSError, RuntimeError, ValueError) as error:
        if isinstance(error, ManifestError):
            raise
        raise ManifestError(
            f"failed to decode video {prepared.spec.display_path}: {error}"
        ) from error
    finally:
        reader.close()

    if decoded != ROLLOUT_FRAME_COUNT:
        raise ManifestError(
            f"rollout {prepared.spec.rollout_id!r} video must contain exactly "
            f"{ROLLOUT_FRAME_COUNT} frames, found {decoded}"
        )


def _iter_assembled_source_frames(
    prepared: PreparedAssembledFrames,
) -> Iterator[SourceFrame]:
    for position, (path, frame_index) in enumerate(
        zip(
            prepared.files,
            prepared.frame_indices,
            strict=True,
        )
    ):
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB").copy()
        except (OSError, ValueError) as error:
            raise ManifestError(f"failed to decode image {path}: {error}") from error
        yield SourceFrame(
            source_id="assembled_frames",
            source_kind="assembled_image_directory",
            frame_index=frame_index,
            source_position=position,
            image=rgb,
            source_file=path.name,
        )


def _preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    source_width, source_height = image.size
    if source_width <= 0 or source_height <= 0:
        raise GaussianStormAdapterError("decoded image has invalid dimensions")
    scale = max(WIDTH / source_width, HEIGHT / source_height)
    resized_width = round(source_width * scale)
    resized_height = round(source_height * scale)
    image = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    left = round((resized_width - WIDTH) / 2.0)
    top = round((resized_height - HEIGHT) / 2.0)
    image = image.crop((left, top, left + WIDTH, top + HEIGHT))
    pixels = np.asarray(image, dtype=np.uint8)
    if pixels.shape != (HEIGHT, WIDTH, 3):
        raise GaussianStormAdapterError(
            f"preprocessed frame has shape {pixels.shape}, expected {(HEIGHT, WIDTH, 3)}"
        )
    return np.ascontiguousarray(pixels)


def _rollout_metadata(prepared: PreparedRollout) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": prepared.spec.rollout_id,
        "path": prepared.spec.display_path,
        "kind": prepared.kind,
        "frame_count": ROLLOUT_FRAME_COUNT,
        "frame_indices": list(prepared.spec.frame_indices),
    }
    if prepared.kind == "image_directory":
        item["files"] = [path.relative_to(prepared.spec.path).as_posix() for path in prepared.files]
    return item


def _assembled_frames_metadata(prepared: PreparedAssembledFrames) -> dict[str, Any]:
    return {
        "kind": "assembled_image_directory",
        "path": prepared.spec.display_path,
        "frame_count": len(prepared.files),
        "files": [
            {
                "path": path.name,
                "frame_index": frame_index,
            }
            for path, frame_index in zip(
                prepared.files,
                prepared.frame_indices,
                strict=True,
            )
        ],
    }


def _temporary_path(destination: Path, suffix: str) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(name)


def _write_video(frames: Sequence[RegisteredFrame], path: Path) -> None:
    try:
        writer = imageio.get_writer(
            path,
            format="FFMPEG",
            mode="I",
            fps=OUTPUT_FPS,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise GaussianStormAdapterError(
            "FFmpeg video support is unavailable; install the declared imageio-ffmpeg dependency"
        ) from error
    try:
        for frame in frames:
            writer.append_data(frame.pixels)
    finally:
        writer.close()


def _validate_encoded_video(path: Path) -> None:
    reader = imageio.get_reader(path)
    try:
        frame_count = int(reader.count_frames())
        metadata = reader.get_meta_data()
        first_frame = reader.get_data(0)
    except Exception as error:
        raise GaussianStormAdapterError(f"failed to validate encoded video: {error}") from error
    finally:
        reader.close()

    height, width = first_frame.shape[:2]
    fps = float(metadata.get("fps", 0.0))
    if frame_count != FRAME_COUNT or (height, width) != (HEIGHT, WIDTH):
        raise GaussianStormAdapterError(
            f"encoded video contract mismatch: frames={frame_count}, resolution={width}x{height}"
        )
    if abs(fps - OUTPUT_FPS) > 0.05:
        raise GaussianStormAdapterError(
            f"encoded video FPS mismatch: expected {OUTPUT_FPS}, got {fps:g}"
        )


def _build_metadata(
    *,
    spec: AssemblySpec,
    output_video: Path,
    metadata_path: Path,
    rollout_metadata: list[dict[str, Any]],
    assembled_frames_metadata: dict[str, Any] | None,
    selected_frames: Sequence[RegisteredFrame],
    deduplicated_indices: list[int],
    ignored_indices: list[int],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "adapter": {"name": ADAPTER_NAME, "version": ADAPTER_VERSION},
        "external_renderer": {
            "name": "GaussianSTORM",
            "integration": "rendered_frames_only",
            "source_code_included": False,
            "license_notice": "GaussianSTORM is external; consult its upstream license.",
        },
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "lateral_offset_m": spec.lateral_offset_m,
        "coordinate_convention": dict(COORDINATE_CONVENTION),
        "input_manifest": {
            "path": spec.manifest_path.name,
        },
        "input_mode": ("assembled_frames" if assembled_frames_metadata is not None else "rollouts"),
        "output": {
            "video": os.path.relpath(output_video, metadata_path.parent),
            "frame_start": spec.start_frame,
            "frame_end": spec.start_frame + FRAME_COUNT - 1,
            "frame_count": FRAME_COUNT,
            "width": WIDTH,
            "height": HEIGHT,
            "fps": OUTPUT_FPS,
        },
        "frames": [
            {
                "frame_index": frame.frame_index,
                "sources": frame.provenance,
            }
            for frame in selected_frames
        ],
        "deduplicated_frame_indices": deduplicated_indices,
        "ignored_frame_indices": ignored_indices,
    }
    if assembled_frames_metadata is not None:
        payload["assembled_frames"] = assembled_frames_metadata
    else:
        payload["rollouts"] = rollout_metadata
    return payload


def _summarize_indices(indices: Sequence[int], limit: int = 20) -> str:
    rendered = ", ".join(str(index) for index in indices[:limit])
    if len(indices) > limit:
        rendered += f", ... ({len(indices)} total)"
    return rendered


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a ReCamDriving condition from rendered GaussianSTORM frames",
        epilog=(
            "GaussianSTORM is an external project with its own license. This adapter consumes "
            "only rendered frames and includes no GaussianSTORM source code."
        ),
    )
    parser.add_argument("--manifest", required=True, help="JSON input manifest")
    parser.add_argument("--output", required=True, help="output 121-frame MP4")
    parser.add_argument("--metadata", help="output JSON metadata (default: output with .json)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        video_path, metadata_path = build_condition_video(
            args.manifest,
            args.output,
            metadata_path=args.metadata,
            overwrite=args.overwrite,
        )
    except (GaussianStormAdapterError, FileExistsError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"condition video: {video_path}")
    print(f"metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
