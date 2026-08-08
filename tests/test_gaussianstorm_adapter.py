from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
from PIL import Image

from recamdriving.condition_adapters.gaussianstorm import (
    AmbiguousFrameError,
    GaussianStormAdapterError,
    GaussianStormMetadataError,
    ManifestError,
    MissingFrameError,
    build_condition_video,
    validate_condition_metadata_offset,
)

try:
    import imageio_ffmpeg

    imageio_ffmpeg.get_ffmpeg_exe()
    FFMPEG_AVAILABLE = True
except (ImportError, RuntimeError):
    FFMPEG_AVAILABLE = False

requires_ffmpeg = pytest.mark.skipif(
    not FFMPEG_AVAILABLE,
    reason="imageio-ffmpeg is required for MP4 integration tests",
)


def _frame(index: int, *, variant: int = 0) -> np.ndarray:
    color = np.array(
        [
            (index * 17 + variant * 31) % 256,
            (index * 43 + variant * 47) % 256,
            (index * 97 + variant * 59) % 256,
        ],
        dtype=np.uint8,
    )
    pixels = np.empty((12, 20, 3), dtype=np.uint8)
    pixels[:] = color
    pixels[index % pixels.shape[0], :, :] = (color + np.array([1, 3, 7])) % 256
    return pixels


def _image_rollout(
    root: Path,
    rollout_id: str,
    frame_indices: list[int],
    *,
    variants: dict[int, int] | None = None,
) -> dict[str, object]:
    directory = root / rollout_id
    directory.mkdir()
    variants = variants or {}
    for position, frame_index in enumerate(frame_indices):
        Image.fromarray(_frame(frame_index, variant=variants.get(position, 0))).save(
            directory / f"{position:03d}.png"
        )
    return {
        "id": rollout_id,
        "path": directory.name,
        "frame_indices": frame_indices,
    }


def _write_manifest(
    root: Path,
    rollouts: list[dict[str, object]],
    *,
    lateral_offset_m: float = 3.0,
) -> Path:
    path = root / "rollouts.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "lateral_offset_m": lateral_offset_m,
                "coordinate_convention": {
                    "frame": "source_camera_local",
                    "axis": "x",
                    "positive_direction": "right",
                    "negative_direction": "left",
                    "unit": "meter",
                },
                "output": {"start_frame": 0, "frame_count": 121},
                "rollouts": rollouts,
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_assembled_manifest(
    root: Path,
    assembled_frames: dict[str, object],
    *,
    start_frame: int = 0,
    include_rollouts: bool = False,
) -> Path:
    payload: dict[str, object] = {
        "format_version": 1,
        "lateral_offset_m": 3.0,
        "coordinate_convention": {
            "frame": "source_camera_local",
            "axis": "x",
            "positive_direction": "right",
            "negative_direction": "left",
            "unit": "meter",
        },
        "output": {"start_frame": start_frame, "frame_count": 121},
        "assembled_frames": assembled_frames,
    }
    if include_rollouts:
        payload["rollouts"] = []
    path = root / "assembled.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _assembled_directory(root: Path, indices: range | list[int]) -> Path:
    directory = root / "frames_shift_+3.0m"
    directory.mkdir()
    for frame_index in indices:
        Image.fromarray(_frame(frame_index)).save(directory / f"{frame_index:03d}.png")
    return directory


def _condition_metadata(*, lateral_offset_m: object = 3.0) -> dict[str, object]:
    return {
        "format_version": 1,
        "adapter": {"name": "gaussianstorm-condition", "version": 1},
        "lateral_offset_m": lateral_offset_m,
        "coordinate_convention": {
            "frame": "source_camera_local",
            "axis": "x",
            "positive_direction": "right",
            "negative_direction": "left",
            "unit": "meter",
        },
    }


def _complete_image_rollouts(root: Path) -> list[dict[str, object]]:
    return [
        _image_rollout(root, f"window-{start:03d}", list(range(start, start + 20)))
        for start in (0, 18, 36, 54, 72, 90, 108)
    ]


def test_validates_recognized_condition_metadata_offset(tmp_path: Path) -> None:
    condition = tmp_path / "condition.mp4"
    condition.with_suffix(".json").write_text(json.dumps(_condition_metadata()), encoding="utf-8")

    validate_condition_metadata_offset(condition, 3.0)

    with pytest.raises(GaussianStormMetadataError, match=r"-3.*metadata \+3"):
        validate_condition_metadata_offset(condition, -3.0)


def test_ignores_absent_or_unrecognized_condition_metadata(tmp_path: Path) -> None:
    condition = tmp_path / "condition.mp4"
    validate_condition_metadata_offset(condition, 3.0)

    condition.with_suffix(".json").write_text(
        json.dumps({"adapter": {"name": "another-renderer"}, "lateral_offset_m": -3.0}),
        encoding="utf-8",
    )
    validate_condition_metadata_offset(condition, 3.0)


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ("{", "failed to read same-stem condition metadata"),
        (
            json.dumps(_condition_metadata(lateral_offset_m="right")),
            "must declare a finite lateral_offset_m",
        ),
        (
            json.dumps({**_condition_metadata(), "format_version": 2}),
            "must declare format_version: 1",
        ),
    ],
)
def test_rejects_malformed_recognized_condition_metadata(
    tmp_path: Path, payload: str, error: str
) -> None:
    condition = tmp_path / "condition.mp4"
    condition.with_suffix(".json").write_text(payload, encoding="utf-8")

    with pytest.raises(GaussianStormMetadataError, match=error):
        validate_condition_metadata_offset(condition, 3.0)


@requires_ffmpeg
def test_builds_strict_condition_and_metadata(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, _complete_image_rollouts(tmp_path))
    output = tmp_path / "condition.mp4"

    video_path, metadata_path = build_condition_video(manifest, output)

    assert video_path == output
    assert metadata_path == output.with_suffix(".json")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert payload["output"] == {
        "video": "condition.mp4",
        "frame_start": 0,
        "frame_end": 120,
        "frame_count": 121,
        "width": 832,
        "height": 480,
        "fps": 24,
    }
    assert len(payload["frames"]) == 121
    assert payload["lateral_offset_m"] == 3.0
    assert payload["coordinate_convention"] == {
        "frame": "source_camera_local",
        "axis": "x",
        "positive_direction": "right",
        "negative_direction": "left",
        "unit": "meter",
    }
    assert payload["external_renderer"] == {
        "name": "GaussianSTORM",
        "integration": "rendered_frames_only",
        "source_code_included": False,
        "license_notice": "GaussianSTORM is external; consult its upstream license.",
    }
    assert payload["input_manifest"] == {"path": manifest.name}
    assert payload["rollouts"][0]["files"][0] == "000.png"
    assert payload["deduplicated_frame_indices"] == [
        18,
        19,
        36,
        37,
        54,
        55,
        72,
        73,
        90,
        91,
        108,
        109,
    ]
    assert payload["ignored_frame_indices"] == list(range(121, 128))

    reader = imageio.get_reader(output)
    try:
        assert reader.count_frames() == 121
        assert reader.get_data(0).shape[:2] == (480, 832)
        assert reader.get_meta_data()["fps"] == pytest.approx(24.0)
    finally:
        reader.close()


def test_rejects_conflicting_content_for_overlapping_index(tmp_path: Path) -> None:
    first = _image_rollout(tmp_path, "first", list(range(20)))
    second = _image_rollout(
        tmp_path,
        "second",
        list(range(20)),
        variants={5: 1},
    )
    manifest = _write_manifest(tmp_path, [first, second])

    with pytest.raises(AmbiguousFrameError, match="frame index 5 has conflicting content"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_requires_lateral_offset(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [_image_rollout(tmp_path, "window", list(range(20)))],
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    del payload["lateral_offset_m"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestError, match="lateral_offset_m must be a finite number"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_requires_positive_right_local_x_convention(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [_image_rollout(tmp_path, "window", list(range(20)))],
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["coordinate_convention"]["positive_direction"] = "left"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestError, match="positive-right"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_allows_identical_content_at_different_indices(tmp_path: Path) -> None:
    rollout = _image_rollout(tmp_path, "window", list(range(20)))
    first = tmp_path / "window" / "000.png"
    second = tmp_path / "window" / "001.png"
    second.write_bytes(first.read_bytes())
    manifest = _write_manifest(tmp_path, [rollout])

    with pytest.raises(MissingFrameError, match="missing frame indices: 20"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_rejects_gap_in_requested_range(tmp_path: Path) -> None:
    rollouts = _complete_image_rollouts(tmp_path)
    indices = rollouts[3]["frame_indices"]
    assert isinstance(indices, list)
    indices[6] = 128
    manifest = _write_manifest(tmp_path, rollouts)

    with pytest.raises(MissingFrameError, match="missing frame indices: 60"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


@requires_ffmpeg
def test_accepts_twenty_frame_video_rollout(tmp_path: Path) -> None:
    video = tmp_path / "window.mp4"
    writer = imageio.get_writer(
        video,
        fps=24,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
    )
    try:
        for index in range(20):
            writer.append_data(_frame(index))
    finally:
        writer.close()

    rollouts: list[dict[str, object]] = [
        {"id": "video", "path": video.name, "frame_indices": list(range(20))}
    ]
    rollouts.extend(
        _image_rollout(tmp_path, f"window-{start:03d}", list(range(start, start + 20)))
        for start in (20, 40, 60, 80, 100, 120)
    )
    manifest = _write_manifest(tmp_path, rollouts, lateral_offset_m=-2.0)

    _, metadata_path = build_condition_video(manifest, tmp_path / "condition.mp4")

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert payload["lateral_offset_m"] == -2.0
    assert payload["rollouts"][0]["kind"] == "video"
    assert payload["ignored_frame_indices"] == list(range(121, 140))


@requires_ffmpeg
def test_rejects_video_rollout_without_exactly_twenty_frames(tmp_path: Path) -> None:
    video = tmp_path / "window.mp4"
    writer = imageio.get_writer(
        video,
        fps=24,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
    )
    try:
        for index in range(19):
            writer.append_data(_frame(index))
    finally:
        writer.close()
    manifest = _write_manifest(
        tmp_path,
        [{"id": "video", "path": video.name, "frame_indices": list(range(20))}],
    )

    with pytest.raises(ManifestError, match="exactly 20 frames, found 19"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


@requires_ffmpeg
def test_builds_from_flat_assembled_image_directory(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, range(140))
    (directory / "002.png").rename(directory / "2.png")
    (directory / "010.png").rename(directory / "10.png")
    manifest = _write_assembled_manifest(tmp_path, {"path": directory.name})

    video_path, metadata_path = build_condition_video(manifest, tmp_path / "condition.mp4")

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert payload["input_mode"] == "assembled_frames"
    assert "rollouts" not in payload
    assembled = payload["assembled_frames"]
    assert assembled["kind"] == "assembled_image_directory"
    assert assembled["path"] == directory.name
    assert assembled["frame_count"] == 140
    assert len(assembled["files"]) == 140
    assert assembled["files"][0] == {
        "path": "000.png",
        "frame_index": 0,
    }
    assert assembled["files"][-1]["path"] == "139.png"
    assert assembled["files"][-1]["frame_index"] == 139
    assert assembled["files"][2]["path"] == "2.png"
    assert assembled["files"][10]["path"] == "10.png"

    assert payload["ignored_frame_indices"] == list(range(121, 140))

    reader = imageio.get_reader(video_path)
    try:
        assert reader.count_frames() == 121
        assert reader.get_data(120).shape[:2] == (480, 832)
        assert reader.get_meta_data()["fps"] == pytest.approx(24.0)
    finally:
        reader.close()


def test_assembled_frames_rejects_video_source(tmp_path: Path) -> None:
    video = tmp_path / "frames.mp4"
    video.write_bytes(b"not needed: directory validation happens first")
    manifest = _write_assembled_manifest(tmp_path, {"path": video.name})

    with pytest.raises(ManifestError, match="must be a regular directory"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_assembled_frames_rejects_directory_symlink(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, [0])
    link = tmp_path / "linked-frames"
    link.symlink_to(directory, target_is_directory=True)
    manifest = _write_assembled_manifest(tmp_path, {"path": link.name})

    with pytest.raises(ManifestError, match="must be a regular directory"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_assembled_frames_rejects_duplicate_numeric_index(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, [0])
    Image.fromarray(_frame(0)).save(directory / "0.png")
    manifest = _write_assembled_manifest(tmp_path, {"path": directory.name})

    with pytest.raises(ManifestError, match="duplicate numeric frame index 0"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_assembled_frames_rejects_non_decimal_name(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, [])
    Image.fromarray(_frame(0)).save(directory / "frame_000.png")
    manifest = _write_assembled_manifest(tmp_path, {"path": directory.name})

    with pytest.raises(ManifestError, match="non-negative decimal global indices"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_assembled_frames_rejects_unsupported_directory_entry(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, [0])
    (directory / "notes.txt").write_text("unexpected", encoding="utf-8")
    manifest = _write_assembled_manifest(tmp_path, {"path": directory.name})

    with pytest.raises(ManifestError, match="unsupported file: notes.txt"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


@pytest.mark.parametrize("extra_key", ["files", "frame_indices"])
def test_assembled_frames_rejects_explicit_mapping(tmp_path: Path, extra_key: str) -> None:
    directory = _assembled_directory(tmp_path, [0])
    manifest = _write_assembled_manifest(
        tmp_path,
        {"path": directory.name, extra_key: []},
    )

    with pytest.raises(ManifestError, match="must contain only path"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_manifest_rejects_both_input_modes(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, [0])
    manifest = _write_assembled_manifest(
        tmp_path,
        {"path": directory.name},
        include_rollouts=True,
    )

    with pytest.raises(ManifestError, match="exactly one of rollouts or assembled_frames"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_manifest_rejects_missing_input_mode(tmp_path: Path) -> None:
    manifest = _write_assembled_manifest(tmp_path, {"path": "unused"})
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    del payload["assembled_frames"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestError, match="exactly one of rollouts or assembled_frames"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_manifest_rejects_boolean_format_version(tmp_path: Path) -> None:
    manifest = _write_assembled_manifest(tmp_path, {"path": "unused"})
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["format_version"] = True
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ManifestError, match="format_version"):
        build_condition_video(manifest, tmp_path / "condition.mp4")


def test_output_cannot_replace_a_rollout_video_with_overwrite(tmp_path: Path) -> None:
    video = tmp_path / "rollout.mp4"
    video.write_bytes(b"input must remain untouched")
    manifest = _write_manifest(
        tmp_path,
        [{"id": "video", "path": video.name, "frame_indices": list(range(20))}],
    )

    with pytest.raises(GaussianStormAdapterError, match="must not overwrite"):
        build_condition_video(manifest, video, overwrite=True)
    assert video.read_bytes() == b"input must remain untouched"


def test_output_cannot_be_written_inside_assembled_directory(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, range(140))
    manifest = _write_assembled_manifest(tmp_path, {"path": directory.name})

    with pytest.raises(GaussianStormAdapterError, match="written inside input sources"):
        build_condition_video(manifest, directory / "condition.mp4", overwrite=True)


def test_assembled_frames_reports_gap_in_requested_range(tmp_path: Path) -> None:
    directory = _assembled_directory(tmp_path, [index for index in range(140) if index != 60])
    manifest = _write_assembled_manifest(tmp_path, {"path": directory.name})

    with pytest.raises(MissingFrameError, match="missing frame indices: 60"):
        build_condition_video(manifest, tmp_path / "condition.mp4")
