from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import pytest
import torch
from PIL import Image

import recamdriving.video as video_module
from recamdriving.constants import FRAME_COUNT, HEIGHT, WIDTH
from recamdriving.video import save_video, tensor_to_frames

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


def _output_frames() -> list[Image.Image]:
    frame = Image.new("RGB", (WIDTH, HEIGHT), color=(32, 64, 96))
    return [frame] * FRAME_COUNT


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_tensor_to_frames_rejects_non_finite_values(invalid_value: float) -> None:
    video = torch.zeros(3, 2, 4, 5)
    video[1, 1, 2, 3] = invalid_value

    with pytest.raises(ValueError, match="NaN or infinite"):
        tensor_to_frames(video)


@requires_ffmpeg
def test_save_video_writes_valid_complete_mp4(tmp_path: Path) -> None:
    output = tmp_path / "result.mp4"

    saved_path = save_video(_output_frames(), output, fps=12)

    assert saved_path == output.resolve()
    assert output.is_file()
    reader = imageio.get_reader(output)
    try:
        decoded_frames = 0
        for frame in reader:
            assert frame.shape == (HEIGHT, WIDTH, 3)
            decoded_frames += 1
        metadata = reader.get_meta_data()
    finally:
        reader.close()
    assert decoded_frames == FRAME_COUNT
    assert metadata["fps"] == pytest.approx(12.0, abs=0.05)


def test_save_video_rejects_wrong_frame_count(tmp_path: Path) -> None:
    output = tmp_path / "result.mp4"

    with pytest.raises(ValueError, match=f"expected {FRAME_COUNT} output frames"):
        save_video(_output_frames()[:-1], output)

    assert not output.exists()


def test_save_video_rejects_wrong_frame_dimensions(tmp_path: Path) -> None:
    output = tmp_path / "result.mp4"
    frames = _output_frames()
    frames[17] = Image.new("RGB", (WIDTH - 1, HEIGHT))

    with pytest.raises(ValueError, match=r"frame 17.*expected 832x480"):
        save_video(frames, output)

    assert not output.exists()


def test_encoder_failure_cleans_temporary_file_and_preserves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.mp4"
    output.write_bytes(b"existing output")
    temporary_paths: list[Path] = []

    def fail_encoding(path: Path, *_args: object, **kwargs: object) -> None:
        temporary_path = Path(path)
        temporary_paths.append(temporary_path)
        temporary_path.write_bytes(b"partial output")
        assert kwargs["quality"] == 5
        raise RuntimeError("simulated encoder failure")

    monkeypatch.setattr(video_module.imageio, "mimsave", fail_encoding)

    with pytest.raises(RuntimeError, match="simulated encoder failure"):
        save_video(_output_frames(), output)

    assert output.read_bytes() == b"existing output"
    assert temporary_paths and not temporary_paths[0].exists()


def test_validation_failure_cleans_temporary_file_and_preserves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.mp4"
    output.write_bytes(b"existing output")
    temporary_paths: list[Path] = []

    def fake_encoding(path: Path, *_args: object, **_kwargs: object) -> None:
        temporary_path = Path(path)
        temporary_paths.append(temporary_path)
        temporary_path.write_bytes(b"encoded output")

    def fail_validation(path: Path, *, expected_fps: float) -> None:
        assert path == temporary_paths[0]
        assert expected_fps == 24.0
        raise ValueError("simulated validation failure")

    monkeypatch.setattr(video_module.imageio, "mimsave", fake_encoding)
    monkeypatch.setattr(video_module, "_validate_encoded_video", fail_validation)

    with pytest.raises(ValueError, match="simulated validation failure"):
        save_video(_output_frames(), output)

    assert output.read_bytes() == b"existing output"
    assert temporary_paths and not temporary_paths[0].exists()
