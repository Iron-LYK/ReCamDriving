from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

from recamdriving.inference import (  # noqa: E402
    _run_inference,
    _validate_inputs,
    _validate_output_path,
    build_parser,
)

COORDINATE_CONVENTION = {
    "frame": "source_camera_local",
    "axis": "x",
    "positive_direction": "right",
    "negative_direction": "left",
    "unit": "meter",
}


def _adapter_metadata(*, lateral_offset_m: object = 3.0) -> dict[str, object]:
    return {
        "format_version": 1,
        "adapter": {"name": "gaussianstorm-condition", "version": 1},
        "lateral_offset_m": lateral_offset_m,
        "coordinate_convention": COORDINATE_CONVENTION,
    }


def _stub_video_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    info = SimpleNamespace(frame_count=121, width=832, height=480)
    monkeypatch.setattr("recamdriving.inference.validate_video_pair", lambda *_: (info, info))


def _inference_arguments(tmp_path: Path) -> list[str]:
    return [
        "--source-video",
        str(tmp_path / "source.mp4"),
        "--condition-video",
        str(tmp_path / "condition_left_3m.mp4"),
        "--lateral-offset-m",
        "-3",
        "--checkpoint",
        str(tmp_path / "ReCamDriving.ckpt"),
        "--output",
        str(tmp_path / "output.mp4"),
    ]


def test_parser_accepts_direct_inference_arguments(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(_inference_arguments(tmp_path))

    assert args.source_video == str(tmp_path / "source.mp4")
    assert args.condition_video == str(tmp_path / "condition_left_3m.mp4")
    assert args.lateral_offset_m == -3.0
    assert args.checkpoint == str(tmp_path / "ReCamDriving.ckpt")
    assert args.output == str(tmp_path / "output.mp4")
    assert parser.prog == "python infer"
    assert "--manifest" not in parser.format_help()


@pytest.mark.parametrize(
    "missing_option",
    ["--source-video", "--condition-video", "--lateral-offset-m", "--output"],
)
def test_parser_requires_direct_inputs(tmp_path: Path, missing_option: str) -> None:
    arguments = _inference_arguments(tmp_path)
    index = arguments.index(missing_option)
    del arguments[index : index + 2]

    with pytest.raises(SystemExit):
        build_parser().parse_args(arguments)


def test_input_validation_accepts_matching_gaussianstorm_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    condition = tmp_path / "condition_right_3m.mp4"
    condition.with_suffix(".json").write_text(json.dumps(_adapter_metadata()), encoding="utf-8")
    _stub_video_validation(monkeypatch)

    _validate_inputs(tmp_path / "source.mp4", condition, 3.0)


def test_input_validation_rejects_gaussianstorm_sidecar_offset_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    condition = tmp_path / "condition_left_3m.mp4"
    condition.with_suffix(".json").write_text(
        json.dumps(_adapter_metadata(lateral_offset_m=3.0)), encoding="utf-8"
    )
    _stub_video_validation(monkeypatch)

    with pytest.raises(ValueError, match=r"lateral_offset_m -3.*metadata \+3"):
        _validate_inputs(tmp_path / "source.mp4", condition, -3.0)


def test_input_validation_ignores_unrecognized_json_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    condition = tmp_path / "condition.mp4"
    condition.with_suffix(".json").write_text(
        json.dumps({"adapter": {"name": "another-renderer"}, "lateral_offset_m": -3}),
        encoding="utf-8",
    )
    _stub_video_validation(monkeypatch)

    _validate_inputs(tmp_path / "source.mp4", condition, 3.0)


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ("{", "failed to read same-stem condition metadata"),
        (
            json.dumps(_adapter_metadata(lateral_offset_m="right")),
            "must declare a finite lateral_offset_m",
        ),
        (
            json.dumps({**_adapter_metadata(), "format_version": 2}),
            "must declare format_version: 1",
        ),
    ],
)
def test_input_validation_rejects_malformed_gaussianstorm_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
    error: str,
) -> None:
    condition = tmp_path / "condition.mp4"
    condition.with_suffix(".json").write_text(payload, encoding="utf-8")
    _stub_video_validation(monkeypatch)

    with pytest.raises(ValueError, match=error):
        _validate_inputs(tmp_path / "source.mp4", condition, 3.0)


def test_inference_validates_video_paths_before_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = build_parser().parse_args(_inference_arguments(tmp_path))

    def unexpected_cuda_query() -> bool:
        raise AssertionError("CUDA must not be queried before input validation")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda_query)
    with pytest.raises(FileNotFoundError, match="video does not exist"):
        _run_inference(args)


@pytest.mark.parametrize("protected_input", ["source", "condition", "checkpoint", "vae"])
def test_output_cannot_replace_an_input_even_with_overwrite(
    tmp_path: Path, protected_input: str
) -> None:
    paths = {
        "source": (tmp_path / "source.mp4").resolve(),
        "condition": (tmp_path / "condition.mp4").resolve(),
        "checkpoint": (tmp_path / "ReCamDriving.ckpt").resolve(),
        "vae": (tmp_path / "Wan2.1_VAE.pth").resolve(),
    }

    with pytest.raises(ValueError, match="collides with an input artifact"):
        _validate_output_path(
            paths[protected_input],
            source_path=paths["source"],
            condition_path=paths["condition"],
            checkpoint_path=paths["checkpoint"],
            vae_path=paths["vae"],
            overwrite=True,
        )


def test_output_requires_mp4_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must use the .mp4 suffix"):
        _validate_output_path(
            tmp_path / "output.mov",
            source_path=tmp_path / "source.mp4",
            condition_path=tmp_path / "condition.mp4",
            checkpoint_path=tmp_path / "ReCamDriving.ckpt",
            vae_path=None,
            overwrite=False,
        )
