from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from recamdriving.checkpoint import (  # noqa: E402
    LEGACY_COMPONENT_RENAMES,
    convert_checkpoint,
    load_state_dict,
    migrate_legacy_keys,
    uses_legacy_names,
)


@pytest.mark.parametrize(("legacy_name", "public_name"), LEGACY_COMPONENT_RENAMES.items())
def test_migrate_legacy_keys_renames_complete_path_components(
    legacy_name: str, public_name: str
) -> None:
    tensor = torch.tensor([1.0])
    old_key = f"blocks.0.{legacy_name}.weight"

    migrated = migrate_legacy_keys(OrderedDict([(old_key, tensor)]))

    assert list(migrated) == [f"blocks.0.{public_name}.weight"]
    assert migrated[f"blocks.0.{public_name}.weight"] is tensor


def test_migrate_legacy_keys_rejects_collisions() -> None:
    state_dict = OrderedDict(
        [
            ("blocks.0.cam_encoder.weight", torch.tensor([1.0])),
            ("blocks.0.camera_pose_encoder.weight", torch.tensor([2.0])),
        ]
    )

    with pytest.raises(ValueError, match="duplicate key"):
        migrate_legacy_keys(state_dict)


@pytest.mark.parametrize("legacy_name", LEGACY_COMPONENT_RENAMES)
def test_detects_every_legacy_component_name(legacy_name: str) -> None:
    state_dict = OrderedDict([(f"blocks.0.{legacy_name}.weight", torch.tensor([1.0]))])

    assert uses_legacy_names(state_dict)


def test_convert_checkpoint_preserves_tensor_values(tmp_path: Path) -> None:
    source = tmp_path / "legacy.ckpt"
    destination = tmp_path / "ReCamDriving.ckpt"
    original = OrderedDict(
        [
            ("blocks.0.cam_encoder.weight", torch.arange(4, dtype=torch.bfloat16)),
            ("head.weight", torch.tensor([2.0], dtype=torch.bfloat16)),
        ]
    )
    torch.save(original, source)

    converted_path = convert_checkpoint(source, destination)
    converted = load_state_dict(converted_path)

    assert converted_path == destination.resolve()
    assert list(converted) == ["blocks.0.camera_pose_encoder.weight", "head.weight"]
    assert torch.equal(
        converted["blocks.0.camera_pose_encoder.weight"], original[next(iter(original))]
    )
    assert torch.equal(converted["head.weight"], original["head.weight"])


def test_convert_checkpoint_does_not_replace_existing_destination(tmp_path: Path) -> None:
    source = tmp_path / "legacy.ckpt"
    destination = tmp_path / "ReCamDriving.ckpt"
    torch.save(
        OrderedDict([("blocks.0.cam_encoder.weight", torch.tensor([1.0]))]),
        source,
    )
    destination.write_bytes(b"existing checkpoint")

    with pytest.raises(FileExistsError, match="--overwrite"):
        convert_checkpoint(source, destination)

    assert destination.read_bytes() == b"existing checkpoint"


def test_convert_checkpoint_rejects_in_place_conversion(tmp_path: Path) -> None:
    checkpoint = tmp_path / "legacy.ckpt"
    torch.save(
        OrderedDict([("blocks.0.cam_encoder.weight", torch.tensor([1.0]))]),
        checkpoint,
    )

    with pytest.raises(ValueError, match="must differ"):
        convert_checkpoint(checkpoint, checkpoint, overwrite=True)
