from __future__ import annotations

import warnings

import pytest

torch = pytest.importorskip("torch")

from recamdriving.camera import (  # noqa: E402
    build_lateral_camera_condition,
    validate_lateral_offset,
)
from recamdriving.constants import LATENT_FRAMES, TRAINING_OFFSETS_METERS  # noqa: E402


@pytest.mark.parametrize("offset", TRAINING_OFFSETS_METERS)
def test_trained_offsets_do_not_warn(offset: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert validate_lateral_offset(offset) == offset


@pytest.mark.parametrize("offset", [0.0, 0.5, -4.1, 5.0])
def test_untrained_finite_offsets_warn(offset: float) -> None:
    with pytest.warns(UserWarning, match="out of distribution"):
        assert validate_lateral_offset(offset) == offset


@pytest.mark.parametrize("offset", [True, False, float("nan"), float("inf"), "not-a-number"])
def test_invalid_offsets_are_rejected(offset: object) -> None:
    with pytest.raises(ValueError, match="finite number"):
        validate_lateral_offset(offset)


@pytest.mark.parametrize("offset", [-3.0, 3.0])
def test_camera_condition_encodes_target_then_identity_source(offset: float) -> None:
    condition = build_lateral_camera_condition(offset, dtype=torch.float32)

    assert condition.shape == (2 * LATENT_FRAMES, 12)
    target = condition[:LATENT_FRAMES].reshape(LATENT_FRAMES, 3, 4)
    source = condition[LATENT_FRAMES:].reshape(LATENT_FRAMES, 3, 4)
    expected_identity = torch.eye(4, dtype=torch.float32)[:3]

    assert torch.all(target[:, 0, 3] == offset)
    assert torch.all(target[:, 1:, 3] == 0)
    assert torch.allclose(source, expected_identity.expand_as(source))
