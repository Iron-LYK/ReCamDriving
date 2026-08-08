from recamdriving import FRAME_COUNT, HEIGHT, OUTPUT_FPS, WIDTH
from recamdriving.constants import (
    LATENT_FRAMES,
    LATENT_HEIGHT,
    LATENT_WIDTH,
    TOKEN_HEIGHT,
    TOKEN_WIDTH,
    TRAINING_OFFSETS_METERS,
)


def test_public_inference_shape_contract() -> None:
    assert (FRAME_COUNT, HEIGHT, WIDTH, OUTPUT_FPS) == (121, 480, 832, 24)


def test_checkpoint_latent_shape_contract() -> None:
    assert (LATENT_FRAMES, LATENT_HEIGHT, LATENT_WIDTH) == (31, 60, 104)
    assert (TOKEN_HEIGHT, TOKEN_WIDTH) == (30, 52)
    assert set(TRAINING_OFFSETS_METERS) == {-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0}
