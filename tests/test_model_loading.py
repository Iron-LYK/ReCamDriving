from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

from einops import repeat  # noqa: E402

import recamdriving.loading as loading  # noqa: E402
from recamdriving.models import ReCamDrivingModel, ReCamDrivingModelConfig  # noqa: E402
from recamdriving.models.recamdriving_dit import (  # noqa: E402
    _modulate,
    sinusoidal_embedding_1d,
)


def _small_config() -> ReCamDrivingModelConfig:
    return ReCamDrivingModelConfig(
        patch_size=(1, 1, 1),
        in_dim=2,
        dim=12,
        ffn_dim=24,
        freq_dim=8,
        text_dim=10,
        out_dim=2,
        num_heads=2,
        num_layers=1,
        latent_frames=2,
        token_height=2,
        token_width=2,
    )


def test_meta_initialized_loader_preserves_complex_rope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _small_config()
    checkpoint = tmp_path / "small.ckpt"
    torch.save(ReCamDrivingModel(config).state_dict(), checkpoint)
    monkeypatch.setattr(loading, "ReCamDrivingModel", lambda: ReCamDrivingModel(config))

    model = loading.load_recamdriving_model(
        checkpoint,
        device="cpu",
        dtype=torch.bfloat16,
    )

    assert next(model.parameters()).dtype == torch.bfloat16
    assert model.rotary_temporal.dtype == torch.complex128
    assert model.rotary_temporal.device.type == "cpu"
    assert model.rotary_temporal[1, 0].imag != 0


def _legacy_duplicated_condition_forward(
    model: ReCamDrivingModel,
    noisy_and_source_latents: torch.Tensor,
    timestep: torch.Tensor,
    camera_poses: torch.Tensor,
    rendering_condition_latents: torch.Tensor,
) -> torch.Tensor:
    """Literal small-shape reference for the released Stage-2 inference path."""
    config = model.config
    time_embedding = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep))
    time_modulation = model.time_projection(time_embedding).unflatten(1, (6, model.dim))
    rendering_tokens, _ = model.patchify(rendering_condition_latents)
    duplicated_rendering = torch.cat((rendering_tokens, rendering_tokens), dim=1)
    hidden_states, full_grid = model.patchify(noisy_and_source_latents)
    rotary_frequencies = model._rotary_frequencies(*full_grid)

    for block in model.blocks:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.modulation + time_modulation
        ).chunk(6, dim=1)
        rendering_gate = block.rendering_attention_gate + time_modulation[:, 2:3]

        camera_embedding = block.camera_pose_encoder(camera_poses)
        target_camera_embedding = camera_embedding[:, : config.latent_frames].repeat(1, 2, 1)
        target_camera_embedding = repeat(
            target_camera_embedding,
            "b f d -> b (f h w) d",
            h=config.token_height,
            w=config.token_width,
        )
        camera_embedding = repeat(
            camera_embedding,
            "b f d -> b (f h w) d",
            h=config.token_height,
            w=config.token_width,
        )
        frame_embedding = repeat(
            block.frame_embedding,
            "f d -> b (n f h w) d",
            b=hidden_states.shape[0],
            n=2,
            h=config.token_height,
            w=config.token_width,
        )

        self_attention_input = (
            _modulate(block.norm1(hidden_states), shift_msa, scale_msa)
            + camera_embedding
            + frame_embedding
        )
        hidden_states = hidden_states + gate_msa * block.self_attention_output_projection(
            block.self_attn(self_attention_input, rotary_frequencies)
        )

        duplicated_condition = duplicated_rendering + target_camera_embedding + frame_embedding
        half = duplicated_condition.shape[1] // 2
        condition = duplicated_condition[:, :half]
        condition = condition + rendering_gate * block.rendering_attention_output_projection(
            block.rendering_attention(condition, rotary_frequencies[:half])
        )
        updated_target = hidden_states[:, :half] + block.cross_attn(
            block.norm3(hidden_states[:, :half]), block.rendering_condition_norm(condition)
        )
        hidden_states = torch.cat((updated_target, hidden_states[:, half:]), dim=1)
        hidden_states = hidden_states + gate_mlp * block.ffn(
            _modulate(block.norm2(hidden_states), shift_mlp, scale_mlp)
        )

    output = model.head(hidden_states, time_embedding)
    output = model.unpatchify(output, full_grid)
    return output[:, :, : config.latent_frames]


def test_single_condition_forward_matches_legacy_duplicated_condition_path() -> None:
    torch.manual_seed(7)
    config = _small_config()
    model = ReCamDrivingModel(config).eval()
    noisy_and_source = torch.randn(1, 2, 2 * config.latent_frames, 2, 2)
    rendering = torch.randn(1, 2, config.latent_frames, 2, 2)
    camera = torch.randn(1, 2 * config.latent_frames, 12)
    timestep = torch.tensor([500.0])

    expected = _legacy_duplicated_condition_forward(
        model,
        noisy_and_source,
        timestep,
        camera,
        rendering,
    )
    actual = model(noisy_and_source, timestep, camera, rendering)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
