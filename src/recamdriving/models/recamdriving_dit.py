# SPDX-License-Identifier: Apache-2.0
# Derived from the Wan/ReCamMaster DiT implementations in DiffSynth-Studio and ReCamMaster.

"""ReCamDriving's camera- and rendering-conditioned Wan DiT."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
from einops import rearrange, repeat

from ..constants import LATENT_FRAMES, TOKEN_HEIGHT, TOKEN_WIDTH
from .attention import CrossAttention, SelfAttention


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    sinusoid = torch.outer(
        position.to(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2),
        ),
    )
    return torch.cat((torch.cos(sinusoid), torch.sin(sinusoid)), dim=1).to(position.dtype)


def _precompute_frequencies(dim: int, end: int = 1024, theta: float = 10000.0) -> torch.Tensor:
    frequencies = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2].div(dim))
    )
    phases = torch.outer(torch.arange(end), frequencies)
    return torch.polar(torch.ones_like(phases), phases)


def _precompute_3d_frequencies(head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    temporal_dim = head_dim - 2 * (head_dim // 3)
    spatial_dim = head_dim // 3
    return (
        _precompute_frequencies(temporal_dim),
        _precompute_frequencies(spatial_dim),
        _precompute_frequencies(spatial_dim),
    )


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


@dataclass(frozen=True)
class ReCamDrivingModelConfig:
    patch_size: tuple[int, int, int] = (1, 2, 2)
    in_dim: int = 16
    dim: int = 1536
    ffn_dim: int = 8960
    freq_dim: int = 256
    text_dim: int = 4096
    out_dim: int = 16
    num_heads: int = 12
    num_layers: int = 30
    eps: float = 1e-6
    latent_frames: int = LATENT_FRAMES
    token_height: int = TOKEN_HEIGHT
    token_width: int = TOKEN_WIDTH


class ReCamDrivingBlock(nn.Module):
    """Wan block augmented with camera encoding and 3DGS rendering attention."""

    def __init__(self, config: ReCamDrivingModelConfig) -> None:
        super().__init__()
        dim = config.dim
        self.latent_frames = config.latent_frames
        self.token_height = config.token_height
        self.token_width = config.token_width

        # Wan2.1 modules retain their upstream names for checkpoint provenance.
        self.self_attn = SelfAttention(dim, config.num_heads, config.eps)
        self.cross_attn = CrossAttention(dim, config.num_heads, config.eps)
        self.norm1 = nn.LayerNorm(dim, eps=config.eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=config.eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=config.eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, config.ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))

        # ReCamDriving-specific modules use descriptive public names.
        self.rendering_attention_gate = nn.Parameter(torch.randn(1, 1, dim) / math.sqrt(dim))
        self.frame_embedding = nn.Parameter(torch.randn(config.latent_frames, dim))
        self.camera_pose_encoder = nn.Linear(12, dim)
        self.self_attention_output_projection = nn.Linear(dim, dim)
        self.rendering_attention_output_projection = nn.Linear(dim, dim)
        self.rendering_attention = SelfAttention(dim, config.num_heads, config.eps)
        self.rendering_condition_norm = nn.LayerNorm(dim, eps=config.eps)

    @property
    def tokens_per_video(self) -> int:
        return self.latent_frames * self.token_height * self.token_width

    def _expand_frame_embedding(self, batch_size: int, video_count: int) -> torch.Tensor:
        embeddings = repeat(
            self.frame_embedding,
            "f d -> n f h w d",
            n=video_count,
            h=self.token_height,
            w=self.token_width,
        )
        return repeat(embeddings, "n f h w d -> b (n f h w) d", b=batch_size)

    def _expand_camera_embedding(self, camera_poses: torch.Tensor) -> torch.Tensor:
        encoded = self.camera_pose_encoder(camera_poses)
        encoded = (
            encoded.unsqueeze(2).unsqueeze(3).repeat(1, 1, self.token_height, self.token_width, 1)
        )
        return rearrange(encoded, "b f h w d -> b (f h w) d")

    def forward(
        self,
        hidden_states: torch.Tensor,
        rendering_tokens: torch.Tensor,
        camera_poses: torch.Tensor,
        time_modulation: torch.Tensor,
        rotary_frequencies: torch.Tensor,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=time_modulation.dtype, device=time_modulation.device)
            + time_modulation
        ).chunk(6, dim=1)
        rendering_gate = (
            self.rendering_attention_gate.to(
                dtype=time_modulation.dtype, device=time_modulation.device
            )
            + time_modulation[:, 2:3]
        )

        batch_size = hidden_states.shape[0]
        camera_embedding = self._expand_camera_embedding(camera_poses)
        frame_embedding = self._expand_frame_embedding(batch_size, video_count=2)
        self_attention_input = (
            _modulate(self.norm1(hidden_states), shift_msa, scale_msa)
            + camera_embedding
            + frame_embedding
        )
        hidden_states = hidden_states + gate_msa * self.self_attention_output_projection(
            self.self_attn(self_attention_input, rotary_frequencies)
        )

        target_camera_embedding = camera_embedding[:, : self.tokens_per_video]
        target_frame_embedding = frame_embedding[:, : self.tokens_per_video]
        conditioned_rendering = rendering_tokens + target_camera_embedding + target_frame_embedding
        rendering_frequencies = rotary_frequencies[: self.tokens_per_video]
        conditioned_rendering = conditioned_rendering + rendering_gate * (
            self.rendering_attention_output_projection(
                self.rendering_attention(conditioned_rendering, rendering_frequencies)
            )
        )

        target_tokens = hidden_states[:, : self.tokens_per_video]
        source_tokens = hidden_states[:, self.tokens_per_video :]
        target_tokens = target_tokens + self.cross_attn(
            self.norm3(target_tokens), self.rendering_condition_norm(conditioned_rendering)
        )
        hidden_states = torch.cat((target_tokens, source_tokens), dim=1)

        ffn_input = _modulate(self.norm2(hidden_states), shift_mlp, scale_mlp)
        return hidden_states + gate_mlp * self.ffn(ffn_input)


class OutputHead(nn.Module):
    def __init__(self, config: ReCamDrivingModelConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.norm = nn.LayerNorm(config.dim, eps=config.eps, elementwise_affine=False)
        self.head = nn.Linear(config.dim, config.out_dim * math.prod(config.patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, config.dim) / math.sqrt(config.dim))

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        shift, scale = (
            self.modulation.to(dtype=time_embedding.dtype, device=time_embedding.device)
            + time_embedding
        ).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class ReCamDrivingModel(nn.Module):
    """Fixed-resolution Stage-2 ReCamDriving denoiser."""

    def __init__(self, config: ReCamDrivingModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ReCamDrivingModelConfig()
        config = self.config
        self.dim = config.dim
        self.freq_dim = config.freq_dim
        self.patch_size = config.patch_size

        self.patch_embedding = nn.Conv3d(
            config.in_dim,
            config.dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(config.text_dim, config.dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.dim, config.dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(config.freq_dim, config.dim),
            nn.SiLU(),
            nn.Linear(config.dim, config.dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, config.dim * 6))
        self.blocks = nn.ModuleList(ReCamDrivingBlock(config) for _ in range(config.num_layers))
        self.head = OutputHead(config)

        head_dim = config.dim // config.num_heads
        temporal, height, width = _precompute_3d_frequencies(head_dim)
        # Keep RoPE outside state_dict and Module.to(dtype=...). Casting these
        # complex tensors to BF16 would discard the imaginary component.
        self.rotary_temporal = temporal
        self.rotary_height = height
        self.rotary_width = width

    @property
    def tokens_per_video(self) -> int:
        return self.config.latent_frames * self.config.token_height * self.config.token_width

    def reset_rotary_frequencies(self, device: torch.device | str = "cpu") -> None:
        head_dim = self.config.dim // self.config.num_heads
        frequencies = _precompute_3d_frequencies(head_dim)
        for name, value in zip(
            ("rotary_temporal", "rotary_height", "rotary_width"), frequencies, strict=True
        ):
            setattr(self, name, value.to(device))

    def patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        x = self.patch_embedding(x)
        grid = tuple(x.shape[2:])
        return rearrange(x, "b c f h w -> b (f h w) c").contiguous(), grid

    def unpatchify(self, x: torch.Tensor, grid: Sequence[int]) -> torch.Tensor:
        return rearrange(
            x,
            "b (f h w) (pf ph pw c) -> b c (f pf) (h ph) (w pw)",
            f=grid[0],
            h=grid[1],
            w=grid[2],
            pf=self.patch_size[0],
            ph=self.patch_size[1],
            pw=self.patch_size[2],
        )

    def _rotary_frequencies(self, frames: int, height: int, width: int) -> torch.Tensor:
        return torch.cat(
            (
                self.rotary_temporal[:frames]
                .view(frames, 1, 1, -1)
                .expand(frames, height, width, -1),
                self.rotary_height[:height]
                .view(1, height, 1, -1)
                .expand(frames, height, width, -1),
                self.rotary_width[:width].view(1, 1, width, -1).expand(frames, height, width, -1),
            ),
            dim=-1,
        ).reshape(frames * height * width, 1, -1)

    def forward(
        self,
        noisy_and_source_latents: torch.Tensor,
        timestep: torch.Tensor,
        camera_poses: torch.Tensor,
        rendering_condition_latents: torch.Tensor,
    ) -> torch.Tensor:
        time_embedding = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        time_modulation = self.time_projection(time_embedding).unflatten(1, (6, self.dim))

        rendering_tokens, rendering_grid = self.patchify(rendering_condition_latents)
        hidden_states, full_grid = self.patchify(noisy_and_source_latents)
        expected_rendering_grid = (
            self.config.latent_frames,
            self.config.token_height,
            self.config.token_width,
        )
        expected_full_grid = (
            2 * self.config.latent_frames,
            self.config.token_height,
            self.config.token_width,
        )
        if rendering_grid != expected_rendering_grid or full_grid != expected_full_grid:
            raise ValueError(
                "checkpoint requires rendering/full DiT grids "
                f"{expected_rendering_grid}/{expected_full_grid}, got "
                f"{rendering_grid}/{full_grid}"
            )
        if camera_poses.shape[1:] != (2 * self.config.latent_frames, 12):
            raise ValueError(
                "camera_poses must have shape "
                f"[batch, {2 * self.config.latent_frames}, 12], got {tuple(camera_poses.shape)}"
            )

        rotary_frequencies = self._rotary_frequencies(*full_grid).to(hidden_states.device)
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                rendering_tokens,
                camera_poses,
                time_modulation,
                rotary_frequencies,
            )

        # Preserve the released implementation's GEMM shape: the output head runs
        # on both target and source tokens before the source half is discarded.
        full_output = self.head(hidden_states, time_embedding)
        full_output = self.unpatchify(full_output, full_grid)
        return full_output[:, :, : self.config.latent_frames]
