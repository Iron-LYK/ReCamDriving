"""Inference-only ReCamDriving pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .camera import build_lateral_camera_condition
from .constants import (
    FRAME_COUNT,
    HEIGHT,
    LATENT_FRAMES,
    LATENT_HEIGHT,
    LATENT_WIDTH,
    WIDTH,
)
from .loading import load_recamdriving_model, load_wan_vae, resolve_vae_path
from .models import ReCamDrivingModel, WanVideoVAE
from .scheduler import FlowMatchScheduler
from .video import tensor_to_frames


@dataclass(frozen=True)
class PipelineConfig:
    num_inference_steps: int = 50
    seed: int = 0
    vae_tile_size: tuple[int, int] = (30, 52)
    vae_tile_stride: tuple[int, int] = (15, 26)


class ReCamDrivingPipeline:
    def __init__(
        self,
        model: ReCamDrivingModel,
        vae: WanVideoVAE,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = model
        self.vae = vae
        self.device = torch.device(device)
        self.dtype = dtype

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        *,
        vae_path: str | Path | None = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> ReCamDrivingPipeline:
        resolved_vae = resolve_vae_path(vae_path)
        model = load_recamdriving_model(checkpoint_path, device=device, dtype=dtype)
        vae = load_wan_vae(resolved_vae, device=device, dtype=dtype)
        return cls(model, vae, device=device, dtype=dtype)

    def encode_video(
        self,
        video: torch.Tensor,
        *,
        tile_size: tuple[int, int] = (30, 52),
        tile_stride: tuple[int, int] = (15, 26),
    ) -> torch.Tensor:
        self._validate_video_tensor(video)
        latent = self.vae.encode(
            video.to(dtype=self.dtype),
            device=self.device,
            tiled=True,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        expected = (1, 16, LATENT_FRAMES, LATENT_HEIGHT, LATENT_WIDTH)
        if tuple(latent.shape) != expected:
            raise RuntimeError(f"VAE produced {tuple(latent.shape)}; expected {expected}")
        return latent.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def generate_from_latents(
        self,
        source_latents: torch.Tensor,
        condition_latents: torch.Tensor,
        lateral_offset_m: float,
        *,
        config: PipelineConfig | None = None,
    ) -> list:
        config = config or PipelineConfig()
        expected = (1, 16, LATENT_FRAMES, LATENT_HEIGHT, LATENT_WIDTH)
        if tuple(source_latents.shape) != expected or tuple(condition_latents.shape) != expected:
            raise ValueError(f"source and condition latents must both have shape {expected}")
        source_latents = source_latents.to(device=self.device, dtype=self.dtype)
        condition_latents = condition_latents.to(device=self.device, dtype=self.dtype)

        scheduler = FlowMatchScheduler(num_inference_steps=config.num_inference_steps, shift=5.0)
        generator = torch.Generator("cpu").manual_seed(config.seed)
        target_latents = torch.randn(expected, generator=generator, dtype=torch.float32)
        target_latents = target_latents.to(device=self.device, dtype=self.dtype)
        camera_poses = (
            build_lateral_camera_condition(lateral_offset_m, dtype=self.dtype)
            .unsqueeze(0)
            .to(self.device)
        )

        for timestep in tqdm(scheduler.timesteps, desc="Denoising", unit="step"):
            model_input = torch.cat((target_latents, source_latents), dim=2)
            timestep_input = timestep.unsqueeze(0).to(device=self.device, dtype=self.dtype)
            predicted_velocity = self.model(
                model_input,
                timestep_input,
                camera_poses,
                condition_latents,
            )
            target_latents = scheduler.step(predicted_velocity, timestep, target_latents)

        decoded = self.vae.decode(
            target_latents,
            device=self.device,
            tiled=True,
            tile_size=config.vae_tile_size,
            tile_stride=config.vae_tile_stride,
        )
        return tensor_to_frames(decoded[0])

    @torch.inference_mode()
    def __call__(
        self,
        source_video: torch.Tensor,
        condition_video: torch.Tensor,
        lateral_offset_m: float,
        *,
        config: PipelineConfig | None = None,
    ) -> list:
        config = config or PipelineConfig()
        source_latents = self.encode_video(
            source_video,
            tile_size=config.vae_tile_size,
            tile_stride=config.vae_tile_stride,
        )
        condition_latents = self.encode_video(
            condition_video,
            tile_size=config.vae_tile_size,
            tile_stride=config.vae_tile_stride,
        )
        return self.generate_from_latents(
            source_latents,
            condition_latents,
            lateral_offset_m,
            config=config,
        )

    @staticmethod
    def _validate_video_tensor(video: torch.Tensor) -> None:
        expected = (1, 3, FRAME_COUNT, HEIGHT, WIDTH)
        if tuple(video.shape) != expected:
            raise ValueError(f"video tensor must have shape {expected}, got {tuple(video.shape)}")
