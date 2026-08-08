# SPDX-License-Identifier: Apache-2.0
# Derived from the FlowMatch scheduler in DiffSynth-Studio.

"""Flow-matching scheduler used by the released checkpoint."""

from __future__ import annotations

import torch


class FlowMatchScheduler:
    def __init__(
        self,
        *,
        num_inference_steps: int = 50,
        num_train_timesteps: int = 1000,
        shift: float = 5.0,
    ) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps: int) -> None:
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]
        self.sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        self.timesteps = self.sigmas * self.num_train_timesteps

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        timestep_cpu = timestep.detach().cpu() if isinstance(timestep, torch.Tensor) else timestep
        timestep_index = torch.argmin((self.timesteps - timestep_cpu).abs())
        sigma = self.sigmas[timestep_index]
        next_sigma = self.sigmas[timestep_index + 1] if timestep_index + 1 < len(self.sigmas) else 0
        return sample + model_output * (next_sigma - sigma)
