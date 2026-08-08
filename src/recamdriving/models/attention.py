# SPDX-License-Identifier: Apache-2.0
# Derived from the Wan DiT implementation in DiffSynth-Studio.

"""Wan attention primitives used by the ReCamDriving DiT."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Run the pinned PyTorch SDPA backend used by the release environment."""
    q, k, v = (rearrange(tensor, "b s (n d) -> b n s d", n=num_heads) for tensor in (q, k, v))
    output = F.scaled_dot_product_attention(q, k, v)
    return rearrange(output, "b n s d -> b s (n d)", n=num_heads)


def apply_rotary_embedding(
    x: torch.Tensor, frequencies: torch.Tensor, num_heads: int
) -> torch.Tensor:
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    complex_x = torch.view_as_complex(x.to(torch.float64).reshape(*x.shape[:-1], -1, 2))
    rotated = torch.view_as_real(complex_x * frequencies).flatten(2)
    return rotated.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=dtype) * self.weight


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
        query = apply_rotary_embedding(self.norm_q(self.q(x)), frequencies, self.num_heads)
        key = apply_rotary_embedding(self.norm_k(self.k(x)), frequencies, self.num_heads)
        value = self.v(x)
        return self.o(attention(query, key, value, self.num_heads))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        query = self.norm_q(self.q(x))
        key = self.norm_k(self.k(context))
        value = self.v(context)
        return self.o(attention(query, key, value, self.num_heads))
