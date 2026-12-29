#!/usr/bin/env python3
"""Shared surgery-relative sinusoidal positional encoding for Stage-I models."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalSurgeryTimeEncoding(nn.Module):
    def __init__(self, d_model: int, min_period_days: float, max_period_days: float) -> None:
        super().__init__()
        if d_model <= 0 or d_model % 2:
            raise ValueError("d_model must be a positive even integer.")
        if min_period_days <= 0 or max_period_days <= min_period_days:
            raise ValueError("Time periods must satisfy 0 < min_period_days < max_period_days.")
        periods = torch.exp(
            torch.linspace(
                math.log(float(min_period_days)),
                math.log(float(max_period_days)),
                d_model // 2,
            )
        )
        self.register_buffer("periods", periods, persistent=True)

    def forward(self, tau_days: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * tau_days.float().unsqueeze(-1) / self.periods
        return torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-2)


class SurgeryTimeConditioning(nn.Module):
    def __init__(self, d_model: int, min_period_days: float, max_period_days: float) -> None:
        super().__init__()
        self.encoding = SinusoidalSurgeryTimeEncoding(d_model, min_period_days, max_period_days)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, visual_token: torch.Tensor, tau_days: torch.Tensor) -> torch.Tensor:
        return self.norm(visual_token + self.encoding(tau_days))
