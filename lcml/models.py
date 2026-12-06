"""Neural network classifiers for irregularly sampled light curves.

Both models share the same interface:
    forward(x, mask, times, g) -> class logits
    embed(x, mask, times, g)   -> penultimate-layer representation

Dropout is kept in every block so the models can be used for Monte Carlo
dropout (approximate Bayesian inference) at prediction time.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Concatenate masked mean and masked max over the time axis."""
    m = mask.unsqueeze(-1).to(h.dtype)
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
    mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
    return torch.cat([mean, mx], dim=-1)


class ClassifierHead(nn.Module):
    def __init__(self, d_in: int, n_global: int, n_classes: int, hidden: int = 128, p_drop: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in + n_global, hidden), nn.GELU())
        self.drop = nn.Dropout(p_drop)
        self.out = nn.Linear(hidden, n_classes)


# --------------------------------------------------------------------------- #
# Temporal CNN
# --------------------------------------------------------------------------- #
class ResidualConvBlock(nn.Module):
    """Pre-norm residual block with a dilated 1D convolution."""

    def __init__(self, width: int, kernel: int, dilation: int, p_drop: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation)
        self.mix = nn.Conv1d(width, width, 1)
        self.drop = nn.Dropout(p_drop)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.norm(h).transpose(1, 2)
        y = self.mix(self.drop(F.gelu(self.conv(y)))).transpose(1, 2)
        return (h + self.drop(y)) * mask.unsqueeze(-1)


class TemporalCNN(nn.Module):
    """Stack of dilated residual convolutions (receptive field ~125 observations)."""

    def __init__(
        self,
        n_in: int,
        n_global: int,
        n_classes: int,
        width: int = 64,
        kernel: int = 5,
        dilations=(1, 2, 4, 8, 16),
        p_drop: float = 0.2,
    ):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList([ResidualConvBlock(width, kernel, d, p_drop) for d in dilations])
        self.norm = nn.LayerNorm(width)
        self.head = ClassifierHead(2 * width, n_global, n_classes, p_drop=p_drop)

    def embed(self, x, mask, times, g):
        h = self.inp(x) * mask.unsqueeze(-1)
        for block in self.blocks:
            h = block(h, mask)
        pooled = masked_pool(self.norm(h), mask)
        return self.head.proj(torch.cat([pooled, g], dim=-1))

    def forward(self, x, mask, times, g):
        return self.head.out(self.head.drop(self.embed(x, mask, times, g)))


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class ContinuousTimeEncoding(nn.Module):
    """Sinusoidal encoding of real-valued observation times (not indices).

    Periods are spaced geometrically from `min_period` to `max_period` days,
    so the attention layers can reason about irregular gaps directly.
    """

    def __init__(self, d_model: int, min_period: float = 0.1, max_period: float = 2000.0):
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), d_model // 2)
        self.register_buffer("omega", 2.0 * math.pi / periods)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        angles = times.unsqueeze(-1) * self.omega
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class LightCurveTransformer(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_global: int,
        n_classes: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 128,
        p_drop: float = 0.1,
        p_head: float = 0.2,
    ):
        super().__init__()
        self.inp = nn.Linear(n_in, d_model)
        self.time_enc = ContinuousTimeEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, p_drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = ClassifierHead(2 * d_model, n_global, n_classes, p_drop=p_head)

    def embed(self, x, mask, times, g):
        h = self.inp(x) + self.time_enc(times)
        h = self.encoder(h, src_key_padding_mask=~mask)
        pooled = masked_pool(self.norm(h), mask)
        return self.head.proj(torch.cat([pooled, g], dim=-1))

    def forward(self, x, mask, times, g):
        return self.head.out(self.head.drop(self.embed(x, mask, times, g)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
