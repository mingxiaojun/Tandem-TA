from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int, maximum: int = 32) -> int:
    for value in range(min(maximum, channels), 0, -1):
        if channels % value == 0:
            return value
    return 1


class ConvGNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = ConvGNAct(in_channels, out_channels, dropout=dropout)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvGNAct(in_channels, out_channels, stride=2, dropout=dropout),
            ResidualBlock(out_channels, out_channels, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossGatedFusion(nn.Module):
    """Three-way soft gating at one encoder scale."""

    def __init__(self, branch_channels: int, out_channels: int) -> None:
        super().__init__()
        self.background_proj = nn.Conv2d(branch_channels, out_channels, 1, bias=False)
        self.observation_proj = nn.Conv2d(branch_channels, out_channels, 1, bias=False)
        self.static_proj = nn.Conv2d(branch_channels, out_channels, 1, bias=False)
        self.gates = nn.Conv2d(3 * branch_channels, 3 * out_channels, 1)
        self.mix = nn.Sequential(
            nn.Conv2d(3 * out_channels, out_channels, 1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, background: torch.Tensor, observation: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        context = torch.cat((background, observation, static), dim=1)
        gate_background, gate_observation, gate_static = torch.sigmoid(self.gates(context)).chunk(3, dim=1)
        background = self.background_proj(background)
        observation = self.observation_proj(observation)
        static = self.static_proj(static)
        gated = torch.cat(
            (
                background * gate_background,
                observation * gate_observation,
                static * gate_static,
            ),
            dim=1,
        )
        return self.mix(gated) + (background + observation + static) / 3.0


class TimeFiLM(nn.Module):
    def __init__(self, time_channels: int, feature_channels: int) -> None:
        super().__init__()
        hidden = max(32, feature_channels // 2)
        self.mlp = nn.Sequential(
            nn.Linear(time_channels, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2 * feature_channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feature: torch.Tensor, time_vector: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.mlp(time_vector).chunk(2, dim=1)
        return feature * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class WindowAttention2d(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8, window_size: int = 8) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.window_size = window_size
        self.norm = nn.GroupNorm(1, channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        batch, channels, height, width = x.shape
        window = self.window_size
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        padded_h, padded_w = x.shape[-2:]
        n_h, n_w = padded_h // window, padded_w // window
        tokens = (
            x.view(batch, channels, n_h, window, n_w, window)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(batch * n_h * n_w, window * window, channels)
        )
        qkv = self.qkv(tokens).view(tokens.shape[0], tokens.shape[1], 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mask = None
        if pad_h or pad_w:
            valid = torch.zeros((padded_h,padded_w),device=x.device,dtype=torch.bool)
            valid[:height,:width] = True
            valid = valid.view(n_h,window,n_w,window).permute(0,2,1,3)
            valid = valid.reshape(n_h*n_w,window*window).repeat(batch,1)
            mask = valid[:,None,None,:]
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        attended = attended.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[1], channels)
        attended = self.proj(attended)
        x = (
            attended.view(batch, n_h, n_w, window, window, channels)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(batch, channels, padded_h, padded_w)
        )
        if pad_h or pad_w:
            x = x[..., :height, :width]
        return residual + x


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.residual = ResidualBlock(out_channels + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.proj(x)
        return self.residual(torch.cat((x, skip), dim=1))


