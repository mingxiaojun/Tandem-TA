from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


EPS = 1.0e-6


@dataclass
class ChannelStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def from_values(cls, mean: Any, std: Any, eps: float = EPS) -> "ChannelStats":
        mean_arr = np.asarray(mean, dtype=np.float32)
        std_arr = np.asarray(std, dtype=np.float32)
        std_arr = np.where(np.isfinite(std_arr) & (std_arr > eps), std_arr, 1.0)
        return cls(mean=mean_arr, std=std_arr)

    def as_json(self) -> dict[str, list[float]]:
        return {"mean": self.mean.astype(float).tolist(), "std": self.std.astype(float).tolist()}

    def normalize(self, data: np.ndarray) -> np.ndarray:
        x = np.asarray(data, dtype=np.float32)
        mean, std = self._broadcast(x.ndim)
        out = (x - mean) / std
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def denormalize(self, data: np.ndarray) -> np.ndarray:
        x = np.asarray(data, dtype=np.float32)
        mean, std = self._broadcast(x.ndim)
        return (x * std + mean).astype(np.float32)

    def _broadcast(self, ndim: int) -> tuple[np.ndarray, np.ndarray]:
        if self.mean.ndim == 0:
            return self.mean.astype(np.float32), self.std.astype(np.float32)
        if ndim == 3:
            return self.mean[:, None, None], self.std[:, None, None]
        if ndim == 4:
            return self.mean[None, :, None, None], self.std[None, :, None, None]
        raise ValueError(f"Expected 3D or 4D array for channel stats, got ndim={ndim}")


def running_channel_mean_std(paths: list[str], channels: int | None = None) -> ChannelStats:
    total = None
    total_sq = None
    count = None

    for i, path in enumerate(paths, 1):
        arr = np.load(path, mmap_mode="r")
        x = np.asarray(arr, dtype=np.float64)
        if channels is None:
            x = x[None, ...]
        elif x.ndim != 3 or x.shape[0] != channels:
            raise ValueError(f"{path} has shape {x.shape}; expected ({channels}, H, W)")

        if total is None:
            total = np.zeros(x.shape[0], dtype=np.float64)
            total_sq = np.zeros(x.shape[0], dtype=np.float64)
            count = np.zeros(x.shape[0], dtype=np.float64)

        flat = x.reshape(x.shape[0], -1)
        valid = np.isfinite(flat)
        safe = np.where(valid, flat, 0.0)
        total += safe.sum(axis=1)
        total_sq += (safe * safe).sum(axis=1)
        count += valid.sum(axis=1)

        if i % 100 == 0 or i == len(paths):
            print(f"stats progress: {i}/{len(paths)} files", flush=True)

    if total is None or count is None:
        raise ValueError("Cannot compute normalization statistics from an empty path list")

    mean = total / np.maximum(count, 1.0)
    var = np.maximum(total_sq / np.maximum(count, 1.0) - mean * mean, EPS * EPS)
    return ChannelStats.from_values(mean, np.sqrt(var))


def array_channel_mean_std(array: np.ndarray) -> ChannelStats:
    x = np.asarray(array, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, ...]
    if x.ndim != 3:
        raise ValueError(f"Expected terrain/field array with shape [C,H,W] or [H,W], got {x.shape}")
    flat = x.reshape(x.shape[0], -1)
    mean = np.nanmean(flat, axis=1)
    std = np.nanstd(flat, axis=1)
    return ChannelStats.from_values(mean, std)


def normalize_latlon(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_arr = np.asarray(lat, dtype=np.float32)
    lon_arr = np.asarray(lon, dtype=np.float32)
    lat_scale = max(float(np.nanmax(lat_arr) - np.nanmin(lat_arr)), EPS)
    lon_scale = max(float(np.nanmax(lon_arr) - np.nanmin(lon_arr)), EPS)
    lat_norm = 2.0 * (lat_arr - np.nanmin(lat_arr)) / lat_scale - 1.0
    lon_norm = 2.0 * (lon_arr - np.nanmin(lon_arr)) / lon_scale - 1.0
    return np.stack([lat_norm, lon_norm], axis=0).astype(np.float32)


def load_stats(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_stats(path: str | Path, stats: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def get_channel_stats(stats: dict, key: str) -> ChannelStats:
    block = stats[key]
    return ChannelStats.from_values(block["mean"], block["std"])
