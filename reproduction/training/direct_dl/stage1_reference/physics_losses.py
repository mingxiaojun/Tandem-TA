from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


DataLossName = Literal["mse", "l1", "smooth_l1"]


@dataclass(frozen=True)
class PhysicsLossWeights:
    gradient: float = 0.10
    terrain: float = 0.05
    increment: float = 0.01
    spectrum: float = 0.0


def _masked_data_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    name: DataLossName,
    beta: float,
) -> torch.Tensor:
    valid = valid_mask.bool() & torch.isfinite(pred) & torch.isfinite(target)
    if not valid.any():
        return pred.sum() * 0.0
    pred_valid = pred[valid]
    target_valid = target[valid]
    if name == "mse":
        return F.mse_loss(pred_valid, target_valid)
    if name == "l1":
        return F.l1_loss(pred_valid, target_valid)
    if name == "smooth_l1":
        return F.smooth_l1_loss(pred_valid, target_valid, beta=beta)
    raise ValueError(f"Unknown data loss: {name}")


def _masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.bool() & torch.isfinite(a) & torch.isfinite(b)
    if not valid.any():
        return a.sum() * 0.0
    return (a[valid] - b[valid]).abs().mean()


def _grid_spacing_km(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, float]:
    earth_radius_km = 6371.0
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    if lat_arr.ndim != 2 or lon_arr.ndim != 2 or lat_arr.shape != lon_arr.shape:
        raise ValueError(f"Expected matching 2D latitude/longitude grids, got {lat_arr.shape} and {lon_arr.shape}")
    lat_1d = lat_arr[:, 0]
    lon_1d = lon_arr[0, :]
    dlat = abs(float(np.nanmedian(np.diff(lat_1d))))
    dlon = abs(float(np.nanmedian(np.diff(lon_1d))))
    dy_km = np.deg2rad(dlat) * earth_radius_km
    dx_km = np.deg2rad(dlon) * earth_radius_km * np.cos(np.deg2rad(lat_1d))
    return np.maximum(dx_km, 1.0e-6).astype(np.float32), max(float(dy_km), 1.0e-6)


def _terrain_direction_from_indices(terrain: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build downslope direction and relief weights from the fixed 8-channel terrain stack."""
    terrain_arr = np.asarray(terrain, dtype=np.float32)
    if terrain_arr.ndim != 3 or terrain_arr.shape[0] < 4:
        raise ValueError(f"Expected terrain [>=4,H,W], got {terrain_arr.shape}")
    slope_deg = np.nan_to_num(terrain_arr[1], nan=0.0, posinf=0.0, neginf=0.0)
    # The terrain asset stores aspect_sin_downslope followed by aspect_cos_downslope.
    ux = np.nan_to_num(terrain_arr[2], nan=0.0, posinf=0.0, neginf=0.0)
    uy = np.nan_to_num(terrain_arr[3], nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.hypot(ux, uy)
    ux = np.divide(ux, norm, out=np.zeros_like(ux), where=norm > 1.0e-6)
    uy = np.divide(uy, norm, out=np.zeros_like(uy), where=norm > 1.0e-6)
    finite_slope = slope_deg[np.isfinite(slope_deg)]
    p95 = max(float(np.percentile(finite_slope, 95.0)) if finite_slope.size else 1.0, 1.0e-6)
    weight = 1.0 + np.clip(slope_deg / p95, 0.0, 1.0)
    return ux.astype(np.float32), uy.astype(np.float32), weight.astype(np.float32)


class PhysicalConstraintLoss(nn.Module):
    """Supervised data loss plus structure-aware constraints evaluated in kelvin."""

    component_names = ("data", "gradient", "terrain", "increment", "spectrum", "physics_ramp")

    def __init__(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        terrain: np.ndarray,
        target_mean: float,
        target_std: float,
        monthly_increment_thresholds: list[float],
        weights: PhysicsLossWeights,
        data_loss: DataLossName = "smooth_l1",
        smooth_l1_beta: float = 1.0,
        warmup_epochs: int = 5,
        gradient_scale: float = 0.05,
        terrain_scale: float = 0.05,
        increment_scale: float = 1.0,
        spectrum_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if len(monthly_increment_thresholds) != 12:
            raise ValueError("monthly_increment_thresholds must contain 12 values")
        dx_km, dy_km = _grid_spacing_km(lat, lon)
        ux, uy, terrain_weight = _terrain_direction_from_indices(terrain)
        height, width = np.asarray(lat).shape
        if terrain.shape[-2:] != (height, width):
            raise ValueError("Terrain and latitude/longitude grids must have identical spatial shapes")

        self.register_buffer("dx_km", torch.from_numpy(dx_km).view(1, 1, height, 1))
        self.register_buffer("terrain_ux", torch.from_numpy(ux)[None, None])
        self.register_buffer("terrain_uy", torch.from_numpy(uy)[None, None])
        self.register_buffer("terrain_weight", torch.from_numpy(terrain_weight)[None, None])
        self.register_buffer(
            "monthly_increment_thresholds",
            torch.tensor(monthly_increment_thresholds, dtype=torch.float32),
        )
        self.register_buffer("hann_y", torch.hann_window(height, periodic=False).view(1, 1, height, 1))
        self.register_buffer("hann_x", torch.hann_window(width, periodic=False).view(1, 1, 1, width))
        fy = torch.fft.fftfreq(height)
        fx = torch.fft.rfftfreq(width)
        self.register_buffer("spectrum_radial_frequency", torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2))

        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.dy_km = float(dy_km)
        self.weights = weights
        self.data_loss = data_loss
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.scales = {
            "gradient": max(float(gradient_scale), 1.0e-8),
            "terrain": max(float(terrain_scale), 1.0e-8),
            "increment": max(float(increment_scale), 1.0e-8),
            "spectrum": max(float(spectrum_scale), 1.0e-8),
        }

    @classmethod
    def from_files(
        cls,
        dataset_root: str | Path,
        terrain_path: str | Path,
        stats_path: str | Path,
        physics_stats_path: str | Path,
        **kwargs,
    ) -> "PhysicalConstraintLoss":
        root = Path(dataset_root)
        stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
        physics_stats = json.loads(Path(physics_stats_path).read_text(encoding="utf-8"))
        return cls(
            lat=np.load(root / "target_lat.npy").astype(np.float32),
            lon=np.load(root / "target_lon_west.npy").astype(np.float32),
            terrain=np.load(terrain_path).astype(np.float32),
            target_mean=float(np.asarray(stats["target"]["mean"]).reshape(-1)[0]),
            target_std=float(np.asarray(stats["target"]["std"]).reshape(-1)[0]),
            monthly_increment_thresholds=physics_stats["monthly_abs_target_q995_k"],
            **kwargs,
        )

    def denormalize(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.float() * self.target_std + self.target_mean

    def _gradient_loss(
        self,
        analysis: torch.Tensor,
        truth: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        losses = []
        for step in (1, 4):
            dx = self.dx_km
            analysis_x = (analysis[..., step:] - analysis[..., :-step]) / (dx * step)
            truth_x = (truth[..., step:] - truth[..., :-step]) / (dx * step)
            mask_x = valid_mask[..., step:] & valid_mask[..., :-step]
            analysis_y = (analysis[..., step:, :] - analysis[..., :-step, :]) / (self.dy_km * step)
            truth_y = (truth[..., step:, :] - truth[..., :-step, :]) / (self.dy_km * step)
            mask_y = valid_mask[..., step:, :] & valid_mask[..., :-step, :]
            losses.append(_masked_l1(analysis_x, truth_x, mask_x))
            losses.append(_masked_l1(analysis_y, truth_y, mask_y))
        return torch.stack(losses).mean()

    def _terrain_loss(
        self,
        analysis: torch.Tensor,
        truth: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        dx = self.dx_km[..., 1:-1, :]
        analysis_x = (analysis[..., 1:-1, 2:] - analysis[..., 1:-1, :-2]) / (2.0 * dx)
        truth_x = (truth[..., 1:-1, 2:] - truth[..., 1:-1, :-2]) / (2.0 * dx)
        analysis_y = (analysis[..., 2:, 1:-1] - analysis[..., :-2, 1:-1]) / (2.0 * self.dy_km)
        truth_y = (truth[..., 2:, 1:-1] - truth[..., :-2, 1:-1]) / (2.0 * self.dy_km)
        directional_error = (
            (analysis_x - truth_x) * self.terrain_ux[..., 1:-1, 1:-1]
            + (analysis_y - truth_y) * self.terrain_uy[..., 1:-1, 1:-1]
        )
        mask = (
            valid_mask[..., 1:-1, 2:]
            & valid_mask[..., 1:-1, :-2]
            & valid_mask[..., 2:, 1:-1]
            & valid_mask[..., :-2, 1:-1]
            & torch.isfinite(directional_error)
        )
        if not mask.any():
            return directional_error.sum() * 0.0
        weighted = self.terrain_weight[..., 1:-1, 1:-1] * directional_error.abs()
        return weighted[mask].mean()

    def _increment_loss(
        self,
        increment: torch.Tensor,
        month_index: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        threshold = self.monthly_increment_thresholds[month_index].view(-1, 1, 1, 1)
        excess = torch.relu(increment.abs() - threshold).square()
        valid = valid_mask.bool() & torch.isfinite(excess)
        if not valid.any():
            return excess.sum() * 0.0
        return excess[valid].mean()

    def _spectrum_vector(self, field: torch.Tensor) -> torch.Tensor:
        x = field.float() - field.float().mean(dim=(-2, -1), keepdim=True)
        power = torch.fft.rfft2(x * self.hann_y * self.hann_x, norm="ortho").abs().square()
        radial = self.spectrum_radial_frequency
        masks = (
            (radial > 0.25) & (radial <= 0.5),
            (radial > 0.10) & (radial <= 0.25),
            (radial > (1.0 / 30.0)) & (radial <= 0.10),
            (radial > 0.0) & (radial <= (1.0 / 30.0)),
        )
        vector = torch.stack([power[..., mask].mean(dim=-1) for mask in masks], dim=-1)
        vector = vector / vector.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        return torch.log(vector.clamp_min(1.0e-12))

    def forward(
        self,
        pred_normalized: torch.Tensor,
        target_normalized: torch.Tensor,
        gfs_t2m: torch.Tensor,
        month_index: torch.Tensor,
        valid_mask: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        data = _masked_data_loss(
            pred_normalized,
            target_normalized,
            valid_mask,
            self.data_loss,
            self.smooth_l1_beta,
        )
        pred_increment = self.denormalize(pred_normalized)
        target_increment = self.denormalize(target_normalized)
        analysis = gfs_t2m.float() + pred_increment
        truth = gfs_t2m.float() + target_increment
        zero = data.detach() * 0.0
        gradient = self._gradient_loss(analysis, truth, valid_mask) if self.weights.gradient > 0 else zero
        terrain = self._terrain_loss(analysis, truth, valid_mask) if self.weights.terrain > 0 else zero
        increment = (
            self._increment_loss(pred_increment, month_index, valid_mask) if self.weights.increment > 0 else zero
        )
        spectrum = (
            F.l1_loss(self._spectrum_vector(analysis), self._spectrum_vector(truth))
            if self.weights.spectrum > 0
            else zero
        )
        ramp = 1.0 if self.warmup_epochs == 0 else min(max(float(epoch), 0.0) / self.warmup_epochs, 1.0)
        total = data + ramp * (
            self.weights.gradient * gradient / self.scales["gradient"]
            + self.weights.terrain * terrain / self.scales["terrain"]
            + self.weights.increment * increment / self.scales["increment"]
            + self.weights.spectrum * spectrum / self.scales["spectrum"]
        )
        return total, {
            "data": data,
            "gradient": gradient,
            "terrain": terrain,
            "increment": increment,
            "spectrum": spectrum,
            "physics_ramp": data.new_tensor(ramp),
        }
