"""Shared contract helpers for the Stage-2 paper-analysis cache.

This module is deliberately independent of PyTorch.  The analysis jobs read
finished NumPy products only; they never mutate models, training data, or
prediction directories.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SEED = 2026
EXPECTED_TEST_TIMES = 1460
EXPECTED_FIRST_TEST_TIME = "2025070100"
EXPECTED_LAST_TEST_TIME = "2026063018"


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    background: str
    feature_set: str
    terrain_channels: int
    conditions: tuple[str, ...]


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("A_raw_full", "raw", "rational_product_9ch", 8, ("real", "zero")),
    Experiment("B_two_stage_full", "hybrid", "rational_product_9ch", 8, ("real", "zero")),
    Experiment("C_raw_no_terrain", "raw", "rational_product_9ch", 0, ("real", "zero")),
    Experiment("D_two_stage_no_terrain", "hybrid", "rational_product_9ch", 0, ("real", "zero")),
    Experiment("E_two_stage_no_multiscale", "hybrid", "no_multiscale_4ch", 8, ("real", "zero")),
    Experiment("B_IS", "is", "rational_product_9ch", 8, ("real",)),
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_valid_time(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if len(text) != 10 or not text.isdigit():
        raise ValueError(f"Invalid valid_time {value!r}; expected YYYYMMDDHH")
    return text


def normalize_realization(value: Any) -> int:
    text = str(value).strip().lower().replace("r", "")
    if text.endswith(".0"):
        text = text[:-2]
    return int(text)


def squeeze_grid(array: np.ndarray, *, name: str = "array") -> np.ndarray:
    value = np.asarray(array)
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 2:
        raise ValueError(f"{name} must reduce to (H,W), got {array.shape}")
    return value


def load_grid(path: str | Path, *, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    value = squeeze_grid(np.load(p, mmap_mode="r"), name=str(p)).astype(np.float32, copy=False)
    if expected_shape is not None and value.shape != expected_shape:
        raise ValueError(f"Grid mismatch for {p}: {value.shape} != {expected_shape}")
    return value


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_inference_manifest(
    path: Path,
    expected_internal_experiment: str,
    condition: str,
) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"valid_time": str, "realization": str})
    required = {
        "experiment", "split", "valid_time", "realization", "analysis_t2m_npy",
        "sample_npz", "checkpoint",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame.loc[frame["split"].astype(str).str.lower().eq("test")].copy()
    frame["valid_time"] = frame["valid_time"].map(normalize_valid_time)
    frame["realization"] = frame["realization"].map(normalize_realization)
    frame = frame.loc[frame["realization"].eq(0)].copy()
    if frame["valid_time"].duplicated().any():
        duplicated = frame.loc[frame["valid_time"].duplicated(False), "valid_time"].tolist()[:10]
        raise ValueError(f"Duplicate r00 test rows in {path}: {duplicated}")
    if not frame["experiment"].astype(str).eq(expected_internal_experiment).all():
        values = sorted(frame["experiment"].astype(str).unique().tolist())
        raise ValueError(
            f"Inference-program experiment mismatch in {path}: "
            f"expected {expected_internal_experiment!r}, got {values}. "
            "The A/B/C/D/E matrix identity is defined by the parent directory and training config."
        )
    frame["condition"] = condition
    return frame.sort_values("valid_time").reset_index(drop=True)


def bilinear_sample_regular(
    field: np.ndarray,
    lat1d: np.ndarray,
    lon1d: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> np.ndarray:
    """Vectorized bilinear sampling on monotonic regular 1-D coordinates."""
    field = np.asarray(field)
    lat_axis = np.asarray(lat1d, dtype=np.float64)
    lon_axis = np.asarray(lon1d, dtype=np.float64)
    qlat = np.asarray(latitude, dtype=np.float64)
    qlon = np.asarray(longitude, dtype=np.float64)
    if field.shape != (lat_axis.size, lon_axis.size):
        raise ValueError(f"field {field.shape} is incompatible with {(lat_axis.size, lon_axis.size)}")

    lat_flip = lat_axis[0] > lat_axis[-1]
    lon_flip = lon_axis[0] > lon_axis[-1]
    if lat_flip:
        lat_axis = lat_axis[::-1]
        field = field[::-1, :]
    if lon_flip:
        lon_axis = lon_axis[::-1]
        field = field[:, ::-1]

    inside = (
        np.isfinite(qlat) & np.isfinite(qlon)
        & (qlat >= lat_axis[0]) & (qlat <= lat_axis[-1])
        & (qlon >= lon_axis[0]) & (qlon <= lon_axis[-1])
    )
    out = np.full(np.broadcast(qlat, qlon).shape, np.nan, dtype=np.float32)
    if not np.any(inside):
        return out
    la = qlat[inside]
    lo = qlon[inside]
    i1 = np.searchsorted(lat_axis, la, side="right").clip(1, lat_axis.size - 1)
    j1 = np.searchsorted(lon_axis, lo, side="right").clip(1, lon_axis.size - 1)
    i0, j0 = i1 - 1, j1 - 1
    lat_den = lat_axis[i1] - lat_axis[i0]
    lon_den = lon_axis[j1] - lon_axis[j0]
    wy = np.divide(la - lat_axis[i0], lat_den, out=np.zeros_like(la), where=lat_den != 0)
    wx = np.divide(lo - lon_axis[j0], lon_den, out=np.zeros_like(lo), where=lon_den != 0)
    v00, v01 = field[i0, j0], field[i0, j1]
    v10, v11 = field[i1, j0], field[i1, j1]
    value = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11)
    out[inside] = value.astype(np.float32)
    return out


def weighted_sums(values: np.ndarray, weights: np.ndarray) -> tuple[float, float, int]:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return 0.0, 0.0, 0
    v = np.asarray(values, dtype=np.float64)[valid]
    w = np.asarray(weights, dtype=np.float64)[valid]
    return float(np.sum(v * w)), float(np.sum(w)), int(valid.sum())
