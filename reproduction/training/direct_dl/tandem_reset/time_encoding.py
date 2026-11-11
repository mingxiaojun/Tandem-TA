"""The original six-channel UTC/day-of-year/local-solar-time encoding."""
from __future__ import annotations

import numpy as np
import pandas as pd

TIME_ENCODING = "utc_local6_original"
TIME_CHANNELS = 6
TIME_ORDER = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "local_hour_sin", "local_hour_cos"]


def utc_time_vector(value) -> np.ndarray:
    ts = pd.to_datetime(value, format="%Y%m%d%H", utc=True) if isinstance(value, str) and len(value) == 10 and value.isdigit() else pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    hour = np.float32(ts.hour)
    doy = np.float32(ts.dayofyear)
    hour_phase = np.float32(2 * np.pi) * hour / np.float32(24)
    doy_phase = np.float32(2 * np.pi) * doy / np.float32(365.2425)
    return np.array([np.sin(hour_phase), np.cos(hour_phase), np.sin(doy_phase), np.cos(doy_phase)], dtype=np.float32)


def spatial_time_features(value, lon_east: np.ndarray) -> np.ndarray:
    """Return [6,H,W]; the last pair varies with longitude as in original E1/C."""
    ts = pd.to_datetime(value, format="%Y%m%d%H", utc=True) if isinstance(value, str) and len(value) == 10 and value.isdigit() else pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    lon_east = np.asarray(lon_east, dtype=np.float32)
    base = utc_time_vector(ts)
    local_hour = (np.float32(ts.hour) + lon_east / np.float32(15)) % np.float32(24)
    local_phase = np.float32(2 * np.pi) * local_hour / np.float32(24)
    return np.stack([
        *(np.full_like(lon_east, value, dtype=np.float32) for value in base),
        np.sin(local_phase).astype(np.float32), np.cos(local_phase).astype(np.float32),
    ], axis=0)
