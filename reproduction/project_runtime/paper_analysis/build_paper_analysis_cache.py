#!/usr/bin/env python3
"""Build a portable, RTMA-independent cache from completed Stage-2 outputs.

The cache is intentionally made of CSV/JSON/NPZ files so it can be copied to
Windows and plotted without PyTorch or access to the server data tree.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from paper_analysis_contract import (
    EXPERIMENTS,
    bilinear_sample_regular,
    load_grid,
    normalize_realization,
    normalize_valid_time,
    sha256_file,
    squeeze_grid,
)


SYSTEMS = ("gfs", "s1", "A", "B", "C", "D", "E", "B_IS")
EXPERIMENT_TO_SHORT = {
    "A_raw_full": "A", "B_two_stage_full": "B", "C_raw_no_terrain": "C",
    "D_two_stage_no_terrain": "D", "E_two_stage_no_multiscale": "E", "B_IS": "B_IS",
}
RESPONSE_EXPERIMENTS = ("B", "D", "E")
DISTANCE_EDGES_KM = np.asarray([0, 5, 15, 30, 50, 100, 200, np.inf], np.float32)
DZ_EDGES_M = np.asarray([0, 100, 300, 600, 1000, 1500, np.inf], np.float32)
RELIEF_EDGES_M = np.asarray([0, 50, 150, 300, 600, 1000, np.inf], np.float32)
SIGNED_DZ_EDGES_M = np.asarray(
    [-np.inf, -1500, -1000, -600, -300, -100, 0, 100, 300, 600, 1000, 1500, np.inf],
    np.float32,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--terrain-npy", type=Path, required=True)
    parser.add_argument("--elevation-npy", type=Path, required=True)
    parser.add_argument("--common-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grid-stride", type=int, default=4)
    parser.add_argument("--max-times", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_npz_grid(z: Any, key: str, shape: tuple[int, int]) -> np.ndarray:
    value = squeeze_grid(z[key], name=key).astype(np.float32, copy=False)
    if value.shape != shape:
        raise ValueError(f"{key} shape {value.shape} != {shape}")
    return value


def binned_sums(
    bin_index: np.ndarray,
    n_bins: int,
    weights: np.ndarray,
    response: np.ndarray,
    improvement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid = (
        (bin_index >= 0) & (bin_index < n_bins) & np.isfinite(weights) & (weights > 0)
        & np.isfinite(response) & np.isfinite(improvement)
    )
    index = bin_index[valid]
    w = weights[valid].astype(np.float64)
    r = response[valid].astype(np.float64)
    imp = improvement[valid].astype(np.float64)
    count = np.bincount(index, minlength=n_bins).astype(np.int64)
    sum_w = np.bincount(index, weights=w, minlength=n_bins)
    sum_response = np.bincount(index, weights=w * r, minlength=n_bins)
    sum_abs_response = np.bincount(index, weights=w * np.abs(r), minlength=n_bins)
    sum_improvement = np.bincount(index, weights=w * imp, minlength=n_bins)
    return count, sum_w, sum_response, sum_abs_response, sum_improvement


def mse_sums(error: np.ndarray) -> tuple[float, int]:
    valid = np.isfinite(error)
    if not np.any(valid):
        return np.nan, 0
    return float(np.square(error[valid].astype(np.float64)).sum()), int(valid.sum())


def gradient_sums(field: np.ndarray, reference: np.ndarray) -> tuple[float, int]:
    error_y = np.diff(field, axis=0) - np.diff(reference, axis=0)
    error_x = np.diff(field, axis=1) - np.diff(reference, axis=1)
    sy, ny = mse_sums(error_y)
    sx, nx = mse_sums(error_x)
    return float(sy + sx), int(ny + nx)


def resolve_station_sources(workflow_root: Path) -> dict[str, Path]:
    manifest = (
        workflow_root / "stage2_rational_product_9ch" / "data" / "hybrid" /
        "precomputed" / "manifest_stage2_precomputed_test.csv"
    )
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    frame = pd.read_csv(manifest, dtype={"valid_time": str, "realization": str})
    required = {"valid_time", "realization", "station_source_npz"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{manifest} is missing {sorted(required.difference(frame.columns))}")
    frame["valid_time"] = frame["valid_time"].map(normalize_valid_time)
    frame["realization"] = frame["realization"].map(normalize_realization)
    frame = frame.loc[frame["realization"].eq(0)]
    if frame["valid_time"].duplicated().any():
        raise ValueError(f"Duplicate hybrid r00 test times in {manifest}")
    return {row.valid_time: Path(str(row.station_source_npz)) for row in frame.itertuples(index=False)}


def nearest_station_terrain(
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    grid_elevation: np.ndarray,
    station_lat: np.ndarray,
    station_lon: np.ndarray,
    station_elevation: np.ndarray,
) -> np.ndarray:
    lat0 = float(np.nanmean(grid_lat))
    cosine = np.cos(np.deg2rad(lat0))
    station_xy = np.column_stack((station_lon * 111.32 * cosine, station_lat * 111.32))
    grid_xy = np.column_stack((grid_lon * 111.32 * cosine, grid_lat * 111.32))
    nearest = cKDTree(station_xy).query(grid_xy, k=1, workers=1)[1]
    return np.abs(grid_elevation - station_elevation[nearest]).astype(np.float32)


def main() -> None:
    args = parse_args()
    if args.grid_stride < 1:
        raise ValueError("--grid-stride must be >= 1")
    main_outputs = (
        "static_grid.npz", "paired_station_records.npz", "per_time_metrics.npz",
        "response_distance_statistics.npz", "terrain_2d_statistics.npz",
        "spatial_error_statistics.npz", "terrain_direction_statistics.npz",
    )
    existing = [name for name in main_outputs if (args.out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Cache outputs already exist: {existing}; pass --overwrite")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = args.out_dir / "cases"
    cases_dir.mkdir(exist_ok=True)

    common = pd.read_csv(args.common_manifest, dtype={"valid_time": str})
    common["valid_time"] = common["valid_time"].map(normalize_valid_time)
    if common["valid_time"].duplicated().any():
        raise ValueError("Duplicate times in common manifest")
    common = common.sort_values("valid_time").reset_index(drop=True)
    if args.max_times:
        common = common.iloc[: args.max_times].copy()
    if common.empty:
        raise ValueError("No common test times")

    lat1d = np.load(args.dataset_root / "target_lat_1d.npy").astype(np.float64)
    lon1d = np.load(args.dataset_root / "target_lon_west_1d.npy").astype(np.float64)
    lat2d = np.load(args.dataset_root / "target_lat.npy").astype(np.float32)
    lon2d = np.load(args.dataset_root / "target_lon_west.npy").astype(np.float32)
    shape = (lat1d.size, lon1d.size)
    if lat2d.shape != shape or lon2d.shape != shape:
        raise ValueError(f"Coordinate grid mismatch: {lat2d.shape}, {lon2d.shape}, expected {shape}")
    terrain = np.load(args.terrain_npy).astype(np.float32)
    if terrain.shape != (8, *shape):
        raise ValueError(f"Terrain shape {terrain.shape} != {(8, *shape)}")
    elevation = load_grid(args.elevation_npy, expected_shape=shape)
    area_weight = np.cos(np.deg2rad(lat2d)).astype(np.float32)
    np.savez_compressed(
        args.out_dir / "static_grid.npz", lat=lat2d, lon=lon2d, elevation_m=elevation,
        terrain=terrain, area_weight=area_weight,
        terrain_channel_order=np.asarray([
            "true_minus_hrrr_terrain_m", "slope_deg", "aspect_sin_downslope",
            "aspect_cos_downslope", "tpi_15km_m", "terrain_relief_15km_m",
            "valley_cold_air_pooling_index_15km_m", "relative_elevation_15km_0to1",
        ]),
    )

    source_lookup = resolve_station_sources(args.workflow_root)
    n_time, n_system = len(common), len(SYSTEMS)
    grid_sse = np.full((n_time, n_system), np.nan, np.float64)
    grid_count = np.zeros((n_time, n_system), np.int64)
    gradient_sse = np.full((n_time, n_system), np.nan, np.float64)
    gradient_count = np.zeros((n_time, n_system), np.int64)
    tendency_sse = np.full((n_time, n_system), np.nan, np.float64)
    tendency_count = np.zeros((n_time, n_system), np.int64)
    station_sse = np.full((n_time, n_system, 2), np.nan, np.float64)
    station_count = np.zeros((n_time, n_system, 2), np.int64)

    n_distance = len(DISTANCE_EDGES_KM) - 1
    distance_shape = (n_time, len(RESPONSE_EXPERIMENTS), n_distance)
    distance_count = np.zeros(distance_shape, np.int64)
    distance_sum_w = np.zeros(distance_shape, np.float64)
    distance_sum_response = np.zeros(distance_shape, np.float64)
    distance_sum_abs_response = np.zeros(distance_shape, np.float64)
    distance_sum_improvement = np.zeros(distance_shape, np.float64)

    n_dz, n_relief = len(DZ_EDGES_M) - 1, len(RELIEF_EDGES_M) - 1
    terrain_shape = (n_time, n_distance, n_dz, n_relief)
    terrain_count = np.zeros(terrain_shape, np.int64)
    terrain_sum_w = np.zeros(terrain_shape, np.float64)
    terrain_sum_abs_response = np.zeros(terrain_shape, np.float64)
    terrain_sum_improvement = np.zeros(terrain_shape, np.float64)

    n_signed_dz = len(SIGNED_DZ_EDGES_M) - 1
    direction_shape = (n_time, n_distance, n_signed_dz)
    direction_count = np.zeros(direction_shape, np.int64)
    direction_sum_w = np.zeros(direction_shape, np.float64)
    direction_sum_response = np.zeros(direction_shape, np.float64)
    direction_sum_abs_response = np.zeros(direction_shape, np.float64)
    direction_sum_improvement = np.zeros(direction_shape, np.float64)

    spatial_sum_error = np.zeros((n_system, *shape), np.float64)
    spatial_sum_sq_error = np.zeros((n_system, *shape), np.float64)
    spatial_count = np.zeros((n_system, *shape), np.int32)
    spatial_response_sum = np.zeros((len(RESPONSE_EXPERIMENTS), *shape), np.float64)
    spatial_abs_response_sum = np.zeros((len(RESPONSE_EXPERIMENTS), *shape), np.float64)
    spatial_response_count = np.zeros((len(RESPONSE_EXPERIMENTS), *shape), np.int32)
    spatial_improvement_sum = np.zeros((len(RESPONSE_EXPERIMENTS), *shape), np.float64)
    spatial_improvement_count = np.zeros((len(RESPONSE_EXPERIMENTS), *shape), np.int32)

    station_chunks: dict[str, list[np.ndarray]] = {
        "time_index": [], "station_id": [], "role": [], "latitude": [], "longitude": [],
        "grid_elevation_m": [], "terrain_relief_15km_m": [], "obs_t2m_k": [],
    }
    station_field_names = (
        "gfs", "s1", "hrrr", "A_real", "A_zero", "B_real", "B_zero",
        "C_real", "C_zero", "D_real", "D_zero", "E_real", "E_zero", "B_IS_real",
    )
    for name in station_field_names:
        station_chunks[name] = []

    score_mean_innovation = np.full(n_time, np.nan, np.float32)
    score_mean_abs_response = np.full(n_time, np.nan, np.float32)
    score_mean_relief = np.full(n_time, np.nan, np.float32)
    previous: dict[str, np.ndarray] | None = None

    coarse = (slice(None, None, args.grid_stride), slice(None, None, args.grid_stride))
    coarse_lat = lat2d[coarse].ravel()
    coarse_lon = lon2d[coarse].ravel()
    coarse_elevation = elevation[coarse].ravel()
    coarse_relief = terrain[5][coarse].ravel()
    coarse_weight = area_weight[coarse].ravel()

    for time_index, row in enumerate(common.itertuples(index=False)):
        valid_time = row.valid_time
        row_map = row._asdict()
        fields: dict[str, np.ndarray] = {}
        for spec in EXPERIMENTS:
            short = EXPERIMENT_TO_SHORT[spec.experiment_id]
            for condition in spec.conditions:
                column = f"{spec.experiment_id}__{condition}__analysis"
                fields[f"{short}_{condition}"] = load_grid(row_map[column], expected_shape=shape)

        raw_sample_path = Path(str(row_map["A_raw_full__real__sample"]))
        hybrid_sample_path = Path(str(row_map["B_two_stage_full__real__sample"]))
        raw_contract_paths = {
            Path(str(row_map[f"{experiment}__{condition}__sample"]))
            for experiment in ("A_raw_full", "C_raw_no_terrain") for condition in ("real", "zero")
        }
        hybrid_contract_paths = {
            Path(str(row_map[f"{experiment}__{condition}__sample"]))
            for experiment in ("B_two_stage_full", "D_two_stage_no_terrain", "E_two_stage_no_multiscale")
            for condition in ("real", "zero")
        }
        is_sample_path = Path(str(row_map["B_IS__real__sample"]))
        if raw_contract_paths != {raw_sample_path}:
            raise ValueError(f"A/C raw samples are not identical at {valid_time}: {raw_contract_paths}")
        if hybrid_contract_paths != {hybrid_sample_path}:
            raise ValueError(f"B/D/E hybrid samples are not identical at {valid_time}: {hybrid_contract_paths}")
        with np.load(raw_sample_path, allow_pickle=False) as raw_z:
            gfs = load_npz_grid(raw_z, "background_t2m", shape)
            raw_all_ids = raw_z["all_station_ids"].astype(str)
            raw_input_ids = raw_z["input_station_ids"].astype(str)
            raw_holdout_ids = raw_z["holdout_station_ids"].astype(str)
        with np.load(hybrid_sample_path, allow_pickle=False) as hybrid_z:
            s1 = load_npz_grid(hybrid_z, "background_t2m", shape)
            hrrr = load_npz_grid(hybrid_z, "hrrr_t2m", shape)
            distance = load_npz_grid(hybrid_z, "nearest_input_distance_km", shape)
            frozen_all_ids = hybrid_z["all_station_ids"].astype(str)
            frozen_input_ids = hybrid_z["input_station_ids"].astype(str)
            frozen_holdout_ids = hybrid_z["holdout_station_ids"].astype(str)
        with np.load(is_sample_path, allow_pickle=False) as is_z:
            is_all_ids = is_z["all_station_ids"].astype(str)
            is_input_ids = is_z["input_station_ids"].astype(str)
            is_holdout_ids = is_z["holdout_station_ids"].astype(str)
        for label, left, right in (
            ("raw/hybrid all", raw_all_ids, frozen_all_ids),
            ("raw/hybrid input", raw_input_ids, frozen_input_ids),
            ("raw/hybrid holdout", raw_holdout_ids, frozen_holdout_ids),
            ("is/hybrid all", is_all_ids, frozen_all_ids),
            ("is/hybrid input", is_input_ids, frozen_input_ids),
            ("is/hybrid holdout", is_holdout_ids, frozen_holdout_ids),
        ):
            if not np.array_equal(left, right):
                raise ValueError(f"Frozen station contract mismatch ({label}) at {valid_time}")

        source_path = source_lookup.get(valid_time)
        if source_path is None or not source_path.is_file():
            raise FileNotFoundError(f"Missing station source for {valid_time}: {source_path}")
        with np.load(source_path, allow_pickle=False) as station_z:
            station_ids = station_z["all_station_id"].astype(str)
            station_lat = station_z["all_lat"].astype(np.float32)
            station_lon = station_z["all_lon"].astype(np.float32)
            station_obs = station_z["all_obs_t2m_k"].astype(np.float32)
        if not np.array_equal(station_ids, frozen_all_ids):
            raise ValueError(f"Station ordering differs between source and hybrid sample at {valid_time}")
        input_set, holdout_set = set(frozen_input_ids.tolist()), set(frozen_holdout_ids.tolist())
        role = np.asarray([0 if sid in input_set else 1 if sid in holdout_set else -1 for sid in station_ids], np.int8)
        if np.any(role < 0) or set(station_ids.tolist()) != input_set.union(holdout_set):
            raise ValueError(f"Invalid input/holdout partition at {valid_time}")

        grid_fields = {
            "gfs": gfs, "s1": s1, "hrrr": hrrr,
            **{name: value for name, value in fields.items()},
        }
        sampled = {
            name: bilinear_sample_regular(value, lat1d, lon1d, station_lat, station_lon)
            for name, value in grid_fields.items()
        }
        sampled_elevation = bilinear_sample_regular(elevation, lat1d, lon1d, station_lat, station_lon)
        sampled_relief = bilinear_sample_regular(terrain[5], lat1d, lon1d, station_lat, station_lon)
        station_chunks["time_index"].append(np.full(len(station_ids), time_index, np.int16))
        station_chunks["station_id"].append(station_ids.astype("U32"))
        station_chunks["role"].append(role)
        station_chunks["latitude"].append(station_lat)
        station_chunks["longitude"].append(station_lon)
        station_chunks["grid_elevation_m"].append(sampled_elevation)
        station_chunks["terrain_relief_15km_m"].append(sampled_relief)
        station_chunks["obs_t2m_k"].append(station_obs)
        for name in station_field_names:
            station_chunks[name].append(sampled[name])

        system_fields = {
            "gfs": gfs, "s1": s1, "A": fields["A_real"], "B": fields["B_real"],
            "C": fields["C_real"], "D": fields["D_real"], "E": fields["E_real"],
            "B_IS": fields["B_IS_real"],
        }
        for system_index, system in enumerate(SYSTEMS):
            error = system_fields[system] - hrrr
            grid_sse[time_index, system_index], grid_count[time_index, system_index] = mse_sums(error)
            gradient_sse[time_index, system_index], gradient_count[time_index, system_index] = gradient_sums(system_fields[system], hrrr)
            finite_error = np.isfinite(error)
            spatial_sum_error[system_index][finite_error] += error[finite_error]
            spatial_sum_sq_error[system_index][finite_error] += np.square(error[finite_error].astype(np.float64))
            spatial_count[system_index][finite_error] += 1
            station_values = sampled[system if system in ("gfs", "s1") else f"{system}_real"]
            reference_values = sampled["hrrr"]
            for role_value in (0, 1):
                mask = role == role_value
                station_sse[time_index, system_index, role_value], station_count[time_index, system_index, role_value] = mse_sums(
                    station_values[mask] - reference_values[mask]
                )
        if previous is not None:
            hrrr_tendency = hrrr - previous["hrrr"]
            for system_index, system in enumerate(SYSTEMS):
                tendency_sse[time_index, system_index], tendency_count[time_index, system_index] = mse_sums(
                    (system_fields[system] - previous[system]) - hrrr_tendency
                )
        previous = {"hrrr": np.array(hrrr, copy=True), **{k: np.array(v, copy=True) for k, v in system_fields.items()}}

        coarse_distance = distance[coarse].ravel()
        distance_bin = np.digitize(coarse_distance, DISTANCE_EDGES_KM[1:-1], right=False)
        hrrr_coarse = hrrr[coarse].ravel()
        for response_index, short in enumerate(RESPONSE_EXPERIMENTS):
            real = fields[f"{short}_real"][coarse].ravel()
            zero = fields[f"{short}_zero"][coarse].ravel()
            response = real - zero
            improvement = np.abs(zero - hrrr_coarse) - np.abs(real - hrrr_coarse)
            values = binned_sums(distance_bin, n_distance, coarse_weight, response, improvement)
            distance_count[time_index, response_index], distance_sum_w[time_index, response_index], \
                distance_sum_response[time_index, response_index], distance_sum_abs_response[time_index, response_index], \
                distance_sum_improvement[time_index, response_index] = values
            full_real = fields[f"{short}_real"]
            full_zero = fields[f"{short}_zero"]
            full_response = full_real - full_zero
            full_improvement = np.abs(full_zero - hrrr) - np.abs(full_real - hrrr)
            finite_response = np.isfinite(full_response)
            finite_improvement = np.isfinite(full_improvement)
            spatial_response_sum[response_index][finite_response] += full_response[finite_response]
            spatial_abs_response_sum[response_index][finite_response] += np.abs(full_response[finite_response])
            spatial_response_count[response_index][finite_response] += 1
            spatial_improvement_sum[response_index][finite_improvement] += full_improvement[finite_improvement]
            spatial_improvement_count[response_index][finite_improvement] += 1

        input_mask = role == 0
        input_elevation = sampled_elevation[input_mask]
        absolute_dz = nearest_station_terrain(
            coarse_lat, coarse_lon, coarse_elevation,
            station_lat[input_mask], station_lon[input_mask], input_elevation,
        )
        # Re-query the nearest station to preserve the sign for directionality.
        lat0 = float(np.nanmean(coarse_lat))
        cosine = np.cos(np.deg2rad(lat0))
        station_xy = np.column_stack((station_lon[input_mask] * 111.32 * cosine, station_lat[input_mask] * 111.32))
        grid_xy = np.column_stack((coarse_lon * 111.32 * cosine, coarse_lat * 111.32))
        nearest_index = cKDTree(station_xy).query(grid_xy, k=1, workers=1)[1]
        signed_dz = coarse_elevation - input_elevation[nearest_index]
        if not np.allclose(np.abs(signed_dz), absolute_dz, equal_nan=True, atol=1e-4):
            raise AssertionError("Signed and absolute nearest-station elevation differences disagree")
        dz_bin = np.digitize(absolute_dz, DZ_EDGES_M[1:-1], right=False)
        relief_bin = np.digitize(coarse_relief, RELIEF_EDGES_M[1:-1], right=False)
        flat_bin = distance_bin * (n_dz * n_relief) + dz_bin * n_relief + relief_bin
        valid_3d_bin = (
            np.isfinite(coarse_distance) & np.isfinite(absolute_dz) & np.isfinite(coarse_relief)
            & (distance_bin >= 0) & (distance_bin < n_distance)
            & (dz_bin >= 0) & (dz_bin < n_dz)
            & (relief_bin >= 0) & (relief_bin < n_relief)
        )
        flat_bin = np.where(valid_3d_bin, flat_bin, -1)
        b_response = fields["B_real"][coarse].ravel() - fields["B_zero"][coarse].ravel()
        b_improvement = np.abs(fields["B_zero"][coarse].ravel() - hrrr_coarse) - np.abs(fields["B_real"][coarse].ravel() - hrrr_coarse)
        values = binned_sums(flat_bin, n_distance * n_dz * n_relief, coarse_weight, b_response, b_improvement)
        terrain_count[time_index] = values[0].reshape(n_distance, n_dz, n_relief)
        terrain_sum_w[time_index] = values[1].reshape(n_distance, n_dz, n_relief)
        terrain_sum_abs_response[time_index] = values[3].reshape(n_distance, n_dz, n_relief)
        terrain_sum_improvement[time_index] = values[4].reshape(n_distance, n_dz, n_relief)

        signed_bin = np.digitize(signed_dz, SIGNED_DZ_EDGES_M[1:-1], right=False)
        flat_direction_bin = distance_bin * n_signed_dz + signed_bin
        valid_direction = (
            np.isfinite(coarse_distance) & np.isfinite(signed_dz)
            & (distance_bin >= 0) & (distance_bin < n_distance)
            & (signed_bin >= 0) & (signed_bin < n_signed_dz)
        )
        flat_direction_bin = np.where(valid_direction, flat_direction_bin, -1)
        values = binned_sums(
            flat_direction_bin, n_distance * n_signed_dz, coarse_weight, b_response, b_improvement
        )
        direction_count[time_index] = values[0].reshape(n_distance, n_signed_dz)
        direction_sum_w[time_index] = values[1].reshape(n_distance, n_signed_dz)
        direction_sum_response[time_index] = values[2].reshape(n_distance, n_signed_dz)
        direction_sum_abs_response[time_index] = values[3].reshape(n_distance, n_signed_dz)
        direction_sum_improvement[time_index] = values[4].reshape(n_distance, n_signed_dz)

        score_mean_innovation[time_index] = float(np.nanmean(station_obs[input_mask] - sampled["s1"][input_mask]))
        score_mean_abs_response[time_index] = float(np.nanmean(np.abs(b_response)))
        score_mean_relief[time_index] = float(np.nanmean(sampled_relief[input_mask]))
        if (time_index + 1) % args.progress_every == 0 or time_index + 1 == n_time:
            print(f"cached {time_index + 1}/{n_time} valid times", flush=True)

    valid_times = common["valid_time"].to_numpy(dtype="U10")
    np.savez_compressed(
        args.out_dir / "paired_station_records.npz", valid_time=valid_times,
        role_definition=np.asarray(["input", "holdout"]),
        **{name: np.concatenate(chunks) for name, chunks in station_chunks.items()},
    )
    np.savez_compressed(
        args.out_dir / "per_time_metrics.npz", valid_time=valid_times,
        systems=np.asarray(SYSTEMS), station_roles=np.asarray(["input", "holdout"]),
        grid_sse=grid_sse, grid_count=grid_count,
        gradient_sse=gradient_sse, gradient_count=gradient_count,
        tendency_6h_sse=tendency_sse, tendency_6h_count=tendency_count,
        station_sse=station_sse, station_count=station_count,
    )
    np.savez_compressed(
        args.out_dir / "response_distance_statistics.npz", valid_time=valid_times,
        experiments=np.asarray(RESPONSE_EXPERIMENTS), distance_edges_km=DISTANCE_EDGES_KM,
        count=distance_count, sum_weight=distance_sum_w, sum_response=distance_sum_response,
        sum_abs_response=distance_sum_abs_response, sum_abs_error_improvement=distance_sum_improvement,
    )
    np.savez_compressed(
        args.out_dir / "terrain_2d_statistics.npz", valid_time=valid_times,
        experiment=np.asarray("B"), distance_edges_km=DISTANCE_EDGES_KM,
        absolute_elevation_difference_edges_m=DZ_EDGES_M, relief_edges_m=RELIEF_EDGES_M,
        count=terrain_count, sum_weight=terrain_sum_w,
        sum_abs_response=terrain_sum_abs_response, sum_abs_error_improvement=terrain_sum_improvement,
        nearest_station_elevation_definition=np.asarray(
            "absolute GLO30 grid elevation difference to nearest input station; station elevation is GLO30 bilinear sample"
        ),
    )
    np.savez_compressed(
        args.out_dir / "terrain_direction_statistics.npz", valid_time=valid_times,
        experiment=np.asarray("B"), distance_edges_km=DISTANCE_EDGES_KM,
        signed_elevation_difference_edges_m=SIGNED_DZ_EDGES_M,
        count=direction_count, sum_weight=direction_sum_w,
        sum_response=direction_sum_response, sum_abs_response=direction_sum_abs_response,
        sum_abs_error_improvement=direction_sum_improvement,
        signed_difference_definition=np.asarray(
            "target GLO30 elevation minus GLO30 elevation sampled at nearest input station"
        ),
    )
    np.savez_compressed(
        args.out_dir / "spatial_error_statistics.npz", systems=np.asarray(SYSTEMS),
        sum_error=spatial_sum_error, sum_squared_error=spatial_sum_sq_error, count=spatial_count,
        response_experiments=np.asarray(RESPONSE_EXPERIMENTS),
        sum_response=spatial_response_sum, sum_abs_response=spatial_abs_response_sum,
        response_count=spatial_response_count,
        sum_abs_error_improvement=spatial_improvement_sum,
        abs_error_improvement_count=spatial_improvement_count,
    )

    score_table = pd.DataFrame({
        "valid_time": valid_times,
        "mean_input_innovation_obs_minus_s1_k": score_mean_innovation,
        "mean_abs_B_response_k": score_mean_abs_response,
        "mean_input_station_relief_m": score_mean_relief,
    })
    score_table.to_csv(args.out_dir / "case_scores.csv", index=False)
    median_response = float(np.nanmedian(score_mean_abs_response))
    selections = {
        "cold_innovation": int(np.nanargmin(score_mean_innovation)),
        "warm_innovation": int(np.nanargmax(score_mean_innovation)),
        "strong_response": int(np.nanargmax(score_mean_abs_response)),
        "complex_terrain": int(np.nanargmax(score_mean_relief)),
        "typical_response": int(np.nanargmin(np.abs(score_mean_abs_response - median_response))),
    }
    for case_name, index in selections.items():
        row_map = common.iloc[index].to_dict()
        with np.load(Path(str(row_map["A_raw_full__real__sample"])), allow_pickle=False) as z:
            case_gfs = load_npz_grid(z, "background_t2m", shape)
        with np.load(Path(str(row_map["B_two_stage_full__real__sample"])), allow_pickle=False) as z:
            case_s1 = load_npz_grid(z, "background_t2m", shape)
            case_hrrr = load_npz_grid(z, "hrrr_t2m", shape)
            case_distance = load_npz_grid(z, "nearest_input_distance_km", shape)
        payload: dict[str, np.ndarray] = {
            "valid_time": np.asarray(valid_times[index]), "gfs": case_gfs, "s1": case_s1,
            "hrrr": case_hrrr, "distance_to_input_station_km": case_distance,
        }
        for spec in EXPERIMENTS:
            short = EXPERIMENT_TO_SHORT[spec.experiment_id]
            for condition in spec.conditions:
                payload[f"{short}_{condition}"] = load_grid(
                    row_map[f"{spec.experiment_id}__{condition}__analysis"], expected_shape=shape
                )
        np.savez_compressed(cases_dir / f"{case_name}_{valid_times[index]}.npz", **payload)

    definitions = {
        "schema_version": "paper_analysis_cache_v1",
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "test_times": len(valid_times),
        "systems": list(SYSTEMS),
        "reference": "HRRR on the common 534x701 grid; HRRR is a reference analysis, not truth",
        "station_primary_role": "holdout",
        "response": "R = analysis(real innovation) - analysis(zero innovation)",
        "abs_error_improvement": "abs(zero-HRRR) - abs(real-HRRR); positive means real innovation improved absolute error",
        "grid_weight": "cos(latitude)",
        "grid_sampling_for_response_bins": f"every {args.grid_stride} grid points in both dimensions",
        "elevation": "GLO30 grid elevation, including bilinear GLO30 samples at stations",
        "uncertainty": "compute paired moving-block bootstrap on the valid_time axis locally; recommended block length 7 days and 2000 replicates",
        "limitations": [
            "No RTMA values are included; local RTMA matching is a separate phase.",
            "No SNOTEL or single-station perturbation is included in this cache.",
            "Terrain bins are descriptive/controlled comparisons and do not by themselves prove causal terrain adaptation.",
        ],
        "selected_cases": {name: valid_times[index] for name, index in selections.items()},
    }
    (args.out_dir / "metric_definitions.json").write_text(json.dumps(definitions, indent=2, ensure_ascii=False), encoding="utf-8")

    checksum_rows = []
    for path in sorted(args.out_dir.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.tsv":
            checksum_rows.append(f"{sha256_file(path)}\t{path.relative_to(args.out_dir).as_posix()}")
    (args.out_dir / "SHA256SUMS.tsv").write_text("\n".join(checksum_rows) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "times": len(valid_times), "out": str(args.out_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
