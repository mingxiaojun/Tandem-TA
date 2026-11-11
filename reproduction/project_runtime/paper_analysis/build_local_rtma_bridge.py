#!/usr/bin/env python3
"""Match local RTMA fields to the Stage-2 station evaluation records.

RTMA stays on its native Lambert grid.  The bridge samples it only at the
frozen station coordinates using four-neighbour inverse-distance weighting on
the sphere.  This is sufficient for the planned station-RMSE scatter and
station delta map without creating hundreds of regridded full-domain fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree


FILENAME_RE = re.compile(r"^(\d{8})_(\d{2})UTC_T2m\.nc$")
EARTH_RADIUS_KM = 6371.0088
SYSTEMS = ("gfs", "s1", "hrrr", "B", "rtma")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--rtma-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=4)
    parser.add_argument("--idw-power", type=float, default=2.0)
    parser.add_argument("--max-nearest-distance-km", type=float, default=5.0)
    parser.add_argument("--coordinate-check-every", type=int, default=100)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def filename_to_valid_time(path: Path) -> str:
    match = FILENAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected RTMA filename: {path.name}")
    return match.group(1) + match.group(2)


def latlon_to_unit_xyz(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(np.asarray(latitude, dtype=np.float64))
    lon = np.deg2rad(np.asarray(longitude, dtype=np.float64))
    cosine = np.cos(lat)
    return np.column_stack((cosine * np.cos(lon), cosine * np.sin(lon), np.sin(lat)))


def chord_to_great_circle_km(chord: np.ndarray) -> np.ndarray:
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.asarray(chord) / 2.0, 0.0, 1.0))


def idw_weights(distance_km: np.ndarray, power: float) -> np.ndarray:
    if power <= 0:
        raise ValueError("--idw-power must be positive")
    distance = np.asarray(distance_km, dtype=np.float64)
    weights = np.zeros_like(distance)
    exact = distance <= 1e-9
    exact_rows = exact.any(axis=1)
    if np.any(exact_rows):
        weights[exact_rows] = exact[exact_rows] / exact[exact_rows].sum(axis=1, keepdims=True)
    ordinary = ~exact_rows
    if np.any(ordinary):
        raw = np.power(distance[ordinary], -power)
        weights[ordinary] = raw / raw.sum(axis=1, keepdims=True)
    return weights


def interpolate_neighbors(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    effective = weights * finite
    denominator = effective.sum(axis=1)
    result = np.full(values.shape[0], np.nan, np.float32)
    valid = denominator > 0
    result[valid] = (
        np.nansum(values[valid].astype(np.float64) * effective[valid], axis=1)
        / denominator[valid]
    ).astype(np.float32)
    return result, finite.sum(axis=1).astype(np.int8)


def mse_sums(error: np.ndarray) -> tuple[float, int]:
    finite = np.isfinite(error)
    if not np.any(finite):
        return np.nan, 0
    return float(np.square(error[finite].astype(np.float64)).sum()), int(finite.sum())


def main() -> None:
    args = parse_args()
    if args.neighbors < 1:
        raise ValueError("--neighbors must be >= 1")
    if args.coordinate_check_every < 1 or args.progress_every < 1:
        raise ValueError("check/progress intervals must be >= 1")
    if not args.cache_dir.is_dir() or not args.rtma_root.is_dir():
        raise FileNotFoundError("cache-dir and rtma-root must exist")
    required_source = args.cache_dir / "paired_station_records.npz"
    if not required_source.is_file():
        raise FileNotFoundError(required_source)
    main_outputs = (
        "rtma_station_records.npz", "rtma_station_summary.csv",
        "rtma_per_time_metrics.npz", "rtma_file_audit.csv", "rtma_bridge_contract.json",
    )
    existing = [name for name in main_outputs if (args.out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Outputs already exist: {existing}; pass --overwrite")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(required_source, allow_pickle=False) as z:
        valid_times = z["valid_time"].astype("U10")
        record_time_index = z["time_index"].astype(np.int32)
        station_id = z["station_id"].astype("U32")
        role = z["role"].astype(np.int8)
        latitude = z["latitude"].astype(np.float32)
        longitude = z["longitude"].astype(np.float32)
        obs = z["obs_t2m_k"].astype(np.float32)
        station_fields = {
            "gfs": z["gfs"].astype(np.float32),
            "s1": z["s1"].astype(np.float32),
            "hrrr": z["hrrr"].astype(np.float32),
            "B": z["B_real"].astype(np.float32),
        }
    n_records = len(station_id)
    if len(valid_times) != 1460 or np.unique(valid_times).size != 1460:
        raise ValueError(f"Expected 1460 unique cache times, got {len(valid_times)}")
    if any(len(value) != n_records for value in (record_time_index, role, latitude, longitude, obs, *station_fields.values())):
        raise ValueError("Station source arrays are not aligned")
    if set(np.unique(role).tolist()) != {0, 1}:
        raise ValueError(f"Unexpected station roles: {np.unique(role)}")

    files = sorted(args.rtma_root.glob("*.nc"))
    file_lookup = {filename_to_valid_time(path): path for path in files}
    if len(files) != len(file_lookup):
        raise ValueError("Duplicate RTMA valid times")
    missing = sorted(set(valid_times.tolist()).difference(file_lookup))
    extra = sorted(set(file_lookup).difference(valid_times.tolist()))
    if missing or extra:
        raise ValueError(f"RTMA/cache time mismatch: missing={missing[:10]}, extra={extra[:10]}")
    ordered_files = [file_lookup[time] for time in valid_times]

    location_key = np.char.add(
        np.char.add(np.char.add(station_id, "|"), np.char.mod("%.6f", latitude)),
        np.char.add("|", np.char.mod("%.6f", longitude)),
    )
    unique_key, unique_first, record_location_index = np.unique(
        location_key, return_index=True, return_inverse=True
    )
    location_lat = latitude[unique_first]
    location_lon = longitude[unique_first]

    first_file = ordered_files[0]
    with xr.open_dataset(first_file) as ds:
        if "t2m" not in ds or "latitude" not in ds or "longitude" not in ds:
            raise ValueError(f"Missing RTMA variables in {first_file}")
        grid_lat = ds["latitude"].values.astype(np.float32)
        grid_lon = ds["longitude"].values.astype(np.float32)
        if ds["t2m"].shape != grid_lat.shape or grid_lon.shape != grid_lat.shape:
            raise ValueError("RTMA t2m/coordinate shape mismatch")
        if str(ds["t2m"].attrs.get("units", "")) != "K":
            raise ValueError("RTMA t2m is not in kelvin")
    coordinate_mask = np.isfinite(grid_lat) & np.isfinite(grid_lon)
    coordinate_flat_index = np.flatnonzero(coordinate_mask)
    tree = cKDTree(latlon_to_unit_xyz(grid_lat[coordinate_mask], grid_lon[coordinate_mask]))
    chord_distance, neighbor_compact_index = tree.query(
        latlon_to_unit_xyz(location_lat, location_lon), k=args.neighbors, workers=1
    )
    if args.neighbors == 1:
        chord_distance = chord_distance[:, None]
        neighbor_compact_index = neighbor_compact_index[:, None]
    distance_km = chord_to_great_circle_km(chord_distance)
    if float(np.max(distance_km[:, 0])) > args.max_nearest_distance_km:
        raise ValueError(
            f"A station is {float(np.max(distance_km[:, 0])):.3f} km from its nearest RTMA node; "
            f"limit={args.max_nearest_distance_km:.3f} km"
        )
    neighbor_flat_index = coordinate_flat_index[neighbor_compact_index]
    weights = idw_weights(distance_km, args.idw_power)

    order = np.argsort(record_time_index, kind="stable")
    boundaries = np.searchsorted(record_time_index[order], np.arange(len(valid_times) + 1))
    rtma_station = np.full(n_records, np.nan, np.float32)
    valid_neighbor_count = np.zeros(n_records, np.int8)
    nearest_distance = distance_km[record_location_index, 0].astype(np.float32)
    audit_rows: list[dict[str, object]] = []
    reference_lat = grid_lat
    reference_lon = grid_lon

    for time_index, (valid_time, path) in enumerate(zip(valid_times, ordered_files)):
        with xr.open_dataset(path) as ds:
            file_valid_time = pd.Timestamp(ds["valid_time"].values).strftime("%Y%m%d%H")
            if file_valid_time != valid_time:
                raise ValueError(f"RTMA internal time mismatch: {path}: {file_valid_time} != {valid_time}")
            if str(ds["t2m"].attrs.get("units", "")) != "K":
                raise ValueError(f"RTMA unit mismatch in {path}")
            field = ds["t2m"].values.astype(np.float32)
            if field.shape != reference_lat.shape:
                raise ValueError(f"RTMA shape mismatch in {path}: {field.shape}")
            check_coordinates = (
                time_index == 0 or time_index == len(valid_times) - 1
                or time_index % args.coordinate_check_every == 0
            )
            if check_coordinates:
                if not np.array_equal(ds["latitude"].values, reference_lat, equal_nan=True):
                    raise ValueError(f"RTMA latitude grid changed in {path}")
                if not np.array_equal(ds["longitude"].values, reference_lon, equal_nan=True):
                    raise ValueError(f"RTMA longitude grid changed in {path}")
        neighbor_values = field.ravel()[neighbor_flat_index]
        location_values, location_valid_count = interpolate_neighbors(neighbor_values, weights)
        record_indices = order[boundaries[time_index]:boundaries[time_index + 1]]
        locations = record_location_index[record_indices]
        rtma_station[record_indices] = location_values[locations]
        valid_neighbor_count[record_indices] = location_valid_count[locations]
        finite_field = np.isfinite(field)
        audit_rows.append({
            "valid_time": valid_time, "filename": path.name, "bytes": path.stat().st_size,
            "internal_valid_time": file_valid_time, "shape_y": field.shape[0], "shape_x": field.shape[1],
            "units": "K", "finite_fraction": float(finite_field.mean()),
            "minimum_k": float(np.nanmin(field)), "maximum_k": float(np.nanmax(field)),
            "coordinates_checked": bool(check_coordinates),
        })
        if (time_index + 1) % args.progress_every == 0 or time_index + 1 == len(valid_times):
            print(f"matched RTMA {time_index + 1}/{len(valid_times)}", flush=True)

    if not np.isfinite(rtma_station).all():
        raise ValueError(f"Non-finite RTMA station samples: {int((~np.isfinite(rtma_station)).sum())}")
    if not np.all((valid_neighbor_count >= 1) & (valid_neighbor_count <= args.neighbors)):
        raise ValueError("Invalid RTMA neighbor counts")

    n_time, n_system = len(valid_times), len(SYSTEMS)
    per_time_sse = np.full((n_time, n_system, 2), np.nan, np.float64)
    per_time_count = np.zeros((n_time, n_system, 2), np.int64)
    all_fields = {**station_fields, "rtma": rtma_station}
    for time_index in range(n_time):
        record_indices = order[boundaries[time_index]:boundaries[time_index + 1]]
        for system_index, system in enumerate(SYSTEMS):
            error = all_fields[system][record_indices] - obs[record_indices]
            local_role = role[record_indices]
            for role_value in (0, 1):
                selected = error[local_role == role_value]
                per_time_sse[time_index, system_index, role_value], per_time_count[time_index, system_index, role_value] = mse_sums(selected)

    summary_rows: list[dict[str, object]] = []
    for station in np.unique(station_id):
        station_mask = station_id == station
        for role_value, role_name in ((0, "input"), (1, "holdout")):
            selected = station_mask & (role == role_value)
            count = int(selected.sum())
            if count == 0:
                continue
            row: dict[str, object] = {
                "station_id": station, "role": role_name, "n": count,
                "latitude": float(np.nanmedian(latitude[selected])),
                "longitude": float(np.nanmedian(longitude[selected])),
                "mean_nearest_rtma_distance_km": float(np.mean(nearest_distance[selected])),
            }
            for system in SYSTEMS:
                error = all_fields[system][selected] - obs[selected]
                row[f"{system}_bias_k"] = float(np.mean(error))
                row[f"{system}_mae_k"] = float(np.mean(np.abs(error)))
                row[f"{system}_rmse_k"] = float(np.sqrt(np.mean(np.square(error.astype(np.float64)))))
            row["b_minus_rtma_rmse_k"] = row["B_rmse_k"] - row["rtma_rmse_k"]
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(["role", "station_id"]).reset_index(drop=True)

    np.savez_compressed(
        args.out_dir / "rtma_station_records.npz", valid_time=valid_times,
        time_index=record_time_index, station_id=station_id, role=role,
        latitude=latitude, longitude=longitude, obs_t2m_k=obs,
        gfs=station_fields["gfs"], s1=station_fields["s1"], hrrr=station_fields["hrrr"],
        B_real=station_fields["B"], rtma_t2m_k=rtma_station,
        nearest_rtma_grid_distance_km=nearest_distance,
        valid_rtma_neighbor_count=valid_neighbor_count,
        interpolation_method=np.asarray(
            f"spherical {args.neighbors}-neighbor inverse-distance weighting; power={args.idw_power:g}"
        ),
    )
    np.savez_compressed(
        args.out_dir / "rtma_per_time_metrics.npz", valid_time=valid_times,
        systems=np.asarray(SYSTEMS), roles=np.asarray(["input", "holdout"]),
        station_sse=per_time_sse, station_count=per_time_count,
    )
    summary.to_csv(args.out_dir / "rtma_station_summary.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(args.out_dir / "rtma_file_audit.csv", index=False)

    contract = {
        "schema_version": "local_rtma_bridge_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache_dir": str(args.cache_dir), "rtma_root": str(args.rtma_root),
        "test_times": len(valid_times), "station_records": n_records,
        "unique_station_locations": len(unique_key),
        "interpolation": {
            "method": "spherical nearest-neighbor query followed by inverse-distance weighting",
            "neighbors": args.neighbors, "power": args.idw_power,
            "maximum_nearest_distance_km": float(np.max(distance_km[:, 0])),
            "maximum_farthest_used_neighbor_distance_km": float(np.max(distance_km[:, -1])),
        },
        "coordinate_grid": {
            "shape": list(reference_lat.shape),
            "checks_every_n_files": args.coordinate_check_every,
            "checked_files": int(sum(bool(row["coordinates_checked"]) for row in audit_rows)),
        },
        "source_sha256": {"paired_station_records.npz": sha256_file(required_source)},
        "primary_evaluation_role": "holdout",
        "limitations": [
            "RTMA is sampled at station locations; this bridge does not regrid all RTMA fields to the 534x701 project grid.",
            "RTMA is a gridded reference analysis, not independent station truth.",
        ],
    }
    (args.out_dir / "rtma_bridge_contract.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    checksum_lines = []
    for name in main_outputs:
        path = args.out_dir / name
        checksum_lines.append(f"{sha256_file(path)}\t{name}")
    (args.out_dir / "SHA256SUMS.tsv").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    validation = {
        "status": "pass", "test_times": len(valid_times), "station_records": n_records,
        "holdout_records": int((role == 1).sum()), "station_summary_rows": len(summary),
        "nonfinite_rtma_station_values": int((~np.isfinite(rtma_station)).sum()),
    }
    (args.out_dir / "VALIDATION_PASS.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation), flush=True)


if __name__ == "__main__":
    main()
