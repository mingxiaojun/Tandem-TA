"""Read-only input audit for the fixed OI project; writes only audit reports.

This is not an OI solver. Full inference and multiprocessing are design items.
All required file paths are checked; array-level checks use stratified samples.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def resolve_source(value: str, root: Path, server_root: str) -> Path:
    value = value.replace("\\", "/")
    prefix = server_root.rstrip("/") + "/"
    if value.startswith(prefix):
        path = root / value[len(prefix):]
    elif Path(value).is_absolute():
        path = Path(value)
    else:
        path = root / value
    return path.resolve()


def grid_field(value: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = np.asarray(value)
    if a.shape == (1, *shape):
        a = a[0]
    if a.shape != shape:
        raise ValueError(f"Grid shape {a.shape} != {shape}")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite temperature in grid; needs explicit paired handling")
    if not 150 < float(a.min()) < float(a.max()) < 370:
        raise ValueError("Temperature array does not pass broad Kelvin sanity check")
    return a


def sample_bilinear(field, lat, lon, points_lat, points_lon):
    # Matches production ascending-axis operator. Fail instead of extrapolating.
    if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
        raise ValueError("Expected verified ascending production axes")
    if (np.any(points_lat < lat[0]) or np.any(points_lat > lat[-1])
            or np.any(points_lon < lon[0]) or np.any(points_lon > lon[-1])):
        raise ValueError("Station outside interpolation grid")
    iy = np.clip(np.searchsorted(lat, points_lat, side="right"), 1, len(lat) - 1)
    ix = np.clip(np.searchsorted(lon, points_lon, side="right"), 1, len(lon) - 1)
    wy = (points_lat - lat[iy - 1]) / (lat[iy] - lat[iy - 1])
    wx = (points_lon - lon[ix - 1]) / (lon[ix] - lon[ix - 1])
    pred = (field[iy - 1, ix - 1] * (1 - wy) * (1 - wx)
            + field[iy - 1, ix] * (1 - wy) * wx
            + field[iy, ix - 1] * wy * (1 - wx)
            + field[iy, ix] * wy * wx)
    return pred.astype(np.float32)


def audit_sample(row, paths, geo, shape):
    with np.load(paths["station_contract"], allow_pickle=False) as z:
        ids = z["all_station_id"].astype(str)
        input_ids = z["input_station_id"].astype(str)
        holdout_ids = z["holdout_station_id"].astype(str)
        obs = z["all_obs_t2m_k"].astype(np.float32)
        lat = z["all_lat"].astype(np.float32)
        lon = z["all_lon"].astype(np.float32)
    if len(set(ids)) != len(ids) or len(set(input_ids)) != len(input_ids) or len(set(holdout_ids)) != len(holdout_ids):
        raise ValueError("Duplicate station identity")
    if set(input_ids) & set(holdout_ids) or set(input_ids) | set(holdout_ids) != set(ids):
        raise ValueError("Invalid input/holdout partition")
    if not (np.isfinite(obs).all() and np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError("Nonfinite station values")
    if not 150 < float(obs.min()) <= float(obs.max()) < 370:
        raise ValueError("Station observations not physically plausible Kelvin")
    for key, number in (("n_total_stations", len(ids)), ("n_input_stations", len(input_ids)), ("n_holdout_stations", len(holdout_ids))):
        if int(row[key]) != number:
            raise ValueError(f"Manifest station count mismatch: {key}")
    index = {sid: i for i, sid in enumerate(ids)}
    hidx = np.array([index[sid] for sid in holdout_ids])
    iidx = np.array([index[sid] for sid in input_ids])
    with np.load(paths["raw_sample"], allow_pickle=False) as z:
        gfs = grid_field(z["background_t2m"], shape)
        hrrr = grid_field(z["hrrr_t2m"], shape)
        for key, expected in (("all_station_ids", ids), ("input_station_ids", input_ids), ("holdout_station_ids", holdout_ids)):
            if not np.array_equal(z[key].astype(str), expected):
                raise ValueError(f"Production raw sample disagrees with station contract: {key}")
        for key, expected in (("holdout_lat", lat[hidx]), ("holdout_lon", lon[hidx]), ("holdout_t2m_k", obs[hidx])):
            if not np.array_equal(z[key], expected):
                raise ValueError(f"Production holdout mismatch: {key}")
        if str(z["valid_time"].item()) != row["valid_time"]:
            raise ValueError("Raw cache valid_time mismatch")
    s1 = grid_field(np.load(paths["stage1_field"], allow_pickle=False), shape)
    bg_gfs = sample_bilinear(gfs, geo["latitude"], geo["longitude"], lat, lon)
    bg_s1 = sample_bilinear(s1, geo["latitude"], geo["longitude"], lat, lon)
    return {
        "valid_time": row["valid_time"], "n_input": len(input_ids), "n_holdout": len(holdout_ids),
        "gfs_input_innovation_minmax_k": [float((obs-bg_gfs)[iidx].min()), float((obs-bg_gfs)[iidx].max())],
        "s1_input_innovation_minmax_k": [float((obs-bg_s1)[iidx].min()), float((obs-bg_s1)[iidx].max())],
        "gfs_temperature_minmax_k": [float(gfs.min()), float(gfs.max())],
        "s1_temperature_minmax_k": [float(s1.min()), float(s1.max())],
        "hrrr_temperature_minmax_k": [float(hrrr.min()), float(hrrr.max())],
        "station_contract_sha256": digest(paths["station_contract"]),
        "stage1_field_sha256": digest(paths["stage1_field"]),
    }


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=base/"configs/oi_fixed_v1.json")
    parser.add_argument("--out", type=Path, default=base/"audit/preflight.json")
    parser.add_argument("--deep-samples-per-split", type=int, default=6)
    args = parser.parse_args()
    if args.deep_samples_per_split < 1:
        parser.error("At least one array-level sample per split is required")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    root = Path(cfg["project_root"]).resolve()
    data = cfg["data"]
    errors, missing, file_rows, splits = [], [], [], {}
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "config_sha256": digest(args.config), "project_root": str(root),
              "scope": "all required path existence and stratified array checks; not full numerical OI validation",
              "python": sys.executable, "python_version": platform.python_version(),
              "logical_cpus": os.cpu_count(), "physical_cores": None,
              "memory_total_gib": None, "memory_available_gib": None,
              "package_versions": {}, "splits": splits, "errors": errors}
    for name in ("numpy", "scipy", "psutil"):
        try:
            report["package_versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["package_versions"][name] = None
    try:
        import psutil
        report["physical_cores"] = psutil.cpu_count(logical=False)
        report["memory_total_gib"] = round(psutil.virtual_memory().total / 2**30, 2)
        report["memory_available_gib"] = round(psutil.virtual_memory().available / 2**30, 2)
    except ImportError:
        pass
    shape = tuple(data["expected_shape"])
    geo_path = root / data["geometry_npz"]
    geo = None
    try:
        with np.load(geo_path, allow_pickle=False) as z:
            geo = {key: z[key] for key in ("latitude", "longitude", "elevation_m", "land")}
        if geo["elevation_m"].shape != shape or geo["land"].shape != shape:
            raise ValueError("Geometry shape mismatch")
        if not np.isfinite(geo["elevation_m"]).all() or geo["land"].dtype != np.bool_:
            raise ValueError("Invalid elevation or land mask")
        if int(geo["land"].sum()) != data["expected_land_cells"]:
            raise ValueError("Land mask differs from paper domain")
        if not (np.all(np.diff(geo["latitude"]) > 0) and np.all(np.diff(geo["longitude"]) > 0)):
            raise ValueError("Expected ascending axes")
        report["geometry"] = {"path": str(geo_path), "sha256": digest(geo_path), "shape": list(shape),
                              "land_cells": int(geo["land"].sum()),
                              "elevation_minmax_m": [float(geo["elevation_m"].min()), float(geo["elevation_m"].max())]}
    except Exception as exc:
        errors.append(f"geometry: {type(exc).__name__}: {exc}")
    for split in data["splits"]:
        try:
            raw_path = root / data["raw_manifest_pattern"].format(split=split)
            hybrid_path = root / data["hybrid_manifest_pattern"].format(split=split)
            raw, hybrid = read_manifest(raw_path), read_manifest(hybrid_path)
            key = lambda r: (r["split"], r["valid_time"], int(r["realization"]))
            a, b = {key(r): r for r in raw}, {key(r): r for r in hybrid}
            if len(a) != len(raw) or len(b) != len(hybrid) or set(a) != set(b):
                raise ValueError("Duplicate or unpaired manifest timestamps")
            if len(a) != data["expected_counts"][split]:
                raise ValueError(f"Unexpected timestamp count {len(a)}")
            ordered = sorted(a)
            counts = np.array([int(a[k]["n_input_stations"]) for k in ordered])
            splits[split] = {"count": len(a), "first_time": ordered[0][1], "last_time": ordered[-1][1],
                "input_station_min_median_max": [int(counts.min()), float(np.median(counts)), int(counts.max())],
                "raw_manifest_sha256": digest(raw_path), "hybrid_manifest_sha256": digest(hybrid_path),
                "deep_samples": [], "required_missing": 0, "optional_hybrid_samples_present": 0}
            selected = set(np.linspace(0, len(ordered)-1, min(args.deep_samples_per_split,len(ordered)), dtype=int))
            for number, k in enumerate(ordered):
                r, s = a[k], b[k]
                if k[0] != split or k[2] != data["required_realization"]:
                    raise ValueError(f"Unexpected split/realization {k}")
                for field in ("n_input_stations", "n_holdout_stations", "n_total_stations", "split_source"):
                    if r[field] != s[field]:
                        raise ValueError(f"Manifest pairing mismatch {k}: {field}")
                if r["split_source"] != "reference_fixed":
                    raise ValueError(f"Station partition not frozen at {k}")
                resolve = lambda v: resolve_source(v, root, cfg["source_server_project_root"])
                if resolve(r["station_source_npz"]) != resolve(s["station_source_npz"]):
                    raise ValueError(f"Different observation contracts at {k}")
                if r["hrrr_t2m_npy"] != s["hrrr_t2m_npy"]:
                    raise ValueError(f"Different HRRR reference paths at {k}")
                paths = {"raw_sample": resolve(r["sample_npz"]),
                         "station_contract": resolve(r["station_source_npz"]),
                         "stage1_field": resolve(s["corrected_t2m_npy"])}
                splits[split]["optional_hybrid_samples_present"] += int(resolve(s["sample_npz"]).is_file())
                all_present = True
                for kind, p in paths.items():
                    present = p.is_file()
                    st = p.stat() if present else None
                    file_rows.append({"split": split, "valid_time": k[1], "kind": kind, "path": str(p),
                                      "exists": present, "bytes": st.st_size if st else 0,
                                      "mtime_ns": st.st_mtime_ns if st else 0})
                    if not present:
                        all_present = False
                        missing.append(file_rows[-1])
                        splits[split]["required_missing"] += 1
                if number in selected and all_present and geo is not None:
                    try:
                        result = audit_sample(r, paths, geo, shape)
                        splits[split]["deep_samples"].append(result)
                    except Exception as exc:
                        errors.append(f"{split}/{k[1]}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            errors.append(f"{split}: {type(exc).__name__}: {exc}")
    report["missing_file_count"] = len(missing)
    report["missing_files_first_20"] = missing[:20]
    report["status"] = "PASS" if not missing and not errors else "FAIL"
    report["solver_implemented"] = False
    report["full_oi_inference_run"] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    inventory = args.out.with_name(args.out.stem + "_files.csv")
    with inventory.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split","valid_time","kind","path","exists","bytes","mtime_ns"])
        writer.writeheader()
        writer.writerows(file_rows)
    print(json.dumps({"status": report["status"], "missing_files": len(missing), "errors": errors,
                      "splits": {k: {"times": v["count"], "deep_samples": len(v["deep_samples"])} for k,v in splits.items()},
                      "out": str(args.out)}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
