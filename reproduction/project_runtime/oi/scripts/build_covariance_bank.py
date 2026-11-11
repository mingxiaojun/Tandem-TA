"""Build exact unit-amplitude C H.T and H C H.T for frozen OI stations.

The bank contains correlations only. Each background applies its own sigma_b**2.
No full grid-by-grid covariance matrix is allocated. A completion marker is
written only after flushing, hashing and checking every delivered bank file.
"""
from __future__ import annotations

import os

for _thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from oi_common import (atomic_json, bilinear_stencil, hash_file, kernel,
                       load_config, load_geometry, load_records)


def station_key(sid: str, lat: float, lon: float) -> str:
    """Exact geometry key shared with the runner; preserve float32 source values."""
    return f"{sid}|{float(lat).hex()}|{float(lon).hex()}"


def _json_digest(value: dict) -> str:
    blob = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _resolve_source(value: str, root: Path, cfg: dict) -> Path:
    normalized = str(value).replace("\\", "/")
    prefix = cfg.get("source_server_project_root", "").rstrip("/")
    if prefix and normalized.startswith(prefix + "/"):
        return (root / normalized[len(prefix) + 1:]).resolve()
    result = Path(normalized)
    return (result if result.is_absolute() else root / result).resolve()


def collect_stations(cfg: dict, root: Path, splits: list[str]):
    """Read station contracts only; no temperature fields or truth are required."""
    by_id: dict[str, tuple[float, float]] = {}
    contract_files: dict[str, dict] = {}
    split_counts = {}
    for split in splits:
        records = load_records(cfg, root, split)
        split_counts[split] = len(records)
        for record in records:
            path = Path(record["station_contract"])
            with np.load(path, allow_pickle=False) as z:
                ids = z["all_station_id"].astype(str)
                input_ids = z["input_station_id"].astype(str)
                lat = np.asarray(z["all_lat"], dtype=np.float64)
                lon = np.asarray(z["all_lon"], dtype=np.float64)
            if ids.ndim != 1 or len(ids) != len(lat) or len(ids) != len(lon):
                raise ValueError(f"Invalid station coordinate dimensions: {path}")
            if len(set(ids)) != len(ids) or len(set(input_ids)) != len(input_ids):
                raise ValueError(f"Duplicate station identity: {path}")
            index = {sid: i for i, sid in enumerate(ids)}
            for sid in input_ids:
                if sid not in index:
                    raise ValueError(f"Input station {sid} missing from all IDs: {path}")
                j = index[sid]
                point = (float(lat[j]), float(lon[j]))
                if not np.isfinite(point).all():
                    raise ValueError(f"Nonfinite station coordinate: {sid}, {path}")
                if sid in by_id and by_id[sid] != point:
                    raise ValueError(
                        f"Station {sid} changed coordinates from {by_id[sid]} to {point}. "
                        "The frozen v3 contract requires resolving geometry before pooling.")
                by_id[sid] = point
            path_str = str(path.resolve())
            if path_str not in contract_files:
                contract_files[path_str] = {"path": path_str, "sha256": hash_file(path)}
        print(f"Station scan: split={split}, times={len(records)}, "
              f"unique_input_stations={len(by_id)}", flush=True)
    if not by_id:
        raise ValueError("No frozen input stations found")
    station_ids = np.asarray(sorted(by_id), dtype=str)
    station_lat = np.asarray([by_id[sid][0] for sid in station_ids], dtype=np.float64)
    station_lon = np.asarray([by_id[sid][1] for sid in station_ids], dtype=np.float64)
    return station_ids, station_lat, station_lon, split_counts, list(contract_files.values())


def build_bank(config_path: Path, root_override: str | None, out: Path,
               splits: list[str], block_size: int, overwrite: bool = False) -> dict:
    if block_size < 1:
        raise ValueError("Grid block size must be positive")
    cfg, root = load_config(config_path, project_root_override=root_override)
    root = Path(root)
    geo = load_geometry(cfg, root)
    ids, lat, lon, split_counts, contract_files = collect_stations(cfg, root, splits)
    idx, weights = bilinear_stencil(geo["latitude"], geo["longitude"], lat, lon)
    idx = np.asarray(idx, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if idx.shape != (len(ids), 4) or weights.shape != idx.shape:
        raise ValueError("Bilinear operator must have exactly four corners per station")
    if np.any(weights < -1e-12) or not np.allclose(weights.sum(axis=1), 1, atol=1e-12):
        raise ValueError("Invalid interpolation weights")
    embedding = np.asarray(geo["grid_xyz_scaled"], dtype=np.float64)
    if embedding.ndim != 2 or embedding.shape[1] != 4:
        raise ValueError("Expected grid embedding [XYZ/Lh, elevation/Lz]")
    ngrid, nstation = embedding.shape[0], len(ids)
    if ngrid != int(np.prod(geo["shape"])) or not np.isfinite(embedding).all():
        raise ValueError("Invalid full-grid embedding")
    if np.any(idx < 0) or np.any(idx >= ngrid):
        raise ValueError("Interpolation index outside full model grid")
    keys = np.asarray([station_key(sid, la, lo) for sid, la, lo in zip(ids, lat, lon)], dtype=str)
    manifest_hashes = {}
    for split in splits:
        for item in ("raw_manifest_pattern", "hybrid_manifest_pattern"):
            path = _resolve_source(cfg["data"][item].format(split=split), root, cfg)
            manifest_hashes[f"{split}:{item}"] = {"path": str(path), "sha256": hash_file(path)}
    geometry_path = _resolve_source(cfg["data"]["geometry_npz"], root, cfg)
    scientific_contract = {
        "geometry_sha256": hash_file(geometry_path),
        "full_grid_shape": list(geo["shape"]),
        "station_geometry_keys": keys.tolist(),
        "horizontal_scale_km": cfg["covariance"]["horizontal_scale_km"],
        "vertical_scale_m": cfg["covariance"]["vertical_scale_m"],
        "earth_radius_km": cfg["covariance"]["earth_radius_km"],
        "kernel": "exp(-0.5*scaled_4d_euclidean_squared_distance)",
        "observation_operator": "frozen_production_bilinear_four_grid_corners",
        "state_space": "full_model_grid_C_order",
        "sigma_applied": False,
    }
    bank_id = _json_digest(scientific_contract)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    final_names = ["grid_station.npy", "station_correlation.npy", "station_metadata.npz",
                   "metadata.json", "BANK_COMPLETE.json"]
    marker = out / "BANK_COMPLETE.json"
    if not overwrite and marker.exists():
        completed = json.loads(marker.read_text(encoding="utf-8-sig"))
        previous = json.loads((out / "metadata.json").read_text(encoding="utf-8-sig"))
        if (completed.get("status") != "COMPLETE" or previous.get("status") != "COMPLETE"
                or completed.get("bank_id") != bank_id or previous.get("bank_id") != bank_id
                or previous.get("scientific_contract") != scientific_contract
                or previous.get("manifest_hashes") != manifest_hashes
                or previous.get("station_contract_files") != contract_files):
            raise ValueError("Existing complete bank does not match frozen geometry/source contract")
        if hash_file(out / "metadata.json") != completed.get("metadata_sha256"):
            raise ValueError("Existing bank metadata checksum mismatch")
        for name in final_names[:3]:
            found = hash_file(out / name)
            if found != completed.get("file_sha256", {}).get(name) or found != previous.get("file_sha256", {}).get(name):
                raise ValueError(f"Existing bank payload checksum mismatch: {name}")
        existing_bank = np.load(out / "grid_station.npy", mmap_mode="r", allow_pickle=False)
        existing_corr = np.load(out / "station_correlation.npy", mmap_mode="r", allow_pickle=False)
        if (existing_bank.shape != (ngrid, nstation) or existing_bank.dtype != np.float64
                or existing_corr.shape != (nstation, nstation) or existing_corr.dtype != np.float64):
            raise ValueError("Existing bank array shape/dtype mismatch")
        print(f"BANK_COMPLETE reused after contract and checksum verification: {out}", flush=True)
        return {**previous, "reused_complete_bank": True}
    if not overwrite and any((out / name).exists() for name in final_names):
        raise FileExistsError(f"Bank destination contains delivered files: {out}. "
                              "Use a new directory or explicitly pass --overwrite.")
    # Invalidate the old completion marker before any explicit overwrite.
    if overwrite and marker.exists():
        marker.unlink()
    bank_path = out / "grid_station.npy"
    temporary_bank = out / "grid_station.part.npy"
    total_bytes = ngrid * nstation * np.dtype(np.float64).itemsize
    print(f"Bank shape=({ngrid}, {nstation}), float64 payload="
          f"{total_bytes / 2**30:.3f} GiB, block={block_size}; "
          f"kernel pairs={4 * ngrid * nstation:,}", flush=True)
    started = time.monotonic()
    last_print = started
    bank = np.lib.format.open_memmap(temporary_bank, mode="w+", dtype=np.float64,
                                     shape=(ngrid, nstation))
    corner_points = [embedding[idx[:, corner]] for corner in range(4)]
    for start in range(0, ngrid, block_size):
        stop = min(start + block_size, ngrid)
        values = np.zeros((stop - start, nstation), dtype=np.float64)
        for corner in range(4):
            values += kernel(embedding[start:stop], corner_points[corner]) * weights[:, corner]
        if not np.isfinite(values).all() or values.min() < -1e-12 or values.max() > 1 + 1e-12:
            raise ValueError(f"Invalid C H.T correlation block {start}:{stop}")
        bank[start:stop] = values
        now = time.monotonic()
        if now - last_print >= 20 or stop == ngrid:
            elapsed = now - started
            eta = elapsed * (ngrid / stop - 1)
            print(f"Bank rows {stop}/{ngrid} ({100 * stop / ngrid:.1f}%), "
                  f"elapsed={elapsed:.1f}s, estimated_remaining={eta:.1f}s", flush=True)
            last_print = now
    bank.flush()
    corr = np.zeros((nstation, nstation), dtype=np.float64)
    for corner in range(4):
        corr += weights[:, corner, None] * bank[idx[:, corner], :]
    symmetry_error = float(np.max(np.abs(corr - corr.T)))
    if symmetry_error > 5e-10:
        raise ValueError(f"H C H.T lost symmetry: maximum error={symmetry_error}")
    # Correct only roundoff; analytical construction remains H C H.T.
    corr = 0.5 * (corr + corr.T)
    diag = np.diag(corr)
    if np.any(diag <= 0) or np.any(diag > 1 + 1e-10):
        raise ValueError("Projected correlation diagonal outside (0, 1]")
    eigenvalues = eigvalsh(corr, check_finite=True)
    psd_tolerance = 1e-10 * max(1.0, float(eigenvalues[-1]))
    if float(eigenvalues[0]) < -psd_tolerance:
        raise ValueError(f"H C H.T is not PSD: min eigenvalue={eigenvalues[0]}")
    del bank
    os.replace(temporary_bank, bank_path)
    temporary_corr = out / "station_correlation.part.npy"
    np.save(temporary_corr, corr, allow_pickle=False)
    os.replace(temporary_corr, out / "station_correlation.npy")
    temporary_stations = out / "station_metadata.part.npz"
    np.savez(temporary_stations, ids=ids, lat=lat, lon=lon, stencil_idx=idx,
             stencil_w=weights, station_keys=keys, station_q=diag)
    os.replace(temporary_stations, out / "station_metadata.npz")
    hashes = {name: hash_file(out / name) for name in final_names[:3]}
    metadata = {
        "schema_version": 1, "status": "COMPLETE", "bank_id": bank_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root), "config_path": str(config_path.resolve()),
        "config_sha256": hash_file(config_path), "builder_sha256": hash_file(Path(__file__)),
        "scientific_contract": scientific_contract,
        "grid_station_shape": [ngrid, nstation], "dtype": "float64",
        "station_correlation_shape": [nstation, nstation],
        "station_count": nstation, "station_ids_unique": True,
        "station_coordinate_change_policy": "fail_and_resolve_geometry_before_pooling",
        "selected_splits": splits, "valid_time_counts": split_counts,
        "manifest_hashes": manifest_hashes, "station_contract_files": contract_files,
        "file_sha256": hashes, "grid_block_size": block_size,
        "checks": {"symmetry_max_abs_error_before_roundoff_symmetrization": symmetry_error,
                   "eigenvalue_min": float(eigenvalues[0]),
                   "eigenvalue_max": float(eigenvalues[-1]),
                   "psd_tolerance": psd_tolerance,
                   "projected_station_q_min": float(diag.min()),
                   "projected_station_q_max": float(diag.max())},
        "elapsed_seconds": time.monotonic() - started,
        "files": {"grid_station": "grid_station.npy",
                  "station_correlation": "station_correlation.npy",
                  "station_metadata": "station_metadata.npz"},
    }
    atomic_json(out / "metadata.json", metadata)
    atomic_json(marker, {"schema_version": 1, "status": "COMPLETE", "bank_id": bank_id,
                         "metadata_sha256": hash_file(out / "metadata.json"),
                         "file_sha256": hashes,
                         "created_utc": datetime.now(timezone.utc).isoformat()})
    print(f"BANK_COMPLETE: {out}; elapsed={metadata['elapsed_seconds']:.1f}s", flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", help="Override project root, preserving source path mapping")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--grid-block-size", type=int, default=2048)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace only named bank artifacts and invalidate old marker first")
    args = parser.parse_args()
    splits = [value.strip() for value in args.splits.split(",") if value.strip()]
    if not splits or len(set(splits)) != len(splits):
        parser.error("--splits must contain unique comma-separated split names")
    build_bank(args.config, args.root, args.out, splits, args.grid_block_size, args.overwrite)


if __name__ == "__main__":
    main()
