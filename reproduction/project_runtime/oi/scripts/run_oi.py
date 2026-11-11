"""Run two OI baselines with training-only locked variances and frozen stations.

The covariance bank stores the exact grid-space C H^T and H C H^T for
unit background variance. This runner never substitutes station-point kernels.
"""
from __future__ import annotations

# Set before importing numerical libraries and before creating spawn workers.
import os
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "1"

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import multiprocessing
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from oi_common import (atomic_json, bilinear_stencil, hash_file, load_case,
                       load_config, load_geometry, load_records, sample_stencil)

METHODS = ("GFS", "Stage-1", "GFS+OI", "Stage-1+OI")
METHOD_KEYS = {"GFS": "gfs", "Stage-1": "stage1",
               "GFS+OI": "gfs_oi", "Stage-1+OI": "stage1_oi"}
_WORKER: dict[str, Any] = {}


def solve_oi_coefficients(correlation_obs: np.ndarray, innovations: np.ndarray,
                          sigma_background_k: float,
                          sigma_observation_k: float) -> np.ndarray:
    """Return alpha solving (sigma_b^2 HCH^T + sigma_o^2 I) alpha = d."""
    c = np.asarray(correlation_obs, dtype=np.float64)
    d = np.asarray(innovations, dtype=np.float64)
    if c.shape != (len(d), len(d)) or d.ndim != 1:
        raise ValueError("Observation covariance / innovation shape mismatch")
    if not (math.isfinite(sigma_background_k) and sigma_background_k > 0
            and math.isfinite(sigma_observation_k) and sigma_observation_k > 0):
        raise ValueError("Error standard deviations must be finite and positive")
    if not np.isfinite(c).all() or not np.isfinite(d).all():
        raise ValueError("Nonfinite covariance or innovations")
    if not np.allclose(c, c.T, rtol=0.0, atol=1e-12):
        raise ValueError("Observation correlation matrix is not symmetric")
    if len(d) == 0:
        return np.empty(0, dtype=np.float64)
    system = np.array(c * sigma_background_k**2, order="F", copy=True)
    system.flat[::len(d) + 1] += sigma_observation_k**2
    # No added jitter, explicit inverse, silently changed observations, or clipping.
    factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
    alpha = cho_solve(factor, d, check_finite=False)
    if not np.isfinite(alpha).all():
        raise ValueError("Nonfinite Cholesky solution")
    return alpha


def apply_oi_coefficients(correlation_grid_station: np.ndarray,
                          active_indices: np.ndarray,
                          coeff_gfs: np.ndarray, coeff_s1: np.ndarray,
                          sigma_gfs: float, sigma_s1: float,
                          shape: tuple[int, int], block_size: int = 2048
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Return two float64 increments from identical active station membership."""
    active = np.asarray(active_indices, dtype=np.int64)
    if block_size < 1 or int(np.prod(shape)) != correlation_grid_station.shape[0]:
        raise ValueError("Invalid grid block size or covariance bank grid shape")
    if len(active) != len(coeff_gfs) or len(active) != len(coeff_s1):
        raise ValueError("Coefficient / active station count mismatch")
    if len(np.unique(active)) != len(active) or np.any(active < 0) or np.any(active >= correlation_grid_station.shape[1]):
        raise ValueError("Active station bank indices must be unique and within the bank")
    increments = np.empty((int(np.prod(shape)), 2), dtype=np.float64)
    # Zero coefficients for stations absent at this time preserve exact all-input
    # OI while keeping every bank block contiguous (avoids expensive column gathers).
    combined = np.zeros((correlation_grid_station.shape[1], 2), dtype=np.float64)
    combined[active, :] = np.column_stack((np.asarray(coeff_gfs, dtype=np.float64) * sigma_gfs**2,
                                          np.asarray(coeff_s1, dtype=np.float64) * sigma_s1**2))
    for start in range(0, len(increments), block_size):
        stop = min(start + block_size, len(increments))
        increments[start:stop] = np.asarray(correlation_grid_station[start:stop, :]) @ combined
    if not np.isfinite(increments).all():
        raise ValueError("Nonfinite analysis increment")
    return increments[:, 0].reshape(shape), increments[:, 1].reshape(shape)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_digest(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _station_key(sid: str, lat: float, lon: float) -> str:
    return f"{sid}|{float(lat).hex()}|{float(lon).hex()}"


def _source_stat(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    st = p.stat()
    return {"path": str(p.resolve()), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def _record_digest(record: dict[str, Any]) -> str:
    return _json_digest({"split": record["split"], "valid_time": record["valid_time"],
                         "sources": [_source_stat(record[k]) for k in
                                     ("raw_npz", "stage1_field", "station_contract")]})


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            np.save(stream, value, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _error_sums(error: np.ndarray) -> dict[str, Any]:
    e = np.asarray(error, dtype=np.float64)
    if not np.isfinite(e).all():
        raise ValueError("Metric common mask contains nonfinite values")
    n = len(e)
    if not n:
        return {"N": 0, "sum_squared_error": 0.0, "sum_absolute_error": 0.0,
                "sum_error": 0.0, "RMSE": None, "MAE": None, "bias": None}
    sse, sae, se = float(e @ e), float(np.abs(e).sum()), float(e.sum())
    return {"N": n, "sum_squared_error": sse, "sum_absolute_error": sae,
            "sum_error": se, "RMSE": math.sqrt(sse / n), "MAE": sae / n,
            "bias": se / n}


def _pool_sums(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = sum(v["N"] for v in items)
    sums = {key: math.fsum(v[key] for v in items) for key in
            ("sum_squared_error", "sum_absolute_error", "sum_error")}
    return {"N": n, **sums,
            "RMSE": math.sqrt(sums["sum_squared_error"] / n) if n else None,
            "MAE": sums["sum_absolute_error"] / n if n else None,
            "bias": sums["sum_error"] / n if n else None}


def _initialize_worker(cfg: dict[str, Any], root: str, bank_dir: str,
                       parameter: dict[str, Any], out: str, contract_hash: str,
                       block_size: int) -> None:
    global _WORKER
    # Environment variables above enforce the thread policy without adding a
    # dependency. If available, threadpoolctl also applies it to loaded pools.
    try:
        from threadpoolctl import threadpool_limits
        limiter = threadpool_limits(limits=1)
    except ImportError:
        limiter = None
    geo = load_geometry(cfg, Path(root))
    bank = Path(bank_dir)
    cg = np.load(bank / "grid_station.npy", mmap_mode="r", allow_pickle=False)
    co = np.load(bank / "station_correlation.npy", mmap_mode="r", allow_pickle=False)
    with np.load(bank / "station_metadata.npz", allow_pickle=False) as z:
        keys = z["station_keys"].astype(str).tolist()
    if len(set(keys)) != len(keys) or len(keys) != cg.shape[1]:
        raise ValueError("Invalid station key registry in bank")
    _WORKER = {"cfg": cfg, "geo": geo, "cg": cg, "co": co,
               "key_index": {key: i for i, key in enumerate(keys)},
               "parameter": parameter, "out": Path(out),
               "contract_hash": contract_hash, "block_size": block_size,
               "thread_limiter": limiter}


def _solve_record(record: dict[str, Any]) -> dict[str, Any]:
    state = _WORKER
    geo = state["geo"]
    source_hash = _record_digest(record)
    case = load_case(record, geo, include_hrrr=True)
    ids = np.asarray(case["ids"]).astype(str)
    input_ids = np.asarray(case["input_ids"]).astype(str)
    holdout_ids = np.asarray(case["holdout_ids"]).astype(str)
    point_lat = np.asarray(case["lat"], dtype=np.float64)
    point_lon = np.asarray(case["lon"], dtype=np.float64)
    obs = np.asarray(case["obs"], dtype=np.float64)
    index = {sid: i for i, sid in enumerate(ids)}
    ii = np.asarray([index[sid] for sid in input_ids], dtype=np.int64)
    hi = np.asarray([index[sid] for sid in holdout_ids], dtype=np.int64)
    active = np.asarray([state["key_index"][_station_key(ids[i], point_lat[i], point_lon[i])]
                         for i in ii], dtype=np.int64)
    stencil_idx, stencil_w = bilinear_stencil(geo["latitude"], geo["longitude"], point_lat, point_lon)
    gfs = np.asarray(case["gfs"], dtype=np.float64)
    s1 = np.asarray(case["s1"], dtype=np.float64)
    hrrr = np.asarray(case["hrrr"], dtype=np.float64)
    pred_gfs = sample_stencil(gfs, stencil_idx, stencil_w)
    pred_s1 = sample_stencil(s1, stencil_idx, stencil_w)
    d_gfs, d_s1 = obs[ii] - pred_gfs[ii], obs[ii] - pred_s1[ii]
    cobs = np.asarray(state["co"])[np.ix_(active, active)]
    sb = state["parameter"]["sigma_background_k"]
    sigma_gfs, sigma_s1 = float(sb["GFS+OI"]), float(sb["Stage-1+OI"])
    sigma_o = float(state["parameter"]["sigma_observation_k"])
    alpha_gfs = solve_oi_coefficients(cobs, d_gfs, sigma_gfs, sigma_o)
    alpha_s1 = solve_oi_coefficients(cobs, d_s1, sigma_s1, sigma_o)
    inc_gfs64, inc_s164 = apply_oi_coefficients(state["cg"], active, alpha_gfs, alpha_s1,
                                               sigma_gfs, sigma_s1, tuple(gfs.shape), state["block_size"])
    # Evaluate the exact float32 fields that are written, not hidden higher precision fields.
    analysis_gfs = (gfs + inc_gfs64).astype(np.float32)
    analysis_s1 = (s1 + inc_s164).astype(np.float32)
    fields = {"GFS": gfs, "Stage-1": s1, "GFS+OI": analysis_gfs, "Stage-1+OI": analysis_s1}
    preds = {method: sample_stencil(field, stencil_idx, stencil_w) for method, field in fields.items()}
    # Same land and station sample membership for all four methods.
    land = np.asarray(geo["land"], dtype=bool)
    grid_mask = land & np.isfinite(hrrr)
    station_mask = np.isfinite(obs[hi])
    for method in METHODS:
        grid_mask &= np.isfinite(fields[method])
        station_mask &= np.isfinite(preds[method][hi])
    if int(grid_mask.sum()) != int(land.sum()) or int(station_mask.sum()) != len(hi):
        raise ValueError("Unexpected missing samples; paired mask would change frozen domain")
    stats = {"HRRR_land": {method: _error_sums(hrrr[grid_mask] - fields[method][grid_mask]) for method in METHODS},
             "GHCNh_holdout": {method: _error_sums(obs[hi][station_mask] - preds[method][hi][station_mask]) for method in METHODS}}
    chunk = state["out"] / "chunks" / record["split"] / record["valid_time"]
    chunk.mkdir(parents=True, exist_ok=True)
    outputs = {
        "gfs_oi_analysis.npy": analysis_gfs,
        "stage1_oi_analysis.npy": analysis_s1,
        "gfs_oi_increment.npy": inc_gfs64.astype(np.float32),
        "stage1_oi_increment.npy": inc_s164.astype(np.float32),
    }
    for name, array in outputs.items():
        _atomic_npy(chunk / name, array)
    station_arrays = {"station_ids": ids, "input_station_ids": input_ids, "holdout_station_ids": holdout_ids,
                      "latitude": point_lat, "longitude": point_lon, "observations_k": obs,
                      "input_indices": ii, "holdout_indices": hi,
                      "gfs_input_innovations_k": d_gfs, "stage1_input_innovations_k": d_s1,
                      "gfs_alpha": alpha_gfs, "stage1_alpha": alpha_s1}
    for method in METHODS:
        station_arrays[f"{METHOD_KEYS[method]}_predictions_k"] = preds[method]
    _atomic_npz(chunk / "station_predictions.npz", **station_arrays)
    metrics = {"split": record["split"], "valid_time": record["valid_time"],
               "n_input": len(ii), "n_holdout": len(hi), "land_cells": int(grid_mask.sum()),
               "bias_sign": "reference_minus_analysis", "metrics": stats,
               "increment_minmax_k": {"GFS+OI": [float(inc_gfs64.min()), float(inc_gfs64.max())],
                                       "Stage-1+OI": [float(inc_s164.min()), float(inc_s164.max())]}}
    atomic_json(chunk / "metrics.json", metrics)
    files = list(outputs) + ["station_predictions.npz", "metrics.json"]
    receipt = {"status": "COMPLETE", "created_utc": _utc_now(), "split": record["split"],
               "valid_time": record["valid_time"], "contract_sha256": state["contract_hash"],
               "source_stat_sha256": source_hash,
               "outputs": {name: {"sha256": hash_file(chunk / name), "bytes": (chunk / name).stat().st_size} for name in files}}
    atomic_json(chunk / "CHUNK_COMPLETE.json", receipt)
    return {"split": record["split"], "valid_time": record["valid_time"], "metrics": metrics}


def _validate_chunk(out: Path, record: dict[str, Any], contract_hash: str,
                    verify_hashes: bool = True) -> dict[str, Any] | None:
    chunk = out / "chunks" / record["split"] / record["valid_time"]
    receipt_file = chunk / "CHUNK_COMPLETE.json"
    if not receipt_file.is_file():
        return None
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    if (receipt.get("status") != "COMPLETE" or receipt.get("contract_sha256") != contract_hash
            or receipt.get("valid_time") != record["valid_time"] or receipt.get("split") != record["split"]
            or receipt.get("source_stat_sha256") != _record_digest(record)):
        raise ValueError(f"Existing chunk has a different contract/source: {chunk}")
    expected = {"gfs_oi_analysis.npy", "stage1_oi_analysis.npy", "gfs_oi_increment.npy",
                "stage1_oi_increment.npy", "station_predictions.npz", "metrics.json"}
    if set(receipt.get("outputs", {})) != expected:
        raise ValueError(f"Chunk output membership differs: {chunk}")
    for name, stored in receipt["outputs"].items():
        p = chunk / name
        if not p.is_file() or p.stat().st_size != stored["bytes"]:
            raise ValueError(f"Incomplete chunk output: {p}")
        if verify_hashes and hash_file(p) != stored["sha256"]:
            raise ValueError(f"Chunk output checksum mismatch: {p}")
    metrics = json.loads((chunk / "metrics.json").read_text(encoding="utf-8"))
    return {"split": record["split"], "valid_time": record["valid_time"], "metrics": metrics}


def _check_bank(bank: Path, cfg: dict[str, Any], geo: dict[str, Any]) -> dict[str, Any]:
    marker = bank / "BANK_COMPLETE.json"
    if not marker.is_file():
        raise ValueError("Covariance bank is not complete (BANK_COMPLETE.json missing)")
    receipt = json.loads(marker.read_text(encoding="utf-8"))
    if receipt.get("status") != "COMPLETE":
        raise ValueError("Covariance bank completion status is not COMPLETE")
    metadata = json.loads((bank / "metadata.json").read_text(encoding="utf-8"))
    files = receipt.get("file_sha256", {})
    required = ("grid_station.npy", "station_correlation.npy", "station_metadata.npz")
    if hash_file(bank / "metadata.json") != receipt.get("metadata_sha256"):
        raise ValueError("Bank metadata checksum mismatch")
    if metadata.get("status") != "COMPLETE" or metadata.get("bank_id") != receipt.get("bank_id"):
        raise ValueError("Bank metadata and completion marker differ")
    for name in required:
        expected_hash = files.get(name)
        if expected_hash is None:
            raise ValueError(f"Bank receipt lacks checksum: {name}")
        if hash_file(bank / name) != expected_hash or expected_hash != metadata.get("file_sha256", {}).get(name):
            raise ValueError(f"Bank checksum mismatch: {name}")
    cg = np.load(bank / "grid_station.npy", mmap_mode="r", allow_pickle=False)
    co = np.load(bank / "station_correlation.npy", mmap_mode="r", allow_pickle=False)
    with np.load(bank / "station_metadata.npz", allow_pickle=False) as z:
        keys = z["station_keys"]
    if cg.dtype != np.float64 or co.dtype != np.float64 or cg.shape != (int(np.prod(geo["elevation_m"].shape)), len(keys)) or co.shape != (len(keys), len(keys)):
        raise ValueError("Bank dtype or shape differs from data contract")
    bank_cov = metadata["scientific_contract"]
    # The caller compares the live geometry hash below for --root portability.
    for key in ("horizontal_scale_km", "vertical_scale_m", "earth_radius_km"):
        if float(bank_cov[key]) != float(cfg["covariance"][key]):
            raise ValueError(f"Bank kernel differs from configured {key}")
    if bank_cov.get("sigma_applied") is not False or bank_cov.get("full_grid_shape") != list(geo["elevation_m"].shape):
        raise ValueError("Bank scientific state-space/amplitude contract differs")
    return {"metadata": metadata, "completion_sha256": hash_file(marker), "files": files}


def _write_summary(out: Path, results: list[dict[str, Any]], partial: bool) -> None:
    by_split: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        by_split.setdefault(result["split"], []).append(result)
    summary = {"status": "PARTIAL_SMOKE" if partial else "COMPLETE", "created_utc": _utc_now(),
               "aggregation": "pooled_sums_not_mean_of_per_time_RMSE",
               "bias_sign": "reference_minus_analysis",
               "HRRR_semantics": "reference_analysis_not_truth", "splits": {}}
    rows = []
    for split, items in sorted(by_split.items()):
        summary["splits"][split] = {"times": len(items), "metrics": {}}
        for reference in ("HRRR_land", "GHCNh_holdout"):
            summary["splits"][split]["metrics"][reference] = {}
            for method in METHODS:
                stat = _pool_sums([item["metrics"]["metrics"][reference][method] for item in items])
                summary["splits"][split]["metrics"][reference][method] = stat
                rows.append({"split": split, "reference": reference, "method": method, **stat})
    atomic_json(out / "summary.json", summary)
    _atomic_csv(out / "summary.csv", rows, ["split", "reference", "method", "N", "RMSE", "MAE", "bias",
                                          "sum_squared_error", "sum_absolute_error", "sum_error"])
    per_time = []
    for item in sorted(results, key=lambda v: (v["split"], v["valid_time"])):
        for reference in ("HRRR_land", "GHCNh_holdout"):
            for method in METHODS:
                per_time.append({"split": item["split"], "valid_time": item["valid_time"],
                                 "reference": reference, "method": method,
                                 **item["metrics"]["metrics"][reference][method]})
    _atomic_csv(out / "metrics_by_time.csv", per_time,
                ["split", "valid_time", "reference", "method", "N", "RMSE", "MAE", "bias",
                 "sum_squared_error", "sum_absolute_error", "sum_error"])


def main() -> int:
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--parameter-file", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grid-block-size", type=int, default=2048)
    parser.add_argument("--limit", type=int, help="Maximum total times for smoke; never creates COMPLETE.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.grid_block_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers/block size/limit must be positive")
    cfg, root = load_config(args.config, project_root_override=args.root)
    geo = load_geometry(cfg, root)
    config_hash = hash_file(args.config)
    parameters = json.loads(args.parameter_file.read_text(encoding="utf-8"))
    if parameters.get("status") != "COMPLETE" or parameters.get("training_only") is not True:
        raise ValueError("Parameters must be a complete training-only lock")
    if parameters.get("config_sha256") != config_hash:
        raise ValueError("Parameter lock was estimated under a different config")
    geometry_hash = hash_file(root / cfg["data"]["geometry_npz"])
    if parameters.get("geometry_sha256") != geometry_hash:
        raise ValueError("Parameter lock uses different geometry")
    if float(parameters.get("sigma_observation_k", -1)) != 1.0:
        raise ValueError("This experiment fixes observation error standard deviation to 1 K")
    for method in ("GFS+OI", "Stage-1+OI"):
        value = float(parameters["sigma_background_k"][method])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid training background standard deviation: {method}")
    splits = [v.strip() for v in args.splits.split(",") if v.strip()]
    if not splits or len(set(splits)) != len(splits) or any(v not in ("val", "test") for v in splits):
        parser.error("splits must be a unique nonempty subset of val,test")
    all_records = []
    manifest_hashes = {}
    for split in splits:
        records = load_records(cfg, root, split)
        if len(records) != cfg["data"]["expected_counts"][split]:
            raise ValueError(f"Unexpected {split} record count")
        all_records.extend(records)
        for kind in ("raw", "hybrid"):
            pattern = cfg["data"][f"{kind}_manifest_pattern"]
            p = root / pattern.format(split=split)
            manifest_hashes[f"{split}_{kind}"] = hash_file(p)
    all_records.sort(key=lambda v: (splits.index(v["split"]), v["valid_time"]))
    source_contracts = {f'{r["split"]}/{r["valid_time"]}': _record_digest(r) for r in all_records}
    bank = _check_bank(args.bank_dir, cfg, geo)
    if bank["metadata"]["scientific_contract"].get("geometry_sha256") != geometry_hash:
        raise ValueError("Bank uses a different model grid/terrain geometry")
    contract = {"schema_version": 1, "config_sha256": config_hash,
                "parameter_file_sha256": hash_file(args.parameter_file), "geometry_sha256": geometry_hash,
                "bank_completion_sha256": bank["completion_sha256"], "manifest_sha256": manifest_hashes,
                "source_stat_sha256": _json_digest(source_contracts), "code_sha256": hash_file(Path(__file__)),
                "common_code_sha256": hash_file(Path(__file__).with_name("oi_common.py")),
                "methods": list(METHODS), "splits": sorted(splits), "numpy_version": np.__version__,
                "dtype_compute": "float64", "dtype_output_fields": "float32",
                "sigma_background_k": parameters["sigma_background_k"], "sigma_observation_k": 1.0,
                "kernel": cfg["covariance"], "bias_sign": "reference_minus_analysis"}
    contract_hash = _json_digest(contract)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.limit is not None and (out / "COMPLETE.json").is_file():
        raise ValueError("A complete run cannot be replaced by a partial smoke summary; use a new output directory")
    contract_file = out / "CONTRACT.json"
    if contract_file.exists():
        existing = json.loads(contract_file.read_text(encoding="utf-8"))
        if existing.get("contract_sha256") != contract_hash:
            raise ValueError("Existing output has a different immutable run contract")
        if not args.resume:
            raise ValueError("Output exists; use --resume after reviewing the matching contract")
    else:
        if any(out.iterdir()):
            raise ValueError("Output directory must be empty for a new run")
        atomic_json(contract_file, {"contract_sha256": contract_hash, "contract": contract, "created_utc": _utc_now()})
    selected = all_records if args.limit is None else all_records[:args.limit]
    results, pending = [], []
    if args.resume:
        for record in selected:
            existing = _validate_chunk(out, record, contract_hash)
            (results if existing is not None else pending).append(existing if existing is not None else record)
    else:
        pending = selected
    print(json.dumps({"status": "RUNNING", "selected_times": len(selected), "total_required_times": len(all_records),
                      "existing_verified": len(results), "pending": len(pending), "workers": args.workers,
                      "blas_threads": 1, "out": str(out)}, ensure_ascii=False), flush=True)
    worker_args = (cfg, str(root), str(args.bank_dir.resolve()), parameters, str(out), contract_hash, args.grid_block_size)
    try:
        if args.workers == 1:
            _initialize_worker(*worker_args)
            for record in pending:
                results.append(_solve_record(record))
                atomic_json(out / "PROGRESS.json", {"status": "RUNNING", "created_utc": _utc_now(),
                            "completed": len(results), "selected": len(selected), "total_required": len(all_records)})
                if len(results) == 1 or len(results) % 25 == 0 or len(results) == len(selected):
                    print(f'[{len(results)}/{len(selected)}] {record["split"]} {record["valid_time"]}', flush=True)
        else:
            context = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                                       initializer=_initialize_worker, initargs=worker_args) as executor:
                records_iter = iter(pending)
                futures = {}
                for _ in range(min(len(pending), args.workers * 2)):
                    record = next(records_iter)
                    futures[executor.submit(_solve_record, record)] = record
                while futures:
                    done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        record = futures.pop(future)
                        results.append(future.result())
                        atomic_json(out / "PROGRESS.json", {"status": "RUNNING", "created_utc": _utc_now(),
                                    "completed": len(results), "selected": len(selected), "total_required": len(all_records)})
                        if len(results) == 1 or len(results) % 25 == 0 or len(results) == len(selected):
                            print(f'[{len(results)}/{len(selected)}] {record["split"]} {record["valid_time"]}', flush=True)
                        next_record = next(records_iter, None)
                        if next_record is not None:
                            futures[executor.submit(_solve_record, next_record)] = next_record
    except BaseException as exc:
        atomic_json(out / "FAILED.json", {"status": "FAILED", "created_utc": _utc_now(),
                    "completed": len(results), "selected": len(selected), "exception": repr(exc),
                    "traceback": traceback.format_exc(), "contract_sha256": contract_hash})
        raise
    # Recheck every selected output checksum; fields and station predictions must exist.
    verified = [_validate_chunk(out, r, contract_hash) for r in selected]
    if any(v is None for v in verified):
        raise ValueError("A completed task is missing its validated atomic output receipt")
    partial = args.limit is not None
    _write_summary(out, verified, partial)
    marker = {"status": "PARTIAL_SMOKE" if partial else "COMPLETE", "created_utc": _utc_now(),
              "contract_sha256": contract_hash, "times": len(verified),
              "split_counts": {s: sum(v["split"] == s for v in verified) for s in splits},
              "expected_split_counts": {s: cfg["data"]["expected_counts"][s] for s in splits},
              "all_output_checksums_verified": True,
              "summary_sha256": hash_file(out / "summary.json")}
    if not partial and marker["split_counts"] != marker["expected_split_counts"]:
        raise ValueError("Full completion counts differ from manifest")
    atomic_json(out / ("SMOKE_COMPLETE.json" if partial else "COMPLETE.json"), marker)
    atomic_json(out / "PROGRESS.json", marker)
    print(json.dumps({"status": marker["status"], "times": len(verified), "out": str(out)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
