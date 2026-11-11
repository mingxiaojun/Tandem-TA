#!/usr/bin/env python3
"""Validate a completed portable paper-analysis cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--expected-times", type=int, default=1460)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    required = [
        "metadata/contract_audit.json", "metadata/common_test_manifest.csv",
        "static_grid.npz", "paired_station_records.npz", "per_time_metrics.npz",
        "response_distance_statistics.npz", "terrain_2d_statistics.npz",
        "spatial_error_statistics.npz", "terrain_direction_statistics.npz",
        "case_scores.csv", "metric_definitions.json", "SHA256SUMS.tsv",
    ]
    for relative in required:
        path = args.cache_dir / relative
        if not path.is_file():
            raise FileNotFoundError(path)
    audit = json.loads((args.cache_dir / "metadata" / "contract_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "pass" or int(audit.get("common_test_times", -1)) != args.expected_times:
        raise ValueError(f"Contract audit is not a {args.expected_times}-time pass")
    definitions = json.loads((args.cache_dir / "metric_definitions.json").read_text(encoding="utf-8"))
    if int(definitions.get("test_times", -1)) != args.expected_times:
        raise ValueError("metric_definitions test_times mismatch")
    with np.load(args.cache_dir / "static_grid.npz", allow_pickle=False) as z:
        if z["lat"].shape != (534, 701) or z["terrain"].shape != (8, 534, 701):
            raise ValueError("Static grid shapes are invalid")
    with np.load(args.cache_dir / "per_time_metrics.npz", allow_pickle=False) as z:
        if len(z["valid_time"]) != args.expected_times:
            raise ValueError("per_time_metrics time count mismatch")
        if z["grid_sse"].shape != (args.expected_times, 8):
            raise ValueError(f"Unexpected grid_sse shape {z['grid_sse'].shape}")
    with np.load(args.cache_dir / "paired_station_records.npz", allow_pickle=False) as z:
        n = len(z["station_id"])
        if n == 0 or any(len(z[key]) != n for key in ("time_index", "role", "obs_t2m_k", "B_real", "B_zero")):
            raise ValueError("Station record arrays are empty or unaligned")
        if not set(np.unique(z["role"]).tolist()).issubset({0, 1}):
            raise ValueError("Unknown station role")
    with np.load(args.cache_dir / "response_distance_statistics.npz", allow_pickle=False) as z:
        if z["count"].shape != (args.expected_times, 3, 7):
            raise ValueError(f"Unexpected distance statistics shape {z['count'].shape}")
    with np.load(args.cache_dir / "terrain_2d_statistics.npz", allow_pickle=False) as z:
        if z["count"].shape != (args.expected_times, 7, 6, 6):
            raise ValueError(f"Unexpected terrain statistics shape {z['count'].shape}")
    with np.load(args.cache_dir / "terrain_direction_statistics.npz", allow_pickle=False) as z:
        if z["count"].shape != (args.expected_times, 7, 12):
            raise ValueError(f"Unexpected terrain direction shape {z['count'].shape}")
    with np.load(args.cache_dir / "spatial_error_statistics.npz", allow_pickle=False) as z:
        if z["sum_error"].shape != (8, 534, 701):
            raise ValueError(f"Unexpected spatial error shape {z['sum_error'].shape}")

    expected_checksums: dict[str, str] = {}
    for line in (args.cache_dir / "SHA256SUMS.tsv").read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split("\t", 1)
        expected_checksums[relative] = checksum
    for relative, expected in expected_checksums.items():
        path = args.cache_dir / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    result = {
        "status": "pass", "expected_times": args.expected_times,
        "station_records": n, "verified_files": len(expected_checksums),
    }
    (args.cache_dir / "VALIDATION_PASS.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
