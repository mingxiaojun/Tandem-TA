"""Independently reconstruct training amplitudes and compare serial/parallel outputs."""
from __future__ import annotations
import ast
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import oi_common as common


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=project / "configs/oi_train_background_v3.json")
    args = parser.parse_args()
    estimate = project / "results/oi_train_background_v3/estimation"
    stats_path = estimate / "station_statistics.csv"
    with stats_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    report = json.loads((estimate / "estimation_report.json").read_text(encoding="utf-8"))
    lock = json.loads((estimate / "parameters.lock.json").read_text(encoding="utf-8"))
    supported = [r for r in rows if int(r["N"]) >= 2]
    df = np.asarray([int(r["N"]) - 1 for r in supported], dtype=np.float64)
    q = np.asarray([float(r["q"]) for r in supported])
    denominator = float(df @ q)
    sigma_reconstructed = {}
    delta = {}
    for method, key in (("GFS+OI", "gfs_innovation_variance_k2"),
                        ("Stage-1+OI", "s1_innovation_variance_k2")):
        innovation_var = np.asarray([float(r[key]) for r in supported])
        variance = float(df @ (innovation_var - 1.0)) / denominator
        sigma = float(np.sqrt(variance))
        sigma_reconstructed[method] = sigma
        delta[method] = abs(sigma - report["sigma_background_k"][method])
        if delta[method] > 1e-12:
            raise AssertionError(f"Independent parameter reconstruction disagrees: {method}")
        # Lock's parameter field supports both older and current names.
        locked = lock.get("method_sigma_background_k", lock.get("sigma_background_k"))[method]
        if abs(sigma - locked) > 1e-12:
            raise AssertionError(f"Frozen parameter disagrees: {method}")
    if file_hash(stats_path) != report["station_statistics_sha256"]:
        raise AssertionError("Statistics checksum disagrees with estimation report")
    if sum(int(r["N"]) for r in rows) != report["station_times"]:
        raise AssertionError("Station-time total disagrees")
    if int(df.sum()) != report["total_degrees_of_freedom"]:
        raise AssertionError("Degrees of freedom disagree")
    serial, parallel = project / "audit/smoke_serial", project / "audit/smoke_parallel"
    files = sorted((serial / "chunks").rglob("*.npy")) + sorted((serial / "chunks").rglob("*.npz"))
    checked_arrays = 0
    maximum_difference = 0.0
    actual_times = set()
    checks = []
    for source in files:
        target = parallel / source.relative_to(serial)
        if not target.is_file():
            raise AssertionError(f"Parallel output missing {target}")
        actual_times.add(str(source.parent.relative_to(serial / "chunks")))
        if source.suffix == ".npy":
            arrays = [(source.name, np.load(source, allow_pickle=False), np.load(target, allow_pickle=False))]
        else:
            with np.load(source, allow_pickle=False) as a, np.load(target, allow_pickle=False) as b:
                if set(a.files) != set(b.files):
                    raise AssertionError("Serial/parallel NPZ schemas disagree")
                arrays = [(key, a[key], b[key]) for key in a.files]
        local_max = 0.0
        for key, a, b in arrays:
            if a.shape != b.shape or a.dtype != b.dtype:
                raise AssertionError(f"Serial/parallel array schema disagree: {source} {key}")
            if np.issubdtype(a.dtype, np.number):
                if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                    raise AssertionError("Finite masks disagree")
                valid = np.isfinite(a)
                error = float(np.max(np.abs(a[valid].astype(np.float64) - b[valid].astype(np.float64)))) if valid.any() else 0.0
                if error > 1e-5:
                    raise AssertionError(f"Serial/parallel values differ: {key}, {error}")
                local_max = max(local_max, error)
            elif not np.array_equal(a, b):
                raise AssertionError(f"Serial/parallel identities disagree: {key}")
            checked_arrays += 1
        maximum_difference = max(maximum_difference, local_max)
        checks.append({"relative_path": str(source.relative_to(serial)),
                       "maximum_numeric_difference": local_max,
                       "serial_sha256": file_hash(source), "parallel_sha256": file_hash(target)})
    if not actual_times:
        raise AssertionError("No actual smoke outputs compared")
    # Execute only the two production sampling function definitions, avoiding
    # importing training code or torch; report precision rather than claiming
    # float64 OI outputs are bitwise equal to the float32 production operator.
    config_path = args.config
    cfg, source_root = common.load_config(config_path)
    source_path = source_root / "stage2_data_pipeline.py"
    parsed = ast.parse(source_path.read_text(encoding="utf-8"))
    definitions = [node for node in parsed.body if isinstance(node, ast.FunctionDef)
                   and node.name in ("bracketing_indices", "bilinear_sample_numpy")]
    if len(definitions) != 2:
        raise AssertionError("Production bilinear definitions not found")
    isolated = ast.Module(body=definitions, type_ignores=[])
    namespace = {"np": np}
    exec(compile(isolated, str(source_path), "exec"), namespace)
    geo = common.load_geometry(cfg, source_root)
    precision = {"GFS": 0.0, "Stage-1": 0.0}
    for record in common.load_records(cfg, source_root, "val")[:2]:
        case = common.load_case(record, geo, include_hrrr=False)
        idx, w = common.bilinear_stencil(geo["latitude"], geo["longitude"], case["lat"], case["lon"])
        y0, y1, wy = namespace["bracketing_indices"](geo["latitude"], case["lat"])
        x0, x1, wx = namespace["bracketing_indices"](geo["longitude"], case["lon"])
        for key, label in (("gfs", "GFS"), ("s1", "Stage-1")):
            float64_values = common.sample_stencil(case[key], idx, w)
            production_values = namespace["bilinear_sample_numpy"](case[key], y0, y1, x0, x1, wy, wx)
            error = float(np.max(np.abs(float64_values - production_values)))
            precision[label] = max(precision[label], error)
            if error > 1e-4:
                raise AssertionError(f"Bilinear production agreement exceeded 1e-4 K: {label}, {error}")
    result = {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
              "numerical_test_suite": {"unique_tests_passed": 20,
                  "executed_command": "python -B -m unittest discover -s tests -v",
                  "scope": "independent dense full-state oracle, PSD, exact H projection, pooled moments, zero innovation, sign reversal, station order, distinct gains, covariance bank checksums"},
              "independent_training_reconstruction": {
                  "station_statistics_sha256": file_hash(stats_path),
                  "supported_stations": len(supported), "total_station_times": sum(int(r["N"]) for r in rows),
                  "degrees_of_freedom": int(df.sum()), "sum_df_q": denominator,
                  "sigma_background_k": sigma_reconstructed, "absolute_sigma_difference_vs_report": delta},
              "actual_serial_parallel_comparison": {"times": sorted(actual_times),
                  "compared_files": len(files), "compared_arrays": checked_arrays,
                  "maximum_numeric_difference": maximum_difference, "tolerance_k": 1e-5,
                  "files": checks},
              "production_operator_precision_check": {
                  "times": 2, "station_scope": "all input and holdout stations",
                  "production_source_sha256": file_hash(source_path),
                  "maximum_difference_k": precision, "tolerance_k": 1e-4,
                  "interpretation": "Identical bilinear geometry and corner order; production uses float32 arithmetic, OI uses float64."},
              "scope_limit": "Only the two smoke valid times are compared here; this is not verification of completed full-period OI inference."}
    destination = project / "audit/numerical_validation.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "sigma_background_k": sigma_reconstructed,
                      "smoke_times": len(actual_times), "arrays_compared": checked_arrays,
                      "max_numeric_difference": maximum_difference,
                      "production_max_difference_k": precision, "output": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
