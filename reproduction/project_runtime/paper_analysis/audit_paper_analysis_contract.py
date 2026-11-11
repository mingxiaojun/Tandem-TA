#!/usr/bin/env python3
"""Fail-fast audit for the completed six-experiment Stage-2 result matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper_analysis_contract import (
    EXPECTED_FIRST_TEST_TIME,
    EXPECTED_LAST_TEST_TIME,
    EXPECTED_TEST_TIMES,
    EXPERIMENTS,
    SEED,
    load_grid,
    read_inference_manifest,
    read_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--expected-times", type=int, default=EXPECTED_TEST_TIMES)
    parser.add_argument("--check-every-array", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    args = parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Non-empty output directory: {args.out_dir}; pass --overwrite")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prediction_root = args.workflow_root / "stage2_rational_product_9ch" / "predictions"
    model_root = args.workflow_root / "stage2_rational_product_9ch" / "models"

    lat = np.load(require_file(args.dataset_root / "target_lat_1d.npy"))
    lon = np.load(require_file(args.dataset_root / "target_lon_west_1d.npy"))
    grid_shape = (int(lat.size), int(lon.size))
    if grid_shape != (534, 701):
        raise ValueError(f"Unexpected target grid {grid_shape}; expected (534,701)")

    manifests: dict[tuple[str, str], object] = {}
    report: dict[str, object] = {
        "status": "running",
        "workflow_root": str(args.workflow_root),
        "dataset_root": str(args.dataset_root),
        "seed": SEED,
        "grid_shape": list(grid_shape),
        "expected_test_times": args.expected_times,
        "experiments": {},
    }
    common_times: set[str] | None = None
    for spec in EXPERIMENTS:
        exp_report: dict[str, object] = {
            "background": spec.background,
            "feature_set": spec.feature_set,
            "terrain_channels": spec.terrain_channels,
            "conditions": {},
        }
        config_path = require_file(model_root / spec.experiment_id / f"seed_{SEED}" / "config.json")
        train_config = read_json(config_path)
        expected_gfs_channels = 4 if spec.feature_set == "no_multiscale_4ch" else 9
        checks = {
            "seed": int(train_config.get("seed", -1)) == SEED,
            "feature_set": train_config.get("feature_set") == spec.feature_set,
            "gfs_channels": int(train_config.get("gfs_channels", -1)) == expected_gfs_channels,
            "terrain_channels": int(train_config.get("terrain_channels", -1)) == spec.terrain_channels,
            "grad_accum_steps": int(train_config.get("grad_accum_steps", -1)) == 1,
        }
        if not all(checks.values()):
            raise ValueError(f"Training contract mismatch for {spec.experiment_id}: {checks}")
        exp_report["training_contract"] = checks

        for condition in spec.conditions:
            directory = prediction_root / spec.experiment_id / f"seed_{SEED}" / condition
            inference_config = read_json(require_file(directory / "inference_config.json"))
            internal_experiment = str(inference_config.get("experiment", ""))
            if internal_experiment != "stage2_rational_product":
                raise ValueError(
                    f"Unexpected inference-program experiment in {directory}: "
                    f"{internal_experiment!r}"
                )
            expected_zero = condition == "zero"
            if bool(inference_config.get("zero_innovation")) != expected_zero:
                raise ValueError(f"zero_innovation mismatch: {directory}")
            if inference_config.get("feature_set") != spec.feature_set:
                raise ValueError(f"feature_set mismatch: {directory}")
            checkpoint = Path(str(inference_config.get("checkpoint", "")))
            if checkpoint.name not in {"best.pt", "best_analysis.pt"}:
                raise ValueError(f"Inference used an unrecognized checkpoint: {directory}: {checkpoint}")

            manifest_path = require_file(directory / "inference_manifest.csv")
            # infer_stage2.py writes its program-level constant
            # ``stage2_rational_product`` into every manifest.  The formal
            # A/B/C/D/E identity is carried by the prediction directory and
            # the experiment-specific training config checked above.
            frame = read_inference_manifest(manifest_path, internal_experiment, condition)
            if len(frame) != args.expected_times:
                raise ValueError(f"{directory}: expected {args.expected_times} r00 test rows, got {len(frame)}")
            times = set(frame["valid_time"].tolist())
            common_times = times if common_times is None else common_times.intersection(times)
            manifests[(spec.experiment_id, condition)] = frame.set_index("valid_time", drop=False)

            missing_paths: list[str] = []
            indices = range(len(frame)) if args.check_every_array else sorted({0, len(frame) // 2, len(frame) - 1})
            for row in frame.itertuples(index=False):
                for column in ("analysis_t2m_npy", "sample_npz"):
                    value = Path(str(getattr(row, column)))
                    if not value.is_file():
                        missing_paths.append(str(value))
            if missing_paths:
                raise FileNotFoundError(f"{directory}: {len(missing_paths)} missing output paths; first={missing_paths[0]}")
            for index in indices:
                load_grid(frame.iloc[index]["analysis_t2m_npy"], expected_shape=grid_shape)
            exp_report["conditions"][condition] = {
                "rows": len(frame),
                "first_time": frame.iloc[0]["valid_time"],
                "last_time": frame.iloc[-1]["valid_time"],
                "manifest": str(manifest_path),
                "zero_innovation": expected_zero,
                "checkpoint": str(checkpoint),
                "matrix_experiment": spec.experiment_id,
                "inference_program_experiment": internal_experiment,
            }
        report["experiments"][spec.experiment_id] = exp_report

    if common_times is None or len(common_times) != args.expected_times:
        raise ValueError(f"Common test intersection is {0 if common_times is None else len(common_times)}")
    ordered_times = sorted(common_times)
    timestamps = pd.to_datetime(ordered_times, format="%Y%m%d%H", utc=True)
    if len(timestamps) > 1 and not (timestamps.to_series().diff().dropna() == pd.Timedelta(hours=6)).all():
        raise ValueError("Common test times are not a continuous 6-hour sequence")
    if args.expected_times == EXPECTED_TEST_TIMES:
        if ordered_times[0] != EXPECTED_FIRST_TEST_TIME or ordered_times[-1] != EXPECTED_LAST_TEST_TIME:
            raise ValueError(f"Unexpected test interval: {ordered_times[0]} .. {ordered_times[-1]}")

    columns = ["valid_time"]
    for spec in EXPERIMENTS:
        for condition in spec.conditions:
            prefix = f"{spec.experiment_id}__{condition}"
            columns.extend((f"{prefix}__analysis", f"{prefix}__sample"))
    output_manifest = args.out_dir / "common_test_manifest.csv"
    with output_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for valid_time in ordered_times:
            row: dict[str, object] = {"valid_time": valid_time}
            for spec in EXPERIMENTS:
                for condition in spec.conditions:
                    record = manifests[(spec.experiment_id, condition)].loc[valid_time]
                    prefix = f"{spec.experiment_id}__{condition}"
                    row[f"{prefix}__analysis"] = record["analysis_t2m_npy"]
                    row[f"{prefix}__sample"] = record["sample_npz"]
            writer.writerow(row)

    report["status"] = "pass"
    report["common_test_times"] = len(ordered_times)
    report["first_test_time"] = ordered_times[0]
    report["last_test_time"] = ordered_times[-1]
    report["common_manifest"] = str(output_manifest)
    (args.out_dir / "contract_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"status": "pass", "times": len(ordered_times), "out": str(args.out_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
