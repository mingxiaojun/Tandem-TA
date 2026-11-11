"""Compute the original monthly abs-error q99.5 threshold on fold fit data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from biasnet_data_pipeline import load_manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest-csv", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--bin-width-k", type=float, default=0.01)
    a = p.parse_args()
    if not 0 < a.bin_width_k <= 0.05:
        raise ValueError("--bin-width-k must be in (0, 0.05]")
    # This histogram is a 0.01 K approximation to the original q99.5 rule.
    upper_k = 100.0
    bins = int(np.ceil(upper_k / a.bin_width_k))
    histogram = np.zeros((12, bins), dtype=np.int64)
    clipped = np.zeros(12, dtype=np.int64)
    manifest = load_manifest(a.dataset_root, a.manifest_csv)
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        month = int(row.time.month) - 1
        values = np.abs(np.load(row.err_npy, mmap_mode="r"))
        values = values[np.isfinite(values)]
        clipped[month] += int(np.count_nonzero(values >= upper_k))
        index = np.minimum((values / a.bin_width_k).astype(np.int32), bins - 1)
        histogram[month] += np.bincount(index, minlength=bins)
        if i % 100 == 0 or i == len(manifest):
            print(f"physics stats {i}/{len(manifest)}", flush=True)
    thresholds = []
    for month, counts in enumerate(histogram):
        total = int(counts.sum())
        if total == 0:
            raise ValueError(f"No fold fit data in month {month+1}")
        index = int(np.searchsorted(np.cumsum(counts), np.ceil(total * .995), side="left"))
        thresholds.append((index + .5) * a.bin_width_k)
    result = {"description": "Fold-fit-only monthly q99.5 abs(HRRR-GFS)",
              "manifest_csv": str(a.manifest_csv), "quantile": 0.995,
              "method": "histogram", "bin_width_k": a.bin_width_k,
              "clipped_ge_100k_per_month": clipped.tolist(),
              "monthly_abs_target_q995_k": thresholds}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
