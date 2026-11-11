"""Compare active-column gathering against a zero-padded full station product."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
import time
from pathlib import Path
import numpy as np
from run_oi import _station_key
from oi_common import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--station-output", type=Path, required=True)
    p.add_argument("--parameters", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    bank = np.load(args.bank / "grid_station.npy", mmap_mode="r")
    metadata = json.loads((args.bank / "metadata.json").read_text())
    shape = tuple(metadata["scientific_contract"]["full_grid_shape"])
    with np.load(args.bank / "station_metadata.npz") as z:
        index = {key: i for i, key in enumerate(z["station_keys"].astype(str))}
    with np.load(args.station_output) as z:
        ids, lat, lon, ii = z["station_ids"].astype(str), z["latitude"], z["longitude"], z["input_indices"]
        active = np.array([index[_station_key(ids[i], lat[i], lon[i])] for i in ii])
        coeff_gfs, coeff_s1 = z["gfs_alpha"], z["stage1_alpha"]
    params = json.loads(args.parameters.read_text())
    sg, ss = params["sigma_background_k"]["GFS+OI"], params["sigma_background_k"]["Stage-1+OI"]
    global_coeff = np.zeros((bank.shape[1], 2), dtype=np.float64)
    global_coeff[active, :] = np.column_stack([coeff_gfs * sg**2, coeff_s1 * ss**2])
    def gathered():
        result = np.empty((bank.shape[0], 2))
        coeff = np.column_stack([coeff_gfs * sg**2, coeff_s1 * ss**2])
        for start in range(0, len(result), 2048):
            result[start:start+2048] = np.asarray(bank[start:start+2048])[:, active] @ coeff
        return result
    def padded():
        result = np.empty((bank.shape[0], 2))
        for start in range(0, len(result), 2048):
            result[start:start+2048] = bank[start:start+2048] @ global_coeff
        return result
    timings = {"gather": [], "padded": []}
    comparisons = []
    for repetition in range(4):
        start = time.perf_counter()
        gathered_result = gathered()
        elapsed = time.perf_counter() - start
        start = time.perf_counter()
        pad = padded()
        elapsed_pad = time.perf_counter() - start
        maxdiff = float(np.max(np.abs(gathered_result - pad)))
        comparisons.append(maxdiff)
        if repetition:
            timings["gather"].append(elapsed)
            timings["padded"].append(elapsed_pad)
    report = {"bank_shape": list(bank.shape), "active_station_count": len(active), "block_size": 2048,
              "timing_seconds_warm": timings, "median_seconds": {k: float(np.median(v)) for k, v in timings.items()},
              "max_difference_k": max(comparisons), "tolerance_k": 1e-10,
              "passed": max(comparisons) <= 1e-10}
    report["padded_speedup"] = report["median_seconds"]["gather"] / report["median_seconds"]["padded"]
    atomic_json(args.out, report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise ValueError("Padded covariance product differs beyond tolerance")

if __name__ == "__main__":
    main()
