"""Frozen adapted OI on the exact archived Figure 9 input subsets.

Only new OI solutions are computed. Neural results and adapted c100 are reused.
Original source data, parameter selection, and results remain unchanged.
"""
import os
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "2"

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WS = ROOT.parents[1]
PREVIOUS = ROOT.parent / "oi_full_test_replay_20261020_v1"
ARCHIVE = WS / ".review_tmp/chapter44_20261017/fig9_audit/verified_inputs"
spec = importlib.util.spec_from_file_location("frozen_replay", PREVIOUS / "run_frozen_oi_test.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
CONDITIONS = [
    dict(name=f"real_c{int(c * 100):03d}_r{r:02d}", coverage=c, realization=r)
    for r in range(5) for c in (.25, .5, .75)
] + [dict(name="real_c100_r00", coverage=1., realization=0)]


def parameters():
    lockpath = PREVIOUS / "selected_parameters.json"
    sealpath = PREVIOUS / "selection_seal.json"
    lock = json.loads(lockpath.read_text(encoding="utf-8"))
    seal = json.loads(sealpath.read_text(encoding="utf-8"))
    assert base.sha(lockpath) == seal["selected_parameters_sha256"]
    assert seal["selection_split"] == "val" and seal["test_used_for_selection"] is False
    p = dict(configuration="adapted", **{k: lock[k] for k in (
        "horizontal_scale_km", "vertical_scale_m", "sigma_background_K",
        "background_variance_K2", "sigma_observation_K")})
    p.update(selected_parameter_lock_sha256=base.sha(lockpath),
             selection_seal_sha256=base.sha(sealpath))
    assert p["horizontal_scale_km"] == 100 and p["vertical_scale_m"] == 500
    assert p["sigma_observation_K"] == 1.5
    return p


def run(phase, setting):
    params = base.BASE.copy() if setting == "original" else parameters()
    if phase == "full":
        assert setting == "adapted"
        for s in ("original", "adapted"):
            assert json.loads((ROOT / f"{s}_pilot/VERIFIED.json").read_text(encoding="utf-8"))["status"] == "PASS"
    old = np.load(ARCHIVE / "14_statistics.npz", allow_pickle=False)
    oldtimes = old["times"].astype(str).tolist()
    names = [c["name"] for c in CONDITIONS]
    assert old["conditions"].astype(str).tolist() == names
    old_index = {t: i for i, t in enumerate(oldtimes)}
    replay = base.Replay(params)
    assert replay.times == oldtimes
    times = [t for t in oldtimes if t[:8] in base.PILOT_DATES] if phase == "pilot" else oldtimes
    used_conditions = CONDITIONS if phase == "pilot" else CONDITIONS[:15]
    out = ROOT / f"{setting}_{phase}"
    out.mkdir(exist_ok=True)
    (out / "chunks").mkdir(exist_ok=True)
    protocol = dict(
        setting=setting, phase=phase, parameters=params, conditions=used_conditions,
        test_times=times, pilot_dates=list(base.PILOT_DATES),
        background_and_normalization_unchanged=True, test_used_for_selection=False,
        parameters_including_sigma_b_frozen_across_coverage=True,
        input_partition="original reset station_partition(t,0); nested_inputs(pool,t,0,coverage,replicate)",
        input_and_counts_checked_against_archive_for_every_time=True,
        reference="HRRR land cells", land_cells=346174,
        evaluation="identical permanent-holdout station-time records; 112 protected,111 valid",
        aggregation="pooled annual RMSE for each actual subset, then equal mean of 5 subsets; c100 used once",
        c100_reused_from=str(PREVIOUS / "adapted_full/per_time_sufficient_statistics.csv"),
        no_neural_inference=True, no_new_training=True, no_parameter_refit=True,
        field_precision="float32(background_float64 + increment_float64); original float32 station interpolation",
        batch_times=12, blas_threads=2, working_set_guard_GiB=6,
        source_files=replay.fixed_sources,
        archived_statistics_sha256=base.sha(ARCHIVE / "14_statistics.npz"),
        script_sha256=base.sha(Path(__file__)),
    )
    pp = out / "PROTOCOL.json"
    if pp.exists():
        assert json.loads(pp.read_text(encoding="utf-8")) == protocol, "Changed contract; refuse resume"
    else:
        base.dump(pp, protocol)
    protocol_sha = base.sha(pp)
    begin = time.monotonic()
    sources = []
    max_residual = 0.
    for start in range(0, len(times), 12):
        stop = min(start + 12, len(times))
        chunk = out / "chunks" / f"{start:04d}_{stop:04d}.npz"
        receipt_path = chunk.with_suffix(".json")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            assert receipt["protocol_sha256"] == protocol_sha and receipt["sha256"] == base.sha(chunk)
            sources.extend(receipt["sources"])
            continue
        assert not chunk.exists(), "Incomplete chunk requires explicit recovery"
        cases = [replay.load(t) for t in times[start:stop]]
        coefficients = []
        metadata = []
        for p in cases:
            ti = old_index[p["time"]]
            assert old["station_count"][ti] == len(p["station_ids"])
            pool = p["source"]["input_ids"]
            local = {sid: j for j, sid in enumerate(pool)}
            last = {}
            subsets = []
            for ci, co in enumerate(used_conditions):
                use = replay.feat.nested_inputs(pool, p["time"], 0, co["coverage"], co["realization"])
                assert len(use) == max(1, round(len(pool) * co["coverage"]))
                assert not set(use) & replay.held
                if co["realization"] in last:
                    assert last[co["realization"]] <= set(use)
                last[co["realization"]] = set(use)
                digest = hashlib.sha256("\n".join(use).encode()).hexdigest()
                assert digest == old["input_set_sha"][ci, ti], (p["time"], co)
                assert len(use) == old["actual_input_counts"][ci, ti]
                ii = np.array([local[s] for s in use])
                coeff, residual = replay.solve(dict(active=p["active"][ii], innovation=p["innovation"][ii]))
                max_residual = max(max_residual, residual)
                coefficients.append(coeff)
                subsets.append(dict(**co, input_count=len(use), input_set_sha256=digest))
            metadata.append(dict(**p["source"], subsets=subsets))
        before = time.monotonic()
        increments = replay.bank @ np.stack(coefficients, axis=1)
        replay.timings["apply_seconds"] += time.monotonic() - before
        before = time.monotonic()
        shape = (len(used_conditions), len(cases))
        ss = np.zeros(shape); gs = np.zeros(shape)
        se = np.zeros(shape); ge = np.zeros(shape)
        sa = np.zeros(shape); ga = np.zeros(shape)
        station_count = []
        for ti, p in enumerate(cases):
            station_count.append(len(p["station_ids"]))
            for ci in range(len(used_conditions)):
                j = ti * len(used_conditions) + ci
                analysis = (p["bg"].astype(np.float64) + increments[:, j].reshape(replay.shape)).astype(np.float32)
                e = replay.feat.sample_numpy(analysis, p["coords"]).astype(np.float64) - p["observed"].astype(np.float64)
                g = analysis[replay.land].astype(np.float64) - p["ref"][replay.land].astype(np.float64)
                ss[ci, ti] = np.square(e).sum(); gs[ci, ti] = np.square(g).sum()
                se[ci, ti] = e.sum(); ge[ci, ti] = g.sum()
                sa[ci, ti] = np.abs(e).sum(); ga[ci, ti] = np.abs(g).sum()
        replay.timings["score_seconds"] += time.monotonic() - before
        np.savez_compressed(chunk, times=np.array([p["time"] for p in cases]),
                            conditions=np.array([c["name"] for c in used_conditions]),
                            station_sse=ss, grid_sse=gs,
                            station_signed_error=se, grid_signed_error=ge,
                            station_absolute_error=sa, grid_absolute_error=ga,
                            station_count=np.array(station_count),
                            grid_count=np.full(len(cases), int(replay.land.sum())))
        mem = base.memory_bytes()
        assert mem["working_set_bytes"] < 6 * 1024 ** 3
        base.dump(receipt_path, dict(protocol_sha256=protocol_sha, sha256=base.sha(chunk),
                                    sources=metadata, max_solve_residual=max_residual))
        sources.extend(metadata)
        progress = dict(status="running", setting=setting, phase=phase, completed_times=stop,
                        total_times=len(times), new_solutions=stop * len(used_conditions),
                        elapsed_seconds=time.monotonic()-begin, timings=replay.timings, memory=mem)
        base.dump(out / "PROGRESS.json", progress)
        if phase == "pilot" or start % 120 == 0 or stop == len(times):
            print(json.dumps(progress), flush=True)
        del cases, coefficients, increments
    arrays = {}
    for chunk in sorted((out / "chunks").glob("*.npz")):
        with np.load(chunk, allow_pickle=False) as z:
            for k in z.files:
                if k != "conditions":
                    arrays.setdefault(k, []).append(z[k])
    complete = {k: np.concatenate(v, axis=1 if v[0].ndim == 2 else 0) for k, v in arrays.items()}
    assert complete["times"].tolist() == times
    np.savez_compressed(out / "sufficient_statistics.npz", **complete,
                        conditions=np.array([c["name"] for c in used_conditions]))
    base.dump(out / "source_manifest.json", sources)
    result = dict(status="complete", setting=setting, phase=phase, parameters=params,
                  times=len(times), actual_configurations=len(used_conditions),
                  new_solutions=len(times)*len(used_conditions), elapsed_seconds=time.monotonic()-begin,
                  max_solve_residual=max_residual, timings=replay.timings,
                  all_input_sets_bitwise_match_archive=True, source_sha256=base.sha(out/"source_manifest.json"),
                  statistics_sha256=base.sha(out/"sufficient_statistics.npz"))
    if phase == "pilot":
        checks = []
        ti = np.array([old_index[t] for t in times])
        if setting == "original":
            for pop, sk, nk in [("holdout", "station_sse", "station_count"), ("land", "grid_sse", "grid_count")]:
                delta = np.abs(np.sqrt(complete[sk] / complete[nk]) - np.sqrt(old[sk][:, ti] / old[nk][ti]))
                assert np.array_equal(complete[nk], old[nk][ti])
                checks.append(dict(population=pop, comparisons=int(delta.size), max_RMSE_difference_K=float(delta.max())))
        else:
            archived = base.readcsv(PREVIOUS / "adapted_full/per_time_sufficient_statistics.csv")
            for population, sk, nk in [("GHCNh_holdout", "station_sse", "station_count"), ("HRRR_land", "grid_sse", "grid_count")]:
                lookup = {r["time"]: r for r in archived if r["population"] == population}
                delta = []
                for j, t in enumerate(times):
                    r = lookup[t]
                    assert int(r["records"]) == int(complete[nk][j])
                    delta.append(abs(np.sqrt(complete[sk][-1, j] / complete[nk][j]) -
                                     np.sqrt(float(r["sse_K2"]) / int(r["records"]))))
                checks.append(dict(population=population, comparisons=len(delta), max_RMSE_difference_K=max(delta)))
        assert all(c["max_RMSE_difference_K"] < 1e-7 for c in checks), checks
        base.dump(out / "VERIFIED.json", dict(status="PASS", checks=checks, tolerance_K=1e-7,
                                            all_input_hashes_match=True, exact_station_counts=True))
        result["pilot_checks"] = checks
    base.dump(out / "RESULTS.json", result)
    base.dump(out / "PROGRESS.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pilot", "full"], required=True)
    parser.add_argument("--setting", choices=["original", "adapted"], required=True)
    args = parser.parse_args()
    run(args.phase, args.setting)
