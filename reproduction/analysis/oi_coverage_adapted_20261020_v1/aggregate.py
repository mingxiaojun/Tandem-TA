"""Join new frozen OI coverage statistics with immutable Figure 9 results."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
WS = ROOT.parents[1]
OLD = WS / ".review_tmp/chapter44_20261017/fig9_audit/verified_inputs"
PREV = ROOT.parent / "oi_full_test_replay_20261020_v1"
PAIRED = ROOT.parent / "major_paired_comparisons_20261020_v1"
OUT = WS / ".review_tmp/figure09_adapted_oi_20261020/figure"
MODELS = ["A", "B", "D", "S", "F", "Stage-1+OI", "Stage1+OI-adapted"]
NAMES = ["Direct-DL", "TandemDA", "NoTerrain", "Single15", "Single15-NoTerrain",
         "Stage1+OI", "Stage1+OI-adapted"]
COVERAGES = [.25, .5, .75, 1.]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def csvwrite(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    assert json.loads((ROOT / "adapted_full/RESULTS.json").read_text(encoding="utf-8"))["status"] == "complete"
    OUT.mkdir(exist_ok=True)
    source = np.load(OLD / "05_full_test_sufficient_statistics.npz", allow_pickle=False)
    old_fig = np.load(OLD / "00_figure09_data.npz", allow_pickle=False)
    configs = json.loads((OLD / "04_ACTUAL_CONFIGURATION_ORDER.json").read_text(encoding="utf-8"))
    fresh = np.load(ROOT / "adapted_full/sufficient_statistics.npz", allow_pickle=False)
    times = source["times"].astype(str)
    np.testing.assert_array_equal(fresh["times"], times)
    for key in ("station_count", "grid_count"):
        np.testing.assert_array_equal(fresh[key], source[key])
    assert int(source["station_count"].sum()) == 136290
    assert int(source["grid_count"].sum()) == 505414040
    reused = list(csv.DictReader((PREV / "adapted_full/per_time_sufficient_statistics.csv").open(encoding="utf-8-sig")))
    new_configs = [
        dict(model=MODELS[-1], seed=None, coverage=c, realization=r)
        for r in range(5) for c in COVERAGES[:3]
    ] + [dict(model=MODELS[-1], seed=None, coverage=1., realization=0)]
    assert len(configs) == 256
    all_configs = configs + new_configs
    sufficient = {"times": times, "station_count": source["station_count"], "grid_count": source["grid_count"]}
    for pop, prefix in [("GHCNh_holdout", "station"), ("HRRR_land", "grid")]:
        mapping = {r["time"]: r for r in reused if r["population"] == pop}
        assert sorted(mapping) == times.tolist()
        q = np.array([float(mapping[t]["sse_K2"]) for t in times])
        n = np.array([int(mapping[t]["records"]) for t in times])
        np.testing.assert_array_equal(n, source[prefix + "_count"])
        sufficient[prefix + "_sse"] = np.concatenate([source[prefix + "_sse"], fresh[prefix + "_sse"], q[None]], axis=0)
    assert len(all_configs) == 272
    with np.load(PAIRED / "bootstrap_date_weights.npz", allow_pickle=False) as z:
        weights = z["weights"].astype(np.float64)
        assert int(z["seed"]) == 2026101409 and int(z["block_days"]) == 7
        np.testing.assert_array_equal(z["dates"], times.reshape(365, 4)[:, 0].astype("U8"))
    assert weights.shape == (2000, 365) and np.all(weights.sum(axis=1) == 365)
    values = np.empty((2, 7, 4))
    rows = []; contrasts = []; configuration_scores = []
    for di, (domain, prefix) in enumerate([("GHCNh holdouts", "station"), ("HRRR land", "grid")]):
        q = sufficient[prefix + "_sse"]
        n = sufficient[prefix + "_count"]
        annual = np.sqrt(q.sum(axis=1) / n.sum())
        daily = q.reshape(272, 365, 4).sum(axis=2)
        dn = n.reshape(365, 4).sum(axis=1)
        boot = np.sqrt((weights @ daily.T) / (weights @ dn)[:, None])
        for ci, co in enumerate(all_configs):
            configuration_scores.append(dict(population=domain, **co, RMSE_K=float(annual[ci])))
        for mi, model in enumerate(MODELS):
            for ci, cov in enumerate(COVERAGES):
                ix = [j for j, co in enumerate(all_configs) if co["model"] == model and co["coverage"] == cov]
                expected = (1 if mi >= 5 else 3) * (1 if cov == 1 else 5)
                assert len(ix) == expected
                v = annual[ix].mean()
                if mi < 6:
                    np.testing.assert_allclose(v, old_fig["rmse_k"][di, mi, ci], rtol=0, atol=1e-12)
                values[di, mi, ci] = v
                lo, hi = np.quantile(boot[:, ix].mean(axis=1), [.025, .975])
                rows.append(dict(population=domain, model=NAMES[mi], coverage_percent=int(cov*100),
                                 RMSE_K=float(v), displayed_RMSE_K=f"{v:.3f}",
                                 CI95_low_K=float(lo), CI95_high_K=float(hi),
                                 configurations=expected, records_per_configuration=int(n.sum())))
        for cov in COVERAGES:
            right = [j for j, co in enumerate(all_configs) if co["model"] == MODELS[-1] and co["coverage"] == cov]
            for model in ("B", "S", "Stage-1+OI"):
                left = [j for j, co in enumerate(all_configs) if co["model"] == model and co["coverage"] == cov]
                b = boot[:, left].mean(axis=1) - boot[:, right].mean(axis=1)
                lo, hi = np.quantile(b, [.025, .975])
                contrasts.append(dict(population=domain, comparison=f"{NAMES[MODELS.index(model)]} minus Stage1+OI-adapted",
                                      coverage_percent=int(cov*100),
                                      delta_RMSE_K=float(annual[left].mean()-annual[right].mean()),
                                      CI95_low_K=float(lo), CI95_high_K=float(hi)))
    np.savez_compressed(ROOT / "combined_sufficient_statistics.npz", **sufficient)
    dump(ROOT / "ACTUAL_CONFIGURATION_ORDER.json", all_configs)
    np.savez_compressed(OUT / "figure09_data.npz", models=np.array(MODELS), display_names=np.array(NAMES),
                        coverage=np.array(COVERAGES), rmse_k=values)
    csvwrite(OUT / "Figure09_statistics.csv", rows)
    csvwrite(OUT / "Figure09_paired_comparisons.csv", contrasts)
    csvwrite(ROOT / "annual_configuration_scores.csv", configuration_scores)
    sources = [OLD / "05_full_test_sufficient_statistics.npz", OLD / "04_ACTUAL_CONFIGURATION_ORDER.json",
               OLD / "00_figure09_data.npz", ROOT / "adapted_full/sufficient_statistics.npz",
               PREV / "adapted_full/per_time_sufficient_statistics.csv", PREV / "selected_parameters.json",
               PREV / "selection_seal.json", PAIRED / "bootstrap_date_weights.npz", Path(__file__)]
    receipt = dict(status="PASS", models=NAMES, coverage_percent=[25,50,75,100],
                   values_RMSE_K=values.tolist(), all_original_bar_values_preserved=True,
                   adapted_c100_reused=True, no_neural_inference=True,
                   old_results_modified=False, test_used_for_parameter_selection=False,
                   times=1460, protected_holdouts=112, valid_holdouts=111, station_time_records=136290,
                   land_cells=346174, seed_counts="3 neural; deterministic OI once per subset",
                   subsets_per_coverage=[5,5,5,1], parameters_frozen_across_coverage=True,
                   point_estimator="separate pooled annual configuration RMSE, then equal mean",
                   paired_interval="2000 shared 7-day circular calendar blocks; seed2026101409; pointwise95%, unadjusted",
                   figure_displays_intervals=False, sources=[dict(path=str(p),sha256=sha(p)) for p in sources])
    dump(OUT / "DATA_VERIFIED.json", receipt)
    print(json.dumps(dict(status="PASS", adapted_OI=values[:, -1].tolist(),
                          tandem_minus_adapted=(values[:,1]-values[:,-1]).tolist(),
                          contrasts=[r for r in contrasts if r["comparison"].startswith("TandemDA")]), ensure_ascii=False))


if __name__ == "__main__":
    main()
