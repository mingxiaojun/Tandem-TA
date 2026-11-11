from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER_ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
if str(PAPER_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(PAPER_ANALYSIS_ROOT))

import build_paper_analysis_cache
from paper_analysis_contract import bilinear_sample_regular, read_inference_manifest


def test_bilinear_sample_regular_handles_ascending_and_descending_axes() -> None:
    field = np.asarray([[0.0, 1.0], [2.0, 3.0]], np.float32)
    expected = np.asarray([1.5, 0.0, 3.0], np.float32)
    got = bilinear_sample_regular(
        field, np.asarray([0.0, 1.0]), np.asarray([10.0, 11.0]),
        np.asarray([0.5, 0.0, 1.0]), np.asarray([10.5, 10.0, 11.0]),
    )
    descending = bilinear_sample_regular(
        field[::-1, ::-1], np.asarray([1.0, 0.0]), np.asarray([11.0, 10.0]),
        np.asarray([0.5, 0.0, 1.0]), np.asarray([10.5, 10.0, 11.0]),
    )
    np.testing.assert_allclose(got, expected)
    np.testing.assert_allclose(descending, expected)


def test_manifest_uses_inference_program_name_not_matrix_directory_name(tmp_path: Path) -> None:
    manifest = tmp_path / "inference_manifest.csv"
    pd.DataFrame([{
        "experiment": "stage2_rational_product", "split": "test",
        "valid_time": "2025010100", "realization": "00",
        "analysis_t2m_npy": "analysis.npy", "sample_npz": "sample.npz",
        "checkpoint": "best_analysis.pt",
    }]).to_csv(manifest, index=False)
    frame = read_inference_manifest(manifest, "stage2_rational_product", "real")
    assert len(frame) == 1
    assert frame.iloc[0]["condition"] == "real"


def save_sample(
    path: Path,
    background: np.ndarray,
    hrrr: np.ndarray,
    station_ids: np.ndarray,
    input_ids: np.ndarray,
    holdout_ids: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, background_t2m=background[None], hrrr_t2m=hrrr[None],
        nearest_input_distance_km=np.full((1, *background.shape), 12.0, np.float32),
        all_station_ids=station_ids, input_station_ids=input_ids, holdout_station_ids=holdout_ids,
    )


def test_build_cache_end_to_end_on_tiny_grid(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "dataset"
    workflow = tmp_path / "run"
    output = tmp_path / "cache"
    dataset.mkdir()
    lat1d = np.asarray([0.0, 1.0, 2.0], np.float32)
    lon1d = np.asarray([10.0, 11.0, 12.0, 13.0], np.float32)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    np.save(dataset / "target_lat_1d.npy", lat1d)
    np.save(dataset / "target_lon_west_1d.npy", lon1d)
    np.save(dataset / "target_lat.npy", lat2d)
    np.save(dataset / "target_lon_west.npy", lon2d)
    terrain = np.zeros((8, 3, 4), np.float32)
    terrain[5] = np.arange(12, dtype=np.float32).reshape(3, 4) * 10
    elevation = 100 + np.arange(12, dtype=np.float32).reshape(3, 4) * 20
    terrain_path, elevation_path = tmp_path / "terrain.npy", tmp_path / "elevation.npy"
    np.save(terrain_path, terrain)
    np.save(elevation_path, elevation)

    station_ids = np.asarray(["S1", "S2"])
    input_ids, holdout_ids = station_ids[:1], station_ids[1:]
    times = ["2025010100", "2025010106"]
    source_rows: list[dict[str, object]] = []
    common_rows: list[dict[str, object]] = []
    precomputed = workflow / "stage2_rational_product_9ch" / "data" / "hybrid" / "precomputed"
    for time_index, valid_time in enumerate(times):
        base = np.full((3, 4), 280.0 + time_index, np.float32)
        hrrr = base + 1.0
        source = tmp_path / f"stations_{valid_time}.npz"
        np.savez_compressed(
            source, all_station_id=station_ids,
            all_lat=np.asarray([0.5, 1.5], np.float32),
            all_lon=np.asarray([10.5, 12.5], np.float32),
            all_obs_t2m_k=np.asarray([281.2, 281.8], np.float32) + time_index,
        )
        source_rows.append({"valid_time": valid_time, "realization": 0, "station_source_npz": str(source)})
        raw_sample = tmp_path / f"raw_{valid_time}.npz"
        hybrid_sample = tmp_path / f"hybrid_{valid_time}.npz"
        is_sample = tmp_path / f"is_{valid_time}.npz"
        save_sample(raw_sample, base, hrrr, station_ids, input_ids, holdout_ids)
        save_sample(hybrid_sample, base + 0.4, hrrr, station_ids, input_ids, holdout_ids)
        save_sample(is_sample, base + 0.5, hrrr, station_ids, input_ids, holdout_ids)
        row: dict[str, object] = {"valid_time": valid_time}
        for experiment, sample in (
            ("A_raw_full", raw_sample), ("B_two_stage_full", hybrid_sample),
            ("C_raw_no_terrain", raw_sample), ("D_two_stage_no_terrain", hybrid_sample),
            ("E_two_stage_no_multiscale", hybrid_sample), ("B_IS", is_sample),
        ):
            conditions = ("real",) if experiment == "B_IS" else ("real", "zero")
            for condition in conditions:
                analysis = tmp_path / f"{experiment}_{condition}_{valid_time}.npy"
                offset = 0.8 if condition == "real" else 0.6
                np.save(analysis, base + offset)
                prefix = f"{experiment}__{condition}"
                row[f"{prefix}__analysis"] = str(analysis)
                row[f"{prefix}__sample"] = str(sample)
        common_rows.append(row)
    precomputed.mkdir(parents=True)
    pd.DataFrame(source_rows).to_csv(precomputed / "manifest_stage2_precomputed_test.csv", index=False)
    common_manifest = tmp_path / "common.csv"
    pd.DataFrame(common_rows).to_csv(common_manifest, index=False)

    monkeypatch.setattr(sys, "argv", [
        "build_paper_analysis_cache.py", "--workflow-root", str(workflow),
        "--dataset-root", str(dataset), "--terrain-npy", str(terrain_path),
        "--elevation-npy", str(elevation_path), "--common-manifest", str(common_manifest),
        "--out-dir", str(output), "--grid-stride", "1", "--progress-every", "1",
    ])
    build_paper_analysis_cache.main()
    with np.load(output / "per_time_metrics.npz", allow_pickle=False) as z:
        assert z["grid_sse"].shape == (2, 8)
        assert np.all(z["grid_count"] == 12)
    with np.load(output / "paired_station_records.npz", allow_pickle=False) as z:
        assert len(z["station_id"]) == 4
        assert set(z["role"].tolist()) == {0, 1}
    assert (output / "SHA256SUMS.tsv").is_file()
