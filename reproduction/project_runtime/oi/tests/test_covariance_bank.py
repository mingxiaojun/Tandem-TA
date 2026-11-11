"""Small independent dense-covariance verification of the streamed OI bank."""
from __future__ import annotations
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from build_covariance_bank import build_bank
from oi_common import hash_file, load_geometry


class CovarianceBankTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="oi_bank_test_")
        self.root = Path(self.temp.name)
        la = np.linspace(32.0, 32.3, 9)
        lo = np.linspace(-120.0, -119.6, 11)
        y, x = np.meshgrid(la, lo, indexing="ij")
        terrain = 1000 + 700 * np.sin((x + 120) * 20) * np.cos((y - 32) * 15)
        np.savez(self.root / "geometry.npz", latitude=la, longitude=lo,
                 elevation_m=terrain, land=np.ones(terrain.shape, bool))
        station_ids = np.array(["A", "B", "C", "D"])
        self.lat = np.array([32.03, 32.15, 32.3, 32.19], dtype=np.float32)
        self.lon = np.array([-119.96, -119.8, -119.6, -119.71], dtype=np.float32)
        # Exact edge is represented in both geometry and float32 station coordinates.
        la[-1] = self.lat[2]
        lo[-1] = self.lon[2]
        np.savez(self.root / "geometry.npz", latitude=la, longitude=lo,
                 elevation_m=terrain, land=np.ones(terrain.shape, bool))
        for split, time, inputs in [("val", "2025010100", ["A", "B", "C"]),
                                    ("test", "2025070100", ["A", "B", "D"])]:
            path = self.root / f"stations_{split}.npz"
            np.savez(path, all_station_id=station_ids, input_station_id=np.array(inputs),
                     holdout_station_id=np.array([sid for sid in station_ids if sid not in inputs]),
                     all_lat=self.lat, all_lon=self.lon, all_obs_t2m_k=np.full(4, 285.0, np.float32))
            row = dict(realization="0", valid_time=time, split=split,
                       n_total_stations="4", n_input_stations="3", n_holdout_stations="1",
                       station_source_npz=str(path), split_source="reference_fixed",
                       sample_npz=str(self.root / "unused_raw.npz"),
                       corrected_t2m_npy=str(self.root / "unused_s1.npy"))
            for role in ["raw", "hybrid"]:
                with (self.root / f"{role}_{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
        self.cfg = dict(project_root=str(self.root), source_server_project_root="/server/root",
                        data=dict(raw_manifest_pattern="raw_{split}.csv",
                                  hybrid_manifest_pattern="hybrid_{split}.csv",
                                  required_realization=0, expected_counts=dict(val=1, test=1),
                                  geometry_npz="geometry.npz", expected_shape=[9,11],
                                  expected_land_cells=99),
                        covariance=dict(sigma_observation_k=1.0, horizontal_scale_km=43.0,
                                        vertical_scale_m=500.0, earth_radius_km=6371.0088,
                                        sigma_background_k={"GFS+OI":None, "Stage-1+OI":None}))
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(self.cfg), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_streamed_bank_equals_explicit_dense_matrix_and_reuses_safely(self):
        out = self.root / "bank"
        meta = build_bank(self.config, None, out, ["val", "test"], 7)
        geo = load_geometry(self.cfg, self.root)
        points = geo["grid_xyz_scaled"]
        difference = points[:,None,:] - points[None,:,:]
        dense_C = np.exp(-0.5*np.sum(difference**2, axis=2))
        with np.load(out / "station_metadata.npz", allow_pickle=False) as stations:
            H = np.zeros((4, len(points)), dtype=np.float64)
            for station in range(4):
                H[station, stations["stencil_idx"][station]] = stations["stencil_w"][station]
            np.testing.assert_array_equal(stations["ids"], np.array(["A","B","C","D"]))
            self.assertEqual(np.count_nonzero(H[2]), 1)
        expected_grid_station = dense_C @ H.T
        expected_station_corr = H @ dense_C @ H.T
        np.testing.assert_allclose(np.load(out / "grid_station.npy"), expected_grid_station,
                                   rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.load(out / "station_correlation.npy"), expected_station_corr,
                                   rtol=1e-13, atol=1e-13)
        marker = json.loads((out / "BANK_COMPLETE.json").read_text())
        self.assertEqual(marker["metadata_sha256"], hash_file(out / "metadata.json"))
        self.assertEqual(meta["bank_id"], marker["bank_id"])
        for name, digest in marker["file_sha256"].items():
            self.assertEqual(digest, hash_file(out / name))
        previous_mtime = (out / "grid_station.npy").stat().st_mtime_ns
        reused = build_bank(self.config, None, out, ["val", "test"], 5)
        self.assertTrue(reused["reused_complete_bank"])
        self.assertEqual(previous_mtime, (out / "grid_station.npy").stat().st_mtime_ns)
        # Sigma changes never invalidate the shared unit-amplitude correlations.
        self.cfg["covariance"]["sigma_background_k"] = {"GFS+OI":2.5, "Stage-1+OI":1.4}
        self.config.write_text(json.dumps(self.cfg), encoding="utf-8")
        self.assertTrue(build_bank(self.config, None, out, ["val", "test"], 3)["reused_complete_bank"])
        corrupted = np.load(out / "station_correlation.npy")
        corrupted[0,0] += 0.01
        np.save(out / "station_correlation.npy", corrupted)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            build_bank(self.config, None, out, ["val", "test"], 7)

    def test_coordinate_change_and_kernel_change_fail_before_completion(self):
        out = self.root / "bank"
        build_bank(self.config, None, out, ["val", "test"], 7)
        self.cfg["covariance"]["vertical_scale_m"] = 400.0
        self.config.write_text(json.dumps(self.cfg), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_bank(self.config, None, out, ["val", "test"], 7)
        path = self.root / "stations_test.npz"
        with np.load(path, allow_pickle=False) as z:
            values = {key:z[key].copy() for key in z.files}
        values["all_lat"][0] += 0.01
        np.savez(path, **values)
        out_changed = self.root / "bank_changed"
        with self.assertRaisesRegex(ValueError, "changed coordinates"):
            build_bank(self.config, None, out_changed, ["val", "test"], 7)
        self.assertFalse((out_changed / "BANK_COMPLETE.json").exists())


if __name__ == "__main__":
    unittest.main()
