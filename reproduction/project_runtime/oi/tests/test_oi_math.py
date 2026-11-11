"""Numerical invariants and a tiny full-state OI oracle.

Run: python -B -m unittest discover -s tests -v
The dense oracle uses spherical angular distances and an explicit H, rather
than the production kernel-bank construction. No project data are modified.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import oi_common as common


def dense_correlation(lat, lon, elevation, lh=43.0, lz=500.0):
    """Independent full-state covariance oracle from angular geometry."""
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    out = np.empty((len(phi), len(phi)), dtype=np.float64)
    for i in range(len(phi)):
        for j in range(len(phi)):
            cos_angle = (np.sin(phi[i]) * np.sin(phi[j])
                         + np.cos(phi[i]) * np.cos(phi[j])
                         * np.cos(lam[i] - lam[j]))
            chord2 = 2 * 6371.0088 ** 2 * max(0.0, 1.0 - cos_angle)
            out[i, j] = np.exp(-0.5 * (chord2 / lh ** 2
                                           + ((elevation[i] - elevation[j]) / lz) ** 2))
    return out


def explicit_h(lat_axis, lon_axis, station_lat, station_lon):
    """Explicit bilinear operator using affine-coordinate equations."""
    h = np.zeros((len(station_lat), len(lat_axis) * len(lon_axis)))
    for row, (la, lo) in enumerate(zip(station_lat, station_lon)):
        iy = min(next((i for i in range(len(lat_axis) - 1)
                       if lat_axis[i] <= la < lat_axis[i + 1]), len(lat_axis) - 2), len(lat_axis) - 2)
        ix = min(next((i for i in range(len(lon_axis) - 1)
                       if lon_axis[i] <= lo < lon_axis[i + 1]), len(lon_axis) - 2), len(lon_axis) - 2)
        fy = (la - lat_axis[iy]) / (lat_axis[iy + 1] - lat_axis[iy])
        fx = (lo - lon_axis[ix]) / (lon_axis[ix + 1] - lon_axis[ix])
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                h[row, (iy + dy) * len(lon_axis) + ix + dx] += wy * wx
    return h


class CorrelationAndObservationTests(unittest.TestCase):
    def setUp(self):
        self.lat = np.array([37.0, 37.2, 37.4])
        self.lon = np.array([-119.0, -118.8, -118.6, -118.4])
        la, lo = np.meshgrid(self.lat, self.lon, indexing="ij")
        self.elev = np.array([[300, 500, 2100, 700], [450, 650, 2300, 850],
                              [550, 750, 2000, 950]], dtype=float)
        ph, lm = np.deg2rad(la.ravel()), np.deg2rad(lo.ravel())
        xyz = 6371.0088 * np.column_stack((np.cos(ph) * np.cos(lm),
                                          np.cos(ph) * np.sin(lm), np.sin(ph)))
        self.embedded = np.column_stack((xyz / 43.0, self.elev.ravel() / 500.0))
        self.geo = {"latitude": self.lat, "longitude": self.lon,
                    "elevation_m": self.elev, "land": np.ones(self.elev.shape, dtype=bool),
                    "shape": self.elev.shape, "grid_xyz_scaled": self.embedded}
        self.slat = np.array([37.05, 37.2, 37.4, 37.32])
        self.slon = np.array([-118.93, -118.8, -118.4, -118.71])
        self.idx, self.w = common.bilinear_stencil(self.lat, self.lon, self.slat, self.slon)
        self.h = explicit_h(self.lat, self.lon, self.slat, self.slon)
        self.c = dense_correlation(la.ravel(), lo.ravel(), self.elev.ravel())

    def test_kernel_matches_independent_sphere_geometry(self):
        np.testing.assert_allclose(common.kernel(self.embedded, self.embedded), self.c,
                                   rtol=2e-10, atol=2e-10)

    def test_kernel_psd_including_duplicate_points(self):
        points = np.vstack((self.embedded, self.embedded[0], self.embedded[-1]))
        c = common.kernel(points, points)
        np.testing.assert_allclose(c, c.T, atol=1e-13)
        np.testing.assert_allclose(np.diag(c), 1.0, atol=1e-13)
        self.assertGreaterEqual(np.linalg.eigvalsh(c).min(), -1e-12)
        np.linalg.cholesky(c + np.eye(len(c)))  # R makes duplicate observations safe.

    def test_kernel_decreases_with_separation_and_height(self):
        origin = np.zeros((1, 4))
        distance = np.zeros((6, 4))
        distance[:, 0] = np.linspace(0, 3, 6)
        height = np.zeros((6, 4))
        height[:, 3] = np.linspace(0, 3, 6)
        kd, kz = common.kernel(origin, distance)[0], common.kernel(origin, height)[0]
        self.assertTrue(np.all(np.diff(kd) < 0))
        self.assertTrue(np.all(np.diff(kz) < 0))
        np.testing.assert_allclose(kd, kz, atol=1e-15)
        self.assertAlmostEqual(kd[0], 1.0)

    def test_bilinear_stencil_matches_explicit_affine_operator(self):
        implicit = np.zeros_like(self.h)
        for i in range(len(self.idx)):
            np.add.at(implicit[i], self.idx[i], self.w[i])
        np.testing.assert_allclose(implicit, self.h, rtol=2e-7, atol=2e-7)
        np.testing.assert_allclose(implicit.sum(axis=1), 1.0, atol=2e-7)
        self.assertTrue(np.all(self.w >= 0))
        # Exact corner values plus affine fields detect index ordering mistakes.
        la, lo = np.meshgrid(self.lat, self.lon, indexing="ij")
        field = 280.0 + 2 * (la - 37) + 3 * (lo + 119)
        sampled = common.sample_stencil(field, self.idx, self.w)
        np.testing.assert_allclose(sampled, 280 + 2 * (self.slat - 37) + 3 * (self.slon + 119), atol=4e-5)

    def test_q_is_full_projection_and_not_unconditionally_one(self):
        expected = np.diag(self.h @ self.c @ self.h.T)
        actual = common.station_q(self.geo, self.idx, self.w)
        np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=3e-7)
        self.assertLess(expected[0], 0.995)
        self.assertAlmostEqual(expected[1], 1.0, places=9)
        self.assertAlmostEqual(expected[2], 1.0, places=9)
        self.assertTrue(np.all(expected >= 0.25 - 1e-12))
        self.assertTrue(np.all(expected <= 1.0 + 1e-12))

    def test_actual_bank_matches_dense_full_grid_projection(self):
        builder = importlib.import_module("build_covariance_bank")
        temporary_parent = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="oi_math_", dir=temporary_parent) as folder:
            root = Path(folder)
            self.assertEqual(root.resolve().parent, temporary_parent)
            cfg = {"covariance": {"horizontal_scale_km": 43.0, "vertical_scale_m": 500.0,
                                  "earth_radius_km": 6371.0088},
                   "data": {"geometry_npz": "geometry.npz", "raw_manifest_pattern": "raw_{split}.csv",
                            "hybrid_manifest_pattern": "hybrid_{split}.csv"},
                   "source_server_project_root": "/not_used"}
            config_path = root / "config.json"
            config_path.write_text(json.dumps(cfg), encoding="utf-8")
            for name in ("geometry.npz", "raw_val.csv", "hybrid_val.csv"):
                (root / name).write_bytes(b"tiny oracle fixture")
            ids = np.array(["S0", "S1", "S2", "S3"])
            station_result = (ids, self.slat, self.slon, {"val": 1}, [])
            with patch.object(builder, "load_config", return_value=(cfg, root)), \
                    patch.object(builder, "load_geometry", return_value=self.geo), \
                    patch.object(builder, "collect_stations", return_value=station_result):
                builder.build_bank(config_path, None, root / "bank", ["val"], 5)
            cross = np.load(root / "bank" / "grid_station.npy")
            obs = np.load(root / "bank" / "station_correlation.npy")
            np.testing.assert_allclose(cross, self.c @ self.h.T, rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(obs, self.h @ self.c @ self.h.T, rtol=2e-10, atol=2e-10)
            marker = json.loads((root / "bank" / "BANK_COMPLETE.json").read_text())
            self.assertEqual(marker["status"], "COMPLETE")
            for name, expected_hash in marker["file_sha256"].items():
                self.assertEqual(common.hash_file(root / "bank" / name), expected_hash)

    def test_invalid_stations_fail_before_interpolation(self):
        for lat, lon in (([36.99], [-118.8]), ([37.2], [-119.01]), ([np.nan], [-118.8])):
            with self.assertRaises(ValueError):
                common.bilinear_stencil(self.lat, self.lon, lat, lon)


class BackgroundMomentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimator = importlib.import_module("estimate_background")

    def test_known_marginal_variances_recover_grid_amplitudes(self):
        counts = np.array([3, 5, 1])
        q = np.array([0.5, 0.8, 0.1])
        expected = np.array([4.0, 1.44])
        m2 = (counts - 1)[:, None] * (q[:, None] * expected + 1.0)
        m2[-1] = 10000  # One-sample station must not contribute.
        result, good, denominator = self.estimator.pooled_moment(counts, m2, q)
        np.testing.assert_allclose(result, expected, atol=1e-14)
        np.testing.assert_array_equal(good, [True, True, False])
        self.assertAlmostEqual(denominator, 2 * 0.5 + 4 * 0.8)

    def test_negative_site_estimates_are_not_individually_clipped(self):
        counts = np.array([3, 3])
        q = np.array([0.5, 0.7])
        variances = np.array([[0.2, 0.5], [4.0, 3.0]])
        result, _, denominator = self.estimator.pooled_moment(counts, 2 * variances, q)
        # Exact signed sums: first site is below R but retained in the pool.
        np.testing.assert_allclose(result, [4.4 / 2.4, 3.0 / 2.4], atol=1e-14)
        self.assertAlmostEqual(denominator, 2.4)

    def test_station_mean_offsets_do_not_enter_random_error(self):
        station_data = [np.array([[-2, -1], [0, 0], [2, 1]], float),
                        np.array([[-3, -2], [-1, -1], [1, 1], [3, 2]], float)]
        q = np.array([0.6, 0.9])
        counts = np.array([len(d) for d in station_data])
        def sums(data):
            return np.array([np.sum((d - d.mean(axis=0)) ** 2, axis=0) for d in data])
        baseline = self.estimator.pooled_moment(counts, sums(station_data), q)[0]
        shifted = [d + shift for d, shift in zip(station_data, ([17, -8], [-9, 14]))]
        np.testing.assert_allclose(self.estimator.pooled_moment(counts, sums(shifted), q)[0], baseline, atol=1e-14)

    def test_unsupported_or_nonpositive_estimate_fails_without_clipping(self):
        with self.assertRaises(ValueError):
            self.estimator.pooled_moment([1, 1], np.zeros((2, 2)), [1, 1])
        with self.assertRaises(ValueError):
            self.estimator.pooled_moment([3, 3], np.ones((2, 2)), [1, 1])

    def test_processing_uses_same_finite_frozen_input_samples(self):
        lat, lon = np.array([37.0, 37.2]), np.array([-119.0, -118.8])
        geo = {"latitude": lat, "longitude": lon,
               "grid_xyz_scaled": np.zeros((4, 4)), "shape": (2, 2)}
        data = {"ids": np.array(["input0", "input1", "holdout"]),
                "input_ids": np.array(["input1", "input0"]),
                "lat": np.array([37.0, 37.2, 37.0]), "lon": np.array([-119.0, -118.8, -118.8]),
                "obs": np.array([280.0, np.nan, 282.0]),
                "gfs": np.full((2, 2), 278.0), "s1": np.full((2, 2), 279.0)}
        with patch.object(self.estimator, "_GEO", geo), patch.object(self.estimator, "load_case", return_value=data):
            result = self.estimator.process({"valid_time": "2023010112", "fold": "F1"})
        np.testing.assert_array_equal(result["ids"], ["input0"])
        np.testing.assert_array_equal(result["d"], [[2.0, 1.0]])
        self.assertEqual(result["rejected"], 1)


class OIUpdateTests(unittest.TestCase):
    """Uses the full-grid mathematical update as oracle for block-bank solver."""
    @classmethod
    def setUpClass(cls):
        cls.solver = importlib.import_module("run_oi")

    def setUp(self):
        CorrelationAndObservationTests.setUp(self)

    def _run(self, d, sigmas=(2.3, 1.1), active=None, block=5):
        if active is None:
            active = np.arange(len(self.h))
        cobs = self.h @ self.c @ self.h.T
        cross = self.c @ self.h.T
        a0 = self.solver.solve_oi_coefficients(cobs[np.ix_(active, active)], np.asarray(d)[active], sigmas[0], 1.0)
        a1 = self.solver.solve_oi_coefficients(cobs[np.ix_(active, active)], np.asarray(d)[active], sigmas[1], 1.0)
        return self.solver.apply_oi_coefficients(cross, active, a0, a1, *sigmas, self.elev.shape, block)

    def test_full_state_direct_update_vs_block_bank_for_two_sigmas(self):
        d = np.array([2.0, -1.5, 0.2, 3.0])
        for block in (1, 5, 50):
            got = self._run(d, block=block)
            for sigma, actual in zip((2.3, 1.1), got):
                b = sigma ** 2 * self.c
                expected = b @ self.h.T @ np.linalg.solve(self.h @ b @ self.h.T + np.eye(len(d)), d)
                self.assertEqual(actual.dtype, np.dtype("float64"))
                np.testing.assert_allclose(actual.ravel(), expected, rtol=2e-12, atol=2e-12)

    def test_zero_innovation_produces_exact_zero(self):
        for increment in self._run(np.zeros(len(self.h))):
            np.testing.assert_array_equal(increment, np.zeros(self.elev.shape))

    def test_one_grid_aligned_observation_matches_analytic_gain(self):
        # Station 1 lies exactly on grid cell (1,1), so HCH'=1.
        source = np.flatnonzero(self.h[1])[0]
        for sigma, increment in zip((2.3, 1.1), self._run(np.array([0, 2.0, 0, 0]), active=np.array([1]))):
            expected = self.c[:, source] * (sigma ** 2 / (sigma ** 2 + 1.0)) * 2.0
            np.testing.assert_allclose(increment.ravel(), expected, rtol=1e-12, atol=1e-12)
            self.assertGreater(increment.ravel()[source], 0)
            self.assertLess(increment.ravel()[source], 2.0)

    def test_sign_reversal_and_linearity(self):
        d0 = np.array([1.0, -1.0, 0.5, 0.2])
        d1 = np.array([0.1, 0.3, -0.4, -0.7])
        positive, negative = self._run(d0), self._run(-d0)
        added = self._run(d0 + d1)
        second = self._run(d1)
        for a, b, c, e in zip(positive, negative, added, second):
            np.testing.assert_allclose(b, -a, atol=2e-12)
            np.testing.assert_allclose(c, a + e, atol=2e-12)

    def test_station_permutation_does_not_change_analysis(self):
        d = np.array([2.0, -1.5, 0.2, 3.0])
        baseline = self._run(d)
        permuted = self._run(d, active=np.array([3, 0, 2, 1]))
        for a, b in zip(baseline, permuted):
            np.testing.assert_allclose(a, b, atol=2e-12)

    def test_separate_background_sigmas_change_gain(self):
        low, high = self._run(np.array([0, 1.0, 0, 0]), sigmas=(0.7, 3.0), active=np.array([1]))
        self.assertGreater(float(high[1, 1]), float(low[1, 1]))
        self.assertAlmostEqual(float(low[1, 1]), 0.7 ** 2 / (0.7 ** 2 + 1), places=12)
        self.assertAlmostEqual(float(high[1, 1]), 9 / 10, places=12)


if __name__ == "__main__":
    unittest.main()
