"""Prepared exact global OI query-corner operator; no search entry point.

This module retains grid-space covariance, all active observations, and native
float32 increment rounding. It never substitutes station-point covariances.
"""
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


def unit_embedding(latitude, longitude, elevation_m):
    la, lo = np.deg2rad(latitude), np.deg2rad(longitude)
    r = 6371.0088
    return np.column_stack((r*np.cos(la)*np.cos(lo),
                            r*np.cos(la)*np.sin(lo), r*np.sin(la), elevation_m))


def scaled_embedding(unit_points, horizontal_km, vertical_m):
    if horizontal_km <= 0 or vertical_m <= 0:
        raise ValueError('Spatial scales must be positive')
    return np.asarray(unit_points, np.float64) / np.array([horizontal_km]*3+[vertical_m])


def gaussian(a, b):
    d = cdist(np.asarray(a, np.float64), np.asarray(b, np.float64), 'sqeuclidean')
    return np.exp(-0.5*d)


def reference_embedding(latitude, longitude, elevation_m, horizontal_km, vertical_m):
    """Preserve original embedding evaluation order and source dtypes.

    In particular grid elevation is float32, and elevation/vertical_m is computed
    in float32 before column_stack promotes it. Promoting elevation first changes
    q at about 5e-8 and prevents bit-exact historical amplitude reproduction.
    """
    lat, lon = np.deg2rad(latitude), np.deg2rad(longitude)
    radius = 6371.0088/horizontal_km
    return np.column_stack([radius*np.cos(lat)*np.cos(lon),
                            radius*np.cos(lat)*np.sin(lon), radius*np.sin(lat),
                            np.asarray(elevation_m)/vertical_m])


def projected_corner_bank(grid_unit, station_indices, weights, horizontal_km, vertical_m):
    """C[unique query corners, :] H_all.T, and H_all C H_all.T.

    station_indices / weights must come from original float64 bilinear_stencil.
    Grid elevations, not installation elevations, enter covariance embedding.
    """
    grid = scaled_embedding(grid_unit, horizontal_km, vertical_m)
    return projected_corner_bank_scaled(grid, station_indices, weights)


def projected_corner_bank_scaled(grid, station_indices, weights):
    """Exact corner bank from an already embedded original-dtype grid."""
    idx = np.asarray(station_indices, np.int64)
    w = np.asarray(weights, np.float64)
    corners, inverse = np.unique(idx.reshape(-1), return_inverse=True)
    corner_rows = inverse.reshape(idx.shape)
    bank = np.zeros((len(corners), len(idx)), np.float64)
    for k in range(4):
        bank += gaussian(grid[corners], grid[idx[:, k]]) * w[None, :, k]
    corr = np.zeros((len(idx), len(idx)), np.float64)
    for k in range(4):
        corr += w[:, k, None] * bank[corner_rows[:, k]]
    if np.max(np.abs(corr-corr.T)) > 5e-10:
        raise ValueError('Projected covariance is not symmetric')
    corr = 0.5*(corr+corr.T)
    return bank, corr, corners, corner_rows


def calibrated_background_variance(counts, centered_m2, q, sigma_observation):
    counts = np.asarray(counts, np.int64)
    m2 = np.asarray(centered_m2, np.float64)
    q = np.asarray(q, np.float64)
    good = counts >= 2
    dof = counts[good]-1
    denominator = float(np.sum(dof*q[good]))
    numerator = float(np.sum(m2[good])-np.sum(dof)*sigma_observation**2)
    if not math.isfinite(numerator) or not numerator > 0 or not denominator > 0:
        raise ValueError('Nonpositive moment-calibrated background variance; no clipping')
    return numerator/denominator


def global_coefficients(correlation, active, innovations, background_variance, observation_sd):
    active = np.asarray(active, np.int64)
    d = np.asarray(innovations, np.float64)
    if len(active) != len(d) or len(np.unique(active)) != len(active):
        raise ValueError('Invalid active station membership')
    matrix = np.array(correlation[np.ix_(active, active)]*background_variance, order='F')
    matrix.flat[::len(active)+1] += observation_sd**2
    alpha = cho_solve(cho_factor(matrix, lower=True, overwrite_a=False, check_finite=True),
                      d, check_finite=True)
    residual = float(np.max(np.abs(matrix@alpha-d))) if len(d) else 0.0
    if residual > 1e-8:
        raise ArithmeticError(f'Cholesky residual too large: {residual}')
    coefficients = np.zeros(correlation.shape[0], np.float64)
    coefficients[active] = background_variance*alpha
    return coefficients, residual


def reset_sample_four(corner_values, wx, wy):
    """Original reset float32 order: 00,10,01,11."""
    values = np.asarray(corner_values, np.float32)
    wx, wy = np.asarray(wx, np.float32), np.asarray(wy, np.float32)
    # Input covariance bank uses original stencil order 00,01,10,11.
    return (values[:, 0]*(1-wy)*(1-wx) + values[:, 2]*wy*(1-wx)
            + values[:, 1]*(1-wy)*wx + values[:, 3]*wy*wx).astype(np.float32)


def query_scores(bank, coefficients, corner_rows, query_indices, query_wx, query_wy,
                 background_corner_values, observations):
    """Return network-validation residuals plus production-rounding diagnostics.

    background_corner_values are BG at the query grid corners in stencil order.
    The parent runner must supply reset float32 bracket weights, not the bank's
    float64 covariance weights.
    """
    rows = corner_rows[np.asarray(query_indices, np.int64)]
    increment64 = bank@coefficients
    increment = increment64[rows].astype(np.float32)
    background = np.asarray(background_corner_values, np.float32)
    observed = np.asarray(observations, np.float32)
    bg_station = reset_sample_four(background, query_wx, query_wy)
    target_delta = (observed-bg_station).astype(np.float32)
    predicted_delta = reset_sample_four(increment, query_wx, query_wy)
    # Match torch validation: subtraction in float32, then cast to double.
    network_residual = (predicted_delta-target_delta).astype(np.float64)
    # Original final OI output rounds BG+increment from float64 to float32.
    final_corners = (background.astype(np.float64)+increment64[rows]).astype(np.float32)
    production_prediction = reset_sample_four(final_corners, query_wx, query_wy)
    production_residual = production_prediction.astype(np.float64)-observed.astype(np.float64)
    return network_residual, production_residual
