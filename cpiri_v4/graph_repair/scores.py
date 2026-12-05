"""Graph-independent scores fitted to training observations, never test labels."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def geographic_distances(coordinates: np.ndarray) -> np.ndarray:
    radians = np.radians(coordinates)
    latitude, longitude = radians[:, 0], radians[:, 1]
    delta_lat = latitude[:, None] - latitude
    delta_lon = longitude[:, None] - longitude
    half_chord = (np.sin(delta_lat / 2) ** 2
                  + np.cos(latitude[:, None]) * np.cos(latitude) * np.sin(delta_lon / 2) ** 2)
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))


def masked_correlation(past: np.ndarray, future: np.ndarray | None = None) -> np.ndarray:
    """Pairwise-complete Pearson correlation. Zeros are invalid observations.

    score[i,j] = corr(past[:,i], future[:,j]). Matrix sufficient statistics
    avoid Python loops and exclude missing values in either series.
    """
    future = past if future is None else future
    first_valid = (np.isfinite(past) & (past != 0)).astype(np.float64)
    second_valid = (np.isfinite(future) & (future != 0)).astype(np.float64)
    first = np.where(first_valid, past, 0).astype(np.float64)
    second = np.where(second_valid, future, 0).astype(np.float64)
    counts = first_valid.T @ second_valid
    safe_counts = np.maximum(counts, 1)
    first_sum = first.T @ second_valid
    second_sum = first_valid.T @ second
    covariance = first.T @ second - first_sum * second_sum / safe_counts
    first_var = (first * first).T @ second_valid - first_sum ** 2 / safe_counts
    second_var = first_valid.T @ (second * second) - second_sum ** 2 / safe_counts
    denominator = np.sqrt(np.maximum(first_var, 0) * np.maximum(second_var, 0))
    result = np.divide(covariance, denominator, out=np.zeros_like(covariance),
                       where=(counts >= 3) & (denominator > 1e-10))
    return np.clip(result, -1, 1).astype(np.float32)


def percentile_ranks(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64).copy()
    np.fill_diagonal(values, np.nan)
    ranks = rankdata(values, axis=1, method="average", nan_policy="omit")
    result = (ranks - 1) / max(len(values) - 2, 1)
    np.fill_diagonal(result, 0)
    return result.astype(np.float32)


def correlation_scores(training_speed: np.ndarray, max_lag: int = 12,
                       window_length: int = 336, window_stride: int = 168) -> dict:
    pearson = masked_correlation(training_speed)
    lagged = np.full_like(pearson, -1)
    for lag in range(1, max_lag + 1):
        lagged = np.maximum(lagged, masked_correlation(training_speed[:-lag], training_speed[lag:]))
    ranks = np.stack([percentile_ranks(masked_correlation(training_speed[start:start + window_length]))
                      for start in range(0, len(training_speed) - window_length + 1, window_stride)])
    return {"pearson": pearson, "lagged_correlation": lagged,
            "window_pearson_mean": ranks.mean(axis=0),
            "window_pearson_std": ranks.std(axis=0), "window_pearson_ranks": ranks}
