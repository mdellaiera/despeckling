"""ENL-based soft classification of homogeneous vs. heterogeneous areas (numpy).

From Verdoliva et al., "Optical-Driven Nonlocal SAR Despeckling", IEEE GRSL 2015, eq. (5):
the local ENL of the intensity, averaged over window sizes N, is passed through a sigmoid
so that f -> 1 in homogeneous areas (fully developed speckle, ENL ~ 1) and f -> 0 in
man-made / strongly heterogeneous areas. Two estimates are then combined as
f * u_guided + (1 - f) * u_sar_only.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import uniform_filter

EPS = 1e-10
DEFAULT_WINDOWS = tuple(range(7, 63, 2))  # N = 7, 9, ..., 61


def mean_enl(intensity: np.ndarray, window_sizes: Sequence[int] = DEFAULT_WINDOWS) -> np.ndarray:
    """Average over window sizes of the local ENL = mean^2 / var of the intensity."""
    intensity = np.asarray(intensity, dtype=np.float64)
    enl_maps = []
    for n in window_sizes:
        mean = uniform_filter(intensity, size=n, mode="mirror")
        mean_sq = uniform_filter(intensity ** 2, size=n, mode="mirror")
        var = np.maximum(mean_sq - mean ** 2, 0.0)
        enl_maps.append(mean ** 2 / (var + EPS))
    return np.mean(enl_maps, axis=0)


def soft_classification(a: np.ndarray, gamma: float = 7.0, a0: float = 0.64) -> np.ndarray:
    """Sigmoid of eq. (5): f -> 1 in homogeneous areas, f -> 0 in man-made areas."""
    return 1.0 / (1.0 + np.exp(-gamma * (np.asarray(a) - a0)))


def homogeneity_map(
    intensity: np.ndarray,
    window_sizes: Sequence[int] = DEFAULT_WINDOWS,
    gamma: float = 7.0,
    a0: float = 0.64,
) -> np.ndarray:
    """f(t) of eq. (5) computed from a single-look intensity image."""
    return soft_classification(mean_enl(intensity, window_sizes), gamma, a0)
