"""Information-theoretic metrics (histogram estimators, natural logarithm -> nats).

Typical uses for optical-guided despeckling:
* NMI(ratio image, optical): optical geometry imposed on the SAR (leakage). Ideal ~ 0.
* NMI(ratio image, filtered): structure removed together with the speckle. Ideal ~ 0.

Histogram estimators are biased upwards by roughly (bins - 1)^2 / (2 N) nats for
independent variables, so always compare methods with the same `bins` and image size,
and report values relative to a baseline (e.g. the noisy image).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def _quantise(x: np.ndarray, bins: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    lo, hi = x.min(), x.max()
    if hi <= lo:
        return np.zeros(x.shape, dtype=int)
    return np.minimum(((x - lo) / (hi - lo) * bins).astype(int), bins - 1)


def _entropy_from_counts(counts: np.ndarray) -> float:
    p = counts[counts > 0].astype(np.float64)
    p /= p.sum()
    return float(-(p * np.log(p)).sum())


def entropy(x: np.ndarray, bins: int = 64) -> float:
    """Shannon entropy of the histogram of x (nats)."""
    return _entropy_from_counts(np.bincount(_quantise(x, bins), minlength=bins))


def joint_entropy(x: np.ndarray, y: np.ndarray, bins: int = 64) -> float:
    qx, qy = _quantise(x, bins), _quantise(y, bins)
    return _entropy_from_counts(np.bincount(qx * bins + qy, minlength=bins * bins))


def mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 64) -> float:
    """I(X; Y) = H(X) + H(Y) - H(X, Y) in nats."""
    if np.shape(x) != np.shape(y):
        raise ValueError(f"Shapes differ: {np.shape(x)} vs {np.shape(y)}.")
    return max(entropy(x, bins) + entropy(y, bins) - joint_entropy(x, y, bins), 0.0)


def normalized_mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 64) -> float:
    """NMI = 2 I(X; Y) / (H(X) + H(Y)), in [0, 1]. 1 when Y is a bijection of X."""
    hx, hy = entropy(x, bins), entropy(y, bins)
    if hx + hy <= EPS:
        return 0.0
    return 2.0 * mutual_information(x, y, bins) / (hx + hy)


def local_nmi_map(x: np.ndarray, y: np.ndarray, window: int = 31, stride: int = 8, bins: int = 16) -> np.ndarray:
    """NMI in sliding windows (centres on a grid of step `stride`).

    Returns an array of shape (n_rows, n_cols) of window NMIs, useful to see where
    optical structure leaks into the output.
    """
    x, y = np.asarray(x), np.asarray(y)
    H, W = x.shape[:2]
    rows = range(0, H - window + 1, stride)
    cols = range(0, W - window + 1, stride)
    out = np.empty((len(rows), len(cols)))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            out[i, j] = normalized_mutual_information(x[r:r + window, c:c + window], y[r:r + window, c:c + window], bins)
    return out
