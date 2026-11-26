"""Metrics that need a clean reference (synthetic speckle, or a multitemporal average).

References
----------
[Wang04]      Z. Wang et al., "Image quality assessment: from error visibility to
              structural similarity", IEEE TIP, 2004.
[DiMartino14] G. Di Martino et al., "Benchmarking framework for SAR despeckling",
              IEEE TGRS, 2014 (despeckling gain, FOM).
[Pratt78]     W. K. Pratt, Digital Image Processing, 1978 (figure of merit).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

EPS = 1e-12


def mse(reference: np.ndarray, estimate: np.ndarray) -> float:
    r, e = np.asarray(reference, dtype=np.float64), np.asarray(estimate, dtype=np.float64)
    return float(np.mean((r - e) ** 2))


def psnr(reference: np.ndarray, estimate: np.ndarray, data_range: float | None = None) -> float:
    """10 log10(data_range^2 / MSE), in dB. data_range defaults to max - min of the reference."""
    r = np.asarray(reference, dtype=np.float64)
    if data_range is None:
        data_range = float(r.max() - r.min())
    return float(10.0 * np.log10(data_range**2 / (mse(r, estimate) + EPS)))


def ssim(
    reference: np.ndarray,
    estimate: np.ndarray,
    data_range: float | None = None,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    return_map: bool = False,
):
    """Structural similarity [Wang04] with an 11x11 Gaussian window (sigma = 1.5).

    Matches skimage.metrics.structural_similarity(gaussian_weights=True,
    use_sample_covariance=False) on the valid (non-border) area.
    """
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if data_range is None:
        data_range = float(x.max() - x.min())
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2

    truncate = 3.5  # 11x11 window for sigma = 1.5, as in the reference implementation
    def blur(z):
        return ndimage.gaussian_filter(z, sigma, truncate=truncate)

    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cxy = blur(x * y) - mx * my

    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    pad = int(truncate * sigma + 0.5)
    value = float(s[pad:-pad, pad:-pad].mean())
    return (value, s) if return_map else value


def despeckling_gain(reference: np.ndarray, noisy: np.ndarray, filtered: np.ndarray) -> float:
    """DG = 10 log10(MSE(noisy) / MSE(filtered)) in dB [DiMartino14]. 0 = no gain."""
    return float(10.0 * np.log10(mse(reference, noisy) / (mse(reference, filtered) + EPS)))


def pratt_fom(reference_edges: np.ndarray, detected_edges: np.ndarray, alpha: float = 1.0 / 9.0) -> float:
    """Pratt's figure of merit between two boolean edge maps (1 = perfect match).

    FOM = 1 / max(N_ref, N_det) * sum over detected edges of 1 / (1 + alpha d^2),
    with d the distance to the nearest reference edge pixel.
    """
    ref = np.asarray(reference_edges, dtype=bool)
    det = np.asarray(detected_edges, dtype=bool)
    n_ref, n_det = int(ref.sum()), int(det.sum())
    if n_ref == 0 and n_det == 0:
        return 1.0
    if n_ref == 0 or n_det == 0:
        return 0.0
    distance = ndimage.distance_transform_edt(~ref)
    return float(np.sum(1.0 / (1.0 + alpha * distance[det] ** 2)) / max(n_ref, n_det))


def edge_map(
    image: np.ndarray,
    sigma: float = 2.0,
    low: float | None = None,
    high: float | None = None,
    use_quantiles: bool = False,
) -> np.ndarray:
    """Canny edge map (needs scikit-image). Apply it to log-intensity for SAR images.

    With `use_quantiles=True`, `low` / `high` are quantiles of the gradient magnitude
    (e.g. 0.8 / 0.9), which gives comparable edge densities across images.
    """
    from skimage.feature import canny

    return canny(np.asarray(image, dtype=np.float64), sigma=sigma, low_threshold=low, high_threshold=high,
                 use_quantiles=use_quantiles)
