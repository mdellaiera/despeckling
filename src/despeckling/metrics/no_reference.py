"""Metrics that need no clean reference (usable on real SAR images).

Unless stated otherwise, images are **linear intensity** (|z|^2). Convert amplitude
with `despeckling.transforms.amplitude_to_intensity` first, so that every method is
scored in the same domain.

References
----------
[Argenti13]  F. Argenti et al., "A tutorial on speckle reduction in SAR images",
             IEEE GRSM, 2013.
[Gomez17]    L. Gomez, R. Ospina, A. C. Frery, "Unassisted quantitative evaluation of
             despeckling filters", Remote Sensing, 9(4):389, 2017.
[Sattar97]   F. Sattar et al., "Image enhancement based on a nonlinear multiscale
             method", IEEE TIP, 1997 (edge preservation index).
[Shamsoddini10] A. Shamsoddini, J. C. Trinder, "Image texture preservation in speckle
             noise suppression", ISPRS, 2010 (SSI, SMPI, ESI).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage

Region = tuple[slice, slice]
EPS = 1e-12


def _crop(x: np.ndarray, region: Region | None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x if region is None else x[region]


# --- speckle suppression ----------------------------------------------------------

def enl(intensity: np.ndarray, region: Region | None = None) -> float:
    """Equivalent number of looks, mean^2 / variance, on a homogeneous region.

    For fully developed L-look speckle on a constant reflectivity, ENL = L.
    """
    x = _crop(intensity, region)
    return float(x.mean() ** 2 / (x.var() + EPS))


def coefficient_of_variation(x: np.ndarray, region: Region | None = None) -> float:
    """std / mean. On L-look intensity speckle, CV = 1 / sqrt(L)."""
    x = _crop(x, region)
    return float(x.std() / (x.mean() + EPS))


def local_enl_map(intensity: np.ndarray, window: int) -> np.ndarray:
    """ENL computed in a sliding `window` x `window` box."""
    x = np.asarray(intensity, dtype=np.float64)
    mean = ndimage.uniform_filter(x, window, mode="mirror")
    var = np.maximum(ndimage.uniform_filter(x * x, window, mode="mirror") - mean**2, 0.0)
    return mean**2 / (var + EPS)


def mean_preservation(noisy: np.ndarray, filtered: np.ndarray, region: Region | None = None) -> float:
    """mean(filtered) / mean(noisy). Ideal: 1 (no radiometric bias)."""
    return float(_crop(filtered, region).mean() / (_crop(noisy, region).mean() + EPS))


def ssi(noisy: np.ndarray, filtered: np.ndarray, region: Region | None = None) -> float:
    """Speckle suppression index = CV(filtered) / CV(noisy) [Shamsoddini10].

    1 for no filtering, 0 for a constant output. Lower is smoother.
    """
    return coefficient_of_variation(filtered, region) / (coefficient_of_variation(noisy, region) + EPS)


def smpi(noisy: np.ndarray, filtered: np.ndarray, region: Region | None = None) -> float:
    """Speckle suppression and mean preservation index [Shamsoddini10].

    SMPI = (1 + |mean(noisy) - mean(filtered)|) * std(filtered) / std(noisy).
    Lower is better. Note: the mean difference is in absolute units, so the index
    depends on the image scale; compare methods on the same input only.
    """
    o, f = _crop(noisy, region), _crop(filtered, region)
    q = 1.0 + abs(o.mean() - f.mean())
    return float(q * f.std() / (o.std() + EPS))


# --- ratio image [Argenti13], [Gomez17] ---------------------------------------------

def ratio_image(noisy: np.ndarray, filtered: np.ndarray) -> np.ndarray:
    """noisy / filtered. For an ideal filter it is pure speckle (mean 1, ENL = L)."""
    return np.asarray(noisy, dtype=np.float64) / (np.asarray(filtered, dtype=np.float64) + EPS)


def ratio_statistics(noisy: np.ndarray, filtered: np.ndarray, region: Region | None = None) -> dict:
    """Mean (MoR), variance (VoR) and ENL of the ratio image.

    Ideal on L-look intensity: MoR = 1, VoR = 1/L, ENL = L.
    """
    r = _crop(ratio_image(noisy, filtered), region)
    return {"mean": float(r.mean()), "var": float(r.var()), "enl": enl(r)}


def glcm_homogeneity(image: np.ndarray, levels: int = 32, offsets: Sequence[tuple[int, int]] = ((0, 1), (1, 0), (1, 1), (1, -1))) -> float:
    """Haralick homogeneity sum p(i,j) / (1 + (i-j)^2) of the grey-level
    co-occurrence matrix, averaged over `offsets`.

    The image is quantised on `levels` levels between its 1st and 99th percentiles.
    """
    x = np.asarray(image, dtype=np.float64)
    lo, hi = np.percentile(x, [1, 99])
    q = np.clip(((x - lo) / (hi - lo + EPS) * levels).astype(int), 0, levels - 1)
    i, j = np.indices((levels, levels))
    weight = 1.0 / (1.0 + (i - j) ** 2)
    values = []
    H, W = q.shape
    for dy, dx in offsets:
        a = q[max(0, -dy): H - max(0, dy), max(0, -dx): W - max(0, dx)]
        b = q[max(0, dy): H + min(0, dy), max(0, dx): W + min(0, dx)]
        glcm = np.bincount((a * levels + b).ravel(), minlength=levels * levels).astype(np.float64)
        glcm = glcm.reshape(levels, levels)
        glcm = glcm + glcm.T                  # symmetric
        glcm /= glcm.sum()
        values.append(float((glcm * weight).sum()))
    return float(np.mean(values))


def find_homogeneous_blocks(intensity: np.ndarray, looks: float, block: int = 25, n: int = 10) -> list[Region]:
    """Non-overlapping blocks whose ENL is closest to `looks` (fully developed speckle).

    This is the automatic selection of "textureless" areas required by the M-index.
    """
    x = np.asarray(intensity, dtype=np.float64)
    H, W = x.shape
    candidates = []
    for r in range(0, H - block + 1, block):
        for c in range(0, W - block + 1, block):
            region = (slice(r, r + block), slice(c, c + block))
            candidates.append((abs(enl(x, region) - looks), region))
    candidates.sort(key=lambda t: t[0])
    return [region for _, region in candidates[:n]]


def m_index(
    noisy: np.ndarray,
    filtered: np.ndarray,
    looks: float,
    regions: Sequence[Region] | None = None,
    n_shuffles: int = 10,
    seed: int = 0,
) -> dict:
    """M-index of Gomez et al. (2017). Lower is better; 0 for an ideal filter.

    M = (r_ENL,mu + delta_h) / 2 with
      r_ENL,mu = mean over homogeneous areas of (|ENL_noisy - ENL_ratio| / ENL_noisy + |1 - mean_ratio|) / 2
      delta_h  = 100 * |h0 - mean(h_shuffled)| / h0, where h is the GLCM homogeneity of the
                 ratio image (h0) and of randomly permuted copies (structure-free).

    If `regions` is None, the homogeneous areas are selected automatically with
    `find_homogeneous_blocks`. Returns a dict with M and its two components.

    Caveat: delta_h is not monotonic in the amount of smoothing. Local averaging of
    the noisy image (e.g. a box filter) correlates neighbouring ratio pixels with the
    noise itself, which can raise or lower the GLCM homogeneity. Interpret M together
    with ENL, EPI and a visual check of the ratio image.
    """
    noisy = np.asarray(noisy, dtype=np.float64)
    ratio = ratio_image(noisy, filtered)
    if regions is None:
        regions = find_homogeneous_blocks(noisy, looks)

    r_terms = []
    for region in regions:
        enl_noisy = enl(noisy, region)
        r = ratio[region]
        r_enl = abs(enl_noisy - enl(r)) / (enl_noisy + EPS)
        r_mu = abs(1.0 - r.mean())
        r_terms.append((r_enl + r_mu) / 2.0)
    r_enl_mu = float(np.mean(r_terms))

    rng = np.random.default_rng(seed)
    h0 = glcm_homogeneity(ratio)
    h_shuffled = np.mean([
        glcm_homogeneity(rng.permutation(ratio.ravel()).reshape(ratio.shape)) for _ in range(n_shuffles)
    ])
    delta_h = 100.0 * abs(h0 - h_shuffled) / (h0 + EPS)

    return {"M": (r_enl_mu + delta_h) / 2.0, "r_enl_mu": r_enl_mu, "delta_h": float(delta_h)}


# --- edges and details ------------------------------------------------------------

def esi(original: np.ndarray, filtered: np.ndarray, direction: str = "horizontal") -> float:
    """Edge save index [Shamsoddini10]: sum |gradient(filtered)| / sum |gradient(original)|
    along rows ("horizontal") or columns ("vertical"). 1 = edges kept, 0 = flat output.
    """
    axis = {"horizontal": 1, "vertical": 0}[direction]
    o = np.abs(np.diff(np.asarray(original, dtype=np.float64), axis=axis)).sum()
    f = np.abs(np.diff(np.asarray(filtered, dtype=np.float64), axis=axis)).sum()
    return float(f / (o + EPS))


def epi(reference: np.ndarray, filtered: np.ndarray, region: Region | None = None) -> float:
    """Edge preservation index [Sattar97]: correlation between the Laplacians of the
    reference and of the filtered image. 1 = identical edges.

    Without a clean image, pass the noisy image as `reference` (as usually done on
    real data); the value is then only meaningful on strong edges (urban areas).
    """
    lr = ndimage.laplace(np.asarray(reference, dtype=np.float64), mode="reflect")
    lf = ndimage.laplace(np.asarray(filtered, dtype=np.float64), mode="reflect")
    a, b = _crop(lr, region), _crop(lf, region)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + EPS))


def target_to_clutter(image: np.ndarray, target: np.ndarray, clutter: np.ndarray) -> float:
    """10 log10(mean over target pixels / mean over clutter pixels), in dB.

    `target` and `clutter` are boolean masks. Compare the value before and after
    filtering to check that point/strong scatterers are preserved.
    """
    x = np.asarray(image, dtype=np.float64)
    return float(10.0 * np.log10(x[target].mean() / (x[clutter].mean() + EPS)))
