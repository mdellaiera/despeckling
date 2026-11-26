"""Conversions between SAR representations.

Conventions used across the package
-----------------------------------
* complex  : single-look complex (SLC) data.
* amplitude: |z|, linear scale.
* intensity: |z|^2, linear scale. Metrics are computed on intensity unless stated.
* dB       : 20 log10(amplitude) (= 10 log10(intensity)).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-10

# Clipping range of the dB representation used for display and some notebooks.
CLIP_DB_MIN = -25.0
CLIP_DB_MAX = 20.0


# --- complex <-> amplitude / phase --------------------------------------------------

def c2ap(sar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complex SAR image -> (linear amplitude, phase)."""
    return np.abs(sar), np.angle(sar)


def ap2c(amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """(linear amplitude, phase) -> complex SAR image."""
    return amplitude * np.exp(1j * phase)


def amplitude_to_intensity(amplitude: np.ndarray) -> np.ndarray:
    return np.abs(amplitude) ** 2


def intensity_to_amplitude(intensity: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(intensity, 0.0))


# --- decibels ------------------------------------------------------------------------

def amplitude_to_db(
    amplitude: np.ndarray,
    clip: tuple[float, float] | None = (CLIP_DB_MIN, CLIP_DB_MAX),
) -> np.ndarray:
    """Linear (or complex) amplitude -> dB, optionally clipped."""
    db = 20.0 * np.log10(np.abs(amplitude) + EPS)
    if clip is not None:
        db = np.clip(db, *clip)
    return db


def db_to_amplitude(db: np.ndarray) -> np.ndarray:
    return 10.0 ** (np.asarray(db) / 20.0)


# --- log1p + min-max normalisation (pre-processing used for TBOG in IGARSS 2026) -----

def log_normalize(amplitude: np.ndarray) -> tuple[np.ndarray, dict]:
    """x = 20 log1p(|a|), then min-max scaled to [0, 1].

    Returns the normalised image and the parameters needed by `inverse_log_normalize`.
    """
    x = 20.0 * np.log1p(np.abs(amplitude))
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo + EPS), {"min": lo, "max": hi}


def log_amplitude_bias(looks: float) -> float:
    """E[ln A] - ln sqrt(R) for L-look speckle: (digamma(L) - ln L) / 2 (= -0.2886 for L = 1)."""
    from scipy.special import digamma

    return float((digamma(looks) - np.log(looks)) / 2.0)


def inverse_log_normalize(x: np.ndarray, params: dict, looks: float | None = None) -> np.ndarray:
    """Inverse of `log_normalize`: back to linear amplitude.

    If `looks` is given, `x` is assumed to be an average over speckle samples in the
    log domain (e.g. the output of a filter applied to `log_normalize(amplitude)`).
    Such an average estimates E[ln A], which is biased by `log_amplitude_bias(looks)`
    (the geometric mean is darker than the true amplitude); the bias is removed so that
    the result estimates the underlying amplitude sqrt(R). The correction is exact for
    ln A and approximate for ln(1 + A) when A is not much larger than 1.
    """
    lo, hi = params["min"], params["max"]
    raw = np.asarray(x) * (hi - lo) + lo          # = 20 ln(1 + A)
    if looks is not None:
        raw = raw - 20.0 * log_amplitude_bias(looks)
    return np.expm1(raw / 20.0)


# --- generic -------------------------------------------------------------------------

def normalize(image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Min-max scale to [0, 1]."""
    lo, hi = float(np.min(image)), float(np.max(image))
    return (image - lo) / (hi - lo + EPS), {"min": lo, "max": hi}


def standardize(image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Zero mean, unit variance."""
    mean, std = float(np.mean(image)), float(np.std(image))
    return (image - mean) / (std + EPS), {"mean": mean, "std": std}


def rgb2gray(rgb: np.ndarray) -> np.ndarray:
    """Average of the first three channels."""
    return np.asarray(rgb)[..., :3].mean(axis=-1)
