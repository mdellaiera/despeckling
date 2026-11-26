"""Optical-driven nonlocal SAR despeckling (GBF).

Reference
---------
L. Verdoliva, R. Gaetano, G. Ruello, G. Poggi,
"Optical-Driven Nonlocal SAR Despeckling", IEEE GRSL, vol. 12, no. 2,
pp. 314-318, Feb. 2015 (extended version of the IGARSS 2014 paper
"SAR despeckling guided by an optical image").

Pipeline (Fig. 2 of the paper)
------------------------------
    u(t) = f(t) * u_O(t) + (1 - f(t)) * u_S(t)                          (4)

* u_O: optical-guided bilateral filter on the SAR amplitude, eq. (1) with
  the weights of eq. (3)
      w(s,t) = C exp{ -lambda_S   ||t - s||^2
                      -lambda_RO  ||o(t) - o(s)||^2
                      -lambda_RS  log2[ v(t)/v(s) + v(s)/v(t) ] }
  over a 31x31 window. The paper prints a minus sign inside the log, which
  makes the argument zero or negative; the distance it cites (PPB, ref. [11])
  has a plus sign, which is used here.
* u_S: SAR-BM3D on the SAR amplitude.
* f:   sigmoid of the ENL of the *intensity*, averaged over N x N windows
       with N = 7, 9, ..., 61, eq. (5).

Input convention
----------------
The SAR image must be single-look and on a *linear* scale (amplitude, or
complex SLC). The ENL classifier and its parameters (gamma, a0) assume
fully developed speckle (ENL ~ 1 on intensity in homogeneous areas): on
log-scaled / normalised data f(t) saturates to 1 and the output collapses
to the optical-guided filter.

lambda_RO is not scale-invariant: it depends on the range of the optical
data, which the paper does not state.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.ndimage import uniform_filter

from despeckling.methods.base import BaseFilter

EPS = 1e-10


def guided_bilateral_filter(
    v: np.ndarray,
    o: np.ndarray,
    lambda_S: float,
    lambda_RO: float,
    lambda_RS: float,
    radius: int,
) -> np.ndarray:
    """Optical-guided bilateral filter, eqs. (1) and (3).

    Parameters
    ----------
    v:
        SAR amplitude, shape (H, W), linear scale, strictly positive.
    o:
        Optical guide, shape (H, W, C). All bands are used (vector norm).
    radius:
        Half-size of the filtering window Omega (15 -> 31x31).
    """
    H, W = v.shape
    v = np.maximum(v.astype(np.float64), EPS)
    o = o.astype(np.float64)

    v_pad = np.pad(v, radius, mode="reflect")
    o_pad = np.pad(o, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")

    num = np.zeros((H, W))
    den = np.zeros((H, W))

    # Loop over the (2r+1)^2 offsets of the window; each step is a full-image
    # vectorised operation, so memory stays O(H * W).
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            v_s = v_pad[radius + dy: radius + dy + H, radius + dx: radius + dx + W]
            o_s = o_pad[radius + dy: radius + dy + H, radius + dx: radius + dx + W]

            d_spatial = dy * dy + dx * dx
            d_optical = np.sum((o - o_s) ** 2, axis=-1)
            d_sar = np.log2(v / v_s + v_s / v)

            w = np.exp(
                -lambda_S * d_spatial
                - lambda_RO * d_optical
                - lambda_RS * d_sar
            )
            num += w * v_s
            den += w

    return num / den


def mean_enl(intensity: np.ndarray, window_sizes: Sequence[int]) -> np.ndarray:
    """Average over window sizes of the local ENL = mean^2 / var of the intensity."""
    enl_maps = []
    for n in window_sizes:
        mean = uniform_filter(intensity, size=n, mode="mirror")
        mean_sq = uniform_filter(intensity ** 2, size=n, mode="mirror")
        var = np.maximum(mean_sq - mean ** 2, 0.0)
        enl_maps.append(mean ** 2 / (var + EPS))
    return np.mean(enl_maps, axis=0)


def soft_classification(a: np.ndarray, gamma: float, a0: float) -> np.ndarray:
    """Sigmoid of eq. (5): f -> 1 in homogeneous areas, f -> 0 in man-made areas."""
    return 1.0 / (1.0 + np.exp(-gamma * (a - a0)))


class GBF(BaseFilter):
    """Optical-driven nonlocal SAR despeckling (Verdoliva et al., GRSL 2015).

    After `filter`, the intermediate results are available as attributes:
    `uO` (optical-guided), `uS` (SAR-BM3D), `at` (mean ENL map) and
    `ft` (soft classification map).
    """

    name = "gbf"

    def __init__(self, matlab_script_path: str | Path | None = None):
        self.matlab_script_path = matlab_script_path
        self.uO = None
        self.uS = None
        self.at = None
        self.ft = None

    def filter(
        self,
        sar: np.ndarray,
        eo: np.ndarray,
        matlab_script_path: str | Path | None = None,
        L: int = 1,
        lambda_S: float = 0.005,
        lambda_RO: float = 0.02,
        lambda_RS: float = 0.1,
        window_radius: int = 15,
        N: Sequence[int] | None = None,
        gamma: float = 7.0,
        a0: float = 0.64,
    ) -> np.ndarray:
        """Despeckle `sar` using the co-registered optical image `eo`.

        Parameters
        ----------
        sar:
            Single-look SAR image on a linear scale, (H, W) or (H, W, 1),
            real amplitude or complex.
        eo:
            Optical guide, (H, W) or (H, W, C).
        matlab_script_path:
            Path to SARBM3D_v10.m (can also be given to the constructor).
        L:
            Number of looks passed to SAR-BM3D.
        lambda_S, lambda_RO, lambda_RS:
            Weights of eq. (3). Paper values: 0.005, 0.02, 0.1.
        window_radius:
            Half-size of the filtering window (paper: 31x31 -> 15).
        N:
            ENL window sizes (paper: 7, 9, ..., 61).
        gamma, a0:
            Sigmoid parameters of eq. (5) (paper: 7, 0.64).

        Returns
        -------
        np.ndarray
            Despeckled amplitude with the input's shape. If the input is
            complex, the original phase is restored.
        """
        if N is None:
            N = list(range(7, 63, 2))

        script = matlab_script_path or self.matlab_script_path
        if script is None:
            raise ValueError("`matlab_script_path` to SARBM3D_v10.m is required.")

        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")
        if not isinstance(eo, np.ndarray):
            raise TypeError(f"`eo` must be a numpy array, got {type(eo)}.")
        if L <= 0:
            raise ValueError(f"`L` must be positive, got {L}.")
        if window_radius < 1:
            raise ValueError(f"`window_radius` must be >= 1, got {window_radius}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)
        if sar.ndim != 2:
            raise ValueError(f"GBF expects SAR to be 2D after squeezing, got {sar.shape}.")

        if eo.ndim == 2:
            eo = eo[..., None]
        if eo.ndim != 3:
            raise ValueError(f"GBF expects EO to be 2D or 3D, got {eo.shape}.")
        if sar.shape != eo.shape[:2]:
            raise ValueError(
                f"SAR and EO spatial dimensions must match. "
                f"Got SAR {sar.shape} and EO {eo.shape}."
            )

        is_complex = np.iscomplexobj(sar)
        phase = np.angle(sar) if is_complex else None
        amplitude = np.abs(sar).astype(np.float64)

        # Optical-guided despeckling, eqs. (1) and (3).
        self.uO = guided_bilateral_filter(
            amplitude, eo,
            lambda_S=lambda_S,
            lambda_RO=lambda_RO,
            lambda_RS=lambda_RS,
            radius=window_radius,
        )

        # SAR-domain despeckling (imported here: needs the MATLAB engine).
        from despeckling.methods.sarbm3d import SARBM3D

        self.uS = np.abs(np.squeeze(SARBM3D(matlab_script_path=script).filter(amplitude, L=L)))

        # Soft classification on the ENL of the intensity, eq. (5).
        self.at = mean_enl(amplitude ** 2, N)
        self.ft = soft_classification(self.at, gamma, a0)

        # Combination, eq. (4).
        output = self.ft * self.uO + (1.0 - self.ft) * self.uS

        if is_complex:
            output = output * np.exp(1j * phase)

        if len(original_shape) == 3:
            output = output[..., np.newaxis]

        return output
