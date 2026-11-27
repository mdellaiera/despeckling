"""TBOG-PW: patch-wise texture-based optical-guided despeckling.

Variant of TBOG (Dellaiera & Mouthaan, IGARSS 2026) whose final non-local mean also
compares SAR *patches*, as in GNLM (Vitale et al., 2019):

    w(p, q) = exp(-||S(p) - S(q)||^2 / (2 sigma_d^2)) * exp(-D_ppb(p, q) / h)

* S: texture descriptor of the optical image (Lab-CIE features, Gaussian-weighted mean
  and Cholesky factor of the covariance), optionally refined by the MUBF of TBOG.
* D_ppb: speckle-aware distance between the noisy SAR patches around p and q (PPB,
  Deledalle et al., 2009), so no pre-filtered SAR image (and no MATLAB) is needed.
* Estimator: weighted mean of the intensity (maximum likelihood for speckle, no bias),
  or of the log-amplitude with the log bias removed.

See `despeckling.ops.patch_nlm` for the weights and the implementation.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from despeckling.methods.base import BaseFilter


class TBOGPW(BaseFilter):
    """Patch-wise TBOG. After `filter`, `self.descriptor` holds the descriptor used."""

    name = "tbog_pw"

    def __init__(self):
        self.descriptor = None

    def compute_descriptor(
        self,
        eo: np.ndarray,
        radius_descriptor: int = 7,
        standardize_features: bool = False,
        mubf: dict | None = None,
        sar_guide: np.ndarray | None = None,
    ) -> np.ndarray:
        """Texture descriptor of the optical image, optionally refined with the MUBF of TBOG.

        `mubf`: None (no refinement, the best setting found on Sentinel-1) or a dict of
        MUBF parameters (sigma_spatial, sigma_guides, gamma_guides, alpha, n_iterations,
        n_blocks); `sar_guide` is then the SAR image used as second guide, in [0, 1].
        """
        import jax.numpy as jnp

        from despeckling.ops.texture import compute_texture_descriptor, rgb2lab

        eo = np.asarray(eo, dtype=np.float32)
        lab = rgb2lab(eo).astype(np.float32) if eo.shape[-1] == 3 else eo
        descriptor = compute_texture_descriptor(img=jnp.asarray(lab), radius=radius_descriptor,
                                                standardize_features=standardize_features)
        descriptor = jnp.nan_to_num(descriptor, nan=0.0)
        if mubf:
            from despeckling.ops.mubf import MUBF

            if sar_guide is None:
                raise ValueError("MUBF refinement needs `sar_guide`.")
            guides = [jnp.asarray(eo.mean(-1))[..., None], jnp.asarray(sar_guide, dtype=jnp.float32)[..., None]]
            descriptor, _ = MUBF().filter(target=descriptor, guides=guides, **mubf)
        return np.asarray(descriptor)

    def filter(
        self,
        sar: np.ndarray,
        eo: np.ndarray,
        looks: float = 1,
        radius_descriptor: int = 7,
        standardize_features: bool = False,
        mubf: dict | None = None,
        sigma_distance: float = 3.0,
        h: float | None = None,
        radius_search: int = 50,
        patch_radius: int = 2,
        estimator: str = "intensity",
        descriptor: np.ndarray | None = None,
        h_relative: float = 0.566,
        self_weight: str = "max",
    ) -> np.ndarray:
        """Despeckle linear SAR amplitude (or complex data, the phase is restored).

        Defaults are the values tuned on Sentinel-1 (experiments/tuning/tune_tbog_pw.py).

        Parameters
        ----------
        sar:            linear amplitude or complex image, (H, W) or (H, W, 1).
        eo:             optical RGB image in [0, 1], (H, W, 3).
        looks:          number of looks (bias correction of the log estimator).
        sigma_distance: width of the descriptor term (inf disables it).
        h:              width of the SAR patch term, on the mean per-pixel PPB distance
                        (inf disables it). If None, `h_relative` is used.
        radius_search:  half-size of the search window.
        patch_radius:   half-size of the SAR patches.
        estimator:      "intensity" (weighted mean of |z|^2) or "log" (weighted mean of
                        ln |z|, bias removed).
        self_weight:    "max" (largest neighbour weight) or "one" (see ops.patch_nlm).
        descriptor:     precomputed descriptor (`self.descriptor` of a previous call with
                        the same optical image), to skip its computation.
        h_relative:     used when `h` is None: h = h_relative x the expected PPB distance
                        between pure-speckle pixels at `looks` looks
                        (`ops.patch_nlm.expected_ppb_distance`), so that one value works
                        across numbers of looks (0.566 -> 0.035 at L = 4.3, 0.174 at L = 1).

        Returns
        -------
        Despeckled amplitude with the shape of `sar` (complex if `sar` is complex).
        """
        from despeckling.ops.patch_nlm import expected_ppb_distance, patchwise_nlm
        from despeckling.transforms import log_amplitude_bias

        if h is None:
            h = h_relative * expected_ppb_distance(looks)
        self.h = h
        if estimator not in ("intensity", "log"):
            raise ValueError(f"`estimator` must be 'intensity' or 'log', got {estimator!r}.")
        original_shape = np.shape(sar)
        sar = np.squeeze(np.asarray(sar))
        if sar.ndim != 2:
            raise ValueError(f"TBOG-PW expects a 2D SAR image after squeezing, got {sar.shape}.")
        phase = np.angle(sar) if np.iscomplexobj(sar) else None
        amplitude = np.abs(sar).astype(np.float64)

        t0 = time.time()
        if descriptor is None:
            sar_guide = None
            if mubf:
                from despeckling.transforms import log_normalize
                sar_guide, _ = log_normalize(amplitude)
            descriptor = self.compute_descriptor(eo, radius_descriptor, standardize_features, mubf, sar_guide)
        self.descriptor = descriptor
        logging.info(f"TBOG-PW descriptor: {time.time() - t0:.1f} s")

        if estimator == "intensity":
            values = amplitude ** 2
        else:
            values = np.log(np.maximum(amplitude, 1e-12))
        out = patchwise_nlm(values, descriptor, amplitude, sigma_distance=sigma_distance, h=h,
                            radius=radius_search, patch_radius=patch_radius, self_weight=self_weight)
        if estimator == "intensity":
            out = np.sqrt(np.maximum(out, 0.0))
        else:
            out = np.exp(out - log_amplitude_bias(looks))
        logging.info(f"TBOG-PW total: {time.time() - t0:.1f} s")

        if phase is not None:
            out = out * np.exp(1j * phase)
        return out.reshape(original_shape) if len(original_shape) == 3 else out
