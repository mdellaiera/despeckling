from __future__ import annotations

import jax
import jax.numpy as jnp
from typing import List
import logging
import numpy as np
from despeckling.ops.texture import compute_texture_descriptor, rgb2lab
from despeckling.ops.mubf import MUBF
from despeckling.ops.nlm import despeckle
import time


class TBOG:
    """Despeckling of SAR images using texture descriptors."""

    def __init__(self):
        self.error = None
    
    def _check_inputs(self, sar: jnp.ndarray, eo: jnp.ndarray):
        """
        Check the validity of input tensors sar and eo.
        
        Parameters:
        sar : jnp.ndarray
            Input SAR image of shape (H, W, 1), pre-processed (e.g. log + min-max normalisation).
        eo : jnp.ndarray
            Input optical image of shape (H, W, 3) (RGB in [0, 1]) or (H, W, 1).
        """
        assert sar.ndim == 3 and sar.shape[-1] == 1, "SAR image should be (H, W, 1)"
        assert eo.ndim == 3 and eo.shape[-1] in [1, 3], "Optical image should be (H, W, 1) or (H, W, 3)"

    def filter(
        self,
        sar: jnp.ndarray,
        eo: jnp.ndarray,
        radius_descriptor: int,
        sigma_spatial: float,
        sigma_guides: List[float],  # [eo, sar]
        gamma_guides: List[float],  # [eo, sar]
        alpha: float,
        n_iterations: int,
        n_blocks_mubf: int,
        sigma_distance: float,
        radius_despeckling: int,
        n_blocks_despeckling: int,
        pilot: jnp.ndarray | None = None,
        sigma_pilot: float | None = None,
        standardize_features: bool = False,
        descriptor: jnp.ndarray | None = None) -> jnp.ndarray:
        """
        Run the despeckling process.

        `standardize_features` divides each texture feature by its standard deviation
        (paper, Sec. III-A; off by default to reproduce the published results).
        `descriptor`: a filtered descriptor from a previous call (`self.descriptor`) with
        the same image and descriptor / MUBF parameters; the descriptor and MUBF stages
        are then skipped (used for parameter searches).

        `pilot` / `sigma_pilot` (optional) add a SAR similarity term to the final
        non-local mean, eq. (11): see `despeckling.ops.nlm.despeckle`. `pilot` must be in
        the same domain as `sar`. The filtered descriptor is kept in `self.descriptor`.

        Returns
        jnp.ndarray
            Filtered SAR image.
        """
        time_start_tbog = time.time()

        input_sar = jnp.array(sar, dtype=jnp.float32)
        if input_sar.ndim == 2:
            input_sar = input_sar[..., None]  # (H, W) -> (H, W, 1)
        input_eo = jnp.array(eo, dtype=jnp.float32)
        self._check_inputs(input_sar, input_eo)

        if descriptor is not None:
            return self._despeckle(input_sar, jnp.asarray(descriptor), sigma_distance, radius_despeckling,
                                   n_blocks_despeckling, pilot, sigma_pilot)

        # Texture descriptor on the Lab-CIE image (paper, Sec. III-A); EO RGB expected in [0, 1].
        descriptor_input = rgb2lab(np.asarray(eo)).astype(np.float32) if input_eo.shape[-1] == 3 else input_eo

        logging.info("Computing texture descriptor...")
        time_start_descriptor = time.time()
        descriptor = compute_texture_descriptor(img=jnp.asarray(descriptor_input), radius=radius_descriptor,
                                                standardize_features=standardize_features)
        if jnp.isnan(descriptor).any():
            logging.info("Warning: NaN values found in texture descriptor. Replacing with zeros.")
            descriptor = jnp.nan_to_num(descriptor, nan=0.0)
        time_end_descriptor = time.time()
        logging.info(f"Texture descriptor computed in {time_end_descriptor - time_start_descriptor:.2f} seconds.")

        logging.info("Filtering texture descriptor with MUBF...")
        mubf = MUBF()
        time_start_mubf = time.time()
        descriptor_filtered, error = mubf.filter(
            target=descriptor, 
            guides=[input_eo.mean(axis=-1)[..., None], input_sar], 
            sigma_spatial=sigma_spatial, 
            sigma_guides=sigma_guides, 
            gamma_guides=gamma_guides,
            alpha=alpha, 
            n_iterations=n_iterations, 
            n_blocks=n_blocks_mubf
        )
        time_end_mubf = time.time()
        logging.info(f"Texture descriptor filtering completed in {time_end_mubf - time_start_mubf:.2f} seconds.")
        self.error = error
        self.descriptor = descriptor_filtered
        
        sar_filtered = self._despeckle(input_sar, descriptor_filtered, sigma_distance, radius_despeckling,
                                       n_blocks_despeckling, pilot, sigma_pilot)

        time_end_tbog = time.time()
        logging.info(f"Total despeckling process completed in {time_end_tbog - time_start_tbog:.2f} seconds.")

        return sar_filtered

    def _despeckle(self, input_sar, descriptor, sigma_distance, radius_despeckling, n_blocks, pilot, sigma_pilot):
        """Final non-local mean, eq. (11), with the optional SAR term."""
        logging.info("Despeckling SAR image...")
        time_start = time.time()
        sar_filtered = despeckle(
            sar=input_sar,
            descriptor=descriptor,
            sigma_distance=sigma_distance,
            radius_despeckling=radius_despeckling,
            n_blocks=n_blocks,
            pilot=None if pilot is None else jnp.asarray(pilot, dtype=jnp.float32).reshape(input_sar.shape),
            sigma_pilot=sigma_pilot,
        )
        logging.info(f"Despeckling completed in {time.time() - time_start:.2f} seconds.")
        return sar_filtered

    def filter_amplitude(
        self,
        amplitude,
        eo,
        looks: float = 1,
        debias: bool = True,
        sar_reference=None,
        sigma_pilot: float | None = None,
        fallback: bool = False,
        enl_windows=tuple(range(7, 63, 2)),
        gamma: float = 7.0,
        a0: float = 0.64,
        **params,
    ) -> np.ndarray:
        """Despeckle a *linear* amplitude image end to end.

        Pipeline: `log_normalize` (20 ln(1 + A), min-max to [0, 1]) -> `filter` ->
        back to linear amplitude.

        Parameters
        ----------
        amplitude:
            Linear SAR amplitude, shape (H, W) or (H, W, 1).
        eo:
            Optical RGB image in [0, 1], shape (H, W, 3).
        looks:
            Number of looks of `amplitude`.
        debias:
            TBOG averages in the log domain, which estimates the geometric mean of the
            speckle (biased low by exp((digamma(L) - ln L) / 2) = 0.749 in amplitude for
            L = 1). Remove this known bias so the output estimates sqrt(R).
        sar_reference:
            Optional SAR-only despeckled amplitude (e.g. FANS or SAR-BM3D output), same
            shape. Used by the two options below.
        sigma_pilot:
            If given (with `sar_reference`), adds a SAR term to the final non-local mean:
            pixels are averaged only if their log-amplitude in `sar_reference` differs by
            about `sigma_pilot` or less (natural-log units; 0.35 ~ 3 dB).
        fallback:
            If True (with `sar_reference`), combine as f * TBOG + (1 - f) * sar_reference
            with the ENL soft classification f of Verdoliva et al. (2015), eq. (5):
            TBOG in homogeneous areas, the SAR-only filter in man-made areas.
        enl_windows, gamma, a0:
            Parameters of the soft classification (paper values).
        **params:
            Parameters of `filter`.
        """
        from despeckling.ops.soft_classification import homogeneity_map
        from despeckling.transforms import inverse_log_normalize, log_normalize

        amplitude2d = np.squeeze(np.asarray(amplitude, dtype=np.float64))
        x, norm = log_normalize(amplitude2d)
        scale = norm["max"] - norm["min"]

        pilot = None
        if sigma_pilot is not None:
            if sar_reference is None:
                raise ValueError("`sigma_pilot` needs `sar_reference`.")
            reference = np.squeeze(np.asarray(sar_reference, dtype=np.float64))
            pilot = (20.0 * np.log1p(np.abs(reference)) - norm["min"]) / scale
            params = {**params, "pilot": pilot, "sigma_pilot": 20.0 * sigma_pilot / scale}

        out = np.asarray(self.filter(sar=x, eo=eo, **params)).squeeze(-1)
        out = inverse_log_normalize(out, norm, looks=looks if debias else None)
        self.u_tbog = out

        if fallback:
            if sar_reference is None:
                raise ValueError("`fallback=True` needs `sar_reference`.")
            self.f = homogeneity_map(amplitude2d ** 2, enl_windows, gamma, a0)
            out = self.f * out + (1.0 - self.f) * np.abs(np.squeeze(np.asarray(sar_reference)))

        return out[..., None] if np.ndim(amplitude) == 3 else out
