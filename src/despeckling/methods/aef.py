from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")  # set JAX_PLATFORM_NAME=gpu to use the GPU

import numpy as np
import jax.numpy as jnp

from despeckling.methods.base import BaseFilter
from despeckling.ops.nlm import despeckle


class AEF(BaseFilter):
    """Non-local mean of the SAR image guided by AlphaEarth Foundations embeddings
    (Dellaiera & Mouthaan, IGARSS 2026): eq. (11) with the 64-D embedding as descriptor."""

    name = "aef"

    def filter(
        self,
        sar: np.ndarray,
        embeddings: np.ndarray,
        sigma_distance: float = 0.1,
        radius_despeckling: int = 30,
        n_blocks: int = 10,
        pilot: np.ndarray | None = None,
        sigma_pilot: float | None = None,
    ) -> np.ndarray:
        """`sar` and the optional SAR `pilot` must be in the same domain (see
        `despeckling.ops.nlm.despeckle`). Returns an array of the shape of `sar`."""
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if not isinstance(embeddings, np.ndarray):
            raise TypeError(f"`embeddings` must be a numpy array, got {type(embeddings)}.")

        if sigma_distance <= 0:
            raise ValueError(f"`sigma_distance` must be positive, got {sigma_distance}.")

        if radius_despeckling <= 0:
            raise ValueError(f"`radius_despeckling` must be positive, got {radius_despeckling}.")

        if n_blocks <= 0:
            raise ValueError(f"`n_blocks` must be positive, got {n_blocks}.")

        if sar.shape[:2] != embeddings.shape[:2]:
            raise ValueError(
                f"SAR and embeddings must have the same spatial size. "
                f"Got SAR {sar.shape} and embeddings {embeddings.shape}."
            )

        squeeze = sar.ndim == 2
        input_sar = jnp.asarray(sar[..., None] if squeeze else sar, dtype=jnp.float32)
        input_embeddings = jnp.asarray(embeddings, dtype=jnp.float32)

        filtered = despeckle(
            sar=input_sar,
            descriptor=input_embeddings,
            sigma_distance=sigma_distance,
            radius_despeckling=radius_despeckling,
            n_blocks=n_blocks,
            pilot=None if pilot is None else jnp.asarray(pilot, dtype=jnp.float32).reshape(input_sar.shape),
            sigma_pilot=sigma_pilot,
        )
        filtered = np.asarray(filtered)
        return filtered[..., 0] if squeeze else filtered

    def filter_amplitude(
        self,
        amplitude: np.ndarray,
        embeddings: np.ndarray,
        looks: float = 1,
        debias: bool = True,
        sar_reference: np.ndarray | None = None,
        sigma_pilot: float | None = None,
        **params,
    ) -> np.ndarray:
        """Despeckle *linear* amplitude: `log_normalize` -> `filter` -> linear amplitude.

        Same conventions as `TBOG.filter_amplitude`: `debias` removes the log-domain bias
        of L-look speckle; `sar_reference` + `sigma_pilot` (natural-log amplitude units)
        add a SAR similarity term computed on a SAR-only despeckled image.
        """
        from despeckling.transforms import inverse_log_normalize, log_normalize

        amplitude2d = np.squeeze(np.asarray(amplitude, dtype=np.float64))
        x, norm = log_normalize(amplitude2d)
        scale = norm["max"] - norm["min"]
        if sigma_pilot is not None:
            if sar_reference is None:
                raise ValueError("`sigma_pilot` needs `sar_reference`.")
            reference = np.abs(np.squeeze(np.asarray(sar_reference, dtype=np.float64)))
            params = {**params, "pilot": (20.0 * np.log1p(reference) - norm["min"]) / scale,
                      "sigma_pilot": 20.0 * sigma_pilot / scale}
        out = self.filter(x, np.asarray(embeddings), **params)
        out = inverse_log_normalize(out, norm, looks=looks if debias else None)
        return out[..., None] if np.ndim(amplitude) == 3 else out