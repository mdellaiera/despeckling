from __future__ import annotations

import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
import jax.numpy as jnp

from despeckling.methods.base import BaseFilter
from despeckling.ops.nlm import despeckle


class AEF(BaseFilter):
    """Wrapper around the AEF despeckling method."""

    name = "aef"

    def filter(
        self,
        sar: np.ndarray,
        embeddings: np.ndarray,
        sigma_distance: float = 0.1,
        radius_despeckling: int = 30,
        n_blocks: int = 10,
    ) -> np.ndarray:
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

        input_sar = jnp.asarray(sar, dtype=jnp.float32)
        input_embeddings = jnp.asarray(embeddings, dtype=jnp.float32)

        filtered = despeckle(
            sar=input_sar,
            descriptor=input_embeddings,
            sigma_distance=sigma_distance,
            radius_despeckling=radius_despeckling,
            n_blocks=n_blocks,
        )

        return np.asarray(filtered)