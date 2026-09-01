from __future__ import annotations

import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"

from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from methods.base import BaseFilter
from methods.sarbm3d import SARBM3D
from scripts.mubf import MUBF
from scripts.enl import ENLClassifier
from scripts.parallelisation import extract_patches


class BF(MUBF):
    """Bilateral filter used inside GBF."""

    def lmbda2sigma(self, lmbda: float) -> float:
        return float(jnp.sqrt(0.5 / lmbda))

    def lmbda2radius(self, lmbda: float) -> int:
        return int(jnp.ceil(3 * self.lmbda2sigma(lmbda)))

    def _update(
        self,
        target: jnp.ndarray,
        update: jnp.ndarray,
        alpha: float,
    ):
        error = float(jnp.linalg.norm(update - target))
        return update, error

    def _loop_over_blocks(
        self,
        start_index,
        end_index,
        target,
        update,
        guides,
        sigmas,
        gammas,
        gaussian_weights,
        kernel_size,
        euclidian_distance,
    ):
        radius = kernel_size // 2
        patches = extract_patches(target, kernel_size, start_index, end_index)

        w_S = gaussian_weights
        w_RO = self._compute_guide_weights(
            guides[0], sigmas[0], radius, start_index, end_index, True
        )
        w_RS = self._compute_guide_weights(
            guides[1], sigmas[1], radius, start_index, end_index, euclidian_distance
        )

        w = w_S * w_RO * w_RS
        w = w / (w.sum(axis=(-2, -1), keepdims=True) + 1e-10)

        update_block = (w * patches).sum(axis=(-3, -2))
        update = jax.lax.dynamic_update_slice(update, update_block, start_index + (0,))

        return update


class GBF(BaseFilter):
    """Guided Bilateral Filter baseline.

    This method combines optical-guided bilateral filtering with SAR-BM3D using
    a soft ENL-based classifier.
    """

    name = "gbf"

    def __init__(self):
        self.uO = None
        self.uS = None
        self.ft = None
        self.at = None

    def filter(
        self,
        sar: np.ndarray,
        eo: np.ndarray,
        matlab_script_path: str | Path,
        L: int = 1,
        lambda_S: float = 0.005,
        lambda_RO: float = 0.02,
        lambda_RS: float = 0.1,
        N: Sequence[int] | None = None,
        gamma: float = 7.0,
        a0: float = 0.64,
        n_blocks: int = 10,
        euclidian_distance: bool = True,
    ) -> np.ndarray:
        if N is None:
            N = list(range(7, 63, 2))

        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if not isinstance(eo, np.ndarray):
            raise TypeError(f"`eo` must be a numpy array, got {type(eo)}.")

        if L <= 0:
            raise ValueError(f"`L` must be positive, got {L}.")

        original_shape = sar.shape

        sar = np.squeeze(sar)
        eo = np.asarray(eo)

        if sar.ndim != 2:
            raise ValueError(f"GBF expects SAR to be 2D after squeezing, got {sar.shape}.")

        if eo.ndim == 3:
            eo_gray = eo.mean(axis=-1)
        elif eo.ndim == 2:
            eo_gray = eo
        else:
            raise ValueError(f"GBF expects EO to be 2D or 3D, got {eo.shape}.")

        if sar.shape != eo_gray.shape:
            raise ValueError(
                f"SAR and EO spatial dimensions must match. "
                f"Got SAR {sar.shape} and EO {eo_gray.shape}."
            )

        input_eo = jnp.asarray(eo_gray, dtype=jnp.float32)[..., None]
        input_sar = jnp.asarray(sar, dtype=jnp.float32)[..., None]

        gbf = BF()
        sar_bm3d = SARBM3D(matlab_script_path=matlab_script_path)
        classifier = ENLClassifier()

        sigma_spatial = gbf.lmbda2sigma(lambda_S)
        sigma_guides = [
            gbf.lmbda2sigma(lambda_RO),
            gbf.lmbda2sigma(lambda_RS),
        ]

        self.uO = gbf.filter(
            target=input_sar,
            guides=[input_eo, input_sar],
            sigma_spatial=sigma_spatial,
            sigma_guides=sigma_guides,
            n_iterations=1,
            n_blocks=n_blocks,
            euclidian_distance=euclidian_distance,
        )

        self.uS = sar_bm3d.filter(np.asarray(input_sar), L=L)
        self.uS = jnp.asarray(self.uS, dtype=jnp.float32)

        self.ft = classifier.classify(jnp.squeeze(input_sar), list(N), gamma, a0)
        self.ft = self.ft[..., None]

        self.at = classifier.at

        output = self.ft * self.uO + (1.0 - self.ft) * self.uS
        output = np.asarray(output)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            return output

        return np.squeeze(output)