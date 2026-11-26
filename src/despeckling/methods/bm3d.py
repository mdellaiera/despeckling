from __future__ import annotations

import numpy as np
import bm3d

from despeckling.methods.base import BaseFilter
from despeckling.transforms import c2ap, ap2c


class BM3D(BaseFilter):
    """Wrapper around the BM3D filter."""

    name = "bm3d"

    _STAGES = {
        "hard_thresholding": bm3d.BM3DStages.HARD_THRESHOLDING,
        "wiener_filtering": bm3d.BM3DStages.WIENER_FILTERING,
        "all": bm3d.BM3DStages.ALL_STAGES,
    }

    def filter(
        self,
        sar: np.ndarray,
        sigma_psd: float,
        stage: str = "all",
    ) -> np.ndarray:
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"BM3D expects a 2D SAR image after squeezing, got shape {sar.shape}."
            )

        if sigma_psd <= 0:
            raise ValueError(f"`sigma_psd` must be positive, got {sigma_psd}.")

        if stage not in self._STAGES:
            raise ValueError(
                f"Unknown BM3D stage '{stage}'. "
                f"Available stages are: {list(self._STAGES)}."
            )

        amplitude, phase = c2ap(sar)
        amplitude = amplitude.astype(np.float32, copy=False)

        filtered_amplitude = bm3d.bm3d(
            amplitude,
            sigma_psd=sigma_psd,
            stage_arg=self._STAGES[stage],
        )

        filtered = ap2c(filtered_amplitude, phase)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            filtered = filtered[..., np.newaxis]

        return filtered