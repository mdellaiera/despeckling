from __future__ import annotations

import numpy as np
import bm3d

from despeckling.methods.base import BaseFilter
from despeckling.transforms import c2ap, ap2c


class BM3D(BaseFilter):
    """Wrapper around the BM3D filter (Dabov et al., 2007), designed for additive
    Gaussian noise.

    Two modes:
    * domain="amplitude": BM3D on the amplitude with a user-given `sigma_psd`
      (suitable for already log-scaled / normalised inputs).
    * domain="log": homomorphic filtering of linear L-look amplitude. The log-amplitude
      speckle has a known standard deviation sqrt(trigamma(L)) / 2 (= 0.641 for L = 1),
      used as `sigma_psd` unless given, and a known bias (digamma(L) - ln L) / 2, which
      is removed after filtering. With spatially correlated speckle (e.g. GRD products),
      the effective number of independent looks used for the noise level can be lower
      than the ENL of the marginal distribution: pass the latter as `bias_looks`.
    """

    name = "bm3d"

    _STAGES = {
        "hard_thresholding": bm3d.BM3DStages.HARD_THRESHOLDING,
        "wiener_filtering": bm3d.BM3DStages.WIENER_FILTERING,
        "all": bm3d.BM3DStages.ALL_STAGES,
    }

    def filter(
        self,
        sar: np.ndarray,
        sigma_psd: float | None = None,
        stage: str = "all",
        domain: str = "amplitude",
        L: float = 1,
        bias_looks: float | None = None,
    ) -> np.ndarray:
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"BM3D expects a 2D SAR image after squeezing, got shape {sar.shape}."
            )

        if domain not in ("amplitude", "log"):
            raise ValueError(f"`domain` must be 'amplitude' or 'log', got {domain!r}.")
        if domain == "log" and sigma_psd is None:
            from scipy.special import polygamma
            sigma_psd = float(np.sqrt(polygamma(1, L)) / 2)
        if sigma_psd is None or sigma_psd <= 0:
            raise ValueError(f"`sigma_psd` must be positive, got {sigma_psd}.")

        if stage not in self._STAGES:
            raise ValueError(
                f"Unknown BM3D stage '{stage}'. "
                f"Available stages are: {list(self._STAGES)}."
            )

        amplitude, phase = c2ap(sar)
        amplitude = amplitude.astype(np.float64, copy=False)

        if domain == "log":
            from scipy.special import digamma
            floor = 1e-6 * max(float(amplitude.max()), 1e-12)
            log_amplitude = np.log(np.maximum(amplitude, floor))
            filtered_log = bm3d.bm3d(log_amplitude, sigma_psd=sigma_psd, stage_arg=self._STAGES[stage])
            bl = L if bias_looks is None else bias_looks
            bias = (digamma(bl) - np.log(bl)) / 2
            filtered_amplitude = np.exp(np.asarray(filtered_log) - bias)
        else:
            filtered_amplitude = bm3d.bm3d(
                amplitude.astype(np.float32),
                sigma_psd=sigma_psd,
                stage_arg=self._STAGES[stage],
            )

        filtered = ap2c(filtered_amplitude, phase)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            filtered = filtered[..., np.newaxis]

        return filtered