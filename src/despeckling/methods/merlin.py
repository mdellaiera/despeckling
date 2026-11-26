from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from despeckling.methods.base import BaseFilter


class MERLIN(BaseFilter):
    """Wrapper around the MERLIN despeckling method.

    MERLIN uses complex-valued SAR data represented as two channels:
    real and imaginary parts.
    """

    name = "merlin"

    def __init__(self, project_path: str | Path):
        self.project_path = Path(project_path).resolve()

        if not self.project_path.exists():
            raise FileNotFoundError(
                f"MERLIN project path not found: {self.project_path}"
            )

    def filter(self, sar: np.ndarray) -> np.ndarray:
        """Apply MERLIN despeckling.

        Parameters
        ----------
        sar:
            Complex-valued SAR image. Accepted shape: (H, W) or (H, W, 1).

        Returns
        -------
        np.ndarray
            MERLIN denoised output.
        """
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"MERLIN expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        if str(self.project_path) not in sys.path:
            sys.path.insert(0, str(self.project_path))

        from deepdespeckling.utils.constants import PATCH_SIZE, STRIDE_SIZE
        from deepdespeckling.merlin.merlin_denoiser import MerlinDenoiser

        input_image = np.stack(
            [np.real(sar), np.imag(sar)],
            axis=-1,
        ).astype(np.float32, copy=False)

        denoiser = MerlinDenoiser(
            model_name="spotlight",
            symetrise=False,
        )

        output = denoiser.denoise_image(
            input_image,
            patch_size=PATCH_SIZE,
            stride_size=STRIDE_SIZE,
        )["denoised"]["full"]

        return np.asarray(output)