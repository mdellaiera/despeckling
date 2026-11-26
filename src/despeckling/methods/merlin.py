from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from despeckling.methods.base import BaseFilter

MODELS = ("spotlight", "stripmap", "Sentinel-TOPS")


class MERLIN(BaseFilter):
    """Wrapper around MERLIN (Dalsasso et al., 2022) from the deepdespeckling package.

    MERLIN denoises the real and imaginary parts of single-look complex (SLC) data.

    Amplitude-only input: with fully developed speckle, the real and imaginary parts of
    an SLC pixel are independent zero-mean Gaussians, which is equivalent to a Rayleigh
    amplitude with an independent uniform phase. With `synthetic_phase=True`, a uniform
    random phase is attached to real amplitude input to build an equivalent SLC. This
    ignores the spatial correlation of real SLC speckle, so results are an approximation.
    """

    name = "merlin"

    def __init__(self, project_path: str | Path):
        self.project_path = Path(project_path).resolve()

        if not self.project_path.exists():
            raise FileNotFoundError(
                f"MERLIN project path not found: {self.project_path}"
            )

    def filter(
        self,
        sar: np.ndarray,
        model_name: str = "spotlight",
        synthetic_phase: bool = False,
        seed: int = 0,
    ) -> np.ndarray:
        """Apply MERLIN despeckling.

        Parameters
        ----------
        sar:
            SLC image (complex), shape (H, W) or (H, W, 1). Real amplitude is accepted
            only with `synthetic_phase=True`.
        model_name:
            Pretrained weights: "spotlight" or "stripmap" (TerraSAR-X), "Sentinel-TOPS".
        synthetic_phase:
            Attach a uniform random phase to real amplitude input (see class docstring).
        seed:
            Seed of the synthetic phase.

        Returns
        -------
        np.ndarray
            Despeckled amplitude, same shape as the input.
        """
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")
        if model_name not in MODELS:
            raise ValueError(f"Unknown MERLIN model '{model_name}'. Available: {MODELS}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"MERLIN expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        if not np.iscomplexobj(sar):
            if not synthetic_phase:
                raise ValueError(
                    "MERLIN needs complex SLC data. For amplitude-only input, pass "
                    "synthetic_phase=True (see the class docstring)."
                )
            phase = np.random.default_rng(seed).uniform(-np.pi, np.pi, sar.shape)
            sar = np.abs(sar) * np.exp(1j * phase)

        if str(self.project_path) not in sys.path:
            sys.path.insert(0, str(self.project_path))

        from deepdespeckling.utils.constants import PATCH_SIZE, STRIDE_SIZE
        from deepdespeckling.merlin.merlin_denoiser import MerlinDenoiser

        input_image = np.stack(
            [np.real(sar), np.imag(sar)],
            axis=-1,
        ).astype(np.float32, copy=False)

        denoiser = MerlinDenoiser(model_name=model_name, symetrise=False)

        output = denoiser.denoise_image(
            input_image,
            patch_size=PATCH_SIZE,
            stride_size=STRIDE_SIZE,
        )["denoised"]["full"]

        output = np.asarray(output)
        if len(original_shape) == 3:
            output = output[..., np.newaxis]
        return output
