from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from despeckling.methods.base import BaseFilter


class SAR2SAR(BaseFilter):
    """Wrapper around the SAR2SAR despeckling method."""

    name = "sar2sar"

    def __init__(self, project_path: str | Path):
        self.project_path = Path(project_path).resolve()

        if not self.project_path.exists():
            raise FileNotFoundError(
                f"SAR2SAR project path not found: {self.project_path}"
            )

    def filter(self, sar: np.ndarray) -> np.ndarray:
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"SAR2SAR expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        if str(self.project_path) not in sys.path:
            sys.path.insert(0, str(self.project_path))

        from deepdespeckling.utils.constants import PATCH_SIZE, STRIDE_SIZE
        from deepdespeckling.sar2sar.sar2sar_denoiser import Sar2SarDenoiser
        from deepdespeckling.model import Model

        class Sar2SarDenoiserFixed(Sar2SarDenoiser):
            def load_model(self, patch_size: int) -> Model:
                model = Model(
                    torch.device(self.device),
                    height=patch_size,
                    width=patch_size,
                )

                checkpoint = torch.load(
                    self.weights_path,
                    map_location=torch.device("cpu"),
                    weights_only=False,
                )

                model.load_state_dict(checkpoint["model_state_dict"])
                return model

        amplitude = np.abs(sar).astype(np.float32, copy=False)

        # The model normalises log(amplitude) with the constants m, M of deepdespeckling
        # (TerraSAR-X amplitudes ~0.24 .. 24000). Data far outside that range (e.g.
        # images scaled to [0, 1]) give meaningless outputs.
        from deepdespeckling.utils.constants import M, m
        median_log = float(np.median(np.log(amplitude[amplitude > 0])))
        if not (m <= median_log <= M):
            raise ValueError(
                f"SAR2SAR expects linear amplitude in the TerraSAR-X range "
                f"(log-amplitude in [{m:.2f}, {M:.2f}]); the median log-amplitude of the "
                f"input is {median_log:.2f}. Do not pass log-scaled or [0, 1]-normalised data."
            )
        # Zero / near-zero pixels map to log ~ -13.8, far outside the training range, and
        # make the network output explode (values > 1e7 around them): clip to [e^m, e^M].
        amplitude = np.clip(amplitude, np.exp(m), np.exp(M)).astype(np.float32)

        denoiser = Sar2SarDenoiserFixed()

        output = denoiser.denoise_image(
            amplitude,
            patch_size=PATCH_SIZE,
            stride_size=STRIDE_SIZE,
        )["denoised"]

        output = np.asarray(output)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            output = output[..., np.newaxis]

        return output