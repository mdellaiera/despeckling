from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matlab
import matlab.engine

from despeckling.methods.base import BaseFilter
from despeckling.transforms import c2ap, ap2c


class GNLM(BaseFilter):
    """Wrapper around the Guided Non-Local Means SAR despeckling filter.

    GNLM is applied to the SAR amplitude using a 3D optical guide image.
    The original SAR phase is restored.
    """

    name = "gnlm"

    def __init__(self, matlab_script_path: str | Path):
        self.matlab_script_path = Path(matlab_script_path).resolve()

        if not self.matlab_script_path.exists():
            raise FileNotFoundError(
                f"GNLM MATLAB script not found: {self.matlab_script_path}"
            )

        self.matlab_dir = self.matlab_script_path.parent

        # Typical path:
        # external/GNLM/matlab/guidedNLMeans.m
        if self.matlab_dir.name == "matlab":
            self.gnlm_root = self.matlab_dir.parent
        else:
            self.gnlm_root = self.matlab_dir

        self._set_library_path()

    def _set_library_path(self) -> None:
        """Set OpenCV library path if required by the MATLAB implementation."""
        opencv_lib_path = self.gnlm_root / "lib_opencv210" / "glnxa64"

        if not opencv_lib_path.exists():
            return

        current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")

        os.environ["LD_LIBRARY_PATH"] = (
            f"{opencv_lib_path}:{current_ld_path}"
            if current_ld_path
            else str(opencv_lib_path)
        )

    def filter(
        self,
        sar: np.ndarray,
        eo: np.ndarray,
        L: int = 1,
        stack_size: int = 256,
        sharpness: float = 0.002,
        balance: float = 0.15,
        th_sar: float = 2.0,
        block_size: int = 8,
        win_size: int = 39,
        stride: int = 3,
    ) -> np.ndarray:
        """Apply GNLM despeckling.

        Parameters
        ----------
        sar:
            Complex-valued SAR image. Accepted shape: (H, W) or (H, W, 1).
        eo:
            Optical guide image. Expected shape: (H, W, B), for example (H, W, 4).
        L:
            Number of looks.
        stack_size:
            Maximum stack size used by GNLM.
        sharpness:
            Decay parameter.
        balance:
            SAR/optical balance parameter.
        th_sar:
            SAR threshold.
        block_size:
            Patch/block size.
        win_size:
            Search window size.
        stride:
            Sliding-window stride.

        Returns
        -------
        np.ndarray
            Complex-valued filtered SAR image with original phase.
        """
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if not isinstance(eo, np.ndarray):
            raise TypeError(f"`eo` must be a numpy array, got {type(eo)}.")

        if L <= 0:
            raise ValueError(f"`L` must be positive, got {L}.")

        original_shape = sar.shape

        # SAR should be 2D for GNLM.
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"GNLM expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        # EO must remain 3D.
        eo = np.asarray(eo)

        if eo.ndim == 2:
            raise ValueError(
                f"GNLM expects a 3D EO guide image, got 2D shape {eo.shape}. "
                "Expected shape is usually (height, width, bands), e.g. (256, 256, 4)."
            )

        if eo.ndim != 3:
            raise ValueError(
                f"GNLM expects a 3D EO guide image, got shape {eo.shape}."
            )

        if eo.shape[-1] == 1:
            raise ValueError(
                f"GNLM expects a multi-band EO guide image, got shape {eo.shape}. "
                "If you compiled with -DGUIDA_NUM_BANDS=4, EO should have 4 bands."
            )

        if sar.shape != eo.shape[:2]:
            raise ValueError(
                f"SAR and EO spatial dimensions must match. "
                f"Got SAR shape {sar.shape} and EO shape {eo.shape}."
            )

        amplitude, phase = c2ap(sar)

        amplitude = amplitude.astype(float, copy=False)
        eo = eo.astype(float, copy=False)

        eng = matlab.engine.start_matlab()

        try:
            # Add the whole GNLM repository recursively.
            eng.addpath(eng.genpath(str(self.gnlm_root)), nargout=0)
            eng.cd(str(self.matlab_dir), nargout=0)

            removezeros_path = eng.which("removezeros")
            if not removezeros_path:
                raise RuntimeError(
                    "MATLAB cannot find `removezeros`. "
                    "Compile `removezeros.cpp` into `removezeros.mexa64` first."
                )

            result = eng.guidedNLMeans(
                matlab.double(amplitude.tolist()),
                float(L),
                matlab.double(eo.tolist()),
                float(stack_size),
                float(sharpness),
                float(balance),
                float(th_sar),
                float(block_size),
                float(win_size),
                float(stride),
                nargout=2,
            )

            filtered_amplitude = np.array(result[0]).reshape(amplitude.shape)

        except Exception as exc:
            raise RuntimeError(f"Error while running GNLM: {exc}") from exc

        finally:
            eng.quit()

        filtered = ap2c(filtered_amplitude, phase)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            filtered = filtered[..., np.newaxis]

        return filtered