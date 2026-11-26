from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matlab
import matlab.engine

from despeckling.methods.base import BaseFilter
from despeckling.transforms import c2ap, ap2c


class PPB(BaseFilter):
    """Wrapper around the PPB SAR despeckling filter.

    PPB is applied to the SAR amplitude.
    The original SAR phase is restored.
    """

    name = "ppb"

    def __init__(self, matlab_script_path: str | Path):
        self.matlab_script_path = Path(matlab_script_path).resolve()

        if not self.matlab_script_path.exists():
            raise FileNotFoundError(
                f"PPB MATLAB script not found: {self.matlab_script_path}"
            )

        self.matlab_dir = self.matlab_script_path.parent

        # Typical path:
        # external/ppb/ppbNakagami/ppb_nakagami.m
        self.ppb_root = self.matlab_dir.parent

        self._set_library_path()

    def _set_library_path(self) -> None:
        """Set OpenCV library path if required by the PPB implementation."""
        opencv_lib_path = self.ppb_root / "lib_opencv210" / "glnxa64"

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
        L: int = 1,
        hw: int = 10,
        hd: int = 3,
        alpha: float = 0.92,
        T: float = 0.2,
        nbits: int = 4,
    ) -> np.ndarray:
        """Apply PPB despeckling.

        Parameters
        ----------
        sar:
            Complex-valued SAR image. Accepted shape: (H, W) or (H, W, 1).
        L:
            Number of looks / ENL parameter.
        hw:
            Half-size of the search window.
        hd:
            Half-size of the patch window.
        alpha:
            Alpha-quantile parameter.
        T:
            Filtering parameter.
        nbits:
            Number of iterations.

        Returns
        -------
        np.ndarray
            Complex-valued filtered SAR image with original phase.
        """
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if L <= 0:
            raise ValueError(f"`L` must be positive, got {L}.")

        if hw <= 0:
            raise ValueError(f"`hw` must be positive, got {hw}.")

        if hd <= 0:
            raise ValueError(f"`hd` must be positive, got {hd}.")

        if nbits <= 0:
            raise ValueError(f"`nbits` must be positive, got {nbits}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"PPB expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        amplitude, phase = c2ap(sar)
        amplitude = amplitude.astype(float, copy=False)

        eng = matlab.engine.start_matlab()

        try:
            # Add the whole PPB folder recursively.
            eng.addpath(eng.genpath(str(self.ppb_root)), nargout=0)
            eng.cd(str(self.matlab_dir), nargout=0)

            ppb_path = eng.which("ppb_nakagami")
            if not ppb_path:
                raise RuntimeError(
                    "MATLAB cannot find `ppb_nakagami`. "
                    "Check that the PPB path is correct and added to MATLAB path."
                )

            result = eng.ppb_nakagami(
                matlab.double(amplitude.tolist()),
                float(L),
                float(hw),
                float(hd),
                float(alpha),
                float(T),
                float(nbits),
                nargout=1,
            )

            filtered_amplitude = np.array(result).reshape(amplitude.shape)

        except Exception as exc:
            raise RuntimeError(f"Error while running PPB: {exc}") from exc

        finally:
            eng.quit()

        filtered = ap2c(filtered_amplitude, phase)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            filtered = filtered[..., np.newaxis]

        return filtered