from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matlab
import matlab.engine

from despeckling.methods.base import BaseFilter
from despeckling.transforms import c2ap, ap2c


class FANS(BaseFilter):
    """Wrapper around the FANS SAR despeckling filter.

    FANS is applied to the SAR amplitude.
    The original phase is restored.
    """

    name = "fans"

    def __init__(self, matlab_script_path: str | Path):
        self.matlab_script_path = Path(matlab_script_path).resolve()

        if not self.matlab_script_path.exists():
            raise FileNotFoundError(
                f"FANS MATLAB script not found: {self.matlab_script_path}"
            )

        self.matlab_dir = self.matlab_script_path.parent
        self._set_library_path()

    def _set_library_path(self) -> None:
        """Set OpenCV library path required by the FANS binary package."""
        opencv_lib_path = self.matlab_dir / "lib_opencv210" / "glnxa64"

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
    ) -> np.ndarray:
        """Apply FANS despeckling.

        Parameters
        ----------
        sar:
            Complex-valued SAR image.
        L:
            Number of looks / ENL parameter used by FANS.

        Returns
        -------
        np.ndarray
            Complex-valued filtered SAR image with original phase.
        """
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if L <= 0:
            raise ValueError(f"`L` must be positive, got {L}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"FANS expects a 2D SAR image after squeezing, got shape {sar.shape}."
            )

        amplitude, phase = c2ap(sar)
        amplitude = amplitude.astype(float, copy=False)

        eng = matlab.engine.start_matlab()

        try:
            eng.addpath(str(self.matlab_dir), nargout=0)
            eng.cd(str(self.matlab_dir), nargout=0)

            result = eng.FANS(
                matlab.double(amplitude.tolist()),
                float(L),
                nargout=2,
            )

            filtered_amplitude = np.array(result[0]).reshape(amplitude.shape)

        except Exception as exc:
            raise RuntimeError(f"Error while running FANS: {exc}") from exc

        finally:
            eng.quit()

        filtered = ap2c(filtered_amplitude, phase)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            filtered = filtered[..., np.newaxis]

        return filtered