from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matlab
import matlab.engine

from despeckling.methods.base import BaseFilter
from despeckling.transforms import c2ap, ap2c


class SARBM3D(BaseFilter):
    """Wrapper around the SAR-BM3D filter."""

    name = "sar_bm3d"

    def __init__(self, matlab_script_path: str | Path):
        self.matlab_script_path = Path(matlab_script_path).resolve()

        if not self.matlab_script_path.exists():
            raise FileNotFoundError(
                f"SAR-BM3D MATLAB script not found: {self.matlab_script_path}"
            )

        self.matlab_dir = self.matlab_script_path.parent
        self._set_library_path()

    def _set_library_path(self) -> None:
        opencv_lib_path = self.matlab_dir / "lib_opencv210" / "glnxa64"

        if not opencv_lib_path.exists():
            return

        current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")

        os.environ["LD_LIBRARY_PATH"] = (
            f"{opencv_lib_path}:{current_ld_path}"
            if current_ld_path
            else str(opencv_lib_path)
        )

    def filter(self, sar: np.ndarray, L: int = 1) -> np.ndarray:
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if L <= 0:
            raise ValueError(f"`L` must be positive, got {L}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"SAR-BM3D expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        amplitude, phase = c2ap(sar)
        amplitude = amplitude.astype(float, copy=False)

        eng = matlab.engine.start_matlab()

        try:
            eng.addpath(eng.genpath(str(self.matlab_dir)), nargout=0)
            eng.cd(str(self.matlab_dir), nargout=0)

            sarbm3d_path = eng.which("SARBM3D_v10")
            if not sarbm3d_path:
                raise RuntimeError(
                    "MATLAB cannot find `SARBM3D_v10`. "
                    "Check that external/SARBM3D_v10_linux64/SARBM3D_v10.m exists."
                )

            result = eng.SARBM3D_v10(
                matlab.double(amplitude.tolist()),
                float(L),
                nargout=2,
            )

            filtered_amplitude = np.array(result[0]).reshape(amplitude.shape)

        except Exception as exc:
            raise RuntimeError(f"Error while running SAR-BM3D: {exc}") from exc

        finally:
            eng.quit()

        filtered = ap2c(filtered_amplitude, phase)

        if len(original_shape) == 3 and original_shape[-1] == 1:
            filtered = filtered[..., np.newaxis]

        return filtered