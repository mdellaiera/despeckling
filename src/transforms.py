from __future__ import annotations

import numpy as np


def c2ap(sar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert complex SAR image to amplitude and phase."""
    amplitude = np.abs(sar)
    phase = np.angle(sar)
    return amplitude, phase


def ap2c(amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Convert amplitude and phase to complex SAR image."""
    return amplitude * np.exp(1j * phase)