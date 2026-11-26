from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseFilter(ABC):
    """Base class for all despeckling filters."""

    name: str

    @abstractmethod
    def filter(self, sar: np.ndarray, **kwargs) -> np.ndarray:
        """Filter a SAR image."""
        raise NotImplementedError