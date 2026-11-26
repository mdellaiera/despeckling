"""Loaders for the scenes used in the experiments."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from despeckling.paths import DATA_DIR, EXTERNAL_DIR


@dataclass
class Scene:
    """A co-registered SAR / optical pair.

    sar:      SAR image as stored (see `sar_domain`).
    eo:       optical image, float in [0, 1], shape (H, W, C).
    looks:    number of looks of the SAR image.
    regions:  named evaluation regions as (row slice, column slice).
    sar_domain: "amplitude" (linear) or a description of the pre-processing applied.
    """

    name: str
    sar: np.ndarray
    eo: np.ndarray
    looks: int = 1
    sar_domain: str = "amplitude"
    regions: dict[str, tuple[slice, slice]] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)


def load_village() -> Scene:
    """Village clip from the GNLM repository (Vitale et al., 2019).

    Single-look linear amplitude (512 x 512) with an 8-bit RGB optical guide and a
    homogeneous area for ENL measurements.
    """
    import scipy.io

    m = scipy.io.loadmat(
        EXTERNAL_DIR / "GNLM" / "matlab" / "clip_T1.mat",
        squeeze_me=True,
        struct_as_record=False,
    )
    a = m["enl_area"]
    homogeneous = (slice(int(a.y1) - 1, int(a.y2)), slice(int(a.x1) - 1, int(a.x2)))  # MATLAB 1-based
    return Scene(
        name="village",
        sar=np.asarray(m["noisy"], dtype=np.float64),
        eo=np.asarray(m["guide"], dtype=np.float64) / 255.0,
        looks=int(m["L"]),
        sar_domain="amplitude",
        regions={"homogeneous": homogeneous},
    )


def load_changi() -> Scene:
    """Sentinel-1 / optical pair over Singapore Changi airport (256 x 256).

    The stored SAR is log-scaled and normalised to [0, 1]; it is not linear amplitude.
    """
    d = np.load(DATA_DIR / "data_changi.npz")
    return Scene(
        name="changi",
        sar=np.asarray(d["sar"][..., 0], dtype=np.float64),
        eo=np.asarray(d["eo"], dtype=np.float64),
        looks=1,
        sar_domain="log-normalised [0, 1]",
        extra={"embeddings": np.asarray(d["embeddings"])},
    )
