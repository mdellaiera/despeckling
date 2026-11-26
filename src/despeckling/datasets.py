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
    """Village clip T1 from the GNLM repository (Vitale et al., 2019).

    TerraSAR-X spotlight, HH, single-look linear amplitude (512 x 512), acquired over
    Rosenheim (Germany) on 27 January 2008; optical guide from Google Earth (~2009),
    co-registered to the SAR. Centre ~47.8899 N, 12.1243 E; pixel size ~1.24 m, rotated
    by ~-11 deg w.r.t. north (estimated by experiments/village/register_aef.py).
    Includes a homogeneous area for ENL measurements.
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


def load_sentinel1_scene(
    name: str = "village",
    year: int = 2017,
    target: int | str | None = None,
    window_days: int = 45,
    block: int = 15,
    exclude: tuple[str, ...] = (),
) -> Scene:
    """Sentinel-1 scene with a multitemporal reference (see experiments/sentinel1/).

    * `sar`: linear amplitude of one acquisition (`target`: index or "YYYY-MM-DD";
      default: the date closest to 15 July, consistent with the leaf-on optical composite).
    * `extra["reference"]`: mean **intensity** of the other acquisitions of the same orbit
      within +-`window_days` of the target (a nearly speckle-free reference; a short window
      limits seasonal changes of the fields).
    * `looks`: ENL of the target measured on the ratio target / reference (GRD products
      are multilooked, ENL ~ 4-5, and the reference keeps a little residual speckle, so
      this slightly underestimates the true value).
    * `regions["homogeneous"]`: the `block` x `block` area with the lowest coefficient of
      variation in the reference.
    * `exclude`: dates ("YYYY-MM-DD") never used in the reference (e.g. the test date when
      the scene is used for tuning).
    """
    d = np.load(DATA_DIR / f"{name}_s1_{year}.npz", allow_pickle=False)
    stack = np.asarray(d["sar_stack"], dtype=np.float64)          # (T, H, W) intensity
    dates = np.array(d["dates"]).astype("datetime64[D]")

    if target is None:
        k = int(np.argmin(np.abs(dates - np.datetime64(f"{year}-07-15"))))
    elif isinstance(target, str):
        k = int(np.where(dates == np.datetime64(target))[0][0])
    else:
        k = int(target)

    within = np.abs((dates - dates[k]).astype(int)) <= window_days
    within[k] = False
    for date in exclude:
        within &= dates != np.datetime64(date)
    if within.sum() < 2:
        raise ValueError(f"Fewer than 2 reference acquisitions within {window_days} days of {dates[k]}.")
    stack = np.nan_to_num(np.maximum(stack, 0.0))
    reference = stack[within].mean(axis=0)
    target_intensity = stack[k]

    ratio = target_intensity / (reference + 1e-12)
    ratio = ratio[(reference > 0) & (ratio < np.percentile(ratio, 99.9))]
    looks = float(ratio.mean() ** 2 / ratio.var())

    from scipy.ndimage import uniform_filter
    mean = uniform_filter(reference, block)
    cv = np.sqrt(np.maximum(uniform_filter(reference**2, block) - mean**2, 0)) / (mean + 1e-12)
    h = block // 2
    cv[:h], cv[-h:], cv[:, :h], cv[:, -h:] = np.inf, np.inf, np.inf, np.inf
    r, c = np.unravel_index(np.argmin(cv), cv.shape)
    homogeneous = (slice(r - h, r - h + block), slice(c - h, c - h + block))

    return Scene(
        name=f"{name}_s1_{year}",
        sar=np.sqrt(target_intensity),
        eo=np.asarray(d["eo"], dtype=np.float64),
        looks=looks,
        sar_domain="amplitude",
        regions={"homogeneous": homogeneous},
        extra={
            "reference": reference,
            "n_reference": np.array(int(within.sum())),
            "target_date": np.array(str(dates[k])),
            "reference_dates": dates[within].astype(str),
            "embeddings": np.asarray(d["embeddings"], dtype=np.float32),
        },
    )
