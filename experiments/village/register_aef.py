"""Register the AEF embeddings (10 m, north-up) to the geometry of the Village clip.

The optical guide of clip T1 was co-registered to the TerraSAR-X image (SAR as master),
so the clip can be rotated, mirrored and has an unknown pixel size (~1 m). This script
searches the similarity transform (flip, rotation, pixel size, translation) that best
aligns the guide, downsampled to 10 m, with the Sentinel-2 RGB of the download step
(normalised cross-correlation), then resamples the 64 embedding bands onto the
512 x 512 clip grid (bilinear).

Run in despeckling_eval:
    python experiments/village/register_aef.py [--year 2017]

Writes data/village_embeddings_<year>.npz (embeddings (512, 512, 64), transform found,
correlation score) and a check figure results/village/aef_registration.png.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage.feature import match_template

from despeckling.datasets import load_village
from despeckling.paths import DATA_DIR, RESULTS_DIR


def standardise(x: np.ndarray) -> np.ndarray:
    x = x - ndimage.uniform_filter(x, 9)      # remove large-scale illumination differences
    return (x - x.mean()) / (x.std() + 1e-9)


def _rotation(angle_deg: float):
    a = np.deg2rad(angle_deg)
    return np.cos(a), np.sin(a)


def clip_to_grid_coords(i, j, shape, p, center):
    """Forward map: clip pixel (i, j) -> fractional (row, col) on the 10 m grid.

    Transform: optional left-right flip, scaling by pixel_size / 10, rotation by `angle`
    (degrees), translation so that the clip centre lands on `center` (grid row, col).
    """
    H, W = shape
    di = np.asarray(i, dtype=np.float64) - (H - 1) / 2
    dj = np.asarray(j, dtype=np.float64) - (W - 1) / 2
    if p["flip"]:
        dj = -dj
    s = p["pixel_size"] / 10.0
    c, sn = _rotation(p["angle"])
    return center[0] + s * (c * di - sn * dj), center[1] + s * (sn * di + c * dj)


def template_on_grid(gray: np.ndarray, p: dict) -> np.ndarray:
    """The clip resampled on the 10 m grid (inverse map of `clip_to_grid_coords`),
    restricted to the largest axis-aligned square fully inside the rotated clip."""
    H, W = gray.shape
    s = p["pixel_size"] / 10.0
    c, sn = _rotation(p["angle"])
    side = int(np.floor(s * min(H, W) / (abs(c) + abs(sn))))
    dr, dc = np.mgrid[0:side, 0:side].astype(np.float64) - (side - 1) / 2
    di = (c * dr + sn * dc) / s
    dj = (-sn * dr + c * dc) / s
    if p["flip"]:
        dj = -dj
    smooth = ndimage.gaussian_filter(gray, sigma=0.5 / s)  # anti-aliasing before 10x downsampling
    return ndimage.map_coordinates(smooth, [di + (H - 1) / 2, dj + (W - 1) / 2], order=1, mode="nearest")


def search(guide_gray, s2_gray, angles, pixel_sizes):
    """Best (flip, angle, pixel_size, centre) by normalised cross-correlation."""
    best = (-np.inf, None)
    target = standardise(s2_gray)
    for flip in (False, True):
        for size in pixel_sizes:
            for angle in angles:
                p = dict(flip=flip, angle=float(angle), pixel_size=float(size))
                tpl = template_on_grid(guide_gray, p)
                if min(tpl.shape) < 8 or tpl.shape[0] >= target.shape[0]:
                    continue
                score_map = match_template(target, standardise(tpl))
                r, c = np.unravel_index(np.argmax(score_map), score_map.shape)
                if score_map[r, c] > best[0]:
                    side = tpl.shape[0]
                    best = (float(score_map[r, c]), {**p, "center": (r + (side - 1) / 2, c + (side - 1) / 2)})
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=2017)
    args = parser.parse_args()

    scene = load_village()
    data = np.load(DATA_DIR / f"village_aef_{args.year}.npz")
    s2_gray = data["s2_rgb"].mean(-1)
    guide_gray = scene.eo.mean(-1)

    # coarse search, then refinement around the best solution
    score, p = search(guide_gray, s2_gray, np.arange(-180, 180, 4), np.arange(0.5, 2.01, 0.1))
    print(f"coarse: score={score:.3f} {p}")
    score, p = search(guide_gray, s2_gray, np.arange(p["angle"] - 4, p["angle"] + 4.1, 0.5),
                      np.arange(max(0.3, p["pixel_size"] - 0.1), p["pixel_size"] + 0.11, 0.02))
    print(f"refined: score={score:.3f} {p}")

    i, j = np.mgrid[0:guide_gray.shape[0], 0:guide_gray.shape[1]]
    ri, rj = clip_to_grid_coords(i, j, guide_gray.shape, p, p["center"])
    embeddings = np.stack([ndimage.map_coordinates(data["embeddings"][..., b], [ri, rj], order=1, mode="nearest")
                           for b in range(data["embeddings"].shape[-1])], axis=-1).astype(np.float32)
    s2_on_clip = np.stack([ndimage.map_coordinates(data["s2_rgb"][..., b], [ri, rj], order=1, mode="nearest")
                           for b in range(3)], axis=-1)

    out = DATA_DIR / f"village_embeddings_{args.year}.npz"
    np.savez_compressed(out, embeddings=embeddings, registration=json.dumps({**p, "score": score}, default=str),
                        year=args.year)
    print(f"saved {out}: {embeddings.shape}")

    RESULTS_DIR.joinpath("village").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    ax[0].imshow(scene.eo); ax[0].set_title("clip T1 optical guide")
    ax[1].imshow(s2_on_clip); ax[1].set_title(f"Sentinel-2 {args.year} resampled on the clip\nNCC = {score:.2f}")
    ax[2].imshow(0.5 * scene.eo + 0.5 * s2_on_clip / max(s2_on_clip.max(), 1e-6)); ax[2].set_title("overlay")
    pcs = embeddings.reshape(-1, 64)
    pcs = (pcs - pcs.mean(0)) @ np.linalg.svd(pcs - pcs.mean(0), full_matrices=False)[2][:3].T
    pcs = (pcs - pcs.min(0)) / (pcs.max(0) - pcs.min(0) + 1e-9)
    ax[3].imshow(pcs.reshape(*guide_gray.shape, 3)); ax[3].set_title("AEF embeddings on the clip (3 PCs)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "village" / "aef_registration.png", dpi=70)


if __name__ == "__main__":
    main()
