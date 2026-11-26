"""Evaluate every despeckled Village output in results/village/ (run in despeckling_eval).

All metrics are computed on linear intensity (amplitude^2):
* homogeneous area (scene.regions["homogeneous"], from clip_T1.mat): ENL, mean preservation,
  SSI, ratio-image mean / ENL;
* whole image: M-index, ESI, NMI(ratio, optical) for optical leakage;
* urban area (EDGE_REGION): EPI against the noisy image.

Writes results/village/metrics.csv, metrics.md and two figures.
"""
from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from despeckling import metrics as M
from despeckling.datasets import load_village
from despeckling.paths import RESULTS_DIR
from despeckling.transforms import amplitude_to_intensity, rgb2gray

ORDER = ["bm3d", "ppb", "sarbm3d", "fans", "sar2sar", "merlin", "speckle2void", "gbf", "gnlm", "tbog",
         "tbog_sar", "tbog_fallback", "tbog_sar_fallback"]
LABELS = {"bm3d": "BM3D (homomorphic)", "ppb": "PPB", "sarbm3d": "SAR-BM3D", "fans": "FANS",
          "sar2sar": "SAR2SAR", "merlin": "MERLIN*", "speckle2void": "Speckle2Void",
          "gbf": "GBF", "gnlm": "GNLM", "tbog": "TBOG",
          "tbog_sar": "TBOG + SAR term", "tbog_fallback": "TBOG + fallback",
          "tbog_sar_fallback": "TBOG + SAR term + fallback"}
OPTICAL = {"gbf", "gnlm", "tbog", "tbog_sar", "tbog_fallback", "tbog_sar_fallback"}
EDGE_REGION = (slice(128, 320), slice(192, 416))  # built-up area

COLUMNS = [
    ("enl", "ENL ↑", "{:.1f}"),
    ("mean_preservation", "mean ratio (1)", "{:.3f}"),
    ("ssi", "SSI ↓", "{:.3f}"),
    ("ratio_mean", "ratio mean (1)", "{:.3f}"),
    ("ratio_enl", "ratio ENL (1)", "{:.3f}"),
    ("m_index", "M-index ↓", "{:.2f}"),
    ("epi_urban", "EPI urban ↑", "{:.3f}"),
    ("esi_h", "ESI-H", "{:.3f}"),
    ("nmi_ratio_optical", "NMI(ratio, optical) ↓", "{:.4f}"),
    ("seconds", "time (s)", "{:.1f}"),
]


def main() -> None:
    scene = load_village()
    noisy = amplitude_to_intensity(scene.sar)
    homogeneous = scene.regions["homogeneous"]
    out_dir = RESULTS_DIR / "village"

    outputs, rows = {}, {}
    for name in ORDER:
        path = out_dir / f"{name}.npz"
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        data = np.load(path)
        outputs[name] = data["amplitude"]
        filtered = amplitude_to_intensity(data["amplitude"])
        r = M.evaluate(noisy, filtered, looks=scene.looks, homogeneous=homogeneous, optical=scene.eo)
        r["epi_urban"] = M.epi(noisy, filtered, EDGE_REGION)
        r["seconds"] = float(data["seconds"])
        rows[name] = r

    rows_noisy = M.evaluate(noisy, noisy, looks=scene.looks, homogeneous=homogeneous, optical=scene.eo, m_index=False)
    rows_noisy["epi_urban"] = 1.0

    # CSV with every metric
    keys = sorted({k for r in rows.values() for k in r})
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + keys)
        for name, r in rows.items():
            w.writerow([name] + [r.get(k, "") for k in keys])

    # Markdown table with the main metrics
    lines = ["| Method | " + " | ".join(c[1] for c in COLUMNS) + " |",
             "|---|" + "---:|" * len(COLUMNS)]
    def fmt(r, key, spec):
        v = r.get(key)
        return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else spec.format(v)
    lines.append("| Noisy (L=1) | " + " | ".join(
        fmt(rows_noisy, k, s) if k in ("enl", "mean_preservation", "ssi", "esi_h") else "—" for k, _, s in COLUMNS) + " |")
    for name, r in rows.items():
        tag = " (optical)" if name in OPTICAL else ""
        lines.append(f"| {LABELS[name]}{tag} | " + " | ".join(fmt(r, k, s) for k, _, s in COLUMNS) + " |")
    table = "\n".join(lines)
    (out_dir / "metrics.md").write_text(table + "\n")
    print(table)

    # Figures: outputs and ratio images
    n = len(outputs) + 2
    cols = 4
    nrows = int(np.ceil(n / cols))
    vmin, vmax = np.percentile(20 * np.log10(scene.sar + 1), [1, 99])
    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 4 * nrows))
    panels = [("Optical", scene.eo, None), ("Noisy SAR", scene.sar, None)] + [(LABELS[k], v, k) for k, v in outputs.items()]
    for ax, (title, img, key) in zip(axes.flat, panels):
        if title == "Optical":
            ax.imshow(img)
        else:
            ax.imshow(20 * np.log10(img + 1), cmap="gray", vmin=vmin, vmax=vmax)
        if key is not None:
            title += f"\nENL {rows[key]['enl']:.0f} | EPI {rows[key]['epi_urban']:.2f} | M {rows[key]['m_index']:.1f}"
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "outputs.png", dpi=80)

    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 4 * nrows))
    for ax, (k, v) in zip(axes.flat, outputs.items()):
        ax.imshow(np.log(M.ratio_image(noisy, amplitude_to_intensity(v))), cmap="gray", vmin=-4, vmax=2)
        ax.set_title(f"log ratio — {LABELS[k]}", fontsize=10)
        ax.axis("off")
    for ax in axes.flat[len(outputs):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "ratio_images.png", dpi=80)
    print("written to", out_dir)


if __name__ == "__main__":
    main()
