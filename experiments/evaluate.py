"""Evaluate every despeckled output in results/<scene>/ (run in despeckling_eval).

    python experiments/evaluate.py --scene village|village_s1

All metrics are computed on linear intensity (amplitude^2):
* homogeneous area (scene.regions["homogeneous"]): ENL, mean preservation, SSI,
  ratio-image mean / ENL;
* whole image: M-index, ESI, NMI(ratio, optical) for optical leakage;
* urban area (EDGE_REGIONS): EPI against the noisy image;
* if the scene has a clean reference (village_s1: multitemporal mean): PSNR and SSIM on
  log-intensity, despeckling gain, EPI against the reference and Pratt's FOM between
  Canny edge maps (quantile thresholds, so all images have comparable edge densities).

Writes results/<scene>/metrics.csv, metrics.md and two figures.
"""
from __future__ import annotations

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from despeckling import metrics as M
from despeckling.datasets import load_sentinel1_scene, load_village
from despeckling.paths import RESULTS_DIR
from despeckling.transforms import amplitude_to_intensity, rgb2gray

ORDER = ["bm3d", "ppb", "sarbm3d", "fans", "sar2sar", "merlin", "speckle2void", "gbf", "gnlm", "tbog",
         "tbog_sar", "tbog_fallback", "tbog_sar_fallback", "tbog_nomubf_sar", "tbog_tuned", "tbog_pw_sar_only", "tbog_pw", "aef", "aef_sar"]
LABELS = {"bm3d": "BM3D (homomorphic)", "ppb": "PPB", "sarbm3d": "SAR-BM3D", "fans": "FANS",
          "sar2sar": "SAR2SAR", "merlin": "MERLIN*", "speckle2void": "Speckle2Void",
          "gbf": "GBF", "gnlm": "GNLM", "tbog": "TBOG",
          "tbog_sar": "TBOG + SAR term", "tbog_fallback": "TBOG + fallback",
          "tbog_sar_fallback": "TBOG + SAR term + fallback",
          "tbog_nomubf_sar": "TBOG no MUBF + SAR term", "tbog_tuned": "TBOG tuned",
          "tbog_pw": "TBOG-PW", "tbog_pw_sar_only": "TBOG-PW, SAR patches only",
          "aef": "AEF", "aef_sar": "AEF + SAR term"}
OPTICAL = {"gbf", "gnlm", "tbog", "tbog_sar", "tbog_fallback", "tbog_sar_fallback", "tbog_nomubf_sar", "tbog_tuned",
           "tbog_pw", "aef", "aef_sar"}
SCENES = {
    "village": load_village,
    "village_s1": lambda: load_sentinel1_scene("village", 2017),
}
EDGE_REGIONS = {                                     # built-up areas, for EPI
    "village": (slice(128, 320), slice(192, 416)),
    "village_s1": (slice(110, 210), slice(100, 190)),
}
# Metrics that are not valid on a scene. Sentinel-1 GRD speckle is spatially correlated:
# the M-index scores the (near-ideal) multitemporal reference itself at 19 because its
# structure term assumes white speckle; the intensity despeckling gain is dominated by a
# few bright scatterers (61 % of the noisy MSE comes from 1 % of the pixels).
INVALID = {"village_s1": {"m_index", "despeckling_gain"}}
REFERENCE_COLUMNS = [
    ("psnr_log", "PSNR log (dB) ↑", "{:.2f}"),
    ("ssim_log", "SSIM log ↑", "{:.3f}"),
    ("despeckling_gain", "DG (dB) ↑", "{:.2f}"),
    ("epi_vs_reference", "EPI ref ↑", "{:.3f}"),
    ("fom", "FOM ↑", "{:.3f}"),
]


def fom(reference_intensity, intensity, floor):
    edges = lambda x: M.edge_map(np.log(np.maximum(x, floor)), sigma=1.5, low=0.85, high=0.95, use_quantiles=True)
    return M.pratt_fom(edges(reference_intensity), edges(intensity))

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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", default="village", choices=sorted(SCENES))
    args = parser.parse_args()

    scene = SCENES[args.scene]()
    noisy = amplitude_to_intensity(scene.sar)
    homogeneous = scene.regions["homogeneous"]
    edge_region = EDGE_REGIONS[args.scene]
    reference = scene.extra.get("reference")
    invalid = INVALID.get(args.scene, set())
    columns = COLUMNS[:-1] + (REFERENCE_COLUMNS if reference is not None else []) + COLUMNS[-1:]
    columns = [c for c in columns if c[0] not in invalid]
    out_dir = RESULTS_DIR / args.scene
    floor = 1e-3 * float(np.median(noisy[noisy > 0]))       # same floor as metrics.evaluate

    outputs, rows = {}, {}
    for name in ORDER:
        path = out_dir / f"{name}.npz"
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        data = np.load(path)
        outputs[name] = data["amplitude"]
        filtered = amplitude_to_intensity(data["amplitude"])
        r = M.evaluate(noisy, filtered, looks=scene.looks, homogeneous=homogeneous, optical=scene.eo,
                       reference=reference, edge_region=edge_region, m_index="m_index" not in invalid)
        r["epi_urban"] = M.epi(noisy, filtered, edge_region)
        if reference is not None:
            r["fom"] = fom(reference, filtered, floor)
        r["seconds"] = float(data["seconds"])
        rows[name] = r

    rows_noisy = M.evaluate(noisy, noisy, looks=scene.looks, homogeneous=homogeneous, optical=scene.eo, m_index=False,
                            reference=reference, edge_region=edge_region)
    rows_noisy["epi_urban"] = 1.0
    if reference is not None:
        rows_noisy["fom"] = fom(reference, noisy, floor)

    # CSV with every metric
    keys = sorted({k for r in rows.values() for k in r})
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + keys)
        for name, r in rows.items():
            w.writerow([name] + [r.get(k, "") for k in keys])

    # Markdown table with the main metrics
    lines = ["| Method | " + " | ".join(c[1] for c in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    def fmt(r, key, spec):
        v = r.get(key)
        return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else spec.format(v)
    noisy_keys = {"enl", "mean_preservation", "ssi", "esi_h"} | {k for k, _, _ in REFERENCE_COLUMNS}
    lines.append(f"| Noisy (L≈{scene.looks:.1f}) | " + " | ".join(
        fmt(rows_noisy, k, s) if k in noisy_keys else "—" for k, _, s in columns) + " |")
    for name, r in rows.items():
        tag = " (optical)" if name in OPTICAL else ""
        lines.append(f"| {LABELS[name]}{tag} | " + " | ".join(fmt(r, k, s) for k, _, s in columns) + " |")
    table = "\n".join(lines)
    (out_dir / "metrics.md").write_text(table + "\n")
    print(table)

    # Figures: outputs and ratio images
    n = len(outputs) + 2 + (reference is not None)
    cols = 4
    nrows = int(np.ceil(n / cols))
    scale = 100.0 / scene.sar.mean()                       # display all scenes on a DN-like scale
    vmin, vmax = np.percentile(20 * np.log10(scene.sar * scale + 1), [1, 99])
    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 4 * nrows))
    panels = [("Optical", scene.eo, None), ("Noisy SAR", scene.sar, None)]
    if reference is not None:
        panels.append((f"Reference ({int(scene.extra['n_reference'])}-date mean)", np.sqrt(reference), None))
    panels += [(LABELS[k], v, k) for k, v in outputs.items()]
    for ax, (title, img, key) in zip(axes.flat, panels):
        if title == "Optical":
            ax.imshow(img)
        else:
            ax.imshow(20 * np.log10(img * scale + 1), cmap="gray", vmin=vmin, vmax=vmax)
        if key is not None:
            r = rows[key]
            title += (f"\nENL {r['enl']:.0f} | PSNR-log {r['psnr_log']:.1f} | SSIM {r['ssim_log']:.2f}" if reference is not None
                      else f"\nENL {r['enl']:.0f} | EPI {r['epi_urban']:.2f} | M {r['m_index']:.1f}")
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
