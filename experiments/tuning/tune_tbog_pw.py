"""Grid search for TBOG-PW on the Sentinel-1 village scene (same protocol as tune_tbog.py).

Tuning dates 2017-06-10 and 2017-08-21, each with its own multitemporal reference that
excludes the test date 2017-07-16. Objective: mean log-intensity PSNR. sigma_distance = inf
disables the optical term (SAR patches only: ablation of the descriptor).

Run in despeckling_tbog (GPU):
    JAX_PLATFORM_NAME=gpu python experiments/tuning/tune_tbog_pw.py
Writes results/tuning/tbog_pw_search.csv and results/tuning/tbog_pw_best.json.
"""
from __future__ import annotations

import csv
import itertools
import json
import logging
import time

import numpy as np

from despeckling import metrics as M
from despeckling.datasets import load_sentinel1_scene
from despeckling.methods.tbog_pw import TBOGPW
from despeckling.paths import RESULTS_DIR

logging.disable(logging.INFO)
TUNING_DATES = ("2017-06-10", "2017-08-21")
TEST_DATE = "2017-07-16"
OUT = RESULTS_DIR / "tuning"
GRID = dict(
    sigma_distance=[1.5, 3.0, 6.0, 12.0, float("inf")],
    h=[0.03, 0.05, 0.1, 0.2, 0.4],
    radius_search=[10, 20, 30],
    patch_radius=[1, 2, 3],
    estimator=["intensity", "log"],
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    problems = []
    for date in TUNING_DATES:
        scene = load_sentinel1_scene("village", 2017, target=date, exclude=(TEST_DATE,))
        noisy = scene.sar ** 2
        floor = 1e-3 * float(np.median(noisy))
        log_ref = np.log(np.maximum(scene.extra["reference"], floor))
        method = TBOGPW()
        descriptor = method.compute_descriptor(scene.eo, radius_descriptor=7)
        problems.append(dict(scene=scene, floor=floor, log_ref=log_ref, descriptor=descriptor,
                             edges=M.edge_map(log_ref, sigma=1.5, low=0.85, high=0.95, use_quantiles=True)))

    rows = []
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        params = dict(zip(keys, values))
        t0 = time.time()
        scores = []
        for p in problems:
            out = TBOGPW().filter(p["scene"].sar, p["scene"].eo, looks=p["scene"].looks, descriptor=p["descriptor"], **params)  # h given explicitly
            log_i = np.log(np.maximum(out ** 2, p["floor"]))
            scores.append(dict(
                psnr_log=M.psnr(p["log_ref"], log_i),
                ssim_log=M.ssim(p["log_ref"], log_i, data_range=float(p["log_ref"].max() - p["log_ref"].min())),
                epi_ref=M.epi(np.exp(p["log_ref"]), np.exp(log_i)),
                fom=M.pratt_fom(p["edges"], M.edge_map(log_i, sigma=1.5, low=0.85, high=0.95, use_quantiles=True)),
            ))
        row = {**params, **{k: float(np.mean([s[k] for s in scores])) for k in scores[0]},
               "seconds": round(time.time() - t0, 2)}
        rows.append(row)
        print(f"psnr={row['psnr_log']:.3f} ssim={row['ssim_log']:.3f} epi={row['epi_ref']:.3f} "
              f"fom={row['fom']:.3f} {params}", flush=True)

    with open(OUT / "tbog_pw_search.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    valid = [r for r in rows if np.isfinite(r["psnr_log"])]
    best = max(valid, key=lambda r: r["psnr_log"])
    sar_only = [r for r in valid if not np.isfinite(r["sigma_distance"])]
    best_sar_only = max(sar_only, key=lambda r: r["psnr_log"]) if sar_only else None
    summary = dict(best=best, best_sar_only=best_sar_only, tuning_dates=TUNING_DATES, n_evaluations=len(rows))
    (OUT / "tbog_pw_best.json").write_text(json.dumps(summary, indent=2))
    print("BEST", json.dumps(summary))


if __name__ == "__main__":
    main()
