"""Hyperparameter search for TBOG on the Sentinel-1 village scene.

Tuning uses two acquisitions other than the test date (2017-06-10 and 2017-08-21), each
with its own multitemporal reference that excludes the test date, so the final scores on
2017-07-16 are not fitted to the test image. Objective: mean log-intensity PSNR over the
two tuning dates (SSIM, EPI and FOM are logged too).

Search (greedy, two stages):
  1. final non-local mean: sigma_d, R, sigma_pilot on the descriptor of the paper settings;
  2. descriptor / MUBF parameters one at a time (standardised features, r, sigma_eo,
     sigma_sar, N_iter, alpha), re-optimising sigma_d and sigma_pilot for each;
  3. combination of the improving changes, then a final sigma_d / R / sigma_pilot refinement.

Run in despeckling_tbog (GPU) after experiments/tuning/sar_reference.py:
    JAX_PLATFORM_NAME=gpu python experiments/tuning/tune_tbog.py
Writes results/tuning/tbog_search.csv and results/tuning/tbog_best.json.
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
from despeckling.methods.tbog import TBOG
from despeckling.paths import RESULTS_DIR
from despeckling.transforms import inverse_log_normalize, log_normalize

logging.disable(logging.INFO)
TUNING_DATES = ("2017-06-10", "2017-08-21")
TEST_DATE = "2017-07-16"
OUT = RESULTS_DIR / "tuning"

# Paper preset (Table I, Changi), the starting point
BASE_DESCRIPTOR = dict(radius_descriptor=7, sigma_spatial=5, sigma_guides=(0.01, 0.01), gamma_guides=(1.0, 1.0),
                       alpha=5, n_iterations=100, n_blocks_mubf=10, standardize_features=False)
BASE_NLM = dict(sigma_distance=1.5, radius_despeckling=50, sigma_pilot=None)


class Problem:
    """One tuning date: inputs, reference and cached descriptors."""

    def __init__(self, date: str):
        scene = load_sentinel1_scene("village", 2017, target=date, exclude=(TEST_DATE,))
        self.date = date
        self.k = 100.0 / scene.sar.mean()
        self.amplitude = scene.sar * self.k
        self.eo = scene.eo
        self.looks = scene.looks
        self.reference = scene.extra["reference"]
        self.noisy = scene.sar ** 2
        self.x, self.norm = log_normalize(self.amplitude)
        scale = self.norm["max"] - self.norm["min"]
        fans = np.load(OUT / f"fans_{date}.npy") * self.k
        self.pilot = (20 * np.log1p(fans) - self.norm["min"]) / scale
        self.pilot_unit = 20.0 / scale            # natural-log amplitude -> normalised units
        self.cache: dict[tuple, np.ndarray] = {}
        self.floor = 1e-3 * float(np.median(self.noisy))
        self.log_ref = np.log(np.maximum(self.reference, self.floor))
        self.edge_ref = M.edge_map(self.log_ref, sigma=1.5, low=0.85, high=0.95, use_quantiles=True)

    def descriptor(self, d: dict) -> np.ndarray:
        key = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in d.items()))
        if key not in self.cache:
            t = TBOG()
            t.filter(sar=self.x, eo=self.eo, **{**d, "sigma_guides": list(d["sigma_guides"]),
                                                "gamma_guides": list(d["gamma_guides"])},
                     sigma_distance=1.0, radius_despeckling=1, n_blocks_despeckling=1)
            self.cache[key] = np.asarray(t.descriptor)
        return self.cache[key]

    def score(self, d: dict, nlm: dict) -> dict:
        t = TBOG()
        sp = nlm["sigma_pilot"]
        out = t.filter(sar=self.x, eo=self.eo, descriptor=self.descriptor(d), radius_descriptor=0, sigma_spatial=0,
                       sigma_guides=[], gamma_guides=[], alpha=0, n_iterations=0, n_blocks_mubf=1,
                       sigma_distance=nlm["sigma_distance"], radius_despeckling=nlm["radius_despeckling"],
                       n_blocks_despeckling=max(4, nlm["radius_despeckling"] // 3),
                       pilot=None if sp is None else self.pilot, sigma_pilot=None if sp is None else sp * self.pilot_unit)
        amplitude = inverse_log_normalize(np.asarray(out)[..., 0], self.norm, looks=self.looks) / self.k
        intensity = np.maximum(amplitude ** 2, self.floor)
        log_i = np.log(intensity)
        return dict(
            psnr_log=M.psnr(self.log_ref, log_i),
            ssim_log=M.ssim(self.log_ref, log_i, data_range=float(self.log_ref.max() - self.log_ref.min())),
            epi_ref=M.epi(self.reference, intensity),
            fom=M.pratt_fom(self.edge_ref, M.edge_map(log_i, sigma=1.5, low=0.85, high=0.95, use_quantiles=True)),
        )


PROBLEMS: list[Problem] = []
LOG: list[dict] = []


def evaluate(d: dict, nlm: dict, stage: str) -> float:
    t0 = time.time()
    per_date = [p.score(d, nlm) for p in PROBLEMS]
    row = {k: float(np.mean([r[k] for r in per_date])) for k in per_date[0]}
    row.update(stage=stage, seconds=round(time.time() - t0, 1),
               **{f"d_{k}": (list(v) if isinstance(v, tuple) else v) for k, v in d.items()},
               **{f"n_{k}": v for k, v in nlm.items()})
    LOG.append(row)
    print(f"[{stage}] psnr={row['psnr_log']:.3f} ssim={row['ssim_log']:.3f} epi={row['epi_ref']:.3f} "
          f"fom={row['fom']:.3f} | {d if stage.startswith('desc') else ''} {nlm}", flush=True)
    return row["psnr_log"]


def best_nlm(d: dict, sigma_ds, radii, pilots, stage: str):
    best = (-np.inf, None)
    for sd, R, sp in itertools.product(sigma_ds, radii, pilots):
        nlm = dict(sigma_distance=sd, radius_despeckling=R, sigma_pilot=sp)
        s = evaluate(d, nlm, stage)
        if s > best[0]:
            best = (s, nlm)
    return best


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PROBLEMS.extend(Problem(date) for date in TUNING_DATES)

    # 0. paper settings
    base_score = evaluate(BASE_DESCRIPTOR, BASE_NLM, "paper")
    base_score_sar = evaluate(BASE_DESCRIPTOR, {**BASE_NLM, "sigma_pilot": 0.35}, "paper+sar")

    # 1. final non-local mean on the paper descriptor
    score, nlm = best_nlm(BASE_DESCRIPTOR, [0.5, 1.0, 1.5, 2.5, 4.0], [10, 20, 35, 50], [None, 0.25, 0.35, 0.5, 0.75], "nlm")
    print("stage 1 best:", score, nlm, flush=True)

    # 2. descriptor parameters, one at a time
    variants = (
        [dict(standardize_features=True)]
        + [dict(radius_descriptor=r) for r in (3, 5, 10)]
        + [dict(sigma_guides=(e, BASE_DESCRIPTOR["sigma_guides"][1])) for e in (0.003, 0.03, 0.1)]
        + [dict(sigma_guides=(BASE_DESCRIPTOR["sigma_guides"][0], s)) for s in (0.003, 0.03, 0.1)]
        + [dict(n_iterations=n) for n in (0, 30)]
        + [dict(alpha=1)]
    )
    improvements = {}
    for change in variants:
        d = {**BASE_DESCRIPTOR, **change}
        factors = [0.25, 0.5, 1.0, 2.0, 4.0]
        s, n = best_nlm(d, [nlm["sigma_distance"] * f for f in factors], [nlm["radius_despeckling"]],
                        [nlm["sigma_pilot"], None] if nlm["sigma_pilot"] else [None, 0.35], f"desc {change}")
        print(f"variant {change}: {s:.3f} (stage-1 best {score:.3f})", flush=True)
        if s > score + 0.02:
            improvements[json.dumps(change, default=list)] = (s, change)

    # 3. combine improving changes (best first, keep if it helps) and refine
    best_d, best_s, best_n = dict(BASE_DESCRIPTOR), score, nlm
    for _, (s_change, change) in sorted(improvements.items(), key=lambda kv: -kv[1][0]):
        merged = dict(best_d)
        for key, value in change.items():
            if key == "sigma_guides":   # combine eo / sar components independently
                merged[key] = tuple(v if v != BASE_DESCRIPTOR[key][i] else merged[key][i] for i, v in enumerate(value))
            else:
                merged[key] = value
        s, n = best_nlm(merged, [best_n["sigma_distance"] * f for f in (0.5, 0.75, 1.0, 1.5, 2.0)],
                        [best_n["radius_despeckling"]],
                        sorted({best_n["sigma_pilot"], 0.25, 0.35, 0.5} - {None}) + [None], f"combine {change}")
        if s > best_s:
            best_d, best_s, best_n = merged, s, n
    s, n = best_nlm(best_d, [best_n["sigma_distance"] * f for f in (0.75, 1.0, 1.25)], [20, 35, 50],
                    [best_n["sigma_pilot"]], "refine")
    if s > best_s:
        best_s, best_n = s, n

    with open(OUT / "tbog_search.csv", "w", newline="") as f:
        keys = sorted({k for r in LOG for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(LOG)
    best = dict(descriptor={**best_d, "sigma_guides": list(best_d["sigma_guides"]),
                            "gamma_guides": list(best_d["gamma_guides"])},
                nlm=best_n, tuning_psnr_log=best_s, paper_psnr_log=base_score, paper_sar_psnr_log=base_score_sar,
                tuning_dates=TUNING_DATES, n_evaluations=len(LOG))
    (OUT / "tbog_best.json").write_text(json.dumps(best, indent=2, default=list))
    print("BEST", json.dumps(best, default=list))


if __name__ == "__main__":
    main()
