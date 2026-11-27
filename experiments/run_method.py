"""Run one despeckling method on a scene and save its output.

Usage (in the method's conda environment, with PYTHONPATH=src or the package installed):
    python experiments/run_method.py <method> [--scene village|village_s1]

Scenes
------
village     GNLM clip T1: TerraSAR-X spotlight, single-look, ~1.24 m, 2008, Rosenheim.
village_s1  Sentinel-1 IW GRD (VV, ENL ~4.9) of the same village, 16 July 2017, with a
            multitemporal reference (experiments/sentinel1/download_scene.py).

The output is saved as linear amplitude in results/<scene>/<method>.npz with the run time
and the parameters, so that every method is evaluated in the same domain.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from despeckling.config import load_config
from despeckling.datasets import Scene, load_sentinel1_scene, load_village
from despeckling.methods import get_method
from despeckling.paths import DATA_DIR, RESULTS_DIR

TBOG_COMMON = dict(radius_descriptor=7, sigma_spatial=5, gamma_guides=[1.0, 1.0], alpha=5, n_iterations=100,
                   n_blocks_mubf=10, radius_despeckling=50, n_blocks_despeckling=20)


@dataclass
class SceneSetup:
    load: Callable[[], Scene]
    methods: tuple[str, ...]
    tbog: dict                                   # Table I preset of the IGARSS 2026 paper
    embeddings: Callable[[Scene], np.ndarray] | None = None
    amplitude_scale: float | None = None         # rescale amplitude to this mean before filtering
    filter_looks: dict | None = None             # per-method noise-level L of the filters (default: scene.looks)
    overrides: dict = field(default_factory=dict)


def _village_embeddings(scene: Scene) -> np.ndarray:
    # registered to the clip by experiments/village/register_aef.py
    return np.load(DATA_DIR / "village_embeddings_2017.npz")["embeddings"]


SCENES = {
    "village": SceneSetup(
        load=load_village,
        methods=("bm3d", "ppb", "sarbm3d", "fans", "gnlm", "gbf", "sar2sar", "merlin", "speckle2void", "tbog", "tbog_pw",
                 "aef"),
        tbog=dict(TBOG_COMMON, sigma_guides=[0.001, 0.01], sigma_distance=5),          # Table I, Village
        embeddings=_village_embeddings,
        overrides={"merlin": dict(model_name="stripmap", synthetic_phase=True)},
    ),
    "village_s1": SceneSetup(
        load=lambda: load_sentinel1_scene("village", 2017),
        # SAR2SAR, Speckle2Void and MERLIN were trained on single-look TerraSAR-X data
        # (MERLIN needs SLC): not applicable to multilooked, calibrated GRD backscatter.
        methods=("bm3d", "ppb", "sarbm3d", "fans", "gnlm", "gbf", "tbog", "tbog_pw", "aef"),
        tbog=dict(TBOG_COMMON, sigma_guides=[0.01, 0.01], sigma_distance=1.5),         # Table I, Changi (S1)
        embeddings=lambda scene: scene.extra["embeddings"],
        # sigma0 amplitudes are ~0.1-1; MATLAB filters and log1p pre-processing expect
        # DN-like values, so the amplitude is scaled to a mean of 100 (outputs scaled back).
        amplitude_scale=100.0,
        # GRD speckle is spatially correlated (lag-1 autocorrelation ~0.7 in both axes), so
        # it carries fewer independent looks than its ENL (4.9). Per-method L chosen by a
        # sweep L in {1, 2, 3, 4.9} maximising log-PSNR against the multitemporal reference
        # (best case for each baseline). Methods not listed use the measured ENL; the
        # bias corrections (BM3D, TBOG, AEF) always use the measured ENL.
        filter_looks={"bm3d": 2.0, "ppb": 2.0, "sarbm3d": 1.0, "fans": 2.0},
    ),
}

# Variants: SAR term in the final non-local mean and/or ENL soft fallback, using the FANS
# output of the same scene as SAR-only reference (run `fans` first).
VARIANTS = {
    "tbog_sar": ("tbog", dict(sigma_pilot=0.35)),
    "tbog_fallback": ("tbog", dict(fallback=True)),
    "tbog_sar_fallback": ("tbog", dict(sigma_pilot=0.35, fallback=True)),
    "aef_sar": ("aef", dict(sigma_pilot=0.35)),
    # Tuned on Sentinel-1 (experiments/tuning/tune_tbog.py, dates 2017-06-10 and 2017-08-21,
    # test date excluded): no MUBF refinement, sigma_d = 3, SAR term sigma_pilot = 0.25.
    "tbog_tuned": ("tbog", dict(n_iterations=0, sigma_distance=3.0, sigma_pilot=0.25)),
    # Structural change only (no MUBF + SAR term), scene preset otherwise: transfer check.
    "tbog_nomubf_sar": ("tbog", dict(n_iterations=0, sigma_pilot=0.35)),
    # TBOG-PW ablation: SAR patches only (no optical descriptor term)
    "tbog_pw_sar_only": ("tbog_pw", dict(sigma_distance=float("inf"))),
}
SAR_REFERENCE = "fans"
AEF_SETTINGS = dict(sigma_distance=0.2, radius_despeckling=50, n_blocks=20)   # Table I, embeddings


def method_config(name: str) -> dict:
    try:
        return load_config(name)
    except ImportError:  # pyyaml not installed in this environment
        return {"parameters": {}, "external": {}}


def run(name: str, scene_name: str, filter_looks_override: float | None = None, tag: str = "") -> dict:
    setup = SCENES[scene_name]
    base, variant = VARIANTS.get(name, (name, {}))
    if name.startswith("tbog_pw") and name not in VARIANTS:
        base, variant = "tbog_pw", {}
    if base not in setup.methods:
        raise SystemExit(f"{name} is not run on {scene_name} (see SCENES in {__file__}).")

    scene = setup.load()
    k = setup.amplitude_scale / scene.sar.mean() if setup.amplitude_scale else 1.0
    sar, eo, looks = scene.sar * k, scene.eo, scene.looks
    filter_looks = filter_looks_override or (setup.filter_looks or {}).get(base) or looks
    out_dir = RESULTS_DIR / scene_name

    cfg = method_config(base)
    ext = cfg["external"]
    params = {**cfg["parameters"], **setup.overrides.get(base, {}), **variant}
    if "L" in params:                        # noise level of the filters
        params["L"] = filter_looks
    if "sigma_pilot" in params or params.get("fallback"):
        params["sar_reference"] = np.load(out_dir / f"{SAR_REFERENCE}.npz")["amplitude"] * k

    Method = get_method(base)
    t0 = time.time()
    if base == "bm3d":
        out = Method().filter(sar, domain="log", L=filter_looks, bias_looks=looks, sigma_psd=None)
    elif base in ("ppb", "sarbm3d", "fans"):
        out = Method(matlab_script_path=ext["matlab_script_path"]).filter(sar, **params)
    elif base == "gnlm":
        out = Method(matlab_script_path=ext["matlab_script_path"]).filter(sar, eo * 255.0, **params)
    elif base == "gbf":
        out = Method(ext["matlab_script_path"]).filter(sar, eo * 255.0, **params)
    elif base in ("sar2sar", "merlin"):
        out = Method(ext["project_path"]).filter(sar, **params)
    elif base == "speckle2void":
        out = Method(ext["checkpoint_path"], ext["libraries_path"]).filter(sar, **params)
    elif base == "tbog":
        params = {**setup.tbog, **variant, **{k_: v for k_, v in params.items() if k_ == "sar_reference"}}
        out = Method().filter_amplitude(sar, eo, looks=looks, debias=True, **params)
    elif base == "tbog_pw":
        params = {**cfg["parameters"], **variant}
        out = Method().filter(sar, eo, looks=looks, **params)
    elif base == "aef":
        params = {**AEF_SETTINGS, **variant, **{k_: v for k_, v in params.items() if k_ == "sar_reference"}}
        out = Method().filter_amplitude(sar, setup.embeddings(scene), looks=looks, **params)
    else:
        raise KeyError(base)
    elapsed = time.time() - t0

    amplitude = np.abs(np.squeeze(np.asarray(out))).astype(np.float64) / k
    params.pop("sar_reference", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}{tag}.npz", amplitude=amplitude, seconds=elapsed,
                        params=json.dumps({**params, "looks": looks, "filter_looks": filter_looks, "amplitude_scale": k},
                                          default=str))
    summary = dict(scene=scene_name, method=name + tag, filter_looks=filter_looks, seconds=round(elapsed, 1), shape=amplitude.shape,
                   mean_ratio=round(float(amplitude.mean() / scene.sar.mean()), 4), nan=int(np.isnan(amplitude).sum()))
    print("RESULT", json.dumps(summary, default=str))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method")
    parser.add_argument("--scene", default="village", choices=sorted(SCENES))
    parser.add_argument("--filter-looks", type=float, default=None, help="override the noise-level L of the filters")
    parser.add_argument("--tag", default="", help="suffix of the output file name")
    args = parser.parse_args()
    run(args.method, args.scene, args.filter_looks, args.tag)
