"""Run one despeckling method on the Village scene and save its output.

Usage (in the method's conda environment):
    python experiments/village/run_method.py <method>

The output is saved as linear amplitude in results/village/<method>.npz, together with
the run time and the parameters used, so that every method is evaluated in the same domain.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from despeckling.config import load_config
from despeckling.datasets import load_village
from despeckling.methods import get_method
from despeckling.paths import RESULTS_DIR
from despeckling.transforms import inverse_log_normalize, log_normalize

# Scene-specific settings. Village is single-look linear amplitude; the optical guide
# is 8-bit RGB (scaled to [0, 255] for GBF / GNLM, whose parameters assume that range).
SETTINGS = {
    "bm3d": dict(domain="log", L=1, sigma_psd=None),
    "ppb": dict(),
    "sarbm3d": dict(),
    "fans": dict(),
    "gnlm": dict(),
    "gbf": dict(),
    "sar2sar": dict(),
    "merlin": dict(model_name="stripmap", synthetic_phase=True),
    "speckle2void": dict(),
    # Table I (Village) of the IGARSS 2026 paper; given in full so the run does not need
    # pyyaml in the TBOG environment.
    "tbog": dict(radius_descriptor=7, sigma_spatial=5, sigma_guides=[0.001, 0.01], gamma_guides=[1.0, 1.0],
                 alpha=5, n_iterations=100, n_blocks_mubf=10, sigma_distance=5, radius_despeckling=50,
                 n_blocks_despeckling=20),
}


def method_config(name: str) -> dict:
    try:
        return load_config(name)
    except ImportError:  # pyyaml not installed in this environment
        return {"parameters": {}, "external": {}}


def run(name: str) -> dict:
    scene = load_village()
    sar, eo = scene.sar, scene.eo
    cfg = method_config(name)
    params = {**cfg["parameters"], **SETTINGS[name]}
    ext = cfg["external"]
    Method = get_method(name)

    t0 = time.time()
    if name == "bm3d":
        out = Method().filter(sar, **params)
    elif name in ("ppb", "sarbm3d", "fans"):
        out = Method(matlab_script_path=ext["matlab_script_path"]).filter(sar, **params)
    elif name == "gnlm":
        out = Method(matlab_script_path=ext["matlab_script_path"]).filter(sar, eo * 255.0, **params)
    elif name == "gbf":
        out = Method(ext["matlab_script_path"]).filter(sar, eo * 255.0, **params)
    elif name in ("sar2sar", "merlin"):
        out = Method(ext["project_path"]).filter(sar, **params)
    elif name == "speckle2void":
        out = Method(ext["checkpoint_path"], ext["libraries_path"]).filter(sar, **params)
    elif name == "tbog":
        sar_log, norm = log_normalize(sar)
        out = Method().filter(sar=sar_log, eo=eo, **params)
        out = inverse_log_normalize(np.asarray(out), norm)
    else:
        raise KeyError(name)
    elapsed = time.time() - t0

    amplitude = np.abs(np.squeeze(np.asarray(out))).astype(np.float64)
    RESULTS_DIR.joinpath("village").mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "village" / f"{name}.npz"
    np.savez_compressed(path, amplitude=amplitude, seconds=elapsed, params=json.dumps(params, default=str))
    summary = dict(method=name, seconds=round(elapsed, 1), shape=amplitude.shape,
                   mean_ratio=round(float(amplitude.mean() / sar.mean()), 4), nan=int(np.isnan(amplitude).sum()))
    print("RESULT", json.dumps(summary, default=str))
    return summary


if __name__ == "__main__":
    run(sys.argv[1])
