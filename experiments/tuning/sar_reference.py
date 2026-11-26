"""FANS outputs (SAR-only reference for the SAR term of TBOG) for the tuning dates.

Run in despeckling_fans:  python experiments/tuning/sar_reference.py
"""
import numpy as np

from despeckling.config import load_config
from despeckling.datasets import load_sentinel1_scene
from despeckling.methods import get_method
from despeckling.paths import RESULTS_DIR

TUNING_DATES = ("2017-06-10", "2017-08-21")
TEST_DATE = "2017-07-16"
FILTER_LOOKS = 2.0   # same as experiments/run_method.py for village_s1

if __name__ == "__main__":
    out_dir = RESULTS_DIR / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("fans")
    fans = get_method("fans")(matlab_script_path=cfg["external"]["matlab_script_path"])
    for date in TUNING_DATES:
        scene = load_sentinel1_scene("village", 2017, target=date, exclude=(TEST_DATE,))
        k = 100.0 / scene.sar.mean()
        out = np.abs(np.squeeze(fans.filter(scene.sar * k, L=FILTER_LOOKS))) / k
        np.save(out_dir / f"fans_{date}.npy", out)
        print("saved", date, "n_ref", int(scene.extra["n_reference"]), "looks", round(scene.looks, 2))
