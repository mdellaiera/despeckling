# TBOG — texture-based optical-guided despeckling

Dellaiera & Mouthaan, "Descriptor-guided despeckling of SAR images", IGARSS 2026.

## Environment

```bash
$ mamba env create -f envs/tbog.yml
$ conda activate despeckling_tbog
$ pip install -e . --no-deps
```

## Inputs

* SAR amplitude pre-processed with `despeckling.transforms.log_normalize`
  (20·log1p(|a|), then min–max scaled to [0, 1]).
* Optical RGB image in [0, 1]. The texture descriptor is computed in Lab-CIE; the
  optical guide of the MUBF is the RGB average.

## Python API

```python
from despeckling.methods.tbog import TBOG

# linear single-look amplitude in, linear amplitude out (pre-processing and bias correction included)
out = TBOG().filter_amplitude(amplitude, eo, looks=1, debias=True, radius_descriptor=7, sigma_spatial=5,
                              sigma_guides=[0.001, 0.01], gamma_guides=[1.0, 1.0], alpha=5, n_iterations=100,
                              n_blocks_mubf=10, sigma_distance=5, radius_despeckling=50, n_blocks_despeckling=20)
```

TBOG averages in the log domain, which estimates the geometric mean of the speckle and is
biased low (factor 0.749 in amplitude for L = 1). `debias=True` removes this known bias
(`despeckling.transforms.inverse_log_normalize(..., looks=L)`).

## Keeping SAR-only structures

The final non-local mean (eq. 11) weights pixels by the optical descriptor only, so
SAR-only structures (buildings, bright scatterers) are averaged with pixels that merely
look similar in the optical image. Two options of `filter_amplitude` fix this, both
using a SAR-only despeckled image (`sar_reference`, e.g. FANS):

* `sigma_pilot`: multiplies the weights by exp(-(ln p(q) - ln p(p))^2 / (2 sigma^2)), with p the
  SAR reference. 0.35 (~3 dB) keeps the ENL of TBOG and restores the edges.
* `fallback=True`: f * TBOG + (1 - f) * sar_reference with the ENL soft classification of
  Verdoliva et al. (2015), so that man-made areas come from the SAR-only filter.

```python
fans = ...  # FANS output on the same image (linear amplitude)
out = TBOG().filter_amplitude(amplitude, eo, looks=1, sar_reference=fans, sigma_pilot=0.35, **params)
```

Village (results in `docs/results_village.md`):

| | ENL | M-index | EPI (urban) | ESI-H |
|---|---:|---:|---:|---:|
| TBOG | 2450 | 6.87 | 0.40 | 0.11 |
| + SAR term (sigma_pilot = 0.35) | 2448 | 4.05 | 0.94 | 0.93 |
| + fallback | 1911 | 3.47 | 0.96 | 0.72 |
| + both | 1034 | 3.15 | 0.96 | 0.75 |

## Command line (Table I of the paper)

```bash
# Village
$ tbog --input_path data/data_village.npz --output_path results/tbog/output_village.npz \
    --radius_descriptor 7 --sigma_spatial 5 \
    --sigma_luminance_eo 0.001 --sigma_luminance_sar 0.01 \
    --alpha 5 --n_iterations 100 --sigma_distance 5 --radius_despeckling 50 --n_blocks 20

# Changi
$ tbog --input_path data/data_changi.npz --output_path results/tbog/output_changi.npz \
    --radius_descriptor 7 --sigma_spatial 5 \
    --sigma_luminance_eo 0.01 --sigma_luminance_sar 0.01 \
    --alpha 5 --n_iterations 100 --sigma_distance 1.5 --radius_despeckling 50 --n_blocks 20
```

The input file must contain the keys `sar` (pre-processed as above) and `eo`. The Village
file can be created from the GNLM clip:

```python
import numpy as np
from despeckling.datasets import load_village
from despeckling.transforms import log_normalize

scene = load_village()
sar, _ = log_normalize(scene.sar)
np.savez("data/data_village.npz", sar=sar, eo=scene.eo)
```

## Known discrepancy with the paper

`despeckling/ops/texture.py` computes `feature_vector / feature_vector.std(...)` without
assigning the result, so the features are **not** standardised, although Sec. III-A says
they are. The published sigma_d values were tuned with this behaviour; fixing it requires
re-tuning sigma_d.
