# Baselines on the Village scene

Village: 512 × 512 single-look linear amplitude with an 8-bit RGB optical guide (GNLM
repository, `clip_T1.mat`). Reproduce with:

```bash
bash experiments/run_all.sh village        # each method in its own conda env, then evaluate
```

All metrics are on **linear intensity**:
- **On the homogeneous area of the clip:** ENL, mean ratio, SSI, ratio mean and ratio ENL.
- **On the urban box (rows 128–320, columns 192–416):** EPI, against the noisy image.
- **On the whole image:** M-index, ESI and NMI.

Ideal values: mean ratio 1, ratio mean 1, ratio ENL = L = 1.

| Method | ENL ↑ | mean ratio (1) | SSI ↓ | ratio mean (1) | ratio ENL (1) | M-index ↓ | EPI urban ↑ | ESI-H | NMI(ratio, optical) ↓ | time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Noisy (L≈1.0) | 1.1 | 1.000 | 1.000 | — | — | — | — | 1.000 | — | — |
| BM3D (homomorphic) | 18.4 | 1.091 | 0.243 | 0.850 | 1.405 | 1.43 | 0.879 | 0.684 | 0.0010 | 1.5 |
| PPB | 77.4 | 1.018 | 0.118 | 0.930 | 1.294 | 4.35 | 0.769 | 0.665 | 0.0015 | 12.8 |
| SAR-BM3D | 9.1 | 0.999 | 0.345 | 0.897 | 1.900 | 0.27 | 0.928 | 0.632 | 0.0013 | 47.9 |
| FANS | 77.9 | 1.040 | 0.118 | 0.937 | 1.205 | 2.53 | 0.964 | 0.745 | 0.0020 | 8.1 |
| SAR2SAR | 1.5 | 1.067 | 0.846 | 0.897 | 2.798 | 3.70 | 0.517 | 2.457 | 0.0030 | 0.8 |
| MERLIN* | 4.2 | 1.456 | 0.511 | 0.688 | 1.595 | 1.91 | 0.449 | 0.906 | 0.0012 | 1.5 |
| Speckle2Void | 34.8 | 0.956 | 0.177 | 0.983 | 1.440 | 3.02 | 0.998 | 0.734 | 0.0013 | 3.8 |
| GBF (optical) | 85.8 | 0.832 | 0.113 | 1.147 | 1.265 | 2.52 | 0.929 | 0.607 | 0.0032 | 54.5 |
| GNLM (optical) | 223.6 | 1.016 | 0.070 | 0.971 | 1.146 | 5.39 | 0.636 | 0.501 | 0.0021 | 22.9 |
| TBOG (optical) | 2450.4 | 1.032 | 0.021 | 0.970 | 1.082 | 6.87 | 0.403 | 0.107 | 0.0023 | 191.5 |
| TBOG + SAR term (optical) | 2447.7 | 1.044 | 0.021 | 0.953 | 1.106 | 4.05 | 0.940 | 0.930 | 0.0030 | 164.7 |
| TBOG + fallback (optical) | 1910.8 | 1.033 | 0.024 | 0.965 | 1.100 | 3.47 | 0.964 | 0.723 | 0.0024 | 163.2 |
| TBOG + SAR term + fallback (optical) | 1033.6 | 1.043 | 0.032 | 0.950 | 1.120 | 3.15 | 0.964 | 0.745 | 0.0023 | 165.2 |
| TBOG no MUBF + SAR term (optical) | 2502.8 | 1.030 | 0.021 | 0.966 | 1.106 | 3.81 | 0.936 | 0.927 | 0.0031 | 22.4 |
| TBOG-PW, SAR patches only | 80.8 | 0.962 | 0.116 | 0.988 | 1.247 | 7.40 | 0.446 | 0.177 | 0.0035 | 7.6 |
| TBOG-PW (optical) | 217.9 | 1.034 | 0.071 | 0.922 | 1.236 | 4.18 | 0.568 | 0.571 | 0.0022 | 7.5 |
| AEF (optical) | 455.1 | 0.947 | 0.049 | 1.059 | 1.081 | 6.45 | -0.008 | 0.003 | 0.0056 | 23.2 |
| AEF + SAR term (optical) | 3425.9 | 1.017 | 0.018 | 0.978 | 1.107 | 4.08 | 0.938 | 0.748 | 0.0022 | 25.6 |

\* MERLIN with a synthetic uniform phase (Village is amplitude only), stripmap weights.
TBOG variants use the FANS output as SAR reference, `sigma_pilot = 0.35` (see `docs/tbog.md`).
AEF uses the 2017 embeddings (10 m) registered to the clip with `experiments/village/register_aef.py`
(rotation −11°, pixel size 1.24 m, NCC 0.64 with Sentinel-2): each embedding pixel covers ~8 × 8 clip
pixels, so AEF alone blurs all structures (EPI ≈ 0); with the SAR term it reaches ENL 3426 and EPI 0.94.

![AEF registration](figures/village_aef_registration.png)

![outputs](figures/village_outputs.png)
![ratio images](figures/village_ratio_images.png)

## Status of each baseline

| Method | Status | Notes |
|---|---|---|
| BM3D | ✅ | Homomorphic mode (`domain="log"`): sigma = sqrt(trigamma(L))/2 and the log bias is removed. Clean ratio image. |
| PPB | ✅ | Strong smoothing (ENL 77); slight structure in the ratio image along edges. |
| SAR-BM3D | ✅ | Best M-index (0.27), mild smoothing (ENL 9). |
| FANS | ✅ | ENL 78 with the best EPI among the non-guided methods. |
| Speckle2Void | ✅ | Fixed: the model works on **intensity** with norm = 1e5, clip = 5e5 (it was given amplitude with norm = 100). ENL 35, EPI ≈ 1. |
| TBOG | ✅ | Run end to end from linear amplitude with `filter_amplitude` (log-normalisation, Table I parameters, log-bias correction). |
| GBF | ✅ | Matches the paper (Verdoliva et al., 2015). The guided filter averages amplitude, so flat areas are ~17 % darker in intensity (mean ratio 0.83). |
| GNLM | ✅ | ENL 224. |
| SAR2SAR | ⚠️ Runs, poor transfer | Zero-valued pixels made the network output explode (values above 5e7); the input is now clipped to the training range. It still barely denoises this sensor (ENL 1.5) and boosts bright targets. |
| MERLIN | ⚠️ Approximate | Needs SLC data. With a synthetic phase it runs but denoises weakly (ENL 4.2), shows patch-grid artefacts and has a mean bias. Needs real SLC data. |
| SAR-CAM | ❌ | No pretrained weights are published ("Add pretrained models" is still a to-do in the upstream README). It would need training. |
| Fuse-MERLIN | — | Not implemented. |

## Observations on TBOG (IGARSS 2026 settings)

- **Speckle suppression is by far the strongest** (ENL 2440). But the M-index (7.1), EPI (0.40) and ESI (0.06) are the worst of all methods, and the ratio image shows building structure. In this metric set, TBOG removes real detail together with the speckle.
- **Radiometric bias (fixed):** TBOG averages in the log domain, which estimates the geometric mean, biased low by exp((digamma(L) - ln L)/2) = 0.749 in amplitude for L = 1. Without correction the intensity mean ratio was 0.58. `TBOG.filter_amplitude(..., looks=L, debias=True)` removes the known bias, giving 1.03 with no other metric changed (ENL, EPI and NMI are invariant to a constant gain).
- **Fixed by the SAR-aware options:** adding a SAR term to the final non-local mean keeps
  ENL at about 2450 while EPI rises from 0.40 to 0.94, ESI from 0.11 to 0.93 and the M-index
  falls from 6.87 to 4.05; the ratio image no longer shows buildings. The ENL fallback to
  FANS in man-made areas gives the best EPI (0.96), at the cost of a lower ENL when combined.
- **Sweep of `sigma_pilot`** (FANS reference): 0.15 → ENL 244, ESI 1.20 (pilot edges injected);
  0.25 → ENL 1067, EPI 0.96; **0.35 → ENL 2448, EPI 0.94**; 0.5 → ENL 3530, EPI 0.91;
  0.75 → ENL 3240, EPI 0.86. With SAR-BM3D as reference the pilot is too noisy (ENL < 50).
- **ENL on its own favours over-smoothing.** Reporting M-index, EPI and the ratio image next to it gives a fairer comparison than ENL / SD / EPI alone (Table II of the paper).
