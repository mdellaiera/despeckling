# Sentinel-1 village scene with a multitemporal reference

The village of the GNLM clip T1 (47.8899° N, 12.1243° E, near Rosenheim), seen by
Sentinel-1 on 16 July 2017. The grid is 256 × 256 pixels at 10 m.

| | |
|---|---|
| Noisy input | IW GRD, VV, linear σ⁰ (`COPERNICUS/S1_GRD_FLOAT`), descending relative orbit 95, measured ENL 4.9 |
| Reference | mean of the 14 other acquisitions of the same orbit within ±45 days (ENL ≈ 126 on its homogeneous block) |
| Optical guide | Sentinel-2 L2A median RGB, May–September 2017 |
| Embeddings | AlphaEarth Foundations 2017 (64 bands) |

Reproduce:

```bash
conda run -n gee python experiments/sentinel1/download_scene.py --project <gcp-project> --year 2017
bash experiments/run_all.sh village_s1
```

| Method | ENL ↑ | mean ratio (1) | SSI ↓ | ratio mean (1) | ratio ENL (1) | EPI urban ↑ | ESI-H | NMI(ratio, optical) ↓ | PSNR log (dB) ↑ | SSIM log ↑ | EPI ref ↑ | FOM ↑ | time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Noisy (L≈4.9) | 4.7 | 1.000 | 1.000 | — | — | — | 1.000 | — | 23.98 | 0.523 | 0.857 | 0.771 | — |
| BM3D (homomorphic) | 22.3 | 1.043 | 0.457 | 0.933 | 9.844 | 0.864 | 0.471 | 0.0070 | 27.80 | 0.745 | 0.754 | 0.776 | 0.6 |
| PPB | 193.4 | 0.994 | 0.155 | 0.987 | 6.071 | 0.907 | 0.404 | 0.0078 | 27.95 | 0.743 | 0.845 | 0.757 | 6.5 |
| SAR-BM3D | 10.3 | 1.003 | 0.673 | 0.973 | 18.621 | 0.948 | 0.599 | 0.0059 | 26.55 | 0.687 | 0.866 | 0.806 | 14.7 |
| FANS | 21.6 | 1.113 | 0.464 | 0.876 | 9.832 | 0.781 | 0.469 | 0.0072 | 27.71 | 0.723 | 0.734 | 0.744 | 4.5 |
| GBF (optical) | 194.9 | 0.970 | 0.155 | 1.030 | 4.916 | 0.927 | 0.417 | 0.0088 | 26.42 | 0.671 | 0.854 | 0.607 | 16.2 |
| GNLM (optical) | 580.3 | 0.971 | 0.090 | 1.020 | 5.199 | 0.894 | 0.336 | 0.0077 | 27.98 | 0.738 | 0.840 | 0.726 | 8.0 |
| TBOG (optical) | 238.6 | 1.061 | 0.140 | 0.939 | 4.808 | 0.453 | 0.526 | 0.0186 | 26.77 | 0.669 | 0.394 | 0.694 | 99.8 |
| TBOG + SAR term (optical) | 197.6 | 1.057 | 0.154 | 0.934 | 5.360 | 0.771 | 0.555 | 0.0179 | 27.29 | 0.698 | 0.704 | 0.720 | 106.6 |
| TBOG + fallback (optical) | 232.9 | 1.059 | 0.141 | 0.940 | 4.835 | 0.771 | 0.525 | 0.0178 | 26.99 | 0.676 | 0.720 | 0.713 | 108.7 |
| TBOG + SAR term + fallback (optical) | 191.1 | 1.056 | 0.156 | 0.935 | 5.387 | 0.788 | 0.538 | 0.0163 | 27.45 | 0.702 | 0.731 | 0.727 | 104.1 |
| TBOG no MUBF + SAR term (optical) | 140.8 | 1.028 | 0.182 | 0.957 | 5.875 | 0.814 | 0.552 | 0.0181 | 27.69 | 0.740 | 0.767 | 0.763 | 11.8 |
| TBOG tuned (optical) | 303.3 | 1.050 | 0.124 | 0.938 | 5.788 | 0.746 | 0.383 | 0.0091 | 28.24 | 0.745 | 0.710 | 0.707 | 12.0 |
| TBOG-PW, SAR patches only | 29.6 | 1.009 | 0.397 | 0.958 | 10.236 | 0.909 | 0.352 | 0.0123 | 27.74 | 0.726 | 0.821 | 0.679 | 4.3 |
| TBOG-PW (optical) | 63.8 | 1.014 | 0.270 | 0.954 | 8.229 | 0.917 | 0.459 | 0.0084 | 28.20 | 0.753 | 0.832 | 0.756 | 4.4 |
| AEF (optical) | 10870.5 | 1.026 | 0.021 | 0.974 | 4.682 | 0.428 | 0.187 | 0.0106 | 27.24 | 0.727 | 0.440 | 0.574 | 9.5 |
| AEF + SAR term (optical) | 1151.5 | 1.026 | 0.064 | 0.966 | 5.168 | 0.771 | 0.300 | 0.0084 | 28.82 | 0.772 | 0.718 | 0.685 | 11.7 |

- **Homogeneous block** (chosen automatically on the reference): ENL, mean ratio, SSI and ratio statistics.
- **Urban box** (rows 110–210, columns 100–190): EPI.
- **Against the reference:** PSNR and SSIM on log-intensity, EPI against the reference, and Pratt's FOM between Canny edge maps of the log images (quantile thresholds).

![outputs](figures/village_s1_outputs.png)

## Points specific to this scene

- **The speckle is spatially correlated.** The noisy/reference ratio has a lag-1
  autocorrelation of 0.70 in both directions (multilooking and terrain-correction resampling).
  Filters that assume white speckle with L = 4.9 barely smooth. Each filter's noise-level L
  was therefore swept over {1, 2, 3, 4.9}, and the value with the best log-PSNR was kept:
  BM3D 2, PPB 2, SAR-BM3D 1, FANS 2, GNLM 4.9, GBF 4.9 (insensitive). This gives each
  baseline its best case against the reference (oracle tuning). The bias corrections still
  use the measured ENL.
- **M-index and despeckling gain are not reported** for this scene. The M-index gives 19 to
  the reference itself, because its structure term assumes white speckle. On intensity,
  61 % of the noisy MSE comes from 1 % of the pixels (bright scatterers), so the
  log-domain PSNR and SSIM are used instead.
- **SAR2SAR, Speckle2Void and MERLIN are not run.** They were trained on single-look
  TerraSAR-X data, and MERLIN needs SLC data.
- **TBOG uses the Changi parameters of Table I**, AEF uses Table I's σ_d = 0.2 and R = 50,
  and the SAR term uses the FANS output with σ_pilot = 0.35.
- **Log metrics floor intensities** at 10⁻³ × the median of the noisy image. FANS can leave a
  few zero-valued pixels on the image border.

## Results

- **AEF + SAR term** is closest to the reference: log-PSNR 28.82 dB (+4.8 dB over the noisy
  image) and SSIM 0.772, both the best. Field parcels and the village are sharp. Native 10 m
  embeddings of the same year are the setting AEF was designed for.
- **GNLM (27.98), PPB (27.95) and BM3D (27.80)** come next. PPB and BM3D only reach these
  scores after the L sweep.
- **AEF alone over-smooths across structures** (ENL 10 870, EPI 0.44, FOM 0.57). The SAR term
  restores the edges (EPI 0.72) while keeping ENL above 1 000.
- **TBOG with the paper parameters (26.8–27.5 dB) is below GNLM.** It has the highest optical
  leakage (NMI 0.018) and patchy artefacts. **Tuned TBOG** (tuned on two other dates, see
  `docs/tbog.md`: no MUBF refinement, sigma_d = 3, SAR term sigma_pilot = 0.25) reaches
  **28.24 dB / SSIM 0.745** on the test date. That is above GNLM, PPB and BM3D and second only
  to AEF + SAR term, with half the optical leakage, and it runs in 12 s instead of 100 s.
- **GBF** has a good EPI against the reference (0.85) but the lowest FOM (0.61): it creates
  edges from the optical image that are not in the reference.
- **TBOG-PW** (patch-wise TBOG, `docs/tbog_pw.md`) reaches 28.20 dB / SSIM 0.753 with the best
  edges of the optical-guided methods except GNLM's EPI (EPI-ref 0.832, FOM 0.756), and needs
  no pre-filtered SAR reference.
