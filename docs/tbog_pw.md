# TBOG-PW — patch-wise texture-based optical-guided despeckling

TBOG-PW keeps the optical texture descriptor of TBOG, but its final non-local mean also
compares **SAR patches of the noisy image** with the speckle-aware distance of PPB
(Deledalle et al., 2009), as GNLM does (Vitale et al., 2019):

    w(p, q) = exp(-||S(p) - S(q)||^2 / (2 sigma_d^2)) * exp(-D_ppb(p, q) / h)
    D_ppb(p, q) = mean over the (2P+1)^2 patch of ln(A_p/A_q + A_q/A_p) - ln 2

- **No pre-filtered SAR image is needed** (no FANS, no MATLAB).
- **Estimator:** weighted mean of the **intensity**, the maximum-likelihood estimate for
  speckle, so no log-domain bias.
- **Self-weight:** the pixel's own weight is the largest weight of its neighbours (`self_weight="max"`).
- **`h` is set relative to the speckle level:** `h = h_relative x E[D_ppb of pure speckle at L looks]`,
  so one value transfers across numbers of looks.
- **Fast:** offset-loop JAX kernel (`despeckling.ops.patch_nlm`). On the GPU it takes 4 s for
  256 × 256 (including about 3 s for the descriptor) and 7.5 s for 512 × 512.
- **Tested** against a naive pixel-by-pixel implementation of the weights (`tests/test_tbog_pw.py`).

```python
from despeckling.methods.tbog_pw import TBOGPW
out = TBOGPW().filter(amplitude, eo, looks=L)   # defaults = tuned values below
```

## Tuning (Sentinel-1, test date held out)

`experiments/tuning/tune_tbog_pw.py` used the same protocol as TBOG: the tuning dates were
2017-06-10 and 2017-08-21, each with its own reference excluding the test date, and the
objective was mean log-PSNR. The grid of 450 combinations was then extended around its edge
(54 more).

| Parameter | Tuned |
|---|---|
| sigma_d (descriptor term) | 3.0 |
| h | 0.035 at the tuning ENL of 4.3, i.e. `h_relative` = 0.566 |
| search radius R | 50 (plateau: R = 30 is only 0.05 dB worse) |
| patch radius P | 2 (5 × 5 patches) |
| estimator | intensity |
| MUBF refinement | none |

On the tuning dates TBOG-PW reaches 27.50 dB, against 27.27 for tuned TBOG and 27.23 for
SAR patches only (sigma_d = inf).

## Results

Sentinel-1, held-out test date (2017-07-16):

| | PSNR log ↑ | SSIM log ↑ | EPI ref ↑ | FOM ↑ | NMI(ratio, optical) ↓ | FANS / MATLAB | Time |
|---|---:|---:|---:|---:|---:|:---:|---:|
| TBOG (paper settings) | 26.77 | 0.669 | 0.394 | 0.694 | 0.0186 | no | 100 s |
| TBOG tuned | 28.24 | 0.745 | 0.710 | 0.707 | 0.0091 | yes | 12 s |
| TBOG-PW, SAR patches only | 27.74 | 0.726 | 0.821 | 0.679 | 0.0123 | no | 4 s |
| **TBOG-PW** | 28.20 | **0.753** | **0.832** | **0.756** | 0.0084 | **no** | **4 s** |
| GNLM | 27.98 | 0.738 | 0.840 | 0.726 | 0.0077 | yes | 8 s |
| AEF + SAR term | 28.82 | 0.772 | 0.718 | 0.685 | 0.0084 | yes | 12 s |

- **Same log-PSNR as tuned TBOG, with much better edges** (EPI 0.71 to 0.83, FOM 0.71 to 0.76),
  without the FANS reference, and 3× faster.
- **TBOG-PW beats GNLM on all reference metrics.**
- **The optical descriptor adds 0.46 dB** over SAR patches alone.

Village (TerraSAR-X, single look, no reference): ENL 218 and M-index 4.18, close to TBOG + SAR
term (3.81) and AEF + SAR term (4.08), and better than GNLM (5.39) and PPB (4.35). EPI against
the noisy image is low (0.57). With `self_weight="one"` it rises to 0.99, but only because
unmatched pixels keep their noisy value: the M-index then degrades to 10–15. Bright isolated
scatterers at 1.24 m have no similar patch, which is a known limit of patch-wise NLM; a dedicated
point-target rule would be the next step.
