# SAR Despeckling Toolkit

This repository contains multiple despeckling baselines and the new method proposed in our article.

## Mamba Installatation (Recommended)

Install mamba following the installation procedure at https://github.com/conda-forge/miniforge.

```bash
$ wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
$ bash Miniforge3-$(uname)-$(uname -m).sh
$ ~/miniforge3/bin/conda init
```

## Conda Installation

If you prefer to install conda instead of mamba, you can refer to the following.

```bash
$ mkdir -p ~/miniconda3
$ wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O
~/miniconda3/miniconda.sh
$ bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
$ rm ~/miniconda3/miniconda.sh
$ source ~/miniconda3/bin/activate
$ conda init
```

## Download the project from GitHub

```bash
$ git clone https://github.com/mdellaiera/despeckling.git
$ cd despeckling
```

The environment created allows to use our method.

## Alternative methods

The method folder includes code or Python wrappers that allow you to reuse methodologies from the literature. Each method can be run using its corresponding environment. For detailed descriptions of each non-deep learning method, please refer to the excellent article [A Tutorial on Speckle Reduction in Synthetic Aperture Radar Images](https://ieeexplore.ieee.org/document/6616053). In addition, an overview of deep learning models can be found at [Deep Learning Methods For Synthetic Aperture Radar Image Despeckling: An Overview Of Trends And Perspectives](https://ieeexplore.ieee.org/document/9416740).

Matlab must be installed on your system to use some of these methods. Python can call matlab code through the Matlab engine. Please follow the installation procedure at https://pypi.org/project/matlabengine/.


| Methods | Input type | Optical-Guided | Deep learning | Article | Code | 
| :------ | :--------: | :------------: | :-----------: | :-----: |:----:|
| PPB     | Amplitude  | No | No | [Iterative Weighted Maximum Likelihood Denoising With Probabilistic Patch-Based Weights](https://ieeexplore.ieee.org/document/5196737) | [Author personal webpage](https://www.charles-deledalle.fr/pages/ppb.php) | 
| BM3D    | Ampltide | No | No | [Image denoising by sparse 3D transform-domain collaborative ltering](https://ieeexplore.ieee.org/document/4271520) | [University website](https://webpages.tuni.fi/foi/GCF-BM3D/) |
| SAR-BM3D | Amplitude | No | No | [A Nonlocal SAR Image Denoising Algorithm Based on LLMMSE Wavelet Shrinkage](https://ieeexplore.ieee.org/document/5989862) | [University website](https://www.grip.unina.it/download/prog/SAR-BM3D/) |
| FANS   | Amplitude | No | No | [Fast Adaptive Nonlocal SAR Despeckling](https://ieeexplore.ieee.org/document/6564458) | [University website](https://www.grip.unina.it/download/prog/FANS/) |
| SAR2SAR | Amplitude | No | Yes | [SAR2SAR: a semi-supervised despeckling algorithm for SAR images](https://ieeexplore.ieee.org/document/9399231) | [GitHub](https://github.com/hi-paris/deepdespeckling) |
| MERLIN   | Complex data | No | Yes | [As if by magic: self-supervised training of deep despeckling networks with MERLIN](https://arxiv.org/abs/2110.13148) | [GitHub](https://github.com/hi-paris/deepdespeckling) |
| Speckle2void | Amplitude | No | Yes | [Speckle2Void: Deep Self-Supervised SAR Despeckling with Blind-Spot Convolutional Neural Networks](https://arxiv.org/abs/2007.02075) | [GitHub](https://github.com/diegovalsesia/speckle2void) |
| GBF    | Amplitude | Yes | No | [Optical-Driven Nonlocal SAR Despeckling](https://doi.org/10.1109/LGRS.2014.2337515) (GRSL 2015; preliminary version: [IGARSS 2014](https://ieeexplore.ieee.org/document/6947286)) | No code available online, it has been re-implemented based on the article |
| GNLM      | Amplitude | Yes | No | [Guided patch-wise nonlocal SAR despeckling](https://arxiv.org/abs/1811.11872) | [University website](https://github.com/grip-unina/GNLM) |
| TBOG | Amplitude | Yes | No | Descriptor-guided despeckling of SAR images (IGARSS 2026) | This repository |
| TBOG-PW | Amplitude | Yes | No | Patch-wise TBOG: texture descriptor × PPB patch distance on the noisy SAR ([docs/tbog_pw.md](docs/tbog_pw.md)) | This repository |
| AEF | Amplitude | Embeddings | No | Same article, guided by AlphaEarth Foundations embeddings | This repository |
| Fuse-MERLIN   | Complex data | Yes | Yes | [SELF-SUPERVISED LEARNING OF MULTI-MODAL COOPERATION FOR SAR DESPECKLING](https://telecom-paris.hal.science/hal-04676452v1/document) | Please contact the main author to obtain filtered images |


## Submodules

```bash
git submodule add https://github.com/hi-paris/deepdespeckling external/deepdespeckling
git submodule add https://github.com/grip-unina/GNLM external/GNLM
git submodule add https://github.com/diegovalsesia/speckle2void external/speckle2void
git submodule add https://github.com/JK-the-Ko/SAR-CAM.git external/SAR-CAM
```

## Project Structure

```
.
├── pyproject.toml            # package definition (src layout)
├── src/despeckling/
│   ├── methods/              # one wrapper per method, loaded lazily: get_method("gbf")
│   ├── ops/                  # shared JAX operators: texture descriptor, MUBF, NLM, ENL, patches
│   ├── metrics/              # evaluation metrics (no-reference, full-reference, information)
│   ├── cli/                  # command-line entry points (tbog)
│   ├── transforms.py         # complex/amplitude/intensity/dB and pre-processing
│   ├── datasets.py           # scene loaders (Village, Changi)
│   ├── config.py, paths.py, io.py
├── configs/methods/          # parameters and external paths of each method
├── envs/                     # conda environments (one per method + eval)
├── external/                 # third-party code (submodules and manual downloads)
├── data/                     # input scenes
├── notebooks/
│   ├── methods/              # run each method on Changi
│   ├── metrics/              # validation of every metric on cases with a known answer
│   └── dev/                  # exploratory notebooks
├── tests/                    # pytest suite (metrics, transforms, GBF core)
├── results/                  # output figures
└── docs/
```

## Installation of the package

Each method has its own conda environment (heavy, conflicting dependencies). Install the
package in editable mode in every environment you use:

```bash
$ conda activate despeckling_<method>
$ pip install -e . --no-deps
```

The metrics, tests and validation notebooks only need numpy and scipy:

```bash
$ mamba env create -f envs/eval.yml
$ conda activate despeckling_eval
$ pip install -e . --no-deps
$ pytest
```

## Usage

```python
from despeckling.methods import get_method
from despeckling.config import load_config
from despeckling.datasets import load_village
from despeckling import metrics
from despeckling.transforms import amplitude_to_intensity

scene = load_village()
cfg = load_config("gbf")
GBF = get_method("gbf")
out = GBF(cfg["external"]["matlab_script_path"]).filter(scene.sar, scene.eo * 255, **cfg["parameters"])

scores = metrics.evaluate(
    amplitude_to_intensity(scene.sar), amplitude_to_intensity(out),
    looks=scene.looks, homogeneous=scene.regions["homogeneous"], optical=scene.eo,
)
```

## Evaluation metrics

`despeckling.metrics` works on **linear intensity**, so that methods returning amplitude,
complex or log-scaled images are compared in the same domain.

| Group | Metrics |
|---|---|
| Speckle suppression | ENL, coefficient of variation, local ENL map, SSI, SMPI, mean preservation |
| Ratio image | mean, variance and ENL of noisy / filtered; M-index (Gomez et al., 2017) |
| Details | ESI (edge save index), EPI (edge preservation index), target-to-clutter ratio |
| Full reference | MSE, PSNR, SSIM, despeckling gain, Pratt's FOM |
| Information | entropy, mutual information, NMI, local NMI maps (optical leakage) |

Each metric is checked against a known answer in `notebooks/metrics/` and `tests/`.

## Results

Village scene (512 × 512, single-look linear amplitude with an RGB optical guide, from the
GNLM repository). All metrics are computed on linear intensity:

- **Flat area of the clip:** ENL and the mean ratio of filtered to noisy intensity (ideal 1).
- **Urban box:** EPI, measured against the noisy image.
- **Whole image:** M-index and ESI.

| Method | Optical | ENL ↑ | Mean ratio (1) | M-index ↓ | EPI (urban) ↑ | ESI-H | Time (s) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| BM3D (homomorphic) |  | 18.4 | 1.091 | 1.43 | 0.879 | 0.684 | 1.5 |
| PPB |  | 77.4 | 1.018 | 4.35 | 0.769 | 0.665 | 12.8 |
| SAR-BM3D |  | 9.1 | 0.999 | 0.27 | 0.928 | 0.632 | 47.9 |
| FANS |  | 77.9 | 1.040 | 2.53 | 0.964 | 0.745 | 8.1 |
| Speckle2Void |  | 34.8 | 0.956 | 3.02 | 0.998 | 0.734 | 3.8 |
| SAR2SAR ⚠️ |  | 1.5 | 1.067 | 3.70 | 0.517 | 2.457 | 0.8 |
| MERLIN ⚠️ |  | 4.2 | 1.456 | 1.91 | 0.449 | 0.906 | 1.5 |
| GBF | ✓ | 85.8 | 0.832 | 2.52 | 0.929 | 0.607 | 54.5 |
| GNLM | ✓ | 223.6 | 1.016 | 5.39 | 0.636 | 0.501 | 22.9 |
| TBOG | ✓ | 2450.4 | 1.032 | 6.87 | 0.403 | 0.107 | 191.5 |
| **TBOG + SAR term** | ✓ | 2447.7 | 1.044 | 4.05 | 0.940 | 0.930 | 164.7 |
| TBOG + fallback | ✓ | 1910.8 | 1.033 | 3.47 | 0.964 | 0.723 | 163.2 |
| TBOG + SAR term + fallback | ✓ | 1033.6 | 1.043 | 3.15 | 0.964 | 0.745 | 165.2 |
| TBOG no MUBF + SAR term | ✓ | 2502.8 | 1.030 | 3.81 | 0.936 | 0.927 | 22.4 |
| TBOG-PW | ✓ | 217.9 | 1.034 | 4.18 | 0.568 | 0.571 | 7.5 |

TBOG variants use the FANS output as SAR reference (`sigma_pilot = 0.35`). MERLIN uses a
synthetic phase because the scene is amplitude only.

![Village outputs](docs/figures/village_outputs.png)

Main findings:

- **SAR-only baselines:** FANS gives the best trade-off (ENL 78, EPI 0.96). SAR-BM3D
  preserves details best (lowest M-index) but smooths little.
- **Optical-guided baselines:** GBF (re-implemented from the paper) reaches ENL 86 with
  EPI 0.93. GNLM smooths more (ENL 224) but loses edges (EPI 0.64).
- **TBOG** gives by far the strongest speckle suppression (ENL 2450). Its final non-local
  mean only uses the optical descriptor, though, so SAR-only structures are averaged away:
  EPI 0.40, and buildings are visible in the ratio image.
- **TBOG + SAR term** also weights pixels by their similarity in a SAR-only despeckled image.
  It keeps the ENL of TBOG (2448), raises EPI to 0.94 and ESI to 0.93, and lowers the M-index
  from 6.87 to 4.05;
  the ratio image no longer shows structure. The ENL soft fallback of GBF gives EPI 0.96
  at a lower ENL.
- **Not working on this scene:** SAR2SAR and MERLIN do not transfer to it (pretrained on
  other sensors; MERLIN needs SLC data). SAR-CAM has no published weights.

Details, ratio images and per-method notes: [docs/results_village.md](docs/results_village.md).

### Sentinel-1 scene with a multitemporal reference

The same village seen by Sentinel-1 (IW GRD VV, 16 July 2017, 10 m, ENL 4.9). The reference
is the mean of the 14 other acquisitions of the same orbit within ±45 days, which allows
full-reference metrics (log-intensity PSNR / SSIM, Pratt's FOM). The optical guide and the
AlphaEarth Foundations embeddings are from the same year, on the same grid.

| Method | Optical | PSNR log (dB) ↑ | SSIM log ↑ | EPI ref ↑ | FOM ↑ | ENL ↑ |
|---|:---:|---:|---:|---:|---:|---:|
| Noisy | | 23.98 | 0.523 | 0.857 | 0.771 | 4.7 |
| BM3D (homomorphic) | | 27.80 | 0.745 | 0.754 | 0.776 | 22 |
| PPB | | 27.95 | 0.743 | 0.845 | 0.757 | 193 |
| SAR-BM3D | | 26.55 | 0.687 | 0.866 | 0.806 | 10 |
| FANS | | 27.71 | 0.723 | 0.734 | 0.744 | 22 |
| GBF | ✓ | 26.42 | 0.671 | 0.854 | 0.607 | 195 |
| GNLM | ✓ | 27.98 | 0.738 | 0.840 | 0.726 | 580 |
| TBOG | ✓ | 26.77 | 0.669 | 0.394 | 0.694 | 239 |
| TBOG + SAR term + fallback | ✓ | 27.45 | 0.702 | 0.731 | 0.727 | 191 |
| TBOG tuned | ✓ | 28.24 | 0.745 | 0.710 | 0.707 | 303 |
| **TBOG-PW** | ✓ | **28.20** | **0.753** | **0.832** | **0.756** | 64 |
| AEF | ✓ | 27.24 | 0.727 | 0.440 | 0.574 | 10 870 |
| **AEF + SAR term** | ✓ | **28.82** | **0.772** | 0.718 | 0.685 | 1 152 |

- **AEF + SAR term is the closest to the reference** (+4.8 dB over the noisy image).
- **TBOG tuned** (tuned on two other dates; the test date is held out) drops the MUBF
  refinement and uses sigma_d = 3 with the SAR term. It gains 1.5 dB over the paper settings,
  beats GNLM / PPB / BM3D and runs 8× faster. See [docs/tbog.md](docs/tbog.md).
- **TBOG-PW** compares SAR patches of the noisy image with the PPB distance instead of
  relying on a FANS reference. It has the same log-PSNR as tuned TBOG with much better
  edges (EPI 0.83, FOM 0.76), beats GNLM on every reference metric, and runs in 4 s without
  MATLAB. See [docs/tbog_pw.md](docs/tbog_pw.md).
- **GRD speckle is spatially correlated** (lag-1 autocorrelation 0.7), so each baseline's
  noise-level L was swept and set to its best value.
- **Not reported here:** the M-index and the intensity despeckling gain are not valid for
  this data, and SAR2SAR, Speckle2Void and MERLIN (trained on single-look TerraSAR-X) are
  not applicable.

Full table and discussion: [docs/results_village_s1.md](docs/results_village_s1.md).
Reproduce with:

```bash
bash experiments/run_all.sh village       # or village_s1
```
