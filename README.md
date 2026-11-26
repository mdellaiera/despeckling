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

