"""Known-answer tests for despeckling.metrics (same cases as notebooks/metrics/)."""
import numpy as np
import pytest
from scipy import ndimage

from despeckling import metrics as M

rng = np.random.default_rng(0)


def speckle(shape, looks, seed=0):
    """L-look intensity speckle: Gamma(L, 1/L), mean 1, variance 1/L."""
    return np.random.default_rng(seed).gamma(looks, 1.0 / looks, shape)


# --- no-reference ---------------------------------------------------------------

@pytest.mark.parametrize("looks", [1, 4, 16])
def test_enl_of_pure_speckle_equals_looks(looks):
    assert M.enl(speckle((512, 512), looks)) == pytest.approx(looks, rel=0.03)


@pytest.mark.parametrize("looks", [1, 4])
def test_cv_of_pure_speckle(looks):
    assert M.coefficient_of_variation(speckle((512, 512), looks)) == pytest.approx(1 / np.sqrt(looks), rel=0.02)


def test_enl_region_selects_pixels():
    x = np.ones((10, 10))
    x[:5] = speckle((5, 10), 1)
    assert M.enl(x, (slice(5, 10), slice(None))) > 1e6  # constant region


def test_mean_preservation_and_ssi():
    noisy = 5 * speckle((256, 256), 1)
    assert M.mean_preservation(noisy, 0.9 * noisy) == pytest.approx(0.9)
    assert M.ssi(noisy, noisy) == pytest.approx(1.0)
    assert M.ssi(noisy, np.full_like(noisy, noisy.mean())) == pytest.approx(0.0, abs=1e-9)
    assert M.smpi(noisy, noisy) == pytest.approx(1.0)


def test_ratio_image_of_ideal_filter_is_pure_speckle():
    looks = 4
    clean = np.ones((256, 256))
    clean[:, 128:] = 10
    noisy = clean * speckle(clean.shape, looks)
    stats = M.ratio_statistics(noisy, clean)
    assert stats["mean"] == pytest.approx(1.0, abs=0.01)
    assert stats["var"] == pytest.approx(1 / looks, rel=0.03)
    assert stats["enl"] == pytest.approx(looks, rel=0.03)


def test_m_index_ranks_ideal_below_blurring_filter():
    looks = 1
    texture = np.exp(ndimage.gaussian_filter(rng.standard_normal((256, 256)), 2) * 3)
    noisy = texture * speckle(texture.shape, looks)
    ideal = M.m_index(noisy, texture, looks)
    oversmoothed = M.m_index(noisy, ndimage.gaussian_filter(texture, 4), looks)  # detail removed
    constant = M.m_index(noisy, np.full_like(noisy, noisy.mean()), looks)       # everything removed
    assert ideal["M"] < 0.5
    assert oversmoothed["M"] > 5 * ideal["M"]
    assert constant["M"] > 5 * ideal["M"]


def test_glcm_homogeneity_bounds():
    assert M.glcm_homogeneity(np.zeros((32, 32)) + np.arange(32)[None, :] * 0) == pytest.approx(1.0)
    assert 0 < M.glcm_homogeneity(rng.random((64, 64))) < 1


def test_esi_and_epi_known_values():
    x = rng.random((128, 128))
    assert M.esi(x, x) == pytest.approx(1.0)
    assert M.esi(x, 3 * x) == pytest.approx(3.0)
    assert M.esi(x, np.zeros_like(x)) == pytest.approx(0.0)
    assert M.epi(x, x) == pytest.approx(1.0)
    assert M.epi(x, 2 * x + 5) == pytest.approx(1.0)
    assert M.epi(x, -x) == pytest.approx(-1.0)


def test_target_to_clutter():
    img = np.ones((50, 50))
    target = np.zeros_like(img, dtype=bool)
    target[20:22, 20:22] = True
    img[target] = 101
    assert M.target_to_clutter(img, target, ~target) == pytest.approx(20 * np.log10(101) / 2)


# --- full reference -------------------------------------------------------------

def test_mse_psnr_constant_offset():
    ref = rng.random((64, 64))
    assert M.mse(ref, ref + 0.1) == pytest.approx(0.01)
    assert M.psnr(ref, ref + 0.1, data_range=1.0) == pytest.approx(20.0)


def test_ssim_matches_skimage():
    skm = pytest.importorskip("skimage.metrics")
    a = rng.random((128, 128))
    b = ndimage.gaussian_filter(a, 1) + 0.05 * rng.random(a.shape)
    expected = skm.structural_similarity(a, b, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    assert M.ssim(a, b, data_range=1.0) == pytest.approx(expected, abs=1e-6)
    assert M.ssim(a, a, data_range=1.0) == pytest.approx(1.0)


def test_despeckling_gain():
    ref = rng.random((64, 64))
    assert M.despeckling_gain(ref, ref + 0.1, ref + 0.1) == pytest.approx(0.0, abs=1e-6)
    assert M.despeckling_gain(ref, ref + 0.2, ref + 0.1) == pytest.approx(10 * np.log10(4))


@pytest.mark.parametrize("shift, expected", [(0, 1.0), (1, 1 / (1 + 1 / 9)), (3, 0.5)])
def test_pratt_fom_shifted_line(shift, expected):
    ref = np.zeros((64, 64), dtype=bool)
    ref[:, 30] = True
    det = np.zeros_like(ref)
    det[:, 30 + shift] = True
    assert M.pratt_fom(ref, det) == pytest.approx(expected)


# --- information ----------------------------------------------------------------

def test_mi_of_identical_discrete_variable_is_its_entropy():
    x = rng.integers(0, 4, 100_000).astype(float)
    assert M.mutual_information(x, x, bins=4) == pytest.approx(np.log(4), abs=1e-3)
    assert M.normalized_mutual_information(x, x, bins=4) == pytest.approx(1.0)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_mi_of_bivariate_gaussian(rho):
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 400_000)
    exact = -0.5 * np.log(1 - rho**2)
    assert M.mutual_information(z[:, 0], z[:, 1], bins=64) == pytest.approx(exact, abs=0.01)


def test_mi_invariant_to_monotonic_transform():
    x = rng.random(50_000)
    y = x + 0.1 * rng.random(50_000)
    a = M.normalized_mutual_information(x, y, bins=32)
    b = M.normalized_mutual_information(np.exp(3 * x), y, bins=32)
    assert b == pytest.approx(a, abs=0.05)  # not exact: bins are equal-width in each domain


# --- evaluate ----------------------------------------------------------------------

def test_evaluate_ideal_filter():
    looks = 1
    clean = np.ones((128, 128))
    clean[:, 64:] = 5
    noisy = clean * speckle(clean.shape, looks)
    region = (slice(0, 128), slice(0, 60))
    out = M.evaluate(noisy, clean, looks, homogeneous=region, reference=clean, optical=clean)
    assert out["ratio_mean"] == pytest.approx(1.0, abs=0.03)
    assert out["ratio_enl"] == pytest.approx(looks, rel=0.1)
    assert out["mean_preservation"] == pytest.approx(1.0, rel=0.05)
    assert out["despeckling_gain"] > 10
    assert out["nmi_ratio_optical"] < 0.01
