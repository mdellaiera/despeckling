"""Tests for transforms, configs and the MATLAB-free parts of GBF."""
import numpy as np
import pytest

from despeckling import transforms as T
from despeckling.methods.gbf import guided_bilateral_filter, mean_enl, soft_classification


def test_complex_amplitude_phase_roundtrip():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
    a, p = T.c2ap(z)
    np.testing.assert_allclose(T.ap2c(a, p), z)


def test_db_roundtrip():
    a = np.array([0.1, 1.0, 10.0])
    np.testing.assert_allclose(T.db_to_amplitude(T.amplitude_to_db(a, clip=None)), a, rtol=1e-8)
    np.testing.assert_allclose(T.amplitude_to_db(np.array([1.0, 10.0]), clip=None), [0.0, 20.0], atol=1e-8)


def test_log_normalize_roundtrip():
    a = np.random.default_rng(1).rayleigh(100, (32, 32))
    x, params = T.log_normalize(a)
    assert x.min() == pytest.approx(0) and x.max() == pytest.approx(1)
    np.testing.assert_allclose(T.inverse_log_normalize(x, params), a, rtol=1e-6)


def test_load_config_resolves_paths():
    pytest.importorskip("yaml")
    from despeckling.config import load_config
    from despeckling.paths import REPO_ROOT

    cfg = load_config("gbf")
    assert cfg["parameters"]["window_radius"] == 15
    assert cfg["external"]["matlab_script_path"].startswith(str(REPO_ROOT))


def test_guided_filter_keeps_constant_image():
    v = np.full((32, 32), 3.0)
    o = np.random.default_rng(0).random((32, 32, 3))
    np.testing.assert_allclose(guided_bilateral_filter(v, o, 0.005, 0.02, 0.1, radius=5), v)


def test_guided_filter_follows_optical_edges():
    rng = np.random.default_rng(0)
    clean = np.ones((64, 64))
    clean[:, 32:] = 4.0
    optical = (clean[..., None] > 2).astype(float) * 255 * np.ones((1, 1, 3))
    noisy = clean * np.sqrt(rng.exponential(1.0, clean.shape))
    out = guided_bilateral_filter(noisy, optical, 0.005, 0.02, 0.1, radius=7)
    # Strong optical term: no mixing across the edge, and speckle reduced on each side.
    assert out[:, :28].mean() < 1.2 and out[:, 36:].mean() > 3.0
    assert out[:, :28].std() < 0.5 * noisy[:, :28].std()


def test_mean_enl_and_sigmoid():
    rng = np.random.default_rng(0)
    intensity = rng.exponential(1.0, (256, 256))
    assert mean_enl(intensity, [7, 15, 31]).mean() == pytest.approx(1.0, abs=0.15)
    assert soft_classification(np.array([0.64]), 7, 0.64)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("looks", [1, 4])
def test_inverse_log_normalize_removes_log_domain_bias(looks):
    """Averaging log_normalize(A) over speckle estimates the geometric mean; looks=L undoes it."""
    from scipy.special import digamma

    rng = np.random.default_rng(0)
    reflectivity = 1e4                                     # A >> 1, so ln(1 + A) ~ ln A
    amplitude = np.sqrt(reflectivity * rng.gamma(looks, 1.0 / looks, (512, 512)))
    x, params = T.log_normalize(amplitude)
    averaged = np.full_like(x, x.mean())                   # ideal log-domain smoother
    biased = T.inverse_log_normalize(averaged, params)
    corrected = T.inverse_log_normalize(averaged, params, looks=looks)
    expected_ratio = np.exp((digamma(looks) - np.log(looks)) / 2)   # 0.749 for L = 1
    assert biased.mean() / np.sqrt(reflectivity) == pytest.approx(expected_ratio, rel=0.01)
    assert corrected.mean() / np.sqrt(reflectivity) == pytest.approx(1.0, rel=0.01)


def test_homogeneity_map_separates_speckle_from_structure():
    """f ~ 0.9 on fully developed speckle (ENL ~ 1), f ~ 0 on strongly heterogeneous areas."""
    from despeckling.ops.soft_classification import homogeneity_map

    rng = np.random.default_rng(0)
    reflectivity = np.ones((256, 256))
    reflectivity[:, 128:] = 1.0 + 200.0 * (rng.random((256, 128)) < 0.02)   # sparse bright scatterers
    f = homogeneity_map(reflectivity * rng.exponential(1.0, reflectivity.shape))
    assert f[:, 20:90].mean() > 0.8
    assert f[:, 160:240].mean() < 0.1


def test_load_sentinel1_scene_reference_and_looks(tmp_path, monkeypatch):
    """Synthetic stack: reference ~ reflectivity, measured looks ~ ENL of each date."""
    import despeckling.datasets as D

    rng = np.random.default_rng(0)
    looks, T = 4.4, 12
    reflectivity = np.ones((64, 64)); reflectivity[:, 32:] = 5.0
    stack = reflectivity * rng.gamma(looks, 1 / looks, (T, 64, 64))
    dates = (np.datetime64("2017-06-01") + 6 * np.arange(T)).astype(str)
    np.savez(tmp_path / "toy_s1_2017.npz", sar_stack=stack, dates=dates, eo=np.zeros((64, 64, 3)),
             embeddings=np.zeros((64, 64, 64)))
    monkeypatch.setattr(D, "DATA_DIR", tmp_path)

    scene = D.load_sentinel1_scene("toy", 2017, window_days=90)
    assert int(scene.extra["n_reference"]) == T - 1
    np.testing.assert_allclose(scene.extra["reference"][:, 5:28].mean(), 1.0, rtol=0.02)
    # ratio ENL: L * (residual reference speckle) -> slightly below L
    assert 3.5 < scene.looks < 4.6
    assert scene.sar.shape == (64, 64)
