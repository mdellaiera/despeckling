"""Tests of the patch-wise non-local mean (ops.patch_nlm) and of TBOG-PW."""
import numpy as np
import pytest
from scipy import ndimage

jax = pytest.importorskip("jax")

from despeckling.ops.patch_nlm import patchwise_nlm  # noqa: E402


def naive_patchwise_nlm(values, descriptor, amplitude, sigma_distance, h, radius, patch_radius):
    """Direct implementation of the weights, pixel by pixel (reference for the fast kernel)."""
    H, W = values.shape
    pad = radius + patch_radius
    v = np.pad(values, pad, mode="reflect")
    s = np.pad(descriptor, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    a = np.pad(amplitude, pad, mode="reflect")
    out = np.zeros((H, W))
    P = patch_radius
    for i in range(H):
        for j in range(W):
            pi, pj = i + pad, j + pad
            num = den = wmax = 0.0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dy == 0 and dx == 0:
                        continue
                    qi, qj = pi + dy, pj + dx
                    d_desc = np.sum((s[pi, pj] - s[qi, qj]) ** 2)
                    pa = a[pi - P:pi + P + 1, pj - P:pj + P + 1]
                    qa = a[qi - P:qi + P + 1, qj - P:qj + P + 1]
                    r = pa / qa
                    d_patch = np.mean(np.log(r + 1 / r) - np.log(2))
                    w = np.exp(-d_desc / (2 * sigma_distance ** 2) - d_patch / h)
                    num += w * v[qi, qj]
                    den += w
                    wmax = max(wmax, w)
            out[i, j] = (num + wmax * v[pi, pj]) / (den + wmax)
    return out


def test_matches_naive_implementation():
    rng = np.random.default_rng(0)
    amplitude = np.sqrt(rng.exponential(1.0, (10, 11))) + 0.05
    values = amplitude ** 2
    descriptor = rng.standard_normal((10, 11, 3))
    fast = patchwise_nlm(values, descriptor, amplitude, sigma_distance=1.5, h=0.3, radius=2, patch_radius=1)
    slow = naive_patchwise_nlm(values, descriptor, amplitude, 1.5, 0.3, radius=2, patch_radius=1)
    np.testing.assert_allclose(fast, slow, rtol=2e-4)


def test_no_guidance_is_a_box_filter():
    """sigma_d = h = inf: uniform weights, centre weight 1 -> mean over the search window."""
    rng = np.random.default_rng(1)
    values = rng.random((32, 32))
    out = patchwise_nlm(values, np.zeros((32, 32, 1)), np.ones((32, 32)), np.inf, np.inf, radius=3, patch_radius=2)
    np.testing.assert_allclose(out, ndimage.uniform_filter(values, 7, mode="mirror"), rtol=1e-5)


def test_constant_image_is_unchanged():
    values = np.full((24, 24), 3.0)
    out = patchwise_nlm(values, np.random.default_rng(2).random((24, 24, 4)), np.full((24, 24), 2.0), 1.0, 0.1, 4, 2)
    np.testing.assert_allclose(out, values, rtol=1e-6)


def test_sar_patch_term_keeps_edges_without_optical_help():
    """Step edge visible only in the SAR: the patch term alone must not mix the two sides."""
    rng = np.random.default_rng(3)
    reflectivity = np.ones((64, 64))
    reflectivity[:, 32:] = 16.0                     # 12 dB step
    amplitude = np.sqrt(reflectivity * rng.gamma(4, 1 / 4, reflectivity.shape))
    out = patchwise_nlm(amplitude ** 2, np.zeros((64, 64, 1)), amplitude, np.inf, 0.05, radius=8, patch_radius=3)
    assert out[:, 4:26].mean() == pytest.approx(1.0, rel=0.1)
    assert out[:, 38:60].mean() == pytest.approx(16.0, rel=0.1)
    assert out[:, 4:26].std() < 0.5 * (amplitude[:, 4:26] ** 2).std()


def test_tbog_pw_intensity_estimator_is_unbiased():
    pytest.importorskip("skimage")
    from despeckling.methods.tbog_pw import TBOGPW

    rng = np.random.default_rng(4)
    reflectivity = np.ones((48, 48))
    reflectivity[24:] = 9.0
    eo = np.zeros((48, 48, 3))
    eo[24:] = 0.8
    amplitude = np.sqrt(reflectivity * rng.exponential(1.0, reflectivity.shape))
    out = TBOGPW().filter(amplitude, eo, looks=1, sigma_distance=3.0, h=0.3, radius_search=6, patch_radius=2,
                          radius_descriptor=3)
    for rows, r in ((slice(4, 20), 1.0), (slice(28, 44), 9.0)):
        assert (out[rows, 4:44] ** 2).mean() == pytest.approx(r, rel=0.15)
