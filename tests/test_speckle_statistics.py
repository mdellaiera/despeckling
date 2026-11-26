"""Speckle statistics used by the wrappers (homomorphic BM3D, MERLIN synthetic phase)."""
import numpy as np
import pytest
from scipy.special import digamma, polygamma


@pytest.mark.parametrize("looks", [1, 2, 4])
def test_log_amplitude_std_and_bias(looks):
    """BM3D(domain="log"): std of log-amplitude = sqrt(trigamma(L))/2, mean bias = (digamma(L) - ln L)/2."""
    rng = np.random.default_rng(0)
    reflectivity = 7.0
    intensity = reflectivity * rng.gamma(looks, 1.0 / looks, 2_000_000)
    log_amp = 0.5 * np.log(intensity)
    assert log_amp.std() == pytest.approx(np.sqrt(polygamma(1, looks)) / 2, rel=0.01)
    bias = (digamma(looks) - np.log(looks)) / 2
    assert log_amp.mean() - 0.5 * np.log(reflectivity) == pytest.approx(bias, abs=0.002)


def test_rayleigh_amplitude_with_uniform_phase_gives_independent_gaussian_iq():
    """MERLIN(synthetic_phase=True): A * exp(i phi), A Rayleigh and phi uniform, is a circular Gaussian SLC."""
    rng = np.random.default_rng(1)
    amplitude = np.sqrt(rng.exponential(2.0, 1_000_000))       # E[A^2] = 2
    z = amplitude * np.exp(1j * rng.uniform(-np.pi, np.pi, amplitude.size))
    re, im = z.real, z.imag
    assert re.mean() == pytest.approx(0, abs=0.005)
    assert re.var() == pytest.approx(1.0, rel=0.01) and im.var() == pytest.approx(1.0, rel=0.01)
    assert np.corrcoef(re, im)[0, 1] == pytest.approx(0, abs=0.003)
    # Gaussian marginals: excess kurtosis ~ 0
    assert ((re - re.mean()) ** 4).mean() / re.var() ** 2 - 3 == pytest.approx(0, abs=0.03)
