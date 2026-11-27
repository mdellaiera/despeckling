"""Patch-wise non-local mean guided by a descriptor and a speckle-aware SAR patch distance.

For every pixel p and every candidate q = p + o in a (2R+1) x (2R+1) search window:

    w(p, q) = exp(-||S(p) - S(q)||^2 / (2 sigma_d^2))          descriptor (optical) term
            * exp(-D_ppb(p, q) / h)                              SAR patch term

    D_ppb(p, q) = mean over the (2P+1)^2 patch of  ln(A(p+t)/A(q+t) + A(q+t)/A(p+t)) - ln 2

D_ppb is the per-pixel dissimilarity of Deledalle et al. (PPB, 2009) for amplitude speckle,
shifted so that identical patches have distance 0. It is computed on the *noisy* amplitude,
so no pre-filtered pilot image is needed (as in GNLM, Vitale et al., 2019).

The estimate is the weighted mean of `values` (e.g. intensity, the maximum-likelihood
estimate for speckle). The weight of p itself is set to the largest weight of its
neighbours, a standard choice in patch-wise NLM that avoids the trivial self-match.

Implementation: loop over offsets (jax.lax.scan); for each offset the per-pixel terms are
computed on the whole image and the patch sum is a box filter, so the cost does not depend
on the patch size.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

LN2 = float(np.log(2.0))


def expected_ppb_distance(looks: float, n: int = 400_000, seed: int = 0) -> float:
    """E[ln(A1/A2 + A2/A1) - ln 2] for two independent L-look speckle amplitudes of the
    same reflectivity: the typical per-pixel distance between pure-speckle patches.

    Used to express `h` relative to the speckle level, so that a value tuned at one number
    of looks transfers to another (e.g. 0.035 at L ~ 4.3 is ~0.12 x this expectation).
    """
    rng = np.random.default_rng(seed)
    a1 = np.sqrt(rng.gamma(looks, 1.0 / looks, n))
    a2 = np.sqrt(rng.gamma(looks, 1.0 / looks, n))
    r = a1 / a2
    return float(np.mean(np.log(r + 1.0 / r)) - LN2)


def _offsets(radius: int) -> np.ndarray:
    o = np.array([(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
                  if (dy, dx) != (0, 0)], dtype=np.int32)
    return o


@partial(jax.jit, static_argnames=("radius", "patch_radius", "shape"))
def _patchwise_nlm(values_pad, descriptor_pad, amplitude_pad, offsets, inv_two_sigma2, inv_h,
                   radius: int, patch_radius: int, shape: tuple[int, int]):
    H, W = shape
    R, P = radius, patch_radius
    pad = R + P
    # centre crops
    v0 = values_pad[pad:pad + H, pad:pad + W]
    s0 = descriptor_pad[pad:pad + H, pad:pad + W]
    a0 = amplitude_pad[R:R + H + 2 * P, R:R + W + 2 * P]           # with a P-margin for the patch

    def step(carry, offset):
        num, den, wmax = carry
        dy, dx = offset[0], offset[1]
        vq = jax.lax.dynamic_slice(values_pad, (pad + dy, pad + dx), (H, W))
        sq = jax.lax.dynamic_slice(descriptor_pad, (pad + dy, pad + dx, 0), (H, W, descriptor_pad.shape[-1]))
        aq = jax.lax.dynamic_slice(amplitude_pad, (R + dy, R + dx), (H + 2 * P, W + 2 * P))

        d_desc = jnp.sum((s0 - sq) ** 2, axis=-1)
        ratio = a0 / aq
        d_pix = jnp.log(ratio + 1.0 / ratio) - LN2                   # >= 0, 0 when equal
        d_patch = jax.lax.reduce_window(d_pix, 0.0, jax.lax.add, (2 * P + 1, 2 * P + 1), (1, 1), "VALID")
        d_patch = d_patch / (2 * P + 1) ** 2

        w = jnp.exp(-d_desc * inv_two_sigma2 - d_patch * inv_h)
        return (num + w * vq, den + w, jnp.maximum(wmax, w)), None

    init = (jnp.zeros((H, W)), jnp.zeros((H, W)), jnp.zeros((H, W)))
    (num, den, wmax), _ = jax.lax.scan(step, init, offsets)
    return num, den, wmax, v0


def patchwise_nlm(
    values: np.ndarray,
    descriptor: np.ndarray,
    amplitude: np.ndarray,
    sigma_distance: float,
    h: float,
    radius: int = 20,
    patch_radius: int = 3,
    return_weight_sum: bool = False,
    self_weight: str = "max",
):
    """Patch-wise descriptor-guided non-local mean (see module docstring).

    Parameters
    ----------
    values:     (H, W) image to average (e.g. intensity, or log-amplitude).
    descriptor: (H, W, D) per-pixel descriptor (texture descriptor, embeddings, ...).
                Use sigma_distance = inf to disable the descriptor term.
    amplitude:  (H, W) noisy linear amplitude used for the SAR patch distance.
                Use h = inf to disable the SAR term.
    radius:     half-size R of the search window.
    patch_radius: half-size P of the SAR patches (0 = single pixels).
    self_weight: weight of the pixel itself: "max" (largest neighbour weight, the usual
                 patch-wise NLM choice) or "one" (its exact patch-match weight, 1). "one"
                 keeps isolated bright scatterers, which have no similar neighbour.
    """
    if self_weight not in ("max", "one"):
        raise ValueError(f"`self_weight` must be 'max' or 'one', got {self_weight!r}.")
    values = np.asarray(values, dtype=np.float32)
    descriptor = np.asarray(descriptor, dtype=np.float32)
    if descriptor.ndim == 2:
        descriptor = descriptor[..., None]
    amplitude = np.asarray(amplitude, dtype=np.float32)
    if not (values.shape == amplitude.shape == descriptor.shape[:2]):
        raise ValueError(f"Shapes differ: values {values.shape}, descriptor {descriptor.shape}, amplitude {amplitude.shape}.")
    H, W = values.shape
    floor = max(1e-6 * float(np.median(amplitude[amplitude > 0])) if np.any(amplitude > 0) else 1e-6, 1e-12)
    amplitude = np.maximum(amplitude, floor)

    pad = radius + patch_radius
    values_pad = np.pad(values, pad, mode="reflect")
    descriptor_pad = np.pad(descriptor, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    amplitude_pad = np.pad(amplitude, pad, mode="reflect")

    inv_two_sigma2 = 0.0 if not np.isfinite(sigma_distance) else 1.0 / (2.0 * sigma_distance ** 2)
    inv_h = 0.0 if not np.isfinite(h) else 1.0 / h
    num, den, wmax, v0 = (np.asarray(x, dtype=np.float64) for x in _patchwise_nlm(
        jnp.asarray(values_pad), jnp.asarray(descriptor_pad), jnp.asarray(amplitude_pad),
        jnp.asarray(_offsets(radius)), jnp.float32(inv_two_sigma2), jnp.float32(inv_h),
        radius=radius, patch_radius=patch_radius, shape=(H, W)))
    wself = np.where(wmax > 0, wmax, 1.0) if self_weight == "max" else np.ones_like(wmax)
    weight_sum = den + wself
    out = (num + wself * v0) / weight_sum
    return (out, np.asarray(weight_sum)) if return_weight_sum else out
