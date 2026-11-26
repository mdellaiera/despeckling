from __future__ import annotations

import jax
import jax.numpy as jnp
from tqdm import tqdm
import logging
from despeckling.ops.patches import extract_patches, compute_indices_from_n_blocks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def despeckle(
        sar: jnp.ndarray, 
        descriptor: jnp.ndarray, 
        sigma_distance: float, 
        radius_despeckling: int, 
        n_blocks: int,
        pilot: jnp.ndarray | None = None,
        sigma_pilot: float | None = None) -> jnp.ndarray:
    """
    Despeckling function.
    
    Parameters
    sar : jnp.ndarray
        Input SAR image of shape (H, W, 1).
    descriptor : jnp.ndarray
        Texture descriptor tensor of shape (H, W, D) where D is the number of descriptors.
    sigma_distance : float
        Standard deviation for the Gaussian kernel used in similarity computation.
    radius_despeckling : int
        Radius to consider neighboring pixels.
    n_blocks : int
        Number of blocks for processing the image in parallel.
    pilot : jnp.ndarray, optional
        Pre-filtered SAR image of shape (H, W, 1), in the same domain as `sar` (e.g. a
        SAR-only despeckled image, log-normalised like `sar`). When given, the weights are
        multiplied by exp(-(pilot(q) - pilot(p))^2 / (2 sigma_pilot^2)), so that pixels are
        averaged only if they are also similar in the SAR domain. This keeps SAR-only
        structures (buildings, bright scatterers) that the optical descriptor cannot see.
    sigma_pilot : float, optional
        Standard deviation of the SAR term, in the units of `pilot`.

    Returns
    jnp.ndarray
        Filtered SAR image of shape (H, W, 1).
    """
    H, W, _ = descriptor.shape
    kernel_size = 2 * radius_despeckling + 1  # k = 2 * r + 1

    # Pad the input arrays to handle borders
    pad_width = ((radius_despeckling, radius_despeckling), (radius_despeckling, radius_despeckling), (0, 0))
    descriptor_pad = jnp.pad(descriptor.copy(), pad_width, mode='reflect')  # (H+2*r, W+2*r, D)
    sar_pad = jnp.pad(sar.copy(), pad_width, mode='reflect')  # (H+2*r, W+2*r, 1)
    use_pilot = pilot is not None
    if use_pilot:
        if sigma_pilot is None or sigma_pilot <= 0:
            raise ValueError("`sigma_pilot` must be positive when `pilot` is given.")
        pilot_pad = jnp.pad(jnp.asarray(pilot, dtype=sar_pad.dtype).reshape(sar.shape), pad_width, mode='reflect')

    # Compute start and end indices for memory efficiency
    start_indices, end_indices = compute_indices_from_n_blocks(n_blocks, H, W, padding=radius_despeckling)

    sar_filtered = jnp.zeros_like(sar_pad)  # Initialize output tensor

    # Iterate over the blocks
    progress_bar = tqdm(total=len(start_indices), desc="Despeckling", unit="block")
    for start_index, end_index in zip(start_indices, end_indices):
        # Extract windows (patches) for all spatial locations
        descriptor_patches = extract_patches(descriptor_pad, kernel_size, start_index, end_index)   # (H', W', k, k, D)
        sar_patches = extract_patches(sar_pad, kernel_size, start_index, end_index)  # (H', W', k, k, 1)

        descriptor_centers = descriptor_patches[..., radius_despeckling, radius_despeckling, :][..., None, None, :]  # Centers are located at (r, r)

        # Compute similarity map
        difference = descriptor_patches - descriptor_centers # (H', W', k, k, D)
        distsq = jnp.sum((difference)**2, axis=-1) 
        similarity_map = jnp.exp(-distsq / (2 * sigma_distance ** 2))[..., None]
        if use_pilot:
            pilot_patches = extract_patches(pilot_pad, kernel_size, start_index, end_index)  # (H', W', k, k, 1)
            pilot_centers = pilot_patches[..., radius_despeckling, radius_despeckling, :][..., None, None, :]
            similarity_map = similarity_map * jnp.exp(-(pilot_patches - pilot_centers) ** 2 / (2 * sigma_pilot ** 2))
        Z = 1 / similarity_map.sum(axis=(-3, -2))  # (H', W')

        # Filtering
        update_block = (similarity_map * sar_patches).sum(axis=(-3, -2)) * Z  # (H', W', 1)

        # Update only the current block
        sar_filtered = jax.lax.dynamic_update_slice(sar_filtered, update_block, start_index + (0,))  
        progress_bar.update(1)
    progress_bar.close()
    
    # Remove padding
    return sar_filtered[radius_despeckling:-radius_despeckling, radius_despeckling:-radius_despeckling, :]
