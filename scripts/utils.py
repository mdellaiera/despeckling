import numpy as np
import jax.numpy as jnp
from typing import Tuple, Union, Dict
from scripts.constants import CLIP_dB_MIN, CLIP_dB_MAX, EPS


def T(sar: np.ndarray, expand_dims: bool = False) -> Tuple[np.ndarray, Dict]:
    sar = jnp.array(sar)
    sar = 20. * jnp.log10(jnp.abs(sar) + EPS)
    sar = jnp.clip(sar, CLIP_dB_MIN, CLIP_dB_MAX)
    if sar.ndim == 2 and expand_dims:
        sar = jnp.expand_dims(sar, axis=-1)  # (H, W) -> (H, W, 1)
    return sar


def invT(sar: np.ndarray) -> np.ndarray:
    sar = jnp.array(sar)
    sar = 10. ** (sar / 20.)
    return sar


def c2ap(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a complex image to amplitude.
    
    Arguments:
        image (np.ndarray): A complex-valued image of shape (H, W) or (H, W, C).
    Returns:
        amplitude (np.ndarray): The amplitude representation of the image.
        phase (np.ndarray): The phase representation of the image, or None if the input is not complex.
    """
    amplitude = 20. * np.log10(np.abs(image) + EPS)
    amplitude = np.clip(amplitude, CLIP_dB_MIN, CLIP_dB_MAX)
    if not np.iscomplexobj(image):
        return amplitude, None
    phase = np.angle(image)
    return amplitude, phase


def ap2c(amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Convert amplitude and phase back to complex representation.

    Arguments:
        amplitude (np.ndarray): The amplitude representation of the image.
        phase (np.ndarray): The phase representation of the image, or None.
    Returns:
        image (np.ndarray): A complex-valued image reconstructed from amplitude and phase if phase is provided,
                            otherwise returns the amplitude as is.
    """
    modulus = 10. ** (amplitude / 20.)
    if phase is None:
        return modulus
    return modulus * np.exp(1j * phase)


def rgb2gray(rgb: Union[np.ndarray, jnp.ndarray]) -> Union[np.ndarray, jnp.ndarray]:
    """Convert RGB image to grayscale.
    
    Arguments:
        rgb (Union[np.ndarray, jnp.ndarray]): An RGB image of shape (H, W, 3).
    Returns:
        gray (Union[np.ndarray, jnp.ndarray]): The grayscale representation of the image.
    """
    if isinstance(rgb, np.ndarray):
        return np.dot(rgb[..., :3], np.array([1./3.] * 3))
    return jnp.dot(rgb[..., :3], jnp.array([1./3.] * 3))


def normalize(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Normalize image to [0, 1]."""
    min_val = np.min(image)
    max_val = np.max(image)
    normalized_image = (image - min_val) / (max_val - min_val + EPS)
    return normalized_image, {'normalize_min': min_val, 'normalize_max': max_val}


def standardize(image: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Standardize image to zero mean and unit variance."""
    mean = np.mean(image)
    std = np.std(image)
    standardized_image = (image - mean) / std
    return standardized_image, {'standardize_mean': mean, 'standardize_std': std}


class BaseFilter:
    """Base class for despeckling methods."""

    def  __init__(self):
        pass
    