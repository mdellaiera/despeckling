"""Reading and writing images (.npy, .npz, .mat)."""
from __future__ import annotations

import os

import numpy as np
import scipy.io

SUPPORTED_FORMATS = (".npy", ".npz", ".mat")
KEY_INPUT_EO = "eo"
KEY_INPUT_SAR = "sar"
KEY_OUTPUT_SAR = "sar_despeckled"
KEY_INPUT_EMBEDDINGS = "embeddings"


def read_image(input_path: str | os.PathLike, key: str) -> np.ndarray:
    """Read the array stored under `key` in a .npy/.npz/.mat file."""
    input_path = str(input_path)
    if input_path.endswith((".npy", ".npz")):
        data = np.load(input_path)
    elif input_path.endswith(".mat"):
        data = scipy.io.loadmat(input_path)
    else:
        raise ValueError(f"Unsupported file format. Use {SUPPORTED_FORMATS} files.")
    if key not in data:
        raise ValueError(f"Input file must contain '{key}' key.")
    return data[key]


def prepare_output_directory(output_path: str | os.PathLike) -> None:
    """Create the parent directory of `output_path`."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)


def save_image(output_path: str | os.PathLike, image: np.ndarray, key: str) -> None:
    """Save `image` under `key` in a .npy/.npz/.mat file."""
    output_path = str(output_path)
    extension = os.path.splitext(output_path)[1]
    if extension not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file format. Use {SUPPORTED_FORMATS} files.")
    if extension in (".npy", ".npz"):
        np.savez_compressed(output_path, **{key: image})
    else:
        scipy.io.savemat(output_path, {key: image})
