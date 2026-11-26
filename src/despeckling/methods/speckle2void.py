from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from despeckling.methods.base import BaseFilter


class Speckle2Void(BaseFilter):
    """Wrapper around the Speckle2Void despeckling method."""

    name = "speckle2void"

    def __init__(
        self,
        checkpoint_path: str | Path,
        libraries_path: str | Path,
    ):
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.libraries_path = Path(libraries_path).resolve()

        # A TF1 checkpoint is a prefix: model.ckpt-N.{index,meta,data-*}.
        if not self.checkpoint_path.with_name(self.checkpoint_path.name + ".index").exists():
            raise FileNotFoundError(
                f"Speckle2Void checkpoint not found: {self.checkpoint_path}"
            )

        if not self.libraries_path.exists():
            raise FileNotFoundError(
                f"Speckle2Void libraries path not found: {self.libraries_path}"
            )

    def filter(
        self,
        sar: np.ndarray,
        norm: float = 100000.0,
        clip: float = 500000.0,
    ) -> np.ndarray:
        """Apply Speckle2Void despeckling.

        The released checkpoint was trained on TerraSAR-X **intensity** (|z|^2) of
        decorrelated SLC data, normalised by `norm` = 1e5, with values above `clip` = 5e5
        treated as point targets (values of the prediction notebook).

        Parameters
        ----------
        sar:
            Linear amplitude or complex SAR image, shape (H, W) or (H, W, 1).
        norm, clip:
            Intensity normalisation and clipping used by the model.

        Returns
        -------
        np.ndarray
            Despeckled amplitude (sqrt of the predicted intensity), same shape as the input.
        """
        if not isinstance(sar, np.ndarray):
            raise TypeError(f"`sar` must be a numpy array, got {type(sar)}.")

        if norm <= 0:
            raise ValueError(f"`norm` must be positive, got {norm}.")

        original_shape = sar.shape
        sar = np.squeeze(sar)

        if sar.ndim != 2:
            raise ValueError(
                f"Speckle2Void expects SAR to be 2D after squeezing, got shape {sar.shape}."
            )

        libraries_parent = self.libraries_path.parent

        for path in [libraries_parent, self.libraries_path]:
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

        from Speckle2Void import Speckle2V

        # Compatibility with TensorFlow 1-style code.
        if hasattr(tf, "reset_default_graph"):
            tf.reset_default_graph()
        else:
            tf.compat.v1.reset_default_graph()

        intensity = (np.abs(sar).astype(np.float64) ** 2).astype(np.float32)
        input_image = intensity.reshape((1, intensity.shape[0], intensity.shape[1], 1))

        model = Speckle2V(
            "./",
            "./",
            str(self.checkpoint_path),
            batch_size=1,
            patch_size=64,
            model_name="speckle2void",
            lr=1e-4,
            steps_per_epoch=2000,
            k_penalty_tv=5e-5,
            shift_list=[3, 1],
            prob=[0.9, 0.1],
            clip=clip,
            norm=norm,
            L_noise=1,
        )

        model.build_inference()
        model.load_weights()

        output = model.predict(input_image)
        output = np.sqrt(np.maximum(np.asarray(output, dtype=np.float64).squeeze(), 0.0))

        if len(original_shape) == 3 and original_shape[-1] == 1:
            output = output[..., np.newaxis]

        return output