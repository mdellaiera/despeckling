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
        norm: float,
    ) -> np.ndarray:
        """Apply Speckle2Void despeckling.

        Parameters
        ----------
        sar:
            Complex-valued SAR image. Accepted shape: (H, W) or (H, W, 1).
        norm:
            Normalization factor used by the Speckle2Void model.

        Returns
        -------
        np.ndarray
            Real-valued denoised SAR amplitude image.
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

        amplitude = np.abs(sar).astype(np.float32, copy=False)
        input_image = amplitude.reshape((1, amplitude.shape[0], amplitude.shape[1], 1))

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
            clip=500000,
            norm=norm,
            L_noise=1,
        )

        model.build_inference()
        model.load_weights()

        output = model.predict(input_image)
        output = np.asarray(output).squeeze()

        if len(original_shape) == 3 and original_shape[-1] == 1:
            output = output[..., np.newaxis]

        return output