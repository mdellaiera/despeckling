"""Despeckling methods.

Each method has its own heavy dependencies (MATLAB engine, PyTorch, TensorFlow, JAX),
usually installed in a dedicated conda environment, so wrappers are imported lazily:

    from despeckling.methods import get_method
    GBF = get_method("gbf")
"""
from __future__ import annotations

import importlib

# name -> (module, class)
METHODS: dict[str, tuple[str, str]] = {
    "aef": ("despeckling.methods.aef", "AEF"),
    "bm3d": ("despeckling.methods.bm3d", "BM3D"),
    "fans": ("despeckling.methods.fans", "FANS"),
    "gbf": ("despeckling.methods.gbf", "GBF"),
    "gnlm": ("despeckling.methods.gnlm", "GNLM"),
    "merlin": ("despeckling.methods.merlin", "MERLIN"),
    "ppb": ("despeckling.methods.ppb", "PPB"),
    "sar2sar": ("despeckling.methods.sar2sar", "SAR2SAR"),
    "sarbm3d": ("despeckling.methods.sarbm3d", "SARBM3D"),
    "speckle2void": ("despeckling.methods.speckle2void", "Speckle2Void"),
    "tbog": ("despeckling.methods.tbog", "TBOG"),
    "tbog_pw": ("despeckling.methods.tbog_pw", "TBOGPW"),
}


def get_method(name: str):
    """Return the class implementing method `name` (imports its dependencies)."""
    try:
        module, cls = METHODS[name]
    except KeyError:
        raise KeyError(f"Unknown method '{name}'. Available: {sorted(METHODS)}") from None
    return getattr(importlib.import_module(module), cls)


__all__ = ["METHODS", "get_method"]
