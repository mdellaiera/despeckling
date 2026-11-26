"""Locations of the repository folders (configs, data, external code).

The repository root is taken from the DESPECKLING_ROOT environment variable if set,
otherwise it is inferred from this file (src/despeckling/paths.py -> repo root), which
works for editable installs and when running from a checkout.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("DESPECKLING_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
EXTERNAL_DIR = REPO_ROOT / "external"
RESULTS_DIR = REPO_ROOT / "results"


def resolve(path: str | os.PathLike) -> Path:
    """Resolve a path relative to the repository root (absolute paths are kept)."""
    path = Path(path)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()
