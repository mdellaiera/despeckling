"""Method configurations stored in configs/methods/<name>.yaml."""
from __future__ import annotations

from typing import Any

from despeckling.paths import CONFIG_DIR, resolve


def load_config(name: str) -> dict[str, Any]:
    """Load the YAML config of a method.

    Paths under `external` are resolved relative to the repository root, and
    parameters written as {value: ...} are flattened to their value.
    """
    import yaml  # optional dependency, only needed here

    path = CONFIG_DIR / "methods" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No config for method '{name}': {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    config["external"] = {k: str(resolve(v)) for k, v in (config.get("external") or {}).items()}
    config["parameters"] = {
        k: (v["value"] if isinstance(v, dict) and "value" in v else v)
        for k, v in (config.get("parameters") or {}).items()
    }
    return config
