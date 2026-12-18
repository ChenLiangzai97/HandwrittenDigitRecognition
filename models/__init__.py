"""The file name is the registry key. Only import the selected architecture."""
from importlib import import_module
from pathlib import Path


def build(config):
    key = config["model"]
    if not key.isidentifier() or key.startswith("_") or not Path(__file__).with_name(key + ".py").is_file():
        raise ValueError(f"Unknown model: {key!r}")
    module = import_module(f"models.{key}")
    return module.Model(**config.get("params", {}))
