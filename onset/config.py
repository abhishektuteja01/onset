"""Load settings from a TOML file in configs/."""

import os
import tomllib
from pathlib import Path

# In the repo, settings, data and runs sit under the repo root. Installed as a package (uvx, D-024), the settings are
# inside it and everything written goes to ~/.onset (or $ONSET_HOME).
_PKG = Path(__file__).resolve().parent
_IN_REPO = (_PKG.parent / "configs" / "default.toml").exists()
ROOT = _PKG.parent if _IN_REPO else Path(os.environ.get("ONSET_HOME") or Path.home() / ".onset")
CONFIGS = (_PKG.parent if _IN_REPO else _PKG) / "configs"
DEFAULT = CONFIGS / "default.toml"


def load(path=None):
    """Settings as a nested dict. Paths under [paths] become absolute Path objects."""
    path = Path(path or DEFAULT)
    cfg = tomllib.loads(path.read_text())
    cfg["paths"] = {k: ((CONFIGS.parent if v.startswith("configs/") else ROOT) / v).resolve() for k, v in cfg["paths"].items()}
    cfg["source"] = path.resolve()
    return cfg


def dump(cfg):
    """The exact text of the config file, to save next to a run."""
    return Path(cfg["source"]).read_text()


def scoped(cfg, split, dataset, seed=None):
    """Settings for one split's cases of one system: views under views/<split>/, runs under runs/<split>/<dataset>/.

    A seed other than [cases] seed is a view variant (new page phase, window and wide delay for the same cases):
    views/<split>/s<seed>/, runs/<split>/s<seed>/<dataset>/. The default seed keeps the plain paths.
    """
    paths, seed = cfg["paths"], cfg["cases"]["seed"] if seed is None else seed
    sub = "" if seed == cfg["cases"]["seed"] else f"s{seed}"
    return {**cfg, "paths": {**paths, "views": paths["views"] / split / sub, "runs": paths["runs"] / split / sub / dataset},
            "cases": {**cfg["cases"], "dataset": dataset, "seed": seed}, "set": split}


def load_split(cfg):
    """The frozen split: {"seen": [...], "test"|"dev"|"train": {dataset: [case ids]}}. Case ids only."""
    return tomllib.loads(Path(cfg["paths"]["split"]).read_text())
