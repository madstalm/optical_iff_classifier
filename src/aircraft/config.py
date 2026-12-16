"""Paths and settings.

Two jobs:
1. Work out WHERE we're running (Kaggle or your laptop) and pick folder paths
   to match, so the rest of the code never has to care.
2. Load a YAML config file (like configs/baseline.yaml) into a simple object.
"""

from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# 1. Where are we running?
# ---------------------------------------------------------------------------

# Kaggle notebooks always have a /kaggle folder, and your laptop doesn't.
# That makes it a simple and reliable way to tell the two apart.
ON_KAGGLE: bool = Path("/kaggle").exists()

if ON_KAGGLE:
    # Anything left in /kaggle/working is kept as the notebook's output, so models go
    # there. The dataset goes in /tmp instead, which Kaggle throws away: otherwise all
    # 10,000 images become output files, and downloading one model takes forever.
    DATA_ROOT = Path("/tmp/data")
    OUT_ROOT = Path("/kaggle/working/outputs")
else:
    # On your laptop: folders next to wherever you start Python/Jupyter.
    # Notebooks live in notebooks/, so we go up one level if we're in there,
    # so that the data/ and outputs/ folders end up at the project root.
    _here = Path.cwd()
    _project_root = _here.parent if _here.name == "notebooks" else _here
    DATA_ROOT = _project_root / "data"
    OUT_ROOT = _project_root / "outputs"


# ---------------------------------------------------------------------------
# 2. Settings
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """All the knobs for one training run.

    A dataclass is a class that's mostly just named fields. The default values
    here are used for anything the YAML file doesn't set.
    """

    arch: str = "convnext_tiny.fb_in22k"
    img_size: int = 320
    batch_size: int = 32
    valid_split: str = "val"
    sample_frac: float = 1.0
    epochs: int = 10
    base_lr: float = 2e-3
    lr_mult: float = 100
    label_smoothing: float = 0.0
    mixed_precision: bool = True
    seed: int = 42


def load_config(name: str = "baseline", **overrides) -> Config:
    """Load configs/<name>.yaml and return a Config.

    Any keyword arguments override the file, which is handy in notebooks:
        cfg = load_config("baseline", sample_frac=0.1, epochs=1)   # quick laptop test

    `name` can also be a path to a .yaml file anywhere on disk.
    """
    path = Path(name)
    if path.suffix in {".yaml", ".yml"} and path.exists():
        text = path.read_text()
    else:
        # Read the YAML that ships *inside* the installed package. This works
        # the same on your laptop and on Kaggle, regardless of the current folder.
        text = resources.files("aircraft").joinpath(f"configs/{name}.yaml").read_text()

    values = yaml.safe_load(text) or {}
    values.update(overrides)

    # Catch typos early: an unknown key like "epoch" (missing "s") would
    # otherwise be silently ignored.
    known = {f.name for f in fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}. Known keys: {sorted(known)}")

    return Config(**values)
