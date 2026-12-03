"""
config.py -- read config.yaml into a dictionary
================================================
Every stage receives the same `cfg` dict, so settings never get out of sync.
Paths in the config are relative to the project root (the folder holding
config.yaml), absolute, or start with ~ (your home folder); `resolve_path`
turns them into absolute paths. Raw data stays in the class Glaciology folder,
two levels up (../../), so the labs and this project share one copy.

Dry runs (M1): `apply_dry_run(cfg, n)` makes a copy of the settings that uses
only the first n patches per split and writes into separate `*_dryrun` folders,
so a quick debugging run can never overwrite or mix with the real outputs.
"""
import copy
from pathlib import Path

import yaml

# Output folders that a dry run redirects. interim_dir (the region cut-out) is
# shared on purpose: stage 1 does not depend on the number of patches, and the
# real cut-out is the slow part, so a dry run reuses it (D17).
DRYRUN_KEYS = ("patches_dir", "sgs_dir", "results_dir")


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(path.parent)          # remember where the project lives
    cfg.setdefault("demo", False)
    return cfg


def resolve_path(cfg, key):
    """Absolute path for cfg['paths'][key]; creates *_dir folders on first use."""
    p = Path(cfg["paths"][key]).expanduser()
    if not p.is_absolute():
        p = Path(cfg["_root"]) / p
    if key.endswith("_dir") and key != "course_dir":   # never create folders in the class folder
        p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def _dryrun_path(p):
    """'data/sgs' -> 'data_dryrun/sgs', 'results' -> 'results_dryrun',
    'demo_output/data/sgs' -> 'demo_output/data_dryrun/sgs'.
    The first part named 'data' or 'results' gets the suffix; if there is none,
    the first part does."""
    parts = list(Path(p).parts)
    i = next((j for j, s in enumerate(parts) if s in ("data", "results")), 0)
    parts[i] += "_dryrun"
    return str(Path(*parts))


def apply_dry_run(cfg, max_patches):
    """Copy of cfg for a dry run: first `max_patches` patches per split, outputs
    in *_dryrun folders. The original cfg is not changed."""
    if int(max_patches) < 1:
        raise ValueError(f"--max-patches must be >= 1, got {max_patches}")
    out = copy.deepcopy(cfg)
    for key in DRYRUN_KEYS:
        out["paths"][key] = _dryrun_path(cfg["paths"][key])
    out["_max_patches"] = int(max_patches)
    return out
