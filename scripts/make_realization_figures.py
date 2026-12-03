"""
make_realization_figures.py -- figures/realizations/: many equally likely beds per patch
========================================================================================
    python scripts/make_realization_figures.py                  # patches #152 and #61
    python scripts/make_realization_figures.py --patches 152 119 130

Reads the full run's 50-member SGS and diffusion ensembles for the sample patches
(config_sample.yaml -> sample_data/), so it runs with the repository alone. Each
figure shows the inputs, 8 realizations per method, and the mean and standard
deviation over all 50: the spread between realizations is the uncertainty.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from bedml import plotting
from bedml.config import load_config, resolve_path
from bedml.quick_demo import load_sample

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config_sample.yaml"))
    ap.add_argument("--patches", type=int, nargs="+", default=[152, 61],
                    help="patch numbers in the full test split (must be in sample_data)")
    ap.add_argument("--out", default=str(ROOT / "figures" / "realizations"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    data, _ = load_sample(cfg)
    with np.load(resolve_path(cfg, "sgs_dir") / "sgs_test.npz") as f:
        sgs = f["sims"]
    with np.load(resolve_path(cfg, "results_dir") / "ensembles" / "diffusion_test_steps100.npz") as f:
        dif = f["sims"]
    ens = {"SGS": sgs, "Diffusion": dif}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pos = data["test_pos"].tolist()
    for p in args.patches:
        if p not in pos:
            sys.exit(f"patch #{p} is not in the sample data (available: {pos})")
        path = out / f"realizations_patch{p}.png"
        plotting.realization_grid(data, pos.index(p), ens, path, n_show=8, title=f"Test patch #{p}")
        print(f"wrote {path}")
