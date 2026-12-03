"""
make_sample_data.py -- cut the small sample dataset (sample_data/) out of the full run
=====================================================================================
    python scripts/make_sample_data.py            # needs the full-run files (see download_data.py)

sample_data/ is what a new user gets with the repository (about 27 MB): six test
patches from test box B, plus everything needed to run SGS and the diffusion model
on them and score both against the hidden radar, with no downloads
(scripts/run_quick_demo.py, notebooks/08_quick_demo.ipynb).

Reads (full run, config.yaml paths)            Writes (sample_data/)
  data/patches/patches_test.npz, index.csv       patches/patches_test.npz, index.csv
  data/sgs/geomodel.pkl                          sgs/geomodel.pkl
  data/sgs/sgs_test.npz          (50 per patch)  sgs/sgs_test.npz
  results/ensembles/diffusion_test_steps100.npz  results/ensembles/diffusion_test_steps100.npz
  results/checkpoints/best.pt                    results/checkpoints/best.pt

The six patches are kept in the same order in every file (index alignment), and
`test_pos` records each patch's position in the full test split, so seeds and
patch numbers (e.g. the poster patch #152) still refer to the full run.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bedml.config import load_config, resolve_path

# Positions in the full test split (159 patches), chosen to span the conditions:
#   152 poster patch (figures.patch_index) | 61 most hidden radar | 119 most exposed rock, steepest
#   130 flattest                           | 16 fewest visible points | 46 lots of radar and rock
SAMPLE_TEST_POS = [152, 61, 119, 130, 16, 46]
OUT = ROOT / "sample_data"


def main():
    cfg = load_config(ROOT / "config.yaml")
    pdir, sdir, rdir = (resolve_path(cfg, k) for k in ("patches_dir", "sgs_dir", "results_dir"))
    pos = np.array(SAMPLE_TEST_POS)
    for sub in ("patches", "sgs", "results/ensembles", "results/checkpoints"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    with np.load(pdir / "patches_test.npz") as f:
        p = {k: f[k][pos] for k in f.files}
    p["test_pos"] = pos.astype(np.int64)
    np.savez_compressed(OUT / "patches/patches_test.npz", **p)
    shutil.copy2(pdir / "index.csv", OUT / "patches/index.csv")      # `index` key points into this table

    with np.load(sdir / "sgs_test.npz") as f:
        np.savez_compressed(OUT / "sgs/sgs_test.npz", sims=f["sims"][pos])
    shutil.copy2(sdir / "geomodel.pkl", OUT / "sgs/geomodel.pkl")

    with np.load(rdir / "ensembles/diffusion_test_steps100.npz") as f:
        np.savez_compressed(OUT / "results/ensembles/diffusion_test_steps100.npz", sims=f["sims"][pos],
                            **{k: f[k] for k in f.files if k != "sims"})
    shutil.copy2(rdir / "checkpoints/best.pt", OUT / "results/checkpoints/best.pt")

    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"sample_data/: {len(pos)} test patches {SAMPLE_TEST_POS}, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
