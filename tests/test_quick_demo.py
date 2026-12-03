"""Quick demo on the bundled sample data: the files are consistent, and the script runs end to end."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data"


def test_sample_data_is_consistent():
    """6 test patches incl. poster patch #152, same order in every file (invariant 4)."""
    with np.load(SAMPLE / "patches/patches_test.npz") as f:
        p = {k: f[k] for k in f.files}
    assert p["test_pos"].tolist()[0] == 152 and len(p["test_pos"]) == 6
    for k in ("surface", "cond_bed", "check_bed", "mask", "bm_bed"):
        assert p[k].shape == (6, 32, 32)
    assert (np.isfinite(p["check_bed"]).sum((1, 2)) > 0).all()                 # every patch can be scored
    assert not (np.isfinite(p["cond_bed"]) & np.isfinite(p["check_bed"])).any()   # hidden stays hidden
    for f in ("sgs/sgs_test.npz", "results/ensembles/diffusion_test_steps100.npz"):
        with np.load(SAMPLE / f) as z:
            assert z["sims"].shape == (6, 50, 32, 32), f
    assert (SAMPLE / "sgs/geomodel.pkl").exists() and (SAMPLE / "results/checkpoints/best.pt").exists()


def test_run_quick_demo_end_to_end_on_one_patch(tmp_path):
    out = tmp_path / "qd"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_quick_demo.py"), "--patches", "1",
                        "--n-real", "4", "--steps", "10", "--out", str(out)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    m = pd.read_csv(out / "quick_demo_metrics.csv")
    assert m.method.tolist() == ["SGS", "Diffusion"]
    assert np.isfinite(m[["rmse_mean", "crps", "coverage", "spread_skill"]].values).all()
    assert (m.n_points == 126).all()                                  # patch #152's hidden radar
    with np.load(out / "quick_demo_ensembles.npz") as z:
        assert z["sgs"].shape == z["diffusion"].shape == (1, 4, 32, 32)
        assert z["test_pos"].tolist() == [152]
        with np.load(SAMPLE / "sgs/sgs_test.npz") as full:           # determinism: = full run's first 4
            assert np.array_equal(z["sgs"], full["sims"][:1, :4])
    for name in ("realizations_patch152.png", "variogram.png"):
        assert (out / name).stat().st_size > 10_000


def test_make_realization_figures(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_realization_figures.py"), "--patches", "119",
                        "--out", str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (tmp_path / "realizations_patch119.png").stat().st_size > 10_000
