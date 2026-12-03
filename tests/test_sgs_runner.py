"""
test_sgs_runner.py -- the chunked SGS run is safe to interrupt      run:  pytest tests/
=====================================================================================
  * an interrupted-then-resumed run gives EXACTLY the same result as one straight run
  * a resumed run only simulates the missing chunks
  * chunks made with different settings or inputs are refused, not silently mixed
"""
import numpy as np
import pytest

from bedml import sgs_runner
from test_geostats import toy_patch, toy_geomodel


def toy_split(n=7):
    """n small patches sharing one geomodel."""
    parts = [toy_patch(n=12, seed=s) for s in range(n)]
    # toy_patch's surface is exactly bed + 800, so every residual would be 0 and
    # every realization identical whatever the seed. Surface noise makes residuals
    # vary, so these tests really check seeds and resume (found in M3).
    surface = np.stack([p[0] for p in parts]) + np.random.default_rng(99).normal(0, 50, (n, 12, 12))
    cond = np.stack([p[1] for p in parts])
    x = np.stack([p[2] for p in parts])
    y = np.stack([p[3] for p in parts])
    geo = toy_geomodel(cond[0], surface[0])
    return {"surface": surface, "cond_bed": cond, "x": x, "y": y}, geo


def cfg(chunk_size=3):
    return {"geostats": {"engine": "fast", "n_jobs": 1, "chunk_size": chunk_size}}


def test_resume_gives_identical_result(tmp_path):
    p, geo = toy_split()
    straight, _ = sgs_runner.run_split(p, geo, 2, cfg(), tmp_path / "a", "train", log=lambda *a: None)

    # "Crash" after the first chunk: run it, then delete everything except chunk 0
    sgs_runner.run_split(p, geo, 2, cfg(), tmp_path / "b", "train", log=lambda *a: None)
    folder = sgs_runner.chunk_dir(tmp_path / "b", "train")
    for k in [1, 2]:
        sgs_runner.chunk_path(folder, k).unlink()
    (tmp_path / "b" / "sgs_train.npz").unlink()

    messages = []
    resumed, _ = sgs_runner.run_split(p, geo, 2, cfg(), tmp_path / "b", "train", log=messages.append)
    assert any("resuming: 1 chunks already on disk, 2 to go" in m for m in messages)
    np.testing.assert_array_equal(straight, resumed)


def test_changed_settings_are_refused(tmp_path):
    p, geo = toy_split()
    sgs_runner.run_split(p, geo, 2, cfg(3), tmp_path, "train", log=lambda *a: None)
    with pytest.raises(RuntimeError, match="different settings"):
        sgs_runner.run_split(p, geo, 2, cfg(4), tmp_path, "train", log=lambda *a: None)


def test_changed_inputs_are_refused(tmp_path):
    p, geo = toy_split()
    sgs_runner.run_split(p, geo, 2, cfg(), tmp_path, "train", log=lambda *a: None)
    p["cond_bed"] = p["cond_bed"] + 1.0                       # e.g. patches were rebuilt
    with pytest.raises(RuntimeError, match="input_fingerprint"):
        sgs_runner.run_split(p, geo, 2, cfg(), tmp_path, "train", log=lambda *a: None)


# ---------------------------------------------------------------------------
# M3: seed bases per split (train 0, test 500,000,000, val 600,000,000)
# ---------------------------------------------------------------------------
def test_seed_bases_never_collide():
    """No two patches in any split share a seed (the old test base, 1000,
    collided with train patch 1000)."""
    assert sgs_runner.SEED_BASES == {"train": 0, "test": 500_000_000, "val": 600_000_000}
    sizes = {"train": 50_000, "val": 5_000, "test": 5_000}     # far more than the real 2,647 / 38 / 159
    sgs_runner.check_seed_ranges(sizes)                         # does not raise
    seeds = [set(range(sgs_runner.seed_base(s), sgs_runner.seed_base(s) + n)) for s, n in sizes.items()]
    assert not (seeds[0] & seeds[1]) and not (seeds[0] & seeds[2]) and not (seeds[1] & seeds[2])
    with pytest.raises(ValueError, match="seed gap"):
        sgs_runner.check_seed_ranges({"train": sgs_runner.SEED_GAP + 1})


def test_stage_sgs_runs_val_with_its_own_seed_base(tmp_path):
    """stage_sgs simulates train, val and test, each with its own seed base and
    ensemble size, and load_sgs refuses files that don't match the patches."""
    from bedml import pipeline
    p, geo = toy_split(4)
    pdir, sdir = tmp_path / "patches", tmp_path / "sgs"
    pdir.mkdir(); sdir.mkdir()
    for split in ["train", "val", "test"]:
        np.savez(pdir / f"patches_{split}.npz", **p)
    geo.save(sdir / "geomodel.pkl")
    c = {"_root": str(tmp_path), "paths": {"patches_dir": "patches", "sgs_dir": "sgs"},
         "geostats": {"engine": "fast", "n_jobs": 1, "chunk_size": 3,
                      "n_realizations_train": 2, "n_realizations_eval": 3}}
    pipeline.stage_sgs(c, log=lambda *a: None)

    import json
    for split, n_real in [("train", 2), ("val", 3), ("test", 3)]:
        m = json.loads((sdir / "chunks" / split / "manifest.json").read_text())
        assert m["seed"] == sgs_runner.SEED_BASES[split] and m["n_realizations"] == n_real
        assert sgs_runner.load_sgs(c, split).shape == (4, n_real, 12, 12)
    # different seeds -> val and test realizations differ even on identical patches
    assert not np.array_equal(sgs_runner.load_sgs(c, "val"), sgs_runner.load_sgs(c, "test"))
    assert set(json.loads((sdir / "timing.json").read_text())) == {"train", "val", "test"}

    np.savez(pdir / "patches_val.npz", **{k: v[:3] for k, v in p.items()})   # patches rebuilt
    with pytest.raises(RuntimeError, match="has 4 patches but"):
        sgs_runner.load_sgs(c, "val")


def test_toy_realizations_actually_vary():
    """Guard for the tests above: if realizations were constant, 'identical after
    resume' and 'different seeds differ' would prove nothing."""
    from bedml.geostats import simulate_patch
    p, geo = toy_split(1)
    a = simulate_patch(p["surface"][0], p["cond_bed"][0], p["x"][0], p["y"][0], geo, 2, seed=0)
    assert np.abs(a[0] - a[1]).max() > 1.0


def test_m3_plots_return_figures():
    """The two notebook-03 figures draw without error on toy data."""
    import matplotlib; matplotlib.use("Agg")
    from bedml import plotting
    p, geo = toy_split(2)
    sims = np.stack([np.random.default_rng(i).normal(0, 100, (5, 12, 12)) for i in range(2)])
    p = dict(p, check_bed=np.where(np.isnan(p["cond_bed"]), p["surface"] - 800, np.nan),
             bm_bed=p["surface"] - 800)
    assert plotting.realizations_vs_radar(p, sims, 1, n_show=3) is not None
    info = {"n_points": 10, "variogram": {"range_m": 3000.0, "sill": 1.0, "nugget": 0.1},
            "experimental": {"lags": [1000.0, 2000.0, 4000.0], "gamma": [0.4, 0.7, 0.95]}}
    geo.info = info
    assert plotting.variogram_vs_lab(geo, info, lab3={"range_m": 3000.0, "sill": 1.0}) is not None
