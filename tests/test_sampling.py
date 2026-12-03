"""
test_sampling.py -- M5: sampling at scale + timing maths        run:  pytest tests/test_sampling.py
====================================================================================================
Tiny untrained U-Net (8 channels, 20 noise steps) on synthetic 16 x 16 patches, on
the CPU (BEDML_DEVICE=cpu: MPS is not bit-for-bit deterministic). Checks:
  * DDIM with every step and eta = 1 is the DDPM chain (same noise -> same beds)
  * observations are honoured exactly with DDPM and with DDIM
  * patch i's realizations don't depend on how patches are batched
  * chunked sampling: interrupted + resumed = uninterrupted; changed settings refused
  * the generic chunking.run_chunked resumes and merges in order
  * timing table: speed-ups and break-even, "never" when diffusion is slower
  * the evaluate stage works on the val split (summary_val.csv)
"""
import numpy as np
import pandas as pd
import pytest
import torch

from bedml import chunking, timing
from bedml import diffusion as D

QUIET = lambda *a, **k: None
T = 20


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("BEDML_DEVICE", "cpu")


def toy_patches(n=5, size=16, seed=0):
    rng = np.random.default_rng(seed)
    surface = rng.uniform(500, 1500, (n, size, size)).astype(np.float32)
    cond = np.full_like(surface, np.nan)
    cond[:, ::4, ::4] = surface[:, ::4, ::4] - 600 + rng.normal(0, 30, (n, size // 4, size // 4))
    return {"surface": surface, "cond_bed": cond.astype(np.float32)}


def toy_model(seed=0):
    torch.manual_seed(seed)
    return D.GaussianDiffusion(D.UNet(base_channels=8), timesteps=T), D.ResidualScaler(-600.0, 1.0, 100.0, 300.0)


def toy_cfg(**kw):
    d = {"seed": 7, "timesteps": T, "n_realizations": 3, "enforce_observations": True, "sample_steps": 5,
         "ddim_eta": 1.0, "sample_batch_patches": 2, "sample_chunk_size": 2}
    d.update(kw)
    return {"diffusion": d}


def seeded_noise(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda shape: torch.randn(shape, generator=g)


def test_ddim_with_all_steps_equals_ddpm():
    model, scaler = toy_model()
    cond = D.make_condition(toy_patches(2), scaler)
    ddpm = model.sample(cond, True, steps=T, noise_fn=seeded_noise(1))          # DDPM path
    ddim = model.ddim_sample(cond, True, steps=T, eta=1.0, noise_fn=seeded_noise(1))
    assert model.ddim_timesteps(T) == list(range(T - 1, -1, -1))
    np.testing.assert_allclose(ddim.numpy(), ddpm.numpy(), atol=1e-4)


def test_ddim_timesteps_are_spread_out():
    model, _ = toy_model()
    ts = model.ddim_timesteps(5)
    assert ts[0] == T - 1 and ts[-1] == 0 and len(ts) == 5 and ts == sorted(ts, reverse=True)


@pytest.mark.parametrize("steps", [T, 5])
def test_observations_honoured_exactly(steps):
    model, scaler = toy_model()
    p = toy_patches(2)
    cond = D.make_condition(p, scaler)
    x = model.sample(cond, True, steps=steps, noise_fn=seeded_noise(2))
    mask = cond[:, 2:3] > 0
    assert torch.equal(x[mask], cond[:, 1:2][mask])               # enforced inside the chain
    beds = D.sample_patches(model, scaler, p, range(2), 3, steps, seed_of=lambda i: i)
    known = np.isfinite(p["cond_bed"])
    for r in range(3):
        assert np.array_equal(beds[:, r][known], p["cond_bed"][known])    # metres, exact
    assert np.isfinite(beds).all()


def test_batching_does_not_change_a_patch():
    model, scaler = toy_model()
    p = toy_patches(4)
    a = D.sample_patches(model, scaler, p, range(4), 3, 5, seed_of=lambda i: 100 + i, batch_patches=1)
    b = D.sample_patches(model, scaler, p, range(4), 3, 5, seed_of=lambda i: 100 + i, batch_patches=3)
    # Same noise per patch -> same beds. Not bit-identical: CPU convolution kernels round
    # differently for different batch sizes (seen: <= 2 cm). Mixed-up noise between
    # patches would differ by tens of metres. Resumed chunks are batched identically,
    # so resume IS bit-identical (test below).
    assert np.abs(a - b).max() < 0.1                                 # metres
    c = D.sample_patches(model, scaler, p, [2], 3, 5, seed_of=lambda i: 100 + i)
    assert np.abs(c[0] - a[2]).max() < 0.1                           # patch 2 alone = patch 2 in the split
    d = D.sample_patches(model, scaler, p, range(4), 3, 5, seed_of=lambda i: 200 + i, batch_patches=1)
    assert np.abs(d - a).max() > 1.0                                  # other seeds really give other beds


def ctrl_c_after_chunk(k):
    def log(msg):
        if f"chunk {k}/" in msg:
            raise KeyboardInterrupt
    return log


def test_chunked_sampling_resume_is_identical(tmp_path):
    model, scaler = toy_model()
    p = toy_patches(5)                                              # chunks of 2: 3 chunks
    cfg = toy_cfg()
    straight, spr = D.run_sampling(model, scaler, p, cfg, "test", tmp_path / "a", log=QUIET)
    assert straight.shape == (5, 3, 16, 16) and spr > 0
    with pytest.raises(KeyboardInterrupt):
        D.run_sampling(model, scaler, p, cfg, "test", tmp_path / "b", log=ctrl_c_after_chunk(1))
    assert chunking.done_chunks(tmp_path / "b") == [0]
    msgs = []
    resumed, _ = D.run_sampling(model, scaler, p, cfg, "test", tmp_path / "b", log=msgs.append)
    assert any("resuming: 1 chunks already on disk, 2 to go" in m for m in msgs)
    np.testing.assert_array_equal(straight, resumed)


def test_changed_sampling_settings_refused(tmp_path):
    model, scaler = toy_model()
    p = toy_patches(3)
    D.run_sampling(model, scaler, p, toy_cfg(), "test", tmp_path, log=QUIET)
    with pytest.raises(RuntimeError, match="steps"):
        D.run_sampling(model, scaler, p, toy_cfg(), "test", tmp_path, steps=4, log=QUIET)
    D.run_sampling(model, scaler, p, toy_cfg(), "test", tmp_path, steps=4, fresh=True, log=QUIET)


def test_chunk_size_must_be_multiple_of_batch():
    with pytest.raises(ValueError, match="multiple"):
        D.sampling_settings(toy_cfg(sample_batch_patches=2, sample_chunk_size=3))


def test_split_seeds_differ():
    cfg = toy_cfg()
    assert D.sample_seed(cfg, "test", 0) != D.sample_seed(cfg, "val", 0) != D.sample_seed(cfg, "train", 0)


def test_run_chunked_resumes_and_merges_in_order(tmp_path):
    calls = []

    def job(start, end):
        calls.append((start, end))
        return {"sims": np.arange(start, end, dtype=np.float32)[:, None]}

    settings = {"what": "toy", "n": 7}
    merged, secs = chunking.run_chunked(job, 7, tmp_path, settings, 3, log=QUIET)
    np.testing.assert_array_equal(merged["sims"][:, 0], np.arange(7))
    chunking.chunk_path(tmp_path, 1).unlink()
    calls.clear()
    merged2, _ = chunking.run_chunked(job, 7, tmp_path, settings, 3, log=QUIET)
    assert calls == [(3, 6)]                                        # only the missing chunk
    np.testing.assert_array_equal(merged["sims"], merged2["sims"])
    with pytest.raises(RuntimeError, match="different settings"):
        chunking.run_chunked(job, 7, tmp_path, {**settings, "n": 8}, 3, log=QUIET)


def test_timing_table_speedups_and_breakeven():
    rows = [timing._row("SGS (gstatsim)", "CPU", 8, 100, 10, 50, 0.0, 100.0),   # scaled: 1000 s
            timing._row("SGS (fast)", "CPU", 8, 100, 100, 50, 0.0, 50.0),
            timing._row("Diffusion (50 steps)", "MPS", 1, 100, 100, 50, 0.0, 10.0),
            timing._row("Diffusion (1000 steps)", "MPS", 1, 100, 100, 50, 0.0, 100.0)]
    df = timing.timing_table(rows, train_s=4000.0)
    g = df.set_index("method")
    assert g.loc["SGS (gstatsim)", "scaled"] and g.loc["SGS (gstatsim)", "total_seconds"] == pytest.approx(1000)
    assert g.loc["Diffusion (50 steps)", "speedup_vs_gstatsim"] == pytest.approx(100)
    assert g.loc["Diffusion (50 steps)", "speedup_vs_fast"] == pytest.approx(5)
    # saved per realization vs gstatsim: (1000 - 10) / 5000 s -> 4000 / 0.198 realizations
    assert g.loc["Diffusion (50 steps)", "breakeven_realizations_vs_gstatsim"] == pytest.approx(4000 / (990 / 5000))
    assert np.isinf(g.loc["Diffusion (1000 steps)", "breakeven_realizations_vs_fast"])   # slower: never
    assert np.isnan(g.loc["SGS (fast)", "speedup_vs_gstatsim"])


def test_scaling_counts_parallel_rounds():
    """4 patches timed on 8 cores = 1 round; 20 patches need 3 rounds, not 5x the time."""
    r = timing._row("SGS (gstatsim)", "CPU", 8, 20, 4, 50, 1.0, 10.0, per_round=8)
    assert r["total_seconds"] == pytest.approx(1.0 + 10.0 * 3) and r["scaled"]
    assert timing._round_up(4, 8, 159) == 8 and timing._round_up(24, 8, 159) == 24
    assert timing._round_up(24, 8, 10) == 10 and timing._round_up(None, 8, 10) is None


def test_unequal_ensemble_sizes_refused():
    with pytest.raises(ValueError, match="unfair"):
        timing.n_realizations({"geostats": {"n_realizations_eval": 50}, "diffusion": {"n_realizations": 16}})


def test_recommend_steps_picks_fastest_good_enough():
    from bedml.metrics import recommend_steps
    t = pd.DataFrame({"steps": [1000, 100, 50, 20], "crps": [100.0, 102.0, 104.0, 130.0],
                      "coverage": [0.90, 0.89, 0.88, 0.70], "sec_per_realization": [1.0, 0.1, 0.05, 0.02]})
    steps, reason = recommend_steps(t)
    assert steps == 50 and "50 steps" in reason
    assert recommend_steps(t, crps_tol=0.01)[0] == 1000           # stricter tolerance -> the reference


def test_evaluate_val_split(tmp_path):
    from bedml import pipeline
    rng = np.random.default_rng(0)
    n, s = 3, 16
    p = toy_patches(n, s)
    check = np.full_like(p["surface"], np.nan)
    check[:, 1::4, 1::4] = p["surface"][:, 1::4, 1::4] - 600
    arr = {**p, "obs_bed": p["cond_bed"], "check_bed": check, "mask": np.full((n, s, s), 2, np.int8),
           "bm_bed": p["surface"] - 600, "x": np.tile(np.arange(s) * 500.0, (n, 1)),
           "y": np.tile(np.arange(s)[::-1] * 500.0, (n, 1)), "index": np.arange(n)}
    cfg = {"_root": str(tmp_path), "_split": "val", "evaluation": {"interval": [5, 95]},
           "paths": {"patches_dir": "patches", "sgs_dir": "sgs", "results_dir": "results"},
           "diffusion": {"timesteps": T, "sample_steps": 5}}
    for d in ("patches", "sgs", "results/ensembles"):
        (tmp_path / d).mkdir(parents=True)
    np.savez(tmp_path / "patches" / "patches_val.npz", **arr)
    sims = (p["surface"][:, None] - 600 + rng.normal(0, 20, (n, 4, s, s))).astype(np.float32)
    np.savez(tmp_path / "sgs" / "sgs_val.npz", sims=sims)
    np.savez(tmp_path / "results" / "ensembles" / "diffusion_val_steps5.npz", sims=sims + 1,
             sec_per_realization=0.01, steps=5)
    pipeline.stage_evaluate(cfg, log=QUIET)
    df = pd.read_csv(tmp_path / "results" / "metrics" / "summary_val.csv")
    assert list(df.method) == ["SGS", "Diffusion", "BedMachine (ref.)"]
    assert df.sample_steps[1] == 5 and not (tmp_path / "results" / "metrics" / "summary.csv").exists()

    # notebook 06's steps table: steps 5 exists, steps 3 not sampled yet
    cfg["diffusion"]["compare_steps"] = [5, 3]
    table, sgs_row, ref_row, missing = pipeline.steps_comparison_table(cfg, "val")
    assert list(table.steps) == [5] and missing == [3]
    assert table.crps[0] == pytest.approx(df.crps[1]) and sgs_row["method"] == "SGS"
    assert ref_row["method"] == "BedMachine (ref.)"


def test_denoising_trajectory_reproduces_saved_realization():
    """Poster figure 12: the recorded chain ends in exactly the realization sample_patches
    gives for the same patch, seed and ensemble size; the callback does not change it."""
    model, scaler = toy_model()
    p = toy_patches(3)
    beds = D.sample_patches(model, scaler, p, [1], 3, 5, seed_of=lambda i: 100 + i)
    keep, states, est, final = D.denoising_trajectory(model, scaler, p, 1, 3, 101, 5, realization=2)
    assert keep == [-1, 4] and states.shape == (2, 16, 16) and est.shape == (2, 16, 16)
    assert np.isnan(est[0]).all() and np.isfinite(est[1]).all()
    np.testing.assert_array_equal(final, beds[0, 2])
    with pytest.raises(ValueError):                                   # DDPM path has no callback
        model.sample(D.make_condition(p, scaler), steps=T, callback=lambda *a: None)


def test_device_defaults_to_cpu_unless_a_gpu_is_asked_for(monkeypatch):
    """A grader's Mac must never crash on MPS: the CPU is used unless BEDML_DEVICE asks for a GPU."""
    import pytest
    import torch
    from bedml.diffusion import get_device
    monkeypatch.delenv("BEDML_DEVICE", raising=False)
    assert get_device() == torch.device("cpu")
    monkeypatch.setenv("BEDML_DEVICE", "CPU ")
    assert get_device() == torch.device("cpu")
    monkeypatch.setenv("BEDML_DEVICE", "auto")
    assert get_device().type in ("cpu", "cuda", "mps")
    monkeypatch.setenv("BEDML_DEVICE", "tpu")
    with pytest.raises(ValueError):
        get_device()
