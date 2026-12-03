"""
timing.py -- M5: a FAIR end-to-end time comparison, SGS vs diffusion (D26)
==========================================================================
Used by: scripts/compare_timing.py, notebook 06.
Reads:   patches_<split>.npz, geomodel.pkl, sgs_<split>.npz (sanity check),
         results/checkpoints/best.pt + loss.csv (training time).
Writes:  nothing during timing (realizations stay in memory); the caller saves
         results/metrics/timing_<split>.csv and results/figures/09_timing_<split>.png.

Rules that make the comparison fair (project goal: "a fair time comparison";
the headline is gstatsim, Lab 3's okrige_sgs, and the fast engine is also shown):
  * same Mac, same split (test box B), same patches, same number of
    realizations per patch (geostats.n_realizations_eval = diffusion.n_realizations);
  * END TO END: the clock starts before the inputs (and the model) are loaded
    and stops when every realization is in memory as metres with the hard data
    copied back;
  * SGS gets ALL CPU cores (timing.n_jobs: -1; the Mac is left idle), and
    diffusion gets the GPU (MPS) with several patches per batch;
  * slow settings are timed on the first `timing.gstatsim_patches` /
    `timing.diffusion_full_steps_patches` patches and SCALED to the whole box.
    Both methods work in parallel ROUNDS: SGS runs one patch per CPU core at a
    time, diffusion runs `sample_batch_patches` patches per GPU batch. So the
    sample is rounded up to whole rounds (otherwise 4 patches on 8 cores would
    leave half the cores idle and make SGS look 2x slower), and
    total = setup + compute x ceil(N / k) / ceil(n / k), k = cores or patches per
    batch. Those rows say scaled = True;
  * training is a one-off cost, so break-even = training time / time saved per
    realization: after that many realizations, diffusion has paid for itself.
"""
import os
import time

import numpy as np
import pandas as pd

from . import diffusion, geostats, patches
from .config import resolve_path


def _round_up(n, k, n_box):
    """n rounded up to a multiple of k (whole parallel rounds), at most n_box."""
    if n is None:
        return None
    return min(int(np.ceil(int(n) / k) * k), n_box)


def _first(p, n):
    if n is None or n >= len(p["surface"]):
        return p
    return {k: (v[:n] if hasattr(v, "__len__") and len(v) == len(p["surface"]) else v) for k, v in p.items()}


def n_realizations(cfg):
    r_sgs, r_dif = int(cfg["geostats"]["n_realizations_eval"]), int(cfg["diffusion"]["n_realizations"])
    if r_sgs != r_dif:
        raise ValueError(f"unfair comparison: geostats.n_realizations_eval={r_sgs} but "
                         f"diffusion.n_realizations={r_dif}; set them equal")
    return r_sgs


def time_sgs(cfg, split, engine, max_patches=None, log=print, load=None, seed=None, keep_sims=False):
    """Time SGS (engine 'gstatsim' or 'fast') end to end with timing.n_jobs workers.

    M6 (compare_region.py): `load()` returns the patches to simulate (called INSIDE
    the clock, like loading the split file); `seed` is the seed base (patch i uses
    seed + i; default the split's base) or a list with one seed per patch; keep_sims=True returns (row, sims)."""
    from joblib import effective_n_jobs
    from . import sgs_runner
    t0 = time.perf_counter()
    data = load() if load is not None else patches.load_patches(cfg, split)
    geo = geostats.GeoModel.load(resolve_path(cfg, "sgs_dir") / "geomodel.pkl")
    N, R = len(data["surface"]), n_realizations(cfg)
    run_cfg = {**cfg, "geostats": {**cfg["geostats"], "engine": engine, "n_jobs": cfg["timing"]["n_jobs"]}}
    workers = effective_n_jobs(run_cfg["geostats"]["n_jobs"])
    sub = _first(data, _round_up(max_patches, workers, N))
    n = len(sub["surface"])
    setup = time.perf_counter() - t0
    t1 = time.perf_counter()
    if seed is None or np.ndim(seed) == 0:
        sims = geostats.simulate_split(sub, geo, R, run_cfg, seed=sgs_runner.seed_base(split) if seed is None else seed)
    else:                                         # one seed per patch (compare_region with mixed sources)
        sims = geostats.simulate_split(sub, geo, R, run_cfg, seeds=seed)
    compute = time.perf_counter() - t1
    matches = None
    if engine == cfg["geostats"]["engine"] and load is None:   # same engine as the saved run -> same numbers
        try:
            saved = sgs_runner.load_sgs(cfg, split)[:n]
            matches = bool(saved.shape == sims.shape and np.array_equal(saved, sims.astype(np.float32)))
        except FileNotFoundError:
            pass
    row = _row(f"SGS ({engine})", "CPU", workers, N, n, R, setup, compute, per_round=workers)
    row.update(engine=engine, steps=np.nan, matches_saved=matches)
    log(f"  SGS {engine}: {n} patches x {R} in {compute:.1f}s (+{setup:.1f}s setup) on {row['workers']} cores"
        + (f" -> scaled to {N} patches: {row['total_seconds']:.0f}s" if row["scaled"] else "")
        + ("" if matches is None else f" | identical to sgs_{split}.npz: {matches}"))
    return (row, sims) if keep_sims else row


def time_diffusion(cfg, split, steps, max_patches=None, checkpoint=None, log=print, load=None, seed_of=None,
                   keep_sims=False):
    """Time diffusion sampling end to end (load model + patches -> realizations in metres).

    M6: `load()` returns the patches (inside the clock), `seed_of(i)` the noise seed
    of patch i (default the split's), keep_sims=True returns (row, sims)."""
    from .pipeline import checkpoint_for_sampling
    d = cfg["diffusion"]
    t0 = time.perf_counter()
    model, scaler = diffusion.load_checkpoint(checkpoint or checkpoint_for_sampling(cfg))
    data = load() if load is not None else patches.load_patches(cfg, split)
    N, R = len(data["surface"]), n_realizations(cfg)
    steps = min(int(steps), model.timesteps)
    st = diffusion.sampling_settings(cfg, steps)
    sub = _first(data, _round_up(max_patches, st["batch_patches"], N))
    n = len(sub["surface"])
    setup = time.perf_counter() - t0
    t1 = time.perf_counter()
    sims = diffusion.sample_patches(model, scaler, sub, range(n), R, steps, st["eta"], st["enforce_observations"],
                                    seed_of=seed_of or (lambda i: diffusion.sample_seed(cfg, split, i)),
                                    batch_patches=st["batch_patches"])
    compute = time.perf_counter() - t1
    device = str(next(model.parameters()).device)
    row = _row(f"Diffusion ({steps} steps)", device.upper(), 1, N, n, R, setup, compute,
               per_round=st["batch_patches"])
    row.update(engine="DDPM" if steps >= model.timesteps else "DDIM", steps=steps, matches_saved=None)
    log(f"  diffusion {steps} steps: {n} patches x {R} in {compute:.1f}s (+{setup:.1f}s setup) on {device}, "
        f"{st['batch_patches']} patches/batch"
        + (f" -> scaled to {N} patches: {row['total_seconds']:.0f}s" if row["scaled"] else ""))
    assert np.isfinite(sims).all()
    return (row, sims) if keep_sims else row


def _row(method, device, workers, n_box, n_timed, R, setup, compute, per_round=1):
    """per_round = patches processed at once (CPU cores for SGS, patches per batch for diffusion)."""
    total = setup + compute * np.ceil(n_box / per_round) / np.ceil(n_timed / per_round)
    return {"method": method, "device": device, "workers": int(workers), "cpu_cores_on_mac": os.cpu_count(),
            "n_patches_box": n_box, "n_patches_timed": n_timed, "realizations_per_patch": R,
            "patches_per_round": int(per_round), "setup_seconds": setup, "compute_seconds_timed": compute, "total_seconds": total,
            "sec_per_realization": total / (n_box * R), "scaled": n_timed < n_box}


def training_seconds(cfg):
    """One-off training cost: sum of the `seconds` column of results/checkpoints/loss.csv."""
    path = resolve_path(cfg, "results_dir") / "checkpoints" / "loss.csv"
    if not path.exists():
        return np.nan
    df = pd.read_csv(path)
    return float(df["seconds"].sum()) if "seconds" in df else np.nan


def breakeven(train_s, sgs_spr, dif_spr):
    """Realizations after which training has paid for itself; inf = never (diffusion not faster)."""
    saved = sgs_spr - dif_spr
    return float(train_s / saved) if saved > 0 else float("inf")


def timing_table(rows, train_s):
    """One row per method + speed-ups and break-even of every diffusion row vs both SGS engines."""
    df = pd.DataFrame(rows)
    df["training_seconds"] = np.where(df.method.str.startswith("Diffusion"), train_s, np.nan)
    for eng in ("gstatsim", "fast"):
        ref = df[df.method == f"SGS ({eng})"]
        sp, be = np.full(len(df), np.nan), np.full(len(df), np.nan)
        if len(ref):
            r = ref.iloc[0]
            for k, row in df.iterrows():
                if row.method.startswith("Diffusion"):
                    sp[k] = r.total_seconds / row.total_seconds
                    be[k] = breakeven(train_s, r.sec_per_realization, row.sec_per_realization)
        df[f"speedup_vs_{eng}"] = sp
        df[f"breakeven_realizations_vs_{eng}"] = be
    return df


def run_comparison(cfg, split="test", steps=None, skip_gstatsim=False, log=print):
    """Time both SGS engines and every diffusion setting; return the table."""
    t = cfg["timing"]
    d = cfg["diffusion"]
    steps = list(steps if steps is not None else t["steps"])
    chosen = min(int(d.get("sample_steps") or d["timesteps"]), int(d["timesteps"]))
    steps = sorted({min(int(s), int(d["timesteps"])) for s in steps} | {chosen}, reverse=True)
    log(f"  timing on the {split} split: {n_realizations(cfg)} realizations per patch; "
        f"diffusion steps {steps} (chosen setting {chosen})")
    rows = []
    if not skip_gstatsim:
        rows.append(time_sgs(cfg, split, "gstatsim", t["gstatsim_patches"], log))
    rows.append(time_sgs(cfg, split, "fast", None, log))
    for s in steps:
        n = t["diffusion_full_steps_patches"] if s >= int(d["timesteps"]) else None
        rows.append(time_diffusion(cfg, split, s, n, log=log))
    df = timing_table(rows, training_seconds(cfg))
    df["chosen_setting"] = df.steps == chosen
    return df
