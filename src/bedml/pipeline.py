"""
pipeline.py -- the system in one file: stages, their inputs and outputs
=======================================================================
Each stage reads files written by earlier stages and writes its own, so any
stage can be re-run alone (e.g. retrain without redoing SGS).

  #  stage      reads                                  writes
  1  region     raw BedMachine + radar (or synthetic)  interim/region.nc
  2  patches    region.nc                              patches/index.csv, patches_<split>.npz
  3  geomodel   patches_train.npz                      sgs/geomodel.pkl
  4  sgs        patches_*.npz, geomodel.pkl            sgs/chunks/<split>/chunk_*.npz (as it goes),
                                                         then sgs/sgs_train.npz, sgs_val.npz, sgs_test.npz
  5  train      patches_train.npz, sgs_train.npz,      results/checkpoints/last.pt (every epoch),
                 geomodel.pkl (trend for scaling),        best.pt (EMA weights), loss.csv
                 patches_val.npz + sgs_val.npz (val loss)
  6  sample     patches_<split>.npz, best.pt           results/ensembles/chunks/<split>_steps<N>/ (as it goes),
                 (--split val|test, --sample-steps N)     then diffusion_<split>_steps<N>.npz
  7  evaluate   patches + SGS + diffusion of the split  results/metrics/summary_<split>.csv (+ summary.csv for test),
                                                         M6: per_patch_, ci_, paired_, by_distance_<split>.csv
  8  figures    everything above                       results/figures/*.png, *.gif; M6: results/figures/poster/*.png

M6 extras (not stages): compare_region (scripts/compare_region.py -> results/compare/<name>/),
make_video (results/figures/poster/19_video_3d_<split>.mp4/.gif/_still.png),
poster_final (notebook 07 -> results/figures/poster_final/: final poster set + captions.md).

Run from the command line:  python scripts/run_pipeline.py --config config.yaml --stages all
Dry run (first N patches per split, separate *_dryrun folders): add --max-patches N.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
import xarray as xr

from . import diffusion, geostats, metrics, patches, plotting
from .config import resolve_path

STAGES = ["region", "patches", "geomodel", "sgs", "train", "sample", "evaluate", "figures"]


def _dir(cfg, key, sub=None):
    d = resolve_path(cfg, key)
    if sub:
        d = d / sub
        d.mkdir(parents=True, exist_ok=True)
    return d


# 1 ---------------------------------------------------------------------------
def stage_region(cfg, log=print):
    if cfg.get("demo"):
        from .demo_data import make_demo_region
        ds = make_demo_region(cfg)
        log("  built SYNTHETIC demo region")
    else:
        from .data_io import load_region
        ds = load_region(cfg, log=log)
    ds.to_netcdf(_dir(cfg, "interim_dir") / "region.nc")
    log(f"  region {dict(ds.sizes)} | radar pixels {int(np.isfinite(ds.radar_bed).sum()):,} "
        f"| ice-free pixels {int((ds['mask'] == 1).sum()):,}")


def load_region_file(cfg):
    return xr.open_dataset(_dir(cfg, "interim_dir") / "region.nc").load()


# 2 ---------------------------------------------------------------------------
def stage_patches(cfg, log=print):
    ds = load_region_file(cfg)
    windows = patches.find_windows(ds, cfg)
    windows = patches.assign_splits(windows, cfg)
    arrays = patches.extract_patches(ds, windows, cfg)
    patches.save_patches(cfg, windows, arrays)
    n = cfg.get("_max_patches")
    log("  " + " | ".join(f"{s}: {len(a['surface'])}"
                          + (f" (dry run keeps {min(n, len(a['surface']))})" if n else "")
                          for s, a in arrays.items())
        + f" | buffer (dropped): {(windows.split == 'buffer').sum()}")


# 3 ---------------------------------------------------------------------------
def stage_geomodel(cfg, log=print):
    train = patches.load_patches(cfg, "train")
    geo = geostats.fit_geomodel(train, cfg)
    geo.save(_dir(cfg, "sgs_dir") / "geomodel.pkl")
    v = geo.info["variogram"]
    log(f"  {geo.info['trend']} | variogram range {v['range_m']/1000:.1f} km, sill {v['sill']:.2f}, "
        f"nugget {v['nugget']:.2f} | {geo.info['n_points']:,} points")


# 4 ---------------------------------------------------------------------------
def stage_sgs(cfg, log=print):
    """Batch SGS in chunks (see sgs_runner.py): saves as it goes, prints progress,
    and resumes from the last finished chunk if rerun after an interruption.

    Splits run in the order train -> val -> test. Train patches get
    n_realizations_train realizations, val and test get n_realizations_eval.
    Seeds: patch i of a split uses SEED_BASES[split] + i (train 0, test
    500,000,000, val 600,000,000), so no two patches share a seed. A split
    without a patch file (e.g. the demo has no val box) is skipped."""
    from . import sgs_runner
    sgs_dir = _dir(cfg, "sgs_dir")
    geo = geostats.GeoModel.load(sgs_dir / "geomodel.pkl")
    pdir = resolve_path(cfg, "patches_dir")
    splits = [s for s in sgs_runner.SPLITS if (pdir / f"patches_{s}.npz").exists()]
    loaded = {s: patches.load_patches(cfg, s) for s in splits}
    sizes = {s: len(p["surface"]) for s, p in loaded.items()}
    sgs_runner.check_seed_ranges(sizes)
    total = sum(sizes[s] * sgs_runner.n_realizations(cfg, s) for s in splits)
    log(f"  splits {', '.join(f'{s} {sizes[s]}x{sgs_runner.n_realizations(cfg, s)}' for s in splits)} "
        f"= {total:,} realizations | n_jobs {cfg['geostats']['n_jobs']}")
    timing = {}
    for split in splits:
        _, timing[split] = sgs_runner.run_split(loaded[split], geo, sgs_runner.n_realizations(cfg, split), cfg,
                                                sgs_dir, split, seed=sgs_runner.seed_base(split),
                                                fresh=cfg.get("_fresh", False), log=log)
    json.dump(timing, open(sgs_dir / "timing.json", "w"))
    log(f"  SGS finished: {', '.join(f'sgs_{s}.npz' for s in splits)} in {sgs_dir}")


# 5 ---------------------------------------------------------------------------
def stage_train(cfg, log=print):
    """Train the diffusion model (M4: resumable, val loss, EMA, best.pt).

    Writes results/checkpoints/last.pt (every epoch), best.pt (EMA weights of
    the best epoch) and loss.csv. Rerunning the same command resumes from
    last.pt; --fresh starts over. With diffusion.overfit_n > 0 (or --overfit N)
    it instead runs the overfit check in checkpoints/overfit/ (see stage_overfit).
    """
    from . import sgs_runner
    d = cfg["diffusion"]
    if int(d.get("overfit_n") or 0) > 0:
        return stage_overfit(cfg, log)
    train = patches.load_patches(cfg, "train")
    sgs_train = sgs_runner.load_sgs(cfg, "train")
    geo = geostats.GeoModel.load(_dir(cfg, "sgs_dir") / "geomodel.pkl")   # trend used for scaling
    val = sgs_val = None
    if (resolve_path(cfg, "patches_dir") / "patches_val.npz").exists():
        val = patches.load_patches(cfg, "val")
        sgs_val = sgs_runner.load_sgs(cfg, "val")       # val patches exist -> their SGS must too
    ck = _dir(cfg, "results_dir", "checkpoints")
    diffusion.train_model(train, sgs_train, geo, cfg, ckpt_dir=ck, val=val, sgs_val=sgs_val,
                          fresh=cfg.get("_fresh", False), log=log)
    log(f"  checkpoints: {ck / 'best.pt'} (EMA, used for sampling), {ck / 'last.pt'}, {ck / 'loss.csv'}")


def stage_overfit(cfg, log=print):
    """Overfit check (M4): train on the first n training patches with no
    augmentation, then sample them with the raw AND the EMA weights. If the
    pipeline is right, samples come out close to one of their SGS targets.
    Files: checkpoints/overfit/{last,best}.pt + loss.csv, figures/08_overfit_check.png.
    Never touches the real checkpoints."""
    from . import sgs_runner
    d = cfg["diffusion"]
    n = int(d["overfit_n"])
    full = patches.load_patches(cfg, "train")
    sub = {k: v[:n] for k, v in full.items()}
    n_per = d.get("n_realizations_per_patch")
    sims = sgs_runner.load_sgs(cfg, "train")[:n]
    geo = geostats.GeoModel.load(_dir(cfg, "sgs_dir") / "geomodel.pkl")
    out = _dir(cfg, "results_dir", "checkpoints") / "overfit"
    log(f"  OVERFIT CHECK: first {len(sims)} training patches, no augmentation, "
        f"{d['overfit_epochs']} epochs x {d.get('overfit_steps_per_epoch')} steps -> {out}")
    raw, scaler, _ = diffusion.train_model(sub, sims, geo, cfg, ckpt_dir=out, fresh=cfg.get("_fresh", False),
                                           epochs=d["overfit_epochs"], augment=False,
                                           steps_per_epoch=d.get("overfit_steps_per_epoch"), log=log)
    ema = diffusion.ema_copy(raw)       # same run, EMA weights (also after a resume)
    targets = sims[:, :n_per] if n_per else sims
    samples = {}
    for name, model in [("raw", raw), ("EMA", ema)]:
        torch.manual_seed(d["seed"])
        samples[name] = diffusion.sample_ensembles(model, scaler, sub, 3, d["enforce_observations"], log=log)
    near = {k: metrics.nearest_target_rmse(v, targets) for k, v in samples.items()}
    yard = metrics.between_realization_rmse(targets)
    path = _dir(cfg, "results_dir", "figures") / "08_overfit_check.png"
    plotting.overfit_check(sub["cond_bed"], targets, samples, near, yard, path)
    log("  " + " | ".join(f"{k}: median nearest-target RMSE {np.median(v):.1f} m" for k, v in near.items())
        + f" | two SGS realizations differ by {yard:.1f} m -> {path}")
    return near, yard


# 6 ---------------------------------------------------------------------------
def checkpoint_for_sampling(cfg):
    """best.pt (EMA weights, M4); falls back to the pre-M4 diffusion.pt."""
    ck = _dir(cfg, "results_dir", "checkpoints")
    for name in ("best.pt", "diffusion.pt"):
        if (ck / name).exists():
            return ck / name
    raise FileNotFoundError(f"no best.pt in {ck}: run the train stage first")


def sample_split(cfg):
    """Split for sample/evaluate (--split val|test; default test)."""
    split = cfg.get("_split") or "test"
    if split not in ("val", "test"):
        raise ValueError(f"--split must be val or test, not {split!r}")
    return split


def sample_steps(cfg, steps=None):
    """Sampling steps actually used: --sample-steps / diffusion.sample_steps, at most timesteps."""
    d = cfg["diffusion"]
    steps = steps if steps is not None else (d.get("sample_steps") or d["timesteps"])
    return min(int(steps), int(d["timesteps"]))


def sample_eta(cfg, eta=None):
    """DDIM eta actually used: --eta / diffusion.ddim_eta (default 1.0)."""
    return float(eta if eta is not None else cfg["diffusion"].get("ddim_eta", 1.0))


def ensemble_tag(cfg, steps=None, eta=None):
    """'steps<N>' (eta = 1, the default) or 'steps<N>_eta<x>' -- names the ensemble
    file and its chunk folder, so an eta experiment never overwrites the default."""
    tag = f"steps{sample_steps(cfg, steps)}"
    e = sample_eta(cfg, eta)
    return tag if e == 1.0 else f"{tag}_eta{e:g}"


def ensemble_path(cfg, split, steps=None, eta=None):
    """results/ensembles/diffusion_<split>_steps<N>[_eta<x>].npz (M5: one file per setting)."""
    return _dir(cfg, "results_dir", "ensembles") / f"diffusion_{split}_{ensemble_tag(cfg, steps, eta)}.npz"


def stage_sample(cfg, log=print):
    """Sample the diffusion model on one split (M5): chunked + resumable
    (results/ensembles/chunks/<split>_steps<N>/), several patches per GPU batch,
    DDPM (steps = timesteps) or DDIM (fewer steps). Rerun the same command to
    resume after a stop; --fresh starts this split/steps setting over."""
    split = sample_split(cfg)
    data = patches.load_patches(cfg, split)
    path = checkpoint_for_sampling(cfg)
    model, scaler = diffusion.load_checkpoint(path)
    steps = sample_steps(cfg)
    log(f"  sampling {split} with {path.name} (epoch {model.checkpoint_info.get('epoch')}) "
        f"on {next(model.parameters()).device}")
    folder = _dir(cfg, "results_dir", "ensembles") / "chunks" / f"{split}_{ensemble_tag(cfg, steps)}"
    t0 = time.time()
    sims, sec = diffusion.run_sampling(model, scaler, data, cfg, split, folder, steps=steps,
                                       fresh=cfg.get("_fresh", False), log=log)
    out = ensemble_path(cfg, split, steps)
    from .chunking import save_atomic
    save_atomic(out, sims=sims, sec_per_realization=sec, steps=steps, eta=sample_eta(cfg))
    log(f"  -> {out.name} {sims.shape} | {sec:.4f} s per realization (compute) "
        f"| this session {time.time() - t0:.0f}s")


# 7 ---------------------------------------------------------------------------
def load_ensembles(cfg, split="test", steps=None, eta=None):
    """(patches, {"SGS", "Diffusion", "BedMachine (ref.)"}, diffusion file) for one split."""
    from . import sgs_runner
    data = patches.load_patches(cfg, split)
    sgs = sgs_runner.load_sgs(cfg, split)
    path = ensemble_path(cfg, split, steps, eta)
    legacy = _dir(cfg, "results_dir", "ensembles") / f"diffusion_{split}.npz"   # pre-M5 name (full DDPM)
    if (not path.exists() and legacy.exists() and sample_eta(cfg, eta) == 1.0
            and sample_steps(cfg, steps) == int(cfg["diffusion"]["timesteps"])):
        path = legacy
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet: run python scripts/run_pipeline.py --config ... "
                                f"--stages sample --split {split} --sample-steps {sample_steps(cfg, steps)}"
                                + ("" if sample_eta(cfg, eta) == 1.0 else f" --eta {sample_eta(cfg, eta):g}"))
    dif = dict(np.load(path))
    if len(dif["sims"]) != len(data["surface"]):
        raise RuntimeError(f"{path.name} has {len(dif['sims'])} patches but patches_{split}.npz has "
                           f"{len(data['surface'])}: resample with --fresh")
    return data, {"SGS": sgs, "Diffusion": dif["sims"], "BedMachine (ref.)": data["bm_bed"][:, None]}, dif


def steps_comparison_table(cfg, split, steps_list=None, eta=None):
    """M5 (notebook 06): score every available steps setting on one split.

    Returns (table, sgs_row, ref_row, missing): table = one row per steps setting
    with the metrics + sec_per_realization; sgs_row / ref_row = SGS and BedMachine
    (ref.) rows on the same split; missing = steps settings not sampled yet.
    """
    steps_list = steps_list or cfg["diffusion"]["compare_steps"]
    rows, missing, base = [], [], None
    for st in sorted({sample_steps(cfg, s) for s in steps_list}, reverse=True):
        try:
            data, ens, dif = load_ensembles(cfg, split, st, eta)
        except FileNotFoundError:
            missing.append(st)
            continue
        if base is None:
            base = metrics.evaluate({k: v for k, v in ens.items() if k != "Diffusion"}, data, cfg)
        r = metrics.evaluate({"Diffusion": ens["Diffusion"]}, data, cfg).iloc[0].to_dict()
        rows.append({"steps": st, "eta": sample_eta(cfg, eta), **r,
                     "sec_per_realization": float(dif["sec_per_realization"])})
    if base is None:
        return pd.DataFrame(), None, None, missing
    timing_file = _dir(cfg, "sgs_dir") / "timing.json"
    timing = json.load(open(timing_file)) if timing_file.exists() else {}
    sgs_row = base.iloc[0].to_dict()
    sgs_row["sec_per_realization"] = timing.get(split, np.nan)
    return pd.DataFrame(rows), sgs_row, base.iloc[1].to_dict(), missing


def stage_evaluate(cfg, log=print):
    """Score SGS, diffusion and BedMachine (ref.) on the hidden radar of one split.
    Writes results/metrics/summary_<split>.csv (test also writes summary.csv), plus a
    copy summary_<split>_steps<N>[_eta<x>].csv kept per sampling setting."""
    split = sample_split(cfg)
    data, ens, dif = load_ensembles(cfg, split)
    summary = metrics.evaluate(ens, data, cfg)
    timing_file = _dir(cfg, "sgs_dir") / "timing.json"
    timing = json.load(open(timing_file)) if timing_file.exists() else {}
    summary["sec_per_realization"] = [timing.get(split, np.nan), float(dif["sec_per_realization"]), np.nan]
    summary["sample_steps"] = [np.nan, int(dif.get("steps", cfg["diffusion"]["timesteps"])), np.nan]
    summary["ddim_eta"] = [np.nan, sample_eta(cfg), np.nan]
    out = _dir(cfg, "results_dir", "metrics")
    summary.to_csv(out / f"summary_{split}.csv", index=False)
    summary.to_csv(out / f"summary_{split}_{ensemble_tag(cfg)}.csv", index=False)   # kept per setting
    if split == "test":
        summary.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 140, "display.precision", 3):
        log(f"  {split} split:")
        log(summary.drop(columns=["n_points"]).to_string(index=False))
    # M6: per-patch sums, 95% bootstrap CIs over patches, paired differences + verdict, by distance (D27)
    tables = metrics.evaluation_tables(ens, data, cfg)
    for key, df in tables.items():
        df.to_csv(out / f"{key}_{split}.csv", index=False)
    if len(tables["paired"]):
        with pd.option_context("display.width", 160, "display.precision", 3):
            log("  paired difference diffusion - SGS (95% CI over patches, pre-registered verdict):")
            log(tables["paired"][["metric", "kind", "diff", "lo", "hi", "threshold", "verdict"]].to_string(index=False))
    log(f"  -> {', '.join(f'{k}_{split}.csv' for k in tables)} in {out}")
    return tables


# 8 ---------------------------------------------------------------------------
def stage_figures(cfg, log=print):
    """Draw every figure whose inputs exist, so this can run after any stage."""
    fig = _dir(cfg, "results_dir", "figures")
    sgs_dir, res = _dir(cfg, "sgs_dir"), _dir(cfg, "results_dir")
    done = []

    ds = load_region_file(cfg)
    index = pd.read_csv(_dir(cfg, "patches_dir") / "index.csv")
    plotting.region_overview(ds, index, fig / "01_region_overview.png"); done.append("region")

    if (sgs_dir / "geomodel.pkl").exists():
        geo = geostats.GeoModel.load(sgs_dir / "geomodel.pkl")
        plotting.variogram_fit(geo, fig / "02_variogram_fit.png"); done.append("variogram")

    if (res / "checkpoints" / "loss.csv").exists():
        plotting.training_loss(pd.read_csv(res / "checkpoints" / "loss.csv"), fig / "03_training_loss.png"); done.append("loss")

    legacy = res / "ensembles" / "diffusion_test.npz"
    have_ensembles = (sgs_dir / "sgs_test.npz").exists() and (ensemble_path(cfg, "test").exists() or (
        legacy.exists() and sample_steps(cfg) == int(cfg["diffusion"]["timesteps"])))
    if have_ensembles:
        test, ens, _ = load_ensembles(cfg, "test")
        gen = {k: v for k, v in ens.items() if v.shape[1] > 1}
        i = int(np.argmax(np.isfinite(test["check_bed"]).sum((1, 2))))      # patch with most held-out radar
        plotting.patch_comparison(test, i, gen, fig / "04_test_patch_comparison.png")

        curves, bins = variogram_curves(test, gen)
        plotting.variogram_comparison(curves, bins, fig / "06_variogram_comparison.png")
        for name, e in gen.items():
            plotting.animate_realizations(e[i], fig / f"07_animation_{name.lower()}.gif", title=name)
        done.append("ensembles")

    if (res / "metrics" / "summary.csv").exists():
        plotting.metrics_bars(pd.read_csv(res / "metrics" / "summary.csv"), fig / "05_metrics.png")
        done.append("metrics")
    written = poster_figures(cfg, "test", log=lambda *a: None)
    if written:
        done.append(f"{len(written)} poster figures in poster/")
    log(f"  figures ({', '.join(done)}) written to {fig}")


# 8b --- M6 poster figures -----------------------------------------------------
def variogram_curves(data, gen, n_real=8, max_lag=16000, n_bins=8):
    """Semivariogram at held-out radar: the radar itself and the mean over the first
    n_real realizations of each method (Lab 3's comparison plot)."""
    bins = np.linspace(0, max_lag, n_bins + 1)
    curves = {"held-out radar": metrics.semivariogram_at_checks(data["check_bed"], data, bins)}
    for name, e in gen.items():
        curves[name] = np.nanmean([metrics.semivariogram_at_checks(e[:, r], data, bins)
                                   for r in range(min(n_real, e.shape[1]))], axis=0)
    return curves, bins


def figure_patch(cfg, data):
    """Patch used for the 3D figures / patch comparison: figures.patch_index, or the
    patch with the most held-out radar (as figure 04)."""
    i = (cfg.get("figures") or {}).get("patch_index")
    return int(i) if i is not None else int(np.argmax(np.isfinite(data["check_bed"]).sum((1, 2))))


def study_boxes(cfg):
    """{label: (box, colour)} for the study-area map: val box and test box."""
    reg = cfg["region"]
    boxes = {}
    if reg.get("val_box"):
        boxes["val box (Meridian)"] = (reg["val_box"], "tab:orange")
    boxes["test box B" if not cfg.get("demo") else "test box (demo)"] = (reg["test_box"], "tab:red")
    return boxes


def _metric_files(cfg, split):
    m = _dir(cfg, "results_dir", "metrics")
    return {k: m / f"{k}_{split}.csv" for k in ("per_patch", "ci", "paired", "by_distance", "summary", "timing")}


def quality_time_table(cfg, split="test", log=print):
    """Points for plotting.quality_vs_time: CRPS (+ 95% CI) and seconds per realization
    for SGS gstatsim, SGS fast and every sampled diffusion steps setting.

    All CRPS values come from ONE split (SGS and diffusion scored on the same patches):
    the test split if at least two steps settings were sampled there, otherwise val
    (the M5 steps curve) if it exists. Times are end to end from timing_test.csv where a
    setting was timed (time per realization does not depend on the split). A setting
    that was sampled but not timed gets an ESTIMATE, linear in steps from the timed
    setting with the nearest number of steps (sampling cost is linear in steps); only
    with no timed diffusion setting at all is the sampling run's compute time used
    (it can include machine sleep). time_source says which.
    A setting that was timed but not sampled on the curve split (e.g. 1000 steps on
    test, timing-only) is added as kind 'diffusion_val' when the val curve has it and
    an anchor setting sampled on both splits: CRPS = curve CRPS(anchor) x
    val CRPS(setting) / val CRPS(anchor), no CI -- labelled "quality from val curve".
    Returns (points DataFrame, split used)."""
    from . import timing as timing_mod
    steps_all = sorted({sample_steps(cfg, s) for s in list(cfg["diffusion"].get("compare_steps") or [])
                        + list(cfg["timing"].get("steps") or []) + [sample_steps(cfg)]})
    have = {sp: [st for st in steps_all if ensemble_path(cfg, sp, st).exists()] for sp in ("test", "val")}
    has_val = (resolve_path(cfg, "patches_dir") / "patches_val.npz").exists()
    curve = split if len(have[split]) >= 2 or not (has_val and have["val"]) else "val"
    if not have[curve]:
        return pd.DataFrame(), curve
    tfile = _metric_files(cfg, "test")["timing"]
    tdf = pd.read_csv(tfile) if tfile.exists() else pd.DataFrame()
    rows, data, sgs_pp = [], None, None
    for st in have[curve]:
        data, ens, dif = load_ensembles(cfg, curve, st)
        pp = metrics.per_patch({"SGS": ens["SGS"], "Diffusion": ens["Diffusion"]}, data, cfg)
        ci = metrics.bootstrap_ci(pp, cfg)
        c = ci[(ci.method == "Diffusion") & (ci.metric == "crps")].iloc[0]
        if sgs_pp is None:
            sgs_pp = ci[(ci.method == "SGS") & (ci.metric == "crps")].iloc[0]
        sec, src, sp = _diffusion_seconds(tdf, st, float(dif["sec_per_realization"]))
        rows.append({"label": f"Diffusion {st} steps", "kind": "diffusion", "steps": st, "sec_per_realization": sec,
                     "crps": c.value, "crps_lo": c.lo, "crps_hi": c.hi, "speedup_vs_gstatsim": sp, "time_source": src})
    # timing-only settings (timed, not sampled on the curve split): quality from the val curve
    timed = sorted({int(x) for x in tdf.steps.dropna()}) if len(tdf) and "steps" in tdf else []
    anchors = [st for st in have[curve] if st in have["val"]]
    if curve != "val" and anchors:
        anchor = max(anchors)
        val_crps = {}
        for st in [anchor] + [t for t in timed if t not in have[curve] and t in have["val"]]:
            vdata, vens, _ = load_ensembles(cfg, "val", st)
            val_crps[st] = float(metrics.evaluate({"Diffusion": vens["Diffusion"]}, vdata, cfg).crps.iloc[0])
        base = next(r["crps"] for r in rows if r["steps"] == anchor)
        for st in sorted(val_crps):
            if st == anchor:
                continue
            sec, src, sp = _diffusion_seconds(tdf, st, np.nan)
            rows.append({"label": f"Diffusion {st} steps", "kind": "diffusion_val", "steps": st,
                         "sec_per_realization": sec, "crps": base * val_crps[st] / val_crps[anchor],
                         "crps_lo": np.nan, "crps_hi": np.nan, "speedup_vs_gstatsim": sp,
                         "time_source": f"{src}; quality from val curve (x CRPS ratio to {anchor} steps)"})
    for eng in ("gstatsim", "fast"):
        trow = tdf[tdf.method == f"SGS ({eng})"] if len(tdf) else pd.DataFrame()
        if len(trow):
            sec, src = float(trow.sec_per_realization.iloc[0]), "end-to-end timing"
        elif eng == "fast":
            tj = _dir(cfg, "sgs_dir") / "timing.json"
            sec = json.load(open(tj)).get(curve, np.nan) if tj.exists() else np.nan
            src = "SGS run (timing.json)"
        else:
            continue
        if not np.isfinite(sec):
            continue
        rows.append({"label": f"SGS {eng}", "kind": f"sgs_{eng}", "steps": np.nan, "sec_per_realization": sec,
                     "crps": sgs_pp.value, "crps_lo": sgs_pp.lo, "crps_hi": sgs_pp.hi, "speedup_vs_gstatsim": np.nan,
                     "time_source": src})
    # speed-up vs gstatsim for diffusion points timed only in the sampling run
    g = [r for r in rows if r["kind"] == "sgs_gstatsim"]
    if g:
        for r in rows:
            if r["kind"].startswith("diffusion") and not np.isfinite(r["speedup_vs_gstatsim"]):
                r["speedup_vs_gstatsim"] = g[0]["sec_per_realization"] / r["sec_per_realization"]
    return pd.DataFrame(rows), curve


def _diffusion_seconds(tdf, steps, fallback):
    """(sec per realization, time_source, speed-up vs gstatsim) for one diffusion setting:
    measured in timing_<split>.csv, else linear in steps from the nearest timed setting,
    else `fallback` (the sampling run's compute time)."""
    dif = tdf[tdf.method.str.startswith("Diffusion")] if len(tdf) else pd.DataFrame()
    if not len(dif):
        return fallback, "sampling run (compute)", np.nan
    hit = dif[dif.steps == steps]
    if len(hit):
        sp = hit.speedup_vs_gstatsim.iloc[0] if "speedup_vs_gstatsim" in hit else np.nan
        return float(hit.sec_per_realization.iloc[0]), "end-to-end timing" + (" (scaled)" if bool(hit.scaled.iloc[0]) else ""), float(sp)
    ref = dif.iloc[(dif.steps - steps).abs().argsort().iloc[0]]
    return (float(ref.sec_per_realization) * steps / float(ref.steps),
            f"estimated: linear in steps from timed {int(ref.steps)} steps", np.nan)


POSTER_FILES = {
    "quality_vs_time": "10_quality_vs_time.png",
    "closeness": "11_closeness_{split}.png",
    "study_area": "12_study_area_map.png",
    "metrics_ci": "13_metrics_ci_{split}.png",
    "by_distance": "14_error_by_distance_{split}.png",
    "variogram": "15_variogram_comparison_{split}.png",
    "patch": "16_patch_comparison_{split}.png",
    "timing": "17_timing_{split}.png",
    "block3d": "18_block3d_{split}.png",
    "video": "19_video_3d_{split}.mp4",
    "terrain": "20_improvement_vs_terrain.png",
}


def poster_path(cfg, key, split="test"):
    return _dir(cfg, "results_dir", "figures/poster") / POSTER_FILES[key].format(split=split)


def poster_figures(cfg, split="test", log=print, with_3d=True):
    """Every poster figure whose inputs exist, at figures.poster_dpi, in results/figures/poster/.
    Returns {key: path} of the files written (the 3D video is make_video, separately)."""
    f = cfg.get("figures") or {}
    dpi = int(f.get("poster_dpi", 300))
    margin = float(cfg["evaluation"].get("closeness_margin", 0.10))
    gap = float(cfg["evaluation"].get("closeness_gap", 0.05))
    out = {}
    files = _metric_files(cfg, split)
    idx_file = resolve_path(cfg, "patches_dir") / "index.csv"
    if idx_file.exists():
        reg = cfg["region"]
        lims = (reg["lat_min"], reg["lon_min"], reg["lon_max"]) if "lat_min" in reg else None
        p = poster_path(cfg, "study_area")
        plotting.study_area_map(pd.read_csv(idx_file), study_boxes(cfg), p, region_limits=lims, dpi=dpi,
                                title="Study area: Antarctic Peninsula" if not cfg.get("demo") else "Study area (demo)")
        out["study_area"] = p
    if files["ci"].exists():
        paired = pd.read_csv(files["paired"]) if files["paired"].exists() else None
        p = poster_path(cfg, "metrics_ci", split)
        plotting.metrics_ci_bars(pd.read_csv(files["ci"]), paired, p, dpi=dpi); out["metrics_ci"] = p
        if paired is not None and len(paired):
            p = poster_path(cfg, "closeness", split)
            plotting.closeness_plot(paired, margin, gap, p, dpi=dpi); out["closeness"] = p
    if files["by_distance"].exists():
        p = poster_path(cfg, "by_distance", split)
        plotting.error_by_distance(pd.read_csv(files["by_distance"]), p, dpi=dpi); out["by_distance"] = p
    tfile = _metric_files(cfg, "test")["timing"]
    if tfile.exists():
        p = poster_path(cfg, "timing", "test")
        plotting.timing_bars(pd.read_csv(tfile), p, dpi=dpi); out["timing"] = p
    try:
        data, ens, _ = load_ensembles(cfg, split)
    except FileNotFoundError:
        data = None
    if data is not None:
        pts, curve = quality_time_table(cfg, split, log)
        if len(pts):
            pts.to_csv(_dir(cfg, "results_dir", "metrics") / f"quality_time_{split}.csv", index=False)
            p = poster_path(cfg, "quality_vs_time")
            plotting.quality_vs_time(pts, margin, p, dpi=dpi,
                                     title=f"Quality vs computation time ({curve} split; CRPS whiskers = 95% CI over patches)")
            out["quality_vs_time"] = p
        gen = {k: v for k, v in ens.items() if v.shape[1] > 1}
        i = figure_patch(cfg, data)
        p = poster_path(cfg, "patch", split)
        plotting.patch_comparison(data, i, gen, p, dpi=dpi); out["patch"] = p
        curves, bins = variogram_curves(data, gen)
        p = poster_path(cfg, "variogram", split)
        plotting.variogram_comparison(curves, bins, p, dpi=dpi); out["variogram"] = p
        if with_3d:
            try:
                p = poster_path(cfg, "block3d", split)
                plotting.block_3d_pair(data["surface"][i], {k: v[i, 0] for k, v in gen.items()}, data["x"][i],
                                       data["y"][i], str(p), data["cond_bed"][i], data["check_bed"][i],
                                       z_exaggeration=float(f.get("z_exaggeration", 5.0)))
                out["block3d"] = p
            except ImportError:
                log("  pyvista not installed: 3D still skipped")
    if all((_metric_files(cfg, s)["ci"]).exists() for s in ("val", "test")):
        res = terrain_improvement(cfg, log=log)
        if res is not None:
            df, stats, holds = res
            p = poster_path(cfg, "terrain")
            plotting.improvement_vs_terrain(df, stats, p, dpi=dpi, holds=holds)
            out["terrain"] = p
    log(f"  poster figures: {', '.join(v.name for v in out.values())}")
    return out


def terrain_improvement(cfg, splits=("val", "test"), steps=None, log=print):
    """D29 (exploratory): per-patch CRPS improvement of diffusion over SGS vs terrain, for
    the val and test patches at the chosen sampling setting. Writes
    results/metrics/improvement_vs_terrain.csv (one row per patch) and
    improvement_vs_terrain_stats.csv (Spearman rho + CI per descriptor and split, and the
    holds-up verdict). Returns (df, stats, holds) or None if a split is missing."""
    e = cfg["evaluation"]
    nb, seed = int(e.get("bootstrap_n", 1000)), int(e.get("bootstrap_seed", 0))
    frames = []
    for split in splits:
        try:
            data, ens, _ = load_ensembles(cfg, split, steps)
        except FileNotFoundError as err:
            log(f"  improvement vs terrain skipped: {err}")
            return None
        pp = metrics.per_patch({k: ens[k] for k in ("SGS", "Diffusion")}, data, cfg)
        d = metrics.crps_improvement(pp).merge(metrics.patch_terrain(data), on="patch")
        d.insert(0, "split", split)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    cols = ["surf_bed_corr", "ice_thickness_m"]
    stats, rows, holds = {}, [], {}
    for c in cols:
        stats[c] = {"pooled": metrics.spearman_ci(df[c], df.improvement, nb, seed)}
        for split in splits:
            g = df[df.split == split]
            stats[c][split] = metrics.spearman_ci(g[c], g.improvement, nb, seed)
        holds[c] = metrics.terrain_holds_up(stats[c]["pooled"], stats[c].get("test", stats[c]["pooled"]))
        for k, v in stats[c].items():
            rows.append({"descriptor": c, "set": k, **v, "holds_up": holds[c]})
    mdir = _dir(cfg, "results_dir", "metrics")
    df.to_csv(mdir / "improvement_vs_terrain.csv", index=False)
    pd.DataFrame(rows).to_csv(mdir / "improvement_vs_terrain_stats.csv", index=False)
    for c in cols:
        st = stats[c]["pooled"]
        log(f"  improvement vs {c}: Spearman {st['rho']:+.2f} [{st['lo']:+.2f}, {st['hi']:+.2f}] (val+test), "
            f"test alone {stats[c]['test']['rho']:+.2f} -> {'holds up' if holds[c] else 'does not hold up'}")
    return df, stats, holds


def make_video(cfg, split="test", log=print):
    """M6 3D video of one test patch (figures.video settings): SGS and diffusion side by
    side, cycling through realizations with a slow orbit; MP4 + GIF + still."""
    v = (cfg.get("figures") or {}).get("video", {})
    data, ens, _ = load_ensembles(cfg, split)
    i = figure_patch(cfg, data)
    gen = {k: e[i] for k, e in ens.items() if e.shape[1] > 1}
    return plotting.video_3d(data["surface"][i], gen, data["x"][i], data["y"][i], poster_path(cfg, "video", split),
                             data["cond_bed"][i], data["check_bed"][i], n_real=int(v.get("n_realizations", 24)),
                             seconds=float(v.get("seconds", 20)), fps=int(v.get("fps", 30)),
                             size=(int(v.get("width", 1920)), int(v.get("height", 1080))),
                             orbit_degrees=float(v.get("orbit_degrees", 60)),
                             z_exaggeration=float((cfg.get("figures") or {}).get("z_exaggeration", 5.0)), log=log)


FINAL_FILES = {
    "method": "01_method_diagram.png",
    "study_area": "02_study_area_map.png",
    "patch": "03_patch_comparison_{split}.png",
    "block3d": "04_block3d_{split}.png",
    "video": "05_video_3d_{split}.mp4",
    "quality_vs_time": "06_quality_vs_time.png",
    "closeness": "07_closeness_{split}.png",
    "profile": "08_profile_{split}.png",
    "pred_vs_obs": "09_pred_vs_obs_{split}.png",
    "variogram": "10_variogram_{split}.png",
    "training": "11_sgs_training_data.png",
    "denoising": "12_diffusion_denoising_strip.png",
}


def variogram_realizations(data, gen, n_real=20, max_lag=16000, n_bins=8):
    """Like variogram_curves, but keeps every realization: {"hidden radar": (n_bins,),
    method: (n_real, n_bins)} (poster figure 10 draws a band across realizations)."""
    bins = np.linspace(0, max_lag, n_bins + 1)
    curves = {"hidden radar": metrics.semivariogram_at_checks(data["check_bed"], data, bins)}
    for name, e in gen.items():
        curves[name] = np.array([metrics.semivariogram_at_checks(e[:, r], data, bins)
                                 for r in range(min(n_real, e.shape[1]))])
    return curves, bins


def training_figure_patch(train, sims, top_frac=0.05):
    """Training patch for poster figure 11: among the top `top_frac` by (radar pixels x
    bed relief of realization 1), the one whose SGS realizations differ most (mean std),
    so the bed maps visibly differ while the radar is dense."""
    n_radar = np.isfinite(train["cond_bed"]).sum((1, 2))
    relief = np.nanpercentile(sims[:, 0], 95, axis=(1, 2)) - np.nanpercentile(sims[:, 0], 5, axis=(1, 2))
    score = n_radar * relief
    top = np.argsort(score)[::-1][:max(1, int(round(top_frac * len(score))))]
    spread = sims[top].std(1).mean((1, 2))
    return int(top[np.argmax(spread)])


def final_path(cfg, key, split="test"):
    return _dir(cfg, "results_dir", "figures/poster_final") / FINAL_FILES[key].format(split=split)


def poster_final(cfg, split="test", log=print, video=True):
    """The final poster set in results/figures/poster_final/ (loads saved files only,
    no stage runs): method diagram, study-area map, the 2D patch comparison and the 3D
    still + video of figures.patch_index, the poster-styled quality-vs-time and closeness
    plots, and captions.md (one sentence per figure). Returns {key: path}."""
    f = cfg.get("figures") or {}
    fin = f.get("final") or {}
    dpi = int(f.get("poster_dpi", 300))
    zex = float(fin.get("z_exaggeration", f.get("z_exaggeration", 2.0)))
    elev, azim = float(fin.get("camera_elevation", 32)), float(fin.get("camera_azimuth", 30))
    region = fin.get("region_label") or ("test box B, southern Palmer Land" if split == "test" else f"the {split} split")
    margin = float(cfg["evaluation"].get("closeness_margin", 0.10))
    gap = float(cfg["evaluation"].get("closeness_gap", 0.05))
    steps = sample_steps(cfg)
    out, cap = {}, {}

    p = final_path(cfg, "method")
    plotting.method_diagram(p, dpi=dpi); out["method"] = p
    cap["method"] = ("Method: the BedMachine v3 ice surface and Bedmap3 radar are cut into 16 × 16 km patches; "
                     "SGS simulates bed realizations that are both the baseline and the training targets for a "
                     "conditional diffusion model, and both methods are scored on radar hidden from them in "
                     "test box B (southern Palmer Land, test split).")

    idx_file = resolve_path(cfg, "patches_dir") / "index.csv"
    if idx_file.exists():
        reg = cfg["region"]
        lims = (reg["lat_min"], reg["lon_min"], reg["lon_max"]) if "lat_min" in reg else None
        p = final_path(cfg, "study_area")
        plotting.study_area_map(pd.read_csv(idx_file), study_boxes(cfg), p, region_limits=lims, dpi=dpi,
                                title="Study area: Antarctic Peninsula" if not cfg.get("demo") else "Study area (demo)")
        out["study_area"] = p
        cap["study_area"] = ("Study area on the Antarctic Peninsula: the training windows, the validation box "
                             "around Meridian Glacier (val split, used for tuning) and test box B in southern "
                             "Palmer Land (test split, never seen in training), where every reported score comes from.")

    data, ens, _ = load_ensembles(cfg, split)
    gen = {k: ens[k] for k in ("SGS", "Diffusion")}
    i = figure_patch(cfg, data)
    n_real = gen["SGS"].shape[1]
    cx, cy = float(np.mean(data["x"][i])) / 1000, float(np.mean(data["y"][i])) / 1000
    where = f"{region} ({split} split, patch {i}, centred at x = {cx:.0f} km, y = {cy:.0f} km in EPSG:3031)"
    dots = "white dots = radar both methods saw, red dots = hidden radar used only for scoring"

    p = final_path(cfg, "patch", split)
    plotting.patch_panels_2d(data, i, gen, p, dpi=dpi, title=f"One 16 × 16 km test patch, {region}")
    out["patch"] = p
    cap["patch"] = (f"One 16 × 16 km test patch from {where}: rows are SGS and diffusion; columns show the radar "
                    f"points on the grey ice surface ({dots}), two realizations, the ensemble mean and the "
                    f"ensemble spread (std) of {n_real} realizations, with all bed panels on one shared colour "
                    f"scale (bed elevation, m).")

    note = f"{region[0].upper() + region[1:]} · test patch {i} · 16 × 16 km · vertical exaggeration ×{zex:g}"
    try:
        p = final_path(cfg, "block3d", split)
        plotting.block_3d_pair(data["surface"][i], {k: v[i, 0] for k, v in gen.items()}, data["x"][i], data["y"][i],
                               str(p), data["cond_bed"][i], data["check_bed"][i], z_exaggeration=zex,
                               elevation=elev, azimuth=azim, suptitle=note)
        out["block3d"] = p
        cap["block3d"] = (f"The same test patch from {where} in 3D (16 × 16 km, vertical exaggeration ×{zex:g}): one "
                          f"SGS and one diffusion realization of the bed (colour = bed elevation, m) under "
                          f"translucent blue ice, with {dots}.")
        if video:
            v = f.get("video", {})
            nv = int(v.get("n_realizations", 24))
            files = plotting.video_3d(data["surface"][i], {k: e[i] for k, e in gen.items()}, data["x"][i],
                                      data["y"][i], final_path(cfg, "video", split), data["cond_bed"][i],
                                      data["check_bed"][i], n_real=nv, seconds=float(v.get("seconds", 20)),
                                      fps=int(v.get("fps", 30)),
                                      size=(int(v.get("width", 1920)), int(v.get("height", 1080))),
                                      orbit_degrees=float(v.get("orbit_degrees", 60)), z_exaggeration=zex,
                                      elevation=elev, azimuth=azim, note=note, log=log)
            for fpath in files:
                out["video" + {".mp4": "", ".gif": "_gif", ".png": "_still"}[fpath.suffix]] = fpath
            cap["video"] = (f"Video of the same test patch from {where}, 16 × 16 km, vertical exaggeration ×{zex:g}: "
                            f"SGS (left) and diffusion (right) cycle through {min(nv, n_real)} realizations each while "
                            f"the camera orbits; colour = bed elevation (m), {dots} (MP4, GIF fallback and a still).")
    except ImportError:
        log("  pyvista not installed: 3D still and video skipped")

    pts, curve = quality_time_table(cfg, split, log)
    if len(pts):
        p = final_path(cfg, "quality_vs_time")
        plotting.quality_vs_time_poster(pts, margin, p, dpi=dpi, chosen_steps=steps,
                                        title=f"Quality vs computer time ({'test box B' if split == 'test' else split})")
        out["quality_vs_time"] = p
        ch = pts[(pts.kind == "diffusion") & (pts.steps == steps)]
        fast = pts[pts.kind == "sgs_fast"]
        speed = ""
        if len(ch) and np.isfinite(ch.speedup_vs_gstatsim.iloc[0]):
            speed = f"; diffusion at {steps} steps is {ch.speedup_vs_gstatsim.iloc[0]:.1f}× faster than gstatsim (the Lab 3 tool)"
            if len(fast):
                speed += (f" but {ch.sec_per_realization.iloc[0] / fast.sec_per_realization.iloc[0]:.0f}× "
                          f"slower than the fast SGS engine")
        cap["quality_vs_time"] = (f"Quality vs computer time in {region} ({curve} split, {len(data['surface'])} "
                                  f"patches): error at the hidden radar (CRPS, m, lower is better; whiskers = 95% "
                                  f"CI over patches) against seconds per bed map for diffusion (blue, one dot per "
                                  f"number of sampling steps; hollow = 1000 steps, timed only, quality estimated from "
                                  f"the val curve) and SGS (orange), with the shaded band = within "
                                  f"{margin * 100:.0f}% of SGS{speed}.")

    pf = _metric_files(cfg, split)["paired"]
    if pf.exists():
        paired = pd.read_csv(pf)
        p = final_path(cfg, "closeness", split)
        plotting.closeness_poster(paired, margin, gap, p, dpi=dpi,
                                  title=f"Is diffusion close to SGS? ({'test box B' if split == 'test' else split})")
        out["closeness"] = p
        reg_ = paired[paired.verdict != "not pre-registered"]
        nc = int((reg_.verdict == "close").sum())
        notc = ", ".join(reg_.metric[reg_.verdict != "close"].map(lambda m: {"mae_mean": "MAE", "rmse_mean": "RMSE",
                                                                        "crps": "CRPS"}.get(m, m)))
        cap["closeness"] = (f"Pre-registered closeness test in {region} ({split} split, "
                            f"{int(paired.n_patches.iloc[0])} patches): dot = diffusion minus SGS on the same "
                            f"patches, bar = 95% CI; green = close (the CI ends inside the band: within "
                            f"{margin * 100:.0f}% of SGS for the errors, within {gap:g} of SGS's distance from ideal "
                            f"calibration), red = not close; close on {nc} of {len(reg_)} metrics"
                            + (f" (not close: {notc})." if notc else "."))

    _poster_final_round2(cfg, split, data, gen, i, region, where, dpi, steps, out, cap, log)

    lines = ["# Poster figures: captions", "",
             f"Generated by `pipeline.poster_final` (notebook 07) from saved results; {split} split, "
             f"diffusion at {steps} sampling steps, patch {i}.", ""]
    for key, fname in FINAL_FILES.items():
        if key in cap:
            name = fname.format(split=split)
            if key == "video":
                name += f" (+ {name[:-4]}.gif, {name[:-4]}_still.png)"
            lines += [f"**{name}**: {cap[key]}", ""]
    cp = _dir(cfg, "results_dir", "figures/poster_final") / "captions.md"
    cp.write_text("\n".join(lines))
    out["captions"] = cp
    log(f"  poster_final: {', '.join(v.name for v in out.values())}")
    return out


def _poster_final_round2(cfg, split, data, gen, i, region, where, dpi, steps, out, cap, log=print):
    """Poster figures 08-12 (round 2, 2026-11-28): profile along a hidden radar line,
    predicted vs measured, variogram, SGS training data, diffusion denoising strip."""
    from . import sgs_runner
    interval = tuple(cfg["evaluation"].get("interval", [5, 95]))
    box = "test box B" if split == "test" else f"the {split} split"
    n_real = gen["SGS"].shape[1]

    line = metrics.hidden_radar_transect(data["check_bed"][i], data["cond_bed"][i])
    if line is None:
        log(f"  patch {i}: no straight hidden radar line that continues into visible radar: 08 skipped")
    else:
        px = abs(float(data["x"][i][1] - data["x"][i][0])) / 1000
        L, H = (line["t1"] - line["t0"]) * px, (line["h1"] - line["h0"]) * px
        p = final_path(cfg, "profile", split)
        plotting.profile_poster(data, i, gen, line, p, dpi=dpi, interval=interval,
                                title="Along a radar line hidden from both methods: how close are their guesses?")
        out["profile"] = p
        cap["profile"] = (f"The bed along one straight radar flight line in {where}: the line ({L:.0f} km) starts in "
                          f"radar both methods saw (white dots) and runs {H:.1f} km into the hidden half, where the "
                          f"measured bed (black line, {line['n_hidden']} hidden radar pixels) was seen by neither "
                          f"method; shaded bands = the {interval[0]}-{interval[1]}% range of {n_real} realizations, "
                          f"solid lines = their average (SGS orange, diffusion blue); the inset shows the line "
                          f"(yellow) on the patch. Chosen as the longest straight run of hidden radar in this patch "
                          f"whose flight line continues into radar the methods saw.")

    p = final_path(cfg, "pred_vs_obs", split)
    _, rmse = plotting.pred_vs_obs_poster(data, gen, p, dpi=dpi,
                                          title=f"Predicted vs measured bed at the hidden radar ({box})")
    out["pred_vs_obs"] = p
    n_pts = int(np.isfinite(data["check_bed"]).sum())
    cap["pred_vs_obs"] = (f"Predicted vs measured bed at every hidden radar point in {region} ({split} split, "
                          f"{len(data['surface'])} patches, {n_pts:,} points): the average of {n_real} realizations "
                          f"against the radar neither method saw, dashed = 1:1 line; RMSE over all points "
                          f"SGS {rmse['SGS']:.0f} m, diffusion {rmse['Diffusion']:.0f} m.")

    curves, bins = variogram_realizations(data, gen)
    p = final_path(cfg, "variogram", split)
    plotting.variogram_poster(curves, bins, p, dpi=dpi, interval=interval,
                              title=f"Does each method's bed vary like the real bed? ({box})")
    out["variogram"] = p
    nr = len(curves["SGS"])
    cap["variogram"] = (f"Spatial structure at the hidden radar in {region} ({split} split): semivariance (half the "
                        f"mean squared difference in bed elevation between two points) against the distance between "
                        f"them, pairs taken within each patch, for the measured hidden radar (black) and for SGS "
                        f"(orange) and diffusion (blue) at the same points (lines = average of {nr} realizations, "
                        f"bands = {interval[0]}-{interval[1]}% range across realizations).")

    try:
        train = patches.load_patches(cfg, "train")
        sims = sgs_runner.load_sgs(cfg, "train")
    except FileNotFoundError:
        train = None
        log("  no train patches / SGS: 11 skipped")
    if train is not None:
        j = training_figure_patch(train, sims)
        n_used = cfg["diffusion"].get("n_realizations_per_patch") or sims.shape[1]
        note = (f"×{sims.shape[1]} SGS maps per patch\n"
                f"(first {n_used} used), {len(sims):,} patches")
        p = final_path(cfg, "training")
        plotting.sgs_training_poster(train, sims, j, p, dpi=dpi, note=note,
                                     title="What the diffusion model learns from: many SGS bed maps per training patch")
        out["training"] = p
        cx, cy = float(np.mean(train["x"][j])) / 1000, float(np.mean(train["y"][j])) / 1000
        cap["training"] = (f"Training data for the diffusion model: one 16 × 16 km training patch (train split, patch "
                           f"{j}, centred at x = {cx:.0f} km, y = {cy:.0f} km in EPSG:3031) with its ice surface and "
                           f"all its radar (white dots), and four of its {sims.shape[1]} SGS realizations on one colour "
                           f"scale (bed elevation, m): all honour the radar exactly and differ between the lines; the "
                           f"model was trained on the first {n_used} realizations of each of the {len(sims):,} training "
                           f"patches, given the surface and the radar.")

    try:
        model, scaler = diffusion.load_checkpoint(checkpoint_for_sampling(cfg))
    except FileNotFoundError:
        model = None
        log("  no checkpoint: 12 skipped")
    if model is not None:
        keep, states, est, final = diffusion.denoising_trajectory(
            model, scaler, data, i, n_real, diffusion.sample_seed(cfg, split, i), steps, sample_eta(cfg))
        dev = float(np.abs(final - gen["Diffusion"][i, 0]).max())
        log(f"  denoising strip: final map vs saved realization 1, max |difference| {dev:.2f} m")
        p = final_path(cfg, "denoising")
        plotting.denoising_strip_poster(keep, states, est, final, steps, data["cond_bed"][i], data["x"][i],
                                        data["y"][i], p, dpi=dpi,
                                        title=f"Diffusion: from random noise to a bed map in {steps} steps")
        out["denoising"] = p
        cap["denoising"] = (f"How diffusion makes one bed map: realization 1 of {box} patch {i} (the patch in "
                            f"figures 03-05). It starts from random noise "
                            f"around the surface-based trend and removes a little noise at each of {steps} steps, "
                            f"guided by the ice surface and the visible radar; top row = the noisy map after "
                            f"{', '.join(str(k + 1) for k in keep[1:-1])} and {steps} steps, bottom row = the model's "
                            f"guess of the finished map at that step; the last column is the saved realization "
                            f"(white dots = radar it saw), on one colour scale (bed elevation, m).")


PRINT_FILES = {"data_map": "data_map.png", "training": "sgs_training_data.png", "denoising": "denoising_strip.png",
               "closeness": "closeness.png", "patch": "patch_comparison.png", "profile": "profile.png",
               "block3d": "block3d.png", "variogram": "variogram.png"}


def poster_print(cfg, sizes, split="test", log=print, dpi=300):
    """Poster figures drawn at EXACTLY their placed size (the caller passes
    sizes = {key: (width_in, height_in)}, in inches), so every font prints at >= 24 pt. Loads saved
    results only (the denoising chain of one saved realization is re-run, ~10 s).
    Writes results/figures/poster_print/<PRINT_FILES[key]>; returns {key: path}."""
    from . import sgs_runner
    d = _dir(cfg, "results_dir", "figures/poster_print")
    out = {}
    data, ens, _ = load_ensembles(cfg, split)
    gen = {k: ens[k] for k in ("SGS", "Diffusion")}
    i = figure_patch(cfg, data)
    if "data_map" in sizes:
        reg = cfg["region"]
        lims = (reg["lat_min"], reg["lon_min"], reg["lon_max"]) if "lat_min" in reg else None
        boxes = {("Validation: Meridian\n(used to tune\nsettings)" if k.startswith("val")
                  else "Test: southern\nPalmer Land\n(unseen)"): v for k, v in study_boxes(cfg).items()}
        out["data_map"] = d / PRINT_FILES["data_map"]
        plotting.data_map_print(pd.read_csv(resolve_path(cfg, "patches_dir") / "index.csv"), boxes,
                                sizes["data_map"], out["data_map"], dpi, region_limits=lims, labels=False)
    if "training" in sizes:
        train, sims = patches.load_patches(cfg, "train"), sgs_runner.load_sgs(cfg, "train")
        out["training"] = d / PRINT_FILES["training"]
        plotting.sgs_training_print(train, sims, training_figure_patch(train, sims), sizes["training"],
                                    out["training"], dpi)
    if "denoising" in sizes:
        model, scaler = diffusion.load_checkpoint(checkpoint_for_sampling(cfg))
        steps = sample_steps(cfg)
        keep, states, est, final = diffusion.denoising_trajectory(
            model, scaler, data, i, gen["SGS"].shape[1], diffusion.sample_seed(cfg, split, i), steps, sample_eta(cfg))
        out["denoising"] = d / PRINT_FILES["denoising"]
        plotting.denoising_row_print(keep, states, final, steps, data["cond_bed"][i], data["x"][i], data["y"][i],
                                     sizes["denoising"], out["denoising"], dpi)
    if "closeness" in sizes:
        out["closeness"] = d / PRINT_FILES["closeness"]
        plotting.closeness_print(pd.read_csv(_metric_files(cfg, split)["paired"]), sizes["closeness"],
                                 out["closeness"], dpi)
    if "patch" in sizes:
        out["patch"] = d / PRINT_FILES["patch"]
        plotting.patch_simple_print(data, i, gen, sizes["patch"], out["patch"], dpi)
    if "profile" in sizes:
        line = metrics.hidden_radar_transect(data["check_bed"][i], data["cond_bed"][i])
        out["profile"] = d / PRINT_FILES["profile"]
        plotting.profile_print(data, i, gen, line, sizes["profile"], out["profile"], dpi,
                               tuple(cfg["evaluation"].get("interval", [5, 95])), simple=True)
    if "variogram" in sizes:
        curves, bins = variogram_realizations(data, gen)
        out["variogram"] = d / PRINT_FILES["variogram"]
        plotting.variogram_rms_print(curves, bins, sizes["variogram"], out["variogram"], dpi,
                                     tuple(cfg["evaluation"].get("interval", [5, 95])))
    if "block3d" in sizes:
        w, h = sizes["block3d"]
        fin = (cfg.get("figures") or {}).get("final") or {}
        px = (int(round(w * dpi)), int(round(h * dpi)))
        out["block3d"] = d / PRINT_FILES["block3d"]
        # font_scale: VTK/overlay text sizes are set in pixels for a ~100 dpi screen; x(dpi/72)
        # brings them to print size at this resolution
        plotting.block_3d_pair(data["surface"][i], {k: v[i, 0] for k, v in gen.items()}, data["x"][i], data["y"][i],
                               str(out["block3d"]), data["cond_bed"][i], data["check_bed"][i],
                               z_exaggeration=float(fin.get("z_exaggeration", 2.0)), window_size=px,
                               elevation=float(fin.get("camera_elevation", 32)),
                               azimuth=float(fin.get("camera_azimuth", 30)), legend=False, axes=False,
                               font_scale=4.2, vtk_font_scale=2.2, bar_box=None, fill=0.97)   # colours as in the patch figure
    log(f"  poster_print: {', '.join(p_.name for p_ in out.values())}")
    return out


def run(cfg, stages="all", log=print):
    todo = STAGES if stages == "all" else [s.strip() for s in stages.split(",")]
    unknown = [s for s in todo if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; choose from {STAGES}")
    if cfg.get("_max_patches"):
        log(f"DRY RUN: first {cfg['_max_patches']} patches per split; outputs in "
            f"{resolve_path(cfg, 'patches_dir').parent} and {resolve_path(cfg, 'results_dir')}")
    for s in todo:
        t0 = time.time()
        log(f"[{STAGES.index(s) + 1}/{len(STAGES)}] {s}")
        globals()[f"stage_{s}"](cfg, log=log)
        log(f"      done in {time.time() - t0:.0f}s")


# M6 --- compare SGS and diffusion on any box (scripts/compare_region.py) -------
def box_patches(cfg, windows):
    """Patch arrays for the windows chosen by patches.windows_in_box, in that order,
    plus one seed per patch (SGS seed; diffusion adds diffusion.seed).

    Windows saved in val/test reuse those arrays and seeds (seed_base(split) + i);
    other windows are cut from region.nc with the hidden-half protocol (rng seeded
    REGION_SEED_BASE) and get seeds REGION_SEED_BASE + k. Windows the cut-out drops
    (too little visible data or nothing to score) are removed from `windows`.
    Returns (patches dict, seeds array, windows kept)."""
    from . import sgs_runner
    keys = None
    parts, seeds, keep = [], [], []
    for source in ("test", "val"):
        w = windows[windows.source == source]
        if len(w):
            p = patches.load_patches(cfg, source)
            keys = keys or [k for k in p if k != "index"]
            pos = w.position.to_numpy()
            parts.append({**{k: p[k][pos] for k in keys}, "index": p["index"][pos]})
            seeds += [sgs_runner.seed_base(source) + int(i) for i in pos]
            keep += list(w.index)
    w = windows[windows.source == "region"]
    if len(w):
        ds = load_region_file(cfg)
        df = w.set_index("index_row")[["row", "col"]].assign(split="test")
        cut = patches.extract_patches(ds, df, cfg, seed=sgs_runner.REGION_SEED_BASE).get("test")
        if cut is not None:
            keys = keys or [k for k in cut if k != "index"]
            parts.append(cut)
            kept_rows = set(int(r) for r in cut["index"])
            new = w[w.index_row.isin(kept_rows)]
            seeds += [sgs_runner.REGION_SEED_BASE + int(k) for k in new.position]
            keep += list(new.index)
    if not parts:
        raise ValueError("no usable patches in the box after the hidden-half cut-out")
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return data, np.array(seeds, dtype=np.int64), windows.loc[keep].reset_index(drop=True)


def compare_region(cfg, box, name, steps=None, skip_gstatsim=False, allow_train_overlap=False, log=print):
    """M6 (a): SGS vs the trained diffusion model on every usable non-training patch
    inside `box` (EPSG:3031 metres), timed end to end, scored with the hidden-radar
    protocol. Writes results/compare/<name>/: metrics.csv (pooled + 95% CI per
    method), paired.csv (diffusion - SGS + pre-registered verdict), per_patch.csv,
    timing.csv, windows.csv, mosaic.png, README.txt. Nothing in data/sgs or
    results/ensembles is touched. Returns a dict of the tables."""
    from . import sgs_runner, timing
    box = {k: float(box[k]) for k in ("xmin", "xmax", "ymin", "ymax")}
    out = _dir(cfg, "results_dir", f"compare/{name}")
    index_df = pd.read_csv(_dir(cfg, "patches_dir") / "index.csv")
    pdir = resolve_path(cfg, "patches_dir")
    saved = {s: patches.load_patches(cfg, s)["index"] for s in ("val", "test") if (pdir / f"patches_{s}.npz").exists()}
    win = patches.windows_in_box(index_df, box, saved, allow_train_overlap, log=log)
    data, seeds, win = box_patches(cfg, win)
    train = index_df[index_df.split == "train"]
    if len(train):          # how far is the nearest training window? (a fair test needs distance)
        gx = np.maximum(0, np.maximum(train.x_min.values[None] - win.x_max.values[:, None],
                                      win.x_min.values[:, None] - train.x_max.values[None]))
        gy = np.maximum(0, np.maximum(train.y_min.values[None] - win.y_max.values[:, None],
                                      win.y_min.values[:, None] - train.y_max.values[None]))
        log(f"  nearest training window: {np.hypot(gx, gy).min() / 1000:.1f} km from the chosen patches")
    N, R = len(data["surface"]), timing.n_realizations(cfg)
    steps = sample_steps(cfg, steps)
    log(f"  {name}: {N} patches x {R} realizations | diffusion {steps} steps | seeds: "
        + ", ".join(f"{s} {int((win.source == s).sum())}" for s in ("test", "val", "region") if (win.source == s).any()))
    load = lambda: data                                           # patches already in memory
    dseed = int(cfg["diffusion"]["seed"])
    rows = []
    if not skip_gstatsim:
        rows.append(timing.time_sgs(cfg, "test", "gstatsim", cfg["timing"]["gstatsim_patches"], log,
                                    load=load, seed=seeds))
    row, sgs = timing.time_sgs(cfg, "test", "fast", None, log, load=load, seed=seeds, keep_sims=True)
    rows.append(row)
    row, dif = timing.time_diffusion(cfg, "test", steps, None, log=log, load=load,
                                     seed_of=lambda i: dseed + int(seeds[i]), keep_sims=True)
    rows.append(row)
    tdf = timing.timing_table(rows, timing.training_seconds(cfg))
    # reused val/test patches with the saved engine must reproduce the saved SGS exactly (determinism)
    if cfg["geostats"]["engine"] == "fast":
        for s in ("test", "val"):
            m = (win.source == s).to_numpy()
            if m.any():
                try:
                    ref = sgs_runner.load_sgs(cfg, s)[win.position[m].to_numpy()]
                    log(f"  SGS on reused {s} patches identical to sgs_{s}.npz: {bool(np.array_equal(ref, sgs[m]))}")
                except FileNotFoundError:
                    pass
    ens = {"SGS": sgs, "Diffusion": dif, "BedMachine (ref.)": data["bm_bed"][:, None]}
    tables = metrics.evaluation_tables(ens, data, cfg)
    ci = tables["ci"]
    wide = ci.pivot_table(index="method", columns="metric", values=["value", "lo", "hi"], sort=False)
    wide.columns = [m if v == "value" else f"{m}_{v}" for v, m in wide.columns]
    wide = wide.reset_index()
    for k, df in (("metrics", wide), ("paired", tables["paired"]), ("per_patch", tables["per_patch"]),
                  ("by_distance", tables["by_distance"]), ("timing", tdf), ("windows", win)):
        df.to_csv(out / f"{k}.csv", index=False)
    # mosaics
    rad = np.where(np.isfinite(data["cond_bed"]), data["cond_bed"], data["check_bed"])
    mos = lambda v: patches.mosaic(v, data["x"], data["y"])
    radar_map, ext = mos(rad)
    hidden_map, _ = mos(data["check_bed"])
    panels = [[("radar + rock (visible and held-out)", radar_map, "radar"), ("held-out radar only", hidden_map, "radar")]]
    for meth, e in (("SGS", sgs), ("Diffusion", dif)):
        panels.append([(f"{meth} mean", mos(e.mean(1))[0], "bed"), (f"{meth} std", mos(e.std(1))[0], "std"),
                       (f"{meth} realization 1", mos(e[:, 0])[0], "bed")])
    plotting.region_mosaic(panels, ext, out / "mosaic.png", dpi=int((cfg.get("figures") or {}).get("poster_dpi", 300)),
                           title=f"{name}: {N} patches, {R} realizations each",
                           note="Patch seams are expected: each 16 km patch is simulated independently.")
    b = box
    (out / "README.txt").write_text(
        f"compare_region.py output for box {name}\n"
        f"command: python scripts/compare_region.py --config <config> --box {b['xmin']:.0f} {b['xmax']:.0f} "
        f"{b['ymin']:.0f} {b['ymax']:.0f} --name {name}\n"
        f"{N} patches ({', '.join(f'{s}: {int((win.source == s).sum())}' for s in ('test', 'val', 'region') if (win.source == s).any())}),"
        f" {R} realizations per patch, diffusion {steps} steps.\n"
        "metrics.csv: pooled metric + 95% CI (over patches) per method; paired.csv: diffusion - SGS with the\n"
        "pre-registered close / not close verdict (D27); timing.csv: end-to-end times, speed-ups, break-even;\n"
        "mosaic.png: region maps (patch seams expected).\n")
    with pd.option_context("display.width", 160, "display.precision", 3):
        log(tables["paired"][["metric", "diff", "lo", "hi", "verdict"]].to_string(index=False))
        log(tdf[["method", "total_seconds", "sec_per_realization", "scaled", "speedup_vs_gstatsim",
                 "speedup_vs_fast"]].to_string(index=False))
    log(f"  -> {out}")
    return {**tables, "metrics": wide, "timing": tdf, "windows": win}
