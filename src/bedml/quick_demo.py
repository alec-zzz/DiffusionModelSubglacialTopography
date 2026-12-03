"""
quick_demo.py -- both methods on the bundled sample data, in a few minutes
==========================================================================
Not a pipeline stage: a small, self-contained run for a new user who has only
the repository (no downloads, no overnight SGS, no training).

Reads (config_sample.yaml paths)              Writes (out_dir, default quick_demo_output/)
  sample_data/patches/patches_test.npz          quick_demo_ensembles.npz  SGS + diffusion, (N, R, 32, 32) m
  sample_data/sgs/geomodel.pkl  (trend, NST,    quick_demo_metrics.csv    scores on the hidden radar
                                 variogram)     realizations_patch<k>.png, variogram.png
  sample_data/results/checkpoints/best.pt

Same maths as the full run, just fewer patches and realizations:
  - SGS: geostats.simulate_patch with the fast engine (Lab 3's method, numpy version),
    seed = test seed base + the patch's position in the full test split, so the
    realizations equal the first n_real of the full run's 50 (determinism, invariant 5).
  - Diffusion: the trained model (best.pt, EMA weights), DDIM with diffusion.sample_steps.
  - Scores: metrics.evaluate against check_bed, the radar both methods never saw.
"""
import time
from pathlib import Path

import numpy as np

from . import diffusion, geostats, metrics
from .config import resolve_path
from .patches import first_n
from .sgs_runner import seed_base


def load_sample(cfg, n_patches=None):
    """Sample test patches (dict of arrays) and the geomodel. `test_pos` = position in the full test split."""
    with np.load(resolve_path(cfg, "patches_dir") / "patches_test.npz") as f:
        data = first_n({k: f[k] for k in f.files}, n_patches)
    if "test_pos" not in data:                       # a full patches_test.npz: positions are 0..N-1
        data["test_pos"] = np.arange(len(data["surface"]))
    geo = geostats.GeoModel.load(resolve_path(cfg, "sgs_dir") / "geomodel.pkl")
    return data, geo


def run_sgs(data, geo, n_real, cfg):
    """(N, n_real, H, W) SGS realizations in metres and seconds per realization."""
    t0 = time.time()
    out = np.stack([geostats.simulate_patch(data["surface"][i], data["cond_bed"][i], data["x"][i], data["y"][i],
                                            geo, n_real, seed_base("test") + int(data["test_pos"][i]),
                                            cfg["geostats"]["engine"])
                    for i in range(len(data["surface"]))])
    return out.astype(np.float32), (time.time() - t0) / out[:, :, 0, 0].size


def run_diffusion(data, n_real, cfg, steps=None):
    """(N, n_real, H, W) diffusion realizations in metres, seconds per realization, device name."""
    ckpt = resolve_path(cfg, "results_dir") / "checkpoints" / "best.pt"
    model, scaler = diffusion.load_checkpoint(ckpt)
    steps = int(steps or cfg["diffusion"]["sample_steps"])
    seed_of = lambda i: diffusion.sample_seed(cfg, "test", int(data["test_pos"][i]))   # noqa: E731
    t0 = time.time()
    out = diffusion.sample_patches(model, scaler, data, range(len(data["surface"])), n_real, steps=steps,
                                   eta=float(cfg["diffusion"]["ddim_eta"]), seed_of=seed_of,
                                   batch_patches=int(cfg["diffusion"]["sample_batch_patches"]))
    return out, (time.time() - t0) / out[:, :, 0, 0].size, str(next(model.parameters()).device)


def run(cfg, n_patches=None, n_real=10, steps=None, out_dir="quick_demo_output", figures=True, log=print):
    """Run both methods on the sample, score them, save ensembles + metrics (+ figures). Returns a dict."""
    out = Path(out_dir)
    if not out.is_absolute():
        out = Path(cfg["_root"]) / out
    out.mkdir(parents=True, exist_ok=True)
    data, geo = load_sample(cfg, n_patches)
    n = len(data["surface"])
    log(f"  {n} test patch(es) {data['test_pos'].tolist()} x {n_real} realizations per method")

    sgs, sgs_sec = run_sgs(data, geo, n_real, cfg)
    log(f"  SGS ({cfg['geostats']['engine']} engine): {sgs_sec:.3f} s per realization")
    dif, dif_sec, device = run_diffusion(data, n_real, cfg, steps)
    log(f"  Diffusion ({steps or cfg['diffusion']['sample_steps']} steps, {device}): {dif_sec:.3f} s per realization")

    ens = {"SGS": sgs, "Diffusion": dif}
    table = metrics.evaluate(ens, data, cfg)
    table["sec_per_realization"] = [sgs_sec, dif_sec]
    table.to_csv(out / "quick_demo_metrics.csv", index=False)
    np.savez_compressed(out / "quick_demo_ensembles.npz", sgs=sgs, diffusion=dif, test_pos=data["test_pos"])
    for name, e in ens.items():                      # invariant 6, checked on every run
        known = np.isfinite(data["cond_bed"])[:, None].repeat(n_real, 1)
        assert np.allclose(e[known], np.broadcast_to(data["cond_bed"][:, None], e.shape)[known]), name

    written = []
    if figures:
        from . import plotting
        from .pipeline import variogram_curves
        for i in range(min(n, 2)):
            p = out / f"realizations_patch{int(data['test_pos'][i])}.png"
            plotting.realization_grid(data, i, ens, p, n_show=min(8, n_real),
                                      title=f"Test patch #{int(data['test_pos'][i])}")
            written.append(p)
        curves, bins = variogram_curves(data, ens, n_real=min(8, n_real))
        plotting.variogram_comparison(curves, bins, out / "variogram.png")
        written.append(out / "variogram.png")
    log(f"  wrote {out}: quick_demo_metrics.csv, quick_demo_ensembles.npz"
        + (f", {len(written)} figures" if written else ""))
    return {"data": data, "ensembles": ens, "metrics": table, "out_dir": out, "figures": written}
