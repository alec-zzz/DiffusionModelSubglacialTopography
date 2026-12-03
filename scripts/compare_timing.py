"""
compare_timing.py -- M5: fair end-to-end timing, SGS (gstatsim + fast) vs diffusion
====================================================================================
Run from the project root, with the Mac otherwise IDLE (SGS uses all CPU cores):
    python scripts/compare_timing.py --config config.yaml --split test
    python scripts/compare_timing.py --config config.yaml --split test --steps 1000,100,50
    python scripts/compare_timing.py --config config.yaml --split test --skip-gstatsim   # without the slow gstatsim timing

Times, on the same patches with the same number of realizations per patch:
  * SGS gstatsim engine (Lab 3's okrige_sgs; timed on timing.gstatsim_patches
    patches and scaled to the whole box -> "scaled"),
  * SGS fast engine (whole box; also checks it reproduces sgs_<split>.npz),
  * diffusion at each steps setting (timing.steps + diffusion.sample_steps; the
    full-DDPM setting is timed on timing.diffusion_full_steps_patches patches, scaled).
Nothing is written to data/sgs or results/ensembles. Writes
results/metrics/timing_<split>.csv and results/figures/09_timing_<split>.png,
plus a log file in logs/. See timing.py for the fairness rules (D26).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without pip install
sys.stdout.reconfigure(line_buffering=True)
from bedml.config import load_config, resolve_path
from bedml.runlog import run_log

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--steps", default=None, help="comma-separated diffusion steps (default timing.steps)")
    ap.add_argument("--skip-gstatsim", action="store_true", help="leave out the (slow) gstatsim engine")
    args = ap.parse_args()
    cfg = load_config(args.config)
    with run_log(cfg, f"{Path(args.config).stem}_timing_{args.split}"):
        import pandas as pd
        from bedml import plotting, timing
        steps = [int(s) for s in args.steps.split(",")] if args.steps else None
        df = timing.run_comparison(cfg, args.split, steps, skip_gstatsim=args.skip_gstatsim)
        out = resolve_path(cfg, "results_dir") / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"timing_{args.split}.csv", index=False)
        figs = resolve_path(cfg, "results_dir") / "figures"
        figs.mkdir(parents=True, exist_ok=True)
        plotting.timing_bars(df, figs / f"09_timing_{args.split}.png")
        cols = ["method", "device", "workers", "total_seconds", "sec_per_realization", "scaled",
                "speedup_vs_gstatsim", "speedup_vs_fast", "breakeven_realizations_vs_gstatsim",
                "breakeven_realizations_vs_fast"]
        with pd.option_context("display.width", 200, "display.precision", 4, "display.max_columns", 20):
            print(df[[c for c in cols if c in df]].to_string(index=False))
        print(f"training time (one-off): {df.training_seconds.max():.0f} s")
        print(f"-> {out / f'timing_{args.split}.csv'}, {figs / f'09_timing_{args.split}.png'}")
