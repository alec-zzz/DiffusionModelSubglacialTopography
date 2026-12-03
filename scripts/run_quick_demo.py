"""
run_quick_demo.py -- SGS vs diffusion on the bundled sample data (no downloads, 1-5 minutes on a CPU)
=============================================================================================
    python scripts/run_quick_demo.py                       # 6 test patches x 10 realizations per method
    python scripts/run_quick_demo.py --n-real 50           # as many as the full run (slower)
    python scripts/run_quick_demo.py --patches 1 --n-real 4 --steps 20    # smoke test (seconds)

Uses config_sample.yaml (sample_data/: 6 test patches from test box B, the fitted
geostatistical model and the trained diffusion model). Both methods see only the
visible half of the radar; both are scored on the hidden half.
Writes quick_demo_output/: quick_demo_metrics.csv, quick_demo_ensembles.npz,
realizations_patch<k>.png (realizations, mean, std) and variogram.png.
Logic lives in src/bedml/quick_demo.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
from bedml import quick_demo
from bedml.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config_sample.yaml"))
    ap.add_argument("--patches", type=int, default=None, help="use only the first N sample patches (default: all 6)")
    ap.add_argument("--n-real", type=int, default=10, help="realizations per method and patch (default 10)")
    ap.add_argument("--steps", type=int, default=None, help="diffusion denoising steps (default: config sample_steps)")
    ap.add_argument("--out", default="quick_demo_output", help="output folder (relative to the project root)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = quick_demo.run(cfg, args.patches, args.n_real, args.steps, args.out, figures=not args.no_figures)
    cols = ["method", "n_points", "rmse_mean", "crps", "coverage", "spread_skill", "roughness", "sec_per_realization"]
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print("\nScores on the hidden radar (lower RMSE/CRPS is better; coverage ideal 0.90; "
              "spread/skill and roughness ideal 1):")
        print(res["metrics"][cols].to_string(index=False))
