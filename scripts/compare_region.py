"""
compare_region.py -- M6: SGS vs diffusion on ANY box of the region, timed and scored
====================================================================================
Run from the project root (Mac idle, like compare_timing.py):
    python scripts/compare_region.py --config config.yaml --box -1786250 -1490250 279250 591250 --name testboxB

--box xmin xmax ymin ymax is in EPSG:3031 metres (Antarctic Polar Stereographic, like
every array in the project). To try another area: read its corners off the study-area
map (results/figures/poster/12_study_area_map.png) or convert lat/lon with pyproj
(EPSG:4326 -> EPSG:3031), and pass them here with a new --name.

What happens:
  1. every usable window WHOLLY inside the box that is not a training window is taken
     (non-overlapping). Windows already in the saved val/test split are reused exactly;
     others are cut from region.nc with the same hidden-half protocol;
  2. if a chosen window overlaps a TRAINING window the script stops (the model has seen
     that bed); --allow-train-overlap continues with a warning (not a fair test);
  3. SGS (fast engine on all patches; gstatsim timed on a few parallel rounds and scaled
     unless --skip-gstatsim) and the trained diffusion model (best.pt, --steps or
     diffusion.sample_steps) make the same number of realizations, timed end to end;
  4. scores on the hidden radar with 95% CIs, the paired diffusion - SGS difference with
     the pre-registered closeness verdict, a time-savings table, and region mosaics.
Writes results/compare/<name>/ only (metrics.csv, paired.csv, per_patch.csv, by_distance.csv,
timing.csv, windows.csv, mosaic.png, README.txt) and a log file in logs/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without pip install
sys.stdout.reconfigure(line_buffering=True)
from bedml.config import load_config
from bedml.runlog import run_log

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--box", nargs=4, type=float, required=True, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    ap.add_argument("--name", default=None, help="output folder name (default from the box corners)")
    ap.add_argument("--steps", type=int, default=None, help="diffusion sampling steps (default diffusion.sample_steps)")
    ap.add_argument("--skip-gstatsim", action="store_true", help="leave out the (slow) gstatsim timing")
    ap.add_argument("--allow-train-overlap", action="store_true", help="warn instead of stopping on training overlap")
    args = ap.parse_args()
    cfg = load_config(args.config)
    xmin, xmax, ymin, ymax = args.box
    if xmin >= xmax or ymin >= ymax:
        ap.error("--box must be xmin xmax ymin ymax with xmin < xmax and ymin < ymax")
    name = args.name or f"box_{xmin:.0f}_{xmax:.0f}_{ymin:.0f}_{ymax:.0f}"
    with run_log(cfg, f"{Path(args.config).stem}_compare_{name}"):
        from bedml import pipeline
        pipeline.compare_region(cfg, dict(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax), name, steps=args.steps,
                                skip_gstatsim=args.skip_gstatsim, allow_train_overlap=args.allow_train_overlap)
