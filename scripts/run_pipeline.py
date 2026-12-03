"""
run_pipeline.py -- run any stages of the pipeline from the command line
=======================================================================
Examples (run from the project root):
    python scripts/run_pipeline.py --config config.yaml --stages all
    python scripts/run_pipeline.py --config config.yaml --stages region,patches
    python scripts/run_pipeline.py --config config.yaml --stages train,sample,evaluate,figures

Every run also writes a log file, logs/<date-time>_<stages>.log (the terminal
still shows everything live).

DRY RUN (debugging on real data in minutes): --max-patches N uses only the first
N patches of each split and writes to separate folders (data_dryrun/,
results_dryrun/), so the real outputs are never touched. The region cut-out
(data/interim/region.nc) is shared with the real run.
    python scripts/run_pipeline.py --config config.yaml --stages patches,geomodel,sgs,train,sample,evaluate,figures --max-patches 5

TRAINING (M4) saves results/checkpoints/last.pt after every epoch and resumes
automatically: if it stops, run the same command again (--fresh starts over).
best.pt (EMA weights, lowest val loss) is what the sample stage uses.
    caffeinate -i python scripts/run_pipeline.py --config config.yaml --stages train 2>&1 | tee logs/train_overnight.log
Overfit check first (first N train patches, no augmentation, figure 08_overfit_check.png;
writes to results/checkpoints/overfit/, never the real checkpoints):
    python scripts/run_pipeline.py --config config.yaml --stages train --overfit 10

SAMPLING (M5) is chunked and resumable like SGS (results/ensembles/chunks/<split>_steps<N>/);
--split val|test picks the split, --sample-steps N the number of denoising steps
(= diffusion.timesteps -> DDPM; fewer -> DDIM, much faster):
    python scripts/run_pipeline.py --config config.yaml --stages sample,evaluate --split val --sample-steps 100
Timing comparison against both SGS engines: scripts/compare_timing.py.

Long stages to start before bed:  sgs (batch SGS) and train (diffusion training).
Keep the Mac awake (macOS Terminal app):
    caffeinate -i python scripts/run_pipeline.py --config config.yaml --stages geomodel,sgs
SGS runs train -> val -> test; geostats.n_jobs: -3 leaves 2 CPU cores free.

SGS saves in chunks and resumes automatically: if it stops, run the same command
again. Add --fresh to throw away existing chunks and start over (e.g. after
changing the patches). Check progress from another terminal with
    python -c "from bedml.config import load_config, resolve_path; from bedml import sgs_runner; sgs_runner.status(resolve_path(load_config('config.yaml'), 'sgs_dir'))"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without pip install
from bedml.config import load_config, apply_dry_run

# Print each line immediately, even through `| tee logs/...`, so progress shows live
sys.stdout.reconfigure(line_buffering=True)
from bedml.pipeline import run, STAGES
from bedml.runlog import run_log

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--stages", default="all", help=f"'all' or comma-separated from: {', '.join(STAGES)}")
    ap.add_argument("--fresh", action="store_true",
                    help="start the chosen stages over: delete SGS chunks (sgs) / training checkpoints (train) / "
                         "sampling chunks of this split and steps (sample)")
    ap.add_argument("--overfit", type=int, default=None, metavar="N",
                    help="train stage: overfit check on the first N train patches instead of training")
    ap.add_argument("--max-patches", type=int, default=None, metavar="N",
                    help="dry run: first N patches per split, outputs in *_dryrun folders")
    ap.add_argument("--split", choices=["val", "test"], default="test",
                    help="sample/evaluate stages: which split (default test; val = choosing settings)")
    ap.add_argument("--sample-steps", type=int, default=None, metavar="N",
                    help="sample/evaluate: sampling steps (default diffusion.sample_steps; "
                         "= timesteps -> DDPM, fewer -> DDIM)")
    ap.add_argument("--eta", type=float, default=None, metavar="X",
                    help="sample/evaluate: DDIM eta (default diffusion.ddim_eta = 1.0); other values "
                         "go to diffusion_<split>_steps<N>_eta<X>.npz")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.max_patches is not None:
        cfg = apply_dry_run(cfg, args.max_patches)
    cfg["_fresh"] = args.fresh
    if args.overfit is not None:
        cfg["diffusion"]["overfit_n"] = args.overfit
    cfg["_split"] = args.split
    if args.sample_steps is not None:
        cfg["diffusion"]["sample_steps"] = args.sample_steps
    if args.eta is not None:
        cfg["diffusion"]["ddim_eta"] = args.eta
    name = f"{Path(args.config).stem}_{args.stages.replace(',', '-')}"
    if args.max_patches is not None:
        name += f"_dryrun{args.max_patches}"
    if args.overfit:
        name += f"_overfit{args.overfit}"
    if any(st in args.stages for st in ("sample", "evaluate", "all")):
        name += f"_{args.split}"
        if args.sample_steps is not None:
            name += f"_steps{args.sample_steps}"
        if args.eta is not None:
            name += f"_eta{args.eta:g}"
    with run_log(cfg, name):
        run(cfg, args.stages)
