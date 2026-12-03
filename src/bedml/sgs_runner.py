"""
sgs_runner.py -- STAGE 4 for long runs: SGS in chunks, with progress and resume
================================================================================
The maths lives in geostats.simulate_patch. This module only organises the
WORK so a multi-hour run is safe:

  1. CHUNKS   Patches are processed in groups of `geostats.chunk_size` (e.g. 200).
              Each finished group is saved straight away as its own small file:
                  data/sgs/chunks/train/chunk_0000.npz   (patches    0-199)
                  data/sgs/chunks/train/chunk_0001.npz   (patches  200-399)
                  ...
  2. PROGRESS After every chunk it prints what's done, how long it took and an
              estimate of the time left.
  3. RESUME   "Which chunk is next?" needs no separate software: the chunk files
              ARE the record. On start-up it lists the folder and simulates only
              the chunks that don't exist yet. So after a crash, a sleeping
              laptop or Ctrl+C, run the same command again and it continues.
  4. MERGE    When every chunk exists, they're joined into the same single file
              as before (data/sgs/sgs_train.npz, array `sims` of shape
              (patches, realizations, 32, 32)), so nothing else in the project changes.

Safety details:
  * manifest.json records the settings a chunk folder was made with (number of
    patches, realizations, chunk size, engine, seed) plus a fingerprint of the
    input patches and geostatistical model. If any of them change, the run stops
    instead of silently mixing old and new chunks.
  * Every chunk is written to a temporary file first and renamed only when
    complete, so a crash mid-write can never leave a half-written chunk that
    looks finished.
  * Patch i always uses random seed (seed + i), so results are identical no
    matter how many times the run was interrupted or what chunk size you use.
  * Each split has its own seed BASE (SEED_BASES below: train 0, test
    500,000,000, val 600,000,000), so no two patches anywhere share a seed.
    (Before M3 the test base was 1000, which collided with train patch 1000.)

M5: the chunk/manifest/resume/merge machinery moved to chunking.py so diffusion
sampling uses the same recipe; this module keeps its public API.

Check progress from another terminal at any time (also shown in notebook 03):
    python -c "from bedml.config import load_config, resolve_path; from bedml import sgs_runner; sgs_runner.status(resolve_path(load_config('config.yaml'), 'sgs_dir'))"
"""
import json
from pathlib import Path

import numpy as np

from .geostats import simulate_patch

# Splits SGS runs on, in the order the overnight run does them: train first (the
# diffusion targets, biggest job), then val (M4's validation loss), then test.
SPLITS = ["train", "val", "test"]

# Seed base per split: patch i of a split uses seed SEED_BASES[split] + i.
# Bases are 100 million apart, so they can never collide for any realistic patch count.
SEED_BASES = {"train": 0, "test": 500_000_000, "val": 600_000_000}
SEED_GAP = 100_000_000
# M6 compare_region.py: windows in a box that are not in a saved val/test split are
# cut out fresh and use seed REGION_SEED_BASE + k (k = position among those windows).
REGION_SEED_BASE = 700_000_000


def seed_base(split):
    return REGION_SEED_BASE if split == "region" else SEED_BASES[split]


def n_realizations(cfg, split):
    """Train patches get n_realizations_train (training targets); val/test get
    n_realizations_eval (the SGS baseline ensemble that gets scored)."""
    g = cfg["geostats"]
    return g["n_realizations_train"] if split == "train" else g["n_realizations_eval"]


def check_seed_ranges(n_patches_by_split):
    """Stop if any two splits' seed ranges [base, base + N) would overlap."""
    ranges = sorted((SEED_BASES[s], SEED_BASES[s] + n, s) for s, n in n_patches_by_split.items())
    for (a0, a1, sa), (b0, _, sb) in zip(ranges, ranges[1:]):
        if a1 > b0:
            raise ValueError(f"seed ranges of {sa} ({a0}..{a1 - 1}) and {sb} (from {b0}) overlap")
    for s, n in n_patches_by_split.items():
        if n > SEED_GAP:
            raise ValueError(f"{s} has {n} patches, more than the seed gap {SEED_GAP}")


# ---------------------------------------------------------------------------
# Helpers: the chunk machinery itself lives in chunking.py (M5), shared with
# diffusion sampling. The old names stay here so existing code and tests work.
# ---------------------------------------------------------------------------
from .chunking import (_fmt, chunk_path, plan_chunks, done_chunks,          # noqa: E402,F401
                       check_manifest as _check_manifest, save_atomic as _save_atomic)
from . import chunking                                                       # noqa: E402


def chunk_dir(sgs_dir, split):
    return Path(sgs_dir) / "chunks" / split


def _fingerprint(patches, geo):
    """Short code that changes if the input patches or the geostatistical model change."""
    import hashlib
    h = hashlib.sha1()
    for key in ["surface", "cond_bed"]:
        h.update(np.ascontiguousarray(patches[key]).tobytes())
    h.update(repr((geo.trend_a, geo.trend_b, geo.vario, geo.k, geo.radius)).encode())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------
def run_split(patches, geo, n_real, cfg, sgs_dir, split, seed=0, fresh=False, log=print):
    """Simulate every patch of one split in chunks, then merge.

    Returns (sims, seconds_per_realization), with sims shaped (N, n_real, H, W).
    """
    from joblib import Parallel, delayed
    g = cfg["geostats"]
    N = len(patches["surface"])
    chunk_size = int(g.get("chunk_size", 200))
    folder = chunk_dir(sgs_dir, split)
    settings = {"split": split, "n_patches": N, "n_realizations": n_real, "chunk_size": chunk_size,
                "engine": g["engine"], "seed": seed, "patch_shape": list(patches["surface"].shape[1:]),
                "input_fingerprint": _fingerprint(patches, geo)}
    n_chunks = len(plan_chunks(N, chunk_size))
    log(f"  {split}: {N} patches x {n_real} realizations = {N * n_real:,} realizations "
        f"in {n_chunks} chunks of {chunk_size}")

    def job(start, end):
        jobs = (delayed(simulate_patch)(patches["surface"][i], patches["cond_bed"][i], patches["x"][i],
                                        patches["y"][i], geo, n_real, seed + i, g["engine"])
                for i in range(start, end))
        return {"sims": np.stack(Parallel(n_jobs=g["n_jobs"])(jobs)).astype(np.float32)}

    chunking.run_chunked(job, N, folder, settings, chunk_size, log=log, fresh=fresh, label=split)
    return merge_split(folder, N, sgs_dir, split, log=log)


def merge_split(folder, n_patches, sgs_dir, split, log=print):
    """Join all chunks into sgs_<split>.npz (the file later stages read)."""
    merged, seconds = chunking.merge_chunks(folder, n_patches, label=split, log=log)
    sims = merged["sims"]
    _save_atomic(Path(sgs_dir) / f"sgs_{split}.npz", sims=sims)   # never a half-written merged file
    sec_per_real = seconds / sims[:, :, 0, 0].size
    n_files = len(plan_chunks(n_patches, json.loads((Path(folder) / "manifest.json").read_text())["chunk_size"]))
    log(f"  [{split}] merged {n_files} chunks -> sgs_{split}.npz {sims.shape} "
        f"| total compute {_fmt(seconds)}")
    return sims, sec_per_real


def load_sgs(cfg, split):
    """Read the merged SGS realizations of one split, (N, R, H, W) in metres.

    Checks that N matches patches_<split>.npz (index alignment, invariant 4), so a
    stale file from older patches can't be paired with the wrong patches.
    """
    from .config import resolve_path
    from .patches import load_patches
    path = resolve_path(cfg, "sgs_dir") / f"sgs_{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet: run the sgs stage first "
                                f"(python scripts/run_pipeline.py --config ... --stages sgs)")
    with np.load(path) as f:
        sims = f["sims"]
    n = len(load_patches(cfg, split)["surface"])
    if len(sims) != n:
        raise RuntimeError(f"{path.name} has {len(sims)} patches but patches_{split}.npz has {n}: "
                           f"rerun the sgs stage with --fresh")
    return sims


# ---------------------------------------------------------------------------
# Status report (notebook 03, or the one-liner in the module docstring)
# ---------------------------------------------------------------------------
def status(sgs_dir, log=print):
    """Print which chunks are done and what's next, for every split that has started."""
    root = Path(sgs_dir) / "chunks"
    if not root.exists():
        log("No SGS run has started yet (no chunks folder).")
        return
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest = folder / "manifest.json"
        if not manifest.exists():
            continue
        s = json.loads(manifest.read_text())
        plan = plan_chunks(s["n_patches"], s["chunk_size"])
        done = set(done_chunks(folder))
        todo = [k for k, _, _ in plan if k not in done]
        secs = []
        for k in done:
            with np.load(chunk_path(folder, k)) as c:
                secs.append(float(c["seconds"]) / (int(c["end"]) - int(c["start"])))
        merged = (Path(sgs_dir) / f"sgs_{folder.name}.npz").exists() and not todo
        log(f"{folder.name}: {len(done)}/{len(plan)} chunks done ({100 * len(done) / len(plan):.0f}%)"
            + (" -- merged, finished" if merged else ""))
        if todo:
            k = todo[0]
            _, start, end = plan[k]
            left = sum(e - st for kk, st, e in plan if kk in todo)
            eta = f", ~{_fmt(np.mean(secs) * left)} of work left" if secs else ""
            log(f"   next: chunk {k + 1} (patches {start}-{end - 1}){eta}")
