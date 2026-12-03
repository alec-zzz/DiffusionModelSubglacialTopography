"""
chunking.py -- generic chunked, resumable long jobs (M5; moved out of sgs_runner.py)
====================================================================================
Used by: sgs_runner.py (stage 4, SGS) and pipeline.stage_sample (stage 6, diffusion
sampling).  Writes: <folder>/manifest.json and <folder>/chunk_KKKK.npz.

The same recipe that made the overnight SGS run safe, now usable by any job that
produces one array per item (patch):

  1. CHUNKS   Items are processed in groups of `chunk_size`; each finished group
              is saved straight away as chunk_KKKK.npz (temp file + rename, so a
              crash can never leave a half-written chunk that looks finished).
  2. PROGRESS After every chunk: what's done, how long it took, time left.
  3. RESUME   The chunk files ARE the record: on start-up only missing chunks run.
  4. MANIFEST manifest.json stores the settings + input fingerprint; if anything
              changed, the run stops instead of mixing old and new chunks
              (--fresh deletes the folder and starts over).
  5. MERGE    When every chunk exists, they are concatenated in item order and
              returned to the caller, which writes the merged file.

A job is a function  job(start, end) -> {"sims": array (end - start, ...), ...}.
Determinism (invariant 5) is the job's responsibility: item i must use a seed
that depends only on i, so chunk size and interruptions never change results.
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np


def _fmt(seconds):
    """1234 -> '20 min 34 s'."""
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min {s:02d} s"
    return f"{s} s"


def chunk_path(folder, k):
    return Path(folder) / f"chunk_{k:04d}.npz"


def plan_chunks(n_items, chunk_size):
    """[(0, 0, 200), (1, 200, 400), ...] = (chunk number, first item, last item + 1)."""
    return [(k, start, min(start + chunk_size, n_items))
            for k, start in enumerate(range(0, n_items, chunk_size))]


def done_chunks(folder):
    """Chunk numbers that already have a finished file on disk."""
    return sorted(int(p.stem.split("_")[1]) for p in Path(folder).glob("chunk_*.npz")
                  if ".tmp" not in p.name)


def check_manifest(folder, settings):
    """Create manifest.json, or stop if existing chunks were made with different settings."""
    path = Path(folder) / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != settings:
            changed = {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}
            raise RuntimeError(
                f"Chunks in {folder} were made with different settings {changed} (old, new).\n"
                f"Rerun with --fresh to delete them and start over.")
    else:
        path.write_text(json.dumps(settings, indent=2))


def save_atomic(path, **arrays):
    """Write to a temporary file, then rename: a file only exists once complete."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def prepare_folder(folder, settings, fresh=False):
    """Make the folder, drop crash leftovers, check/write the manifest."""
    folder = Path(folder)
    if fresh and folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for leftover in folder.glob("*.tmp.npz"):          # half-written file from a crash
        leftover.unlink()
    check_manifest(folder, settings)
    return folder


def merge_chunks(folder, n_items, label="", log=print):
    """Concatenate every chunk in item order -> (dict of arrays, total compute seconds)."""
    chunk_size = json.loads((Path(folder) / "manifest.json").read_text())["chunk_size"]
    files = [chunk_path(folder, k) for k, _, _ in plan_chunks(n_items, chunk_size)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise RuntimeError(f"Cannot merge {label}: missing {missing}")
    parts, seconds = {}, 0.0
    for f in files:
        with np.load(f) as c:
            for key in c.files:
                if key not in ("start", "end", "seconds"):
                    parts.setdefault(key, []).append(c[key])
            seconds += float(c["seconds"])
    merged = {k: np.concatenate(v) for k, v in parts.items()}
    assert len(merged["sims"]) == n_items, f"merged {len(merged['sims'])} items, expected {n_items}"
    return merged, seconds


def run_chunked(job, n_items, folder, settings, chunk_size, log=print, fresh=False, label="",
                unit="patches"):
    """Run job(start, end) over all items in chunks, resuming from finished chunks.

    `settings` (a JSON-able dict) must describe everything that changes the result,
    including an input fingerprint; it must contain "chunk_size".
    Returns (merged dict of arrays, total compute seconds over all chunks).
    """
    settings = {**settings, "chunk_size": int(chunk_size)}
    folder = prepare_folder(folder, settings, fresh)
    plan = plan_chunks(n_items, chunk_size)
    done = set(done_chunks(folder))
    todo = [c for c in plan if c[0] not in done]
    if done:
        log(f"  resuming: {len(done)} chunks already on disk, {len(todo)} to go")

    session_times = []
    for n_finished, (k, start, end) in enumerate(todo, start=1):
        t0 = time.time()
        arrays = job(start, end)
        elapsed = time.time() - t0
        save_atomic(chunk_path(folder, k), **arrays, start=start, end=end, seconds=elapsed)

        session_times.append(elapsed / (end - start))                 # seconds per item
        items_left = sum(e - s for _, s, e in todo[n_finished:])
        n_done = len(done) + n_finished
        log(f"  [{label}] chunk {k + 1}/{len(plan)} ({unit} {start}-{end - 1}) done in {_fmt(elapsed)} "
            f"| {n_done}/{len(plan)} chunks ({100 * n_done / len(plan):.0f}%) "
            f"| ~{_fmt(np.mean(session_times) * items_left)} left")

    return merge_chunks(folder, n_items, label=label, log=log)
