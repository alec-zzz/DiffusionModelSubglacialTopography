"""
patches.py -- STAGE 2: region -> patches, split by REGION            (Lab 4 idea)
=================================================================================
INPUT : region.nc from stage 1
OUTPUT: data/patches/index.csv           one row per window (stats + split label)
        data/patches/patches_<split>.npz stacked arrays, shape (N, size, size):

    surface     ice surface (m)                       -> model condition
    obs_bed     ALL hard data in the patch (m, NaN = none)
    cond_bed    hard data the models are ALLOWED to see (test: one half hidden)
    check_bed   held-out RADAR used only for scoring (test/val only, NaN elsewhere)
    mask        BedMachine mask
    bm_bed      BedMachine bed (reference only, never used for training)
    x, y        pixel-centre coordinates, shape (N, size)

Why split by region (not randomly): bed elevation is spatially autocorrelated,
so a random split puts near-identical pixels in train and test and inflates the
score -- the same reason Lab 4 held out a block. A buffer strip between the
train and test blocks stops overlapping windows from leaking across.

Why hide half of each test patch: the models should be scored on radar they
never saw, at realistic distances (0-16 km) from the radar they did see.
"""
import numpy as np
import pandas as pd

from .config import resolve_path

ARRAY_KEYS = ["surface", "obs_bed", "cond_bed", "check_bed", "mask", "bm_bed", "x", "y"]


# ---------------------------------------------------------------------------
# Window statistics (summed-area table: every window in one pass)
# ---------------------------------------------------------------------------
def window_means(arr, size, stride):
    a = np.nan_to_num(np.asarray(arr, dtype=np.float64))
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    i = np.arange(0, arr.shape[0] - size + 1, stride)
    j = np.arange(0, arr.shape[1] - size + 1, stride)
    I, J = np.meshgrid(i, j, indexing="ij")
    s = c[I + size, J + size] - c[I, J + size] - c[I + size, J] + c[I, J]
    return s / size ** 2, I, J


def find_windows(ds, cfg):
    """Every window that is mostly land/ice and has radar OR enough exposed rock."""
    p = cfg["patches"]
    size, stride = p["size"], p["stride"]
    mask = ds["mask"].values
    f_land, I, J = window_means(np.isin(mask, [1, 2]), size, stride)
    f_radar, _, _ = window_means(np.isfinite(ds["radar_bed"].values), size, stride)
    f_free, _, _ = window_means(mask == 1, size, stride)
    f_region, _, _ = window_means(ds["in_region"].values, size, stride)

    xs, ys = ds.x.values, ds.y.values
    res = abs(xs[1] - xs[0])
    I, J = I.ravel(), J.ravel()
    df = pd.DataFrame({
        "row": I, "col": J,
        "x_min": xs[J] - res / 2, "x_max": xs[J + size - 1] + res / 2,
        "y_min": np.minimum(ys[I], ys[I + size - 1]) - res / 2,
        "y_max": np.maximum(ys[I], ys[I + size - 1]) + res / 2,
        "frac_land_ice": f_land.ravel(), "frac_radar": f_radar.ravel(),
        "frac_ice_free": f_free.ravel(), "frac_region": f_region.ravel(),
    })
    df["x_center"] = (df.x_min + df.x_max) / 2
    df["y_center"] = (df.y_min + df.y_max) / 2
    keep = ((df.frac_region > 0.99) & (df.frac_land_ice >= p["min_land_ice_frac"])
            & ((df.frac_radar >= p["min_radar_frac"]) | (df.frac_ice_free >= p["ice_free_frac"])))
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Train / val / test split by region
# ---------------------------------------------------------------------------
def _inside(df, box):
    """Window lies ENTIRELY inside box. (Centre-inside would let a test window poke
    half a patch out of the box and touch training windows across the buffer.)"""
    return ((df.x_min >= box["xmin"]) & (df.x_max <= box["xmax"])
            & (df.y_min >= box["ymin"]) & (df.y_max <= box["ymax"]))


def _near(df, box, dist):
    """Window box comes within `dist` metres of `box`."""
    return ((df.x_max > box["xmin"] - dist) & (df.x_min < box["xmax"] + dist)
            & (df.y_max > box["ymin"] - dist) & (df.y_min < box["ymax"] + dist))


def _non_overlapping(df):
    """Greedy subset of windows that don't overlap (each test pixel scored once)."""
    chosen = []
    for idx, r in df.sort_values(["row", "col"]).iterrows():
        if all(r.x_min >= c.x_max or r.x_max <= c.x_min or r.y_min >= c.y_max or r.y_max <= c.y_min
               for c in chosen):
            chosen.append(r)
    return [c.name for c in chosen]


def assign_splits(df, cfg):
    reg, p = cfg["region"], cfg["patches"]
    if reg.get("test_box") is None:
        raise ValueError("Set region.test_box in config.yaml (pick it from the Phase 0 map).")
    res = cfg["radar_grid"]["res"]
    buffer_m = p["buffer_px"] * res

    df = df.copy()
    df["split"] = "train"
    for name in ["val", "test"]:
        box = reg.get(f"{name}_box")
        if box is None:
            continue
        near = _near(df, box, buffer_m)
        inside = _inside(df, box)
        df.loc[near & ~inside & (df.split == "train"), "split"] = "buffer"   # dropped
        candidates = df[inside]
        df.loc[inside, "split"] = "buffer"
        df.loc[_non_overlapping(candidates), "split"] = name
    return df


# ---------------------------------------------------------------------------
# Cutting out patch arrays
# ---------------------------------------------------------------------------
def hide_half(obs, radar, mask, rng):
    """Hide all observations in one random half of the patch.

    Returns (cond_bed, check_bed): what models may see, and the hidden RADAR to score on.
    """
    n = obs.shape[0]
    hidden = np.zeros_like(obs, dtype=bool)
    side = rng.integers(4)
    h = n // 2
    if side == 0: hidden[:, :h] = True
    elif side == 1: hidden[:, h:] = True
    elif side == 2: hidden[:h, :] = True
    else: hidden[h:, :] = True
    cond = np.where(hidden, np.nan, obs)
    check = np.where(hidden & (mask == 2), radar, np.nan)
    return cond, check


def extract_patches(ds, df, cfg, seed=0):
    """Cut every window in df out of the region. Returns {split: {key: array}}."""
    rng = np.random.default_rng(seed)
    size = cfg["patches"]["size"]
    out = {}
    for split in ["train", "val", "test"]:
        rows = df[df.split == split]
        arrays = {k: [] for k in ARRAY_KEYS}
        kept = []
        for idx, r in rows.iterrows():
            r0, c0 = int(r.row), int(r.col)
            sl = (slice(r0, r0 + size), slice(c0, c0 + size))
            obs = ds["obs_bed"].values[sl]
            radar = ds["radar_bed"].values[sl]
            mask = ds["mask"].values[sl]
            if split == "train":
                cond, check = obs, np.full_like(obs, np.nan)
            else:
                cond, check = hide_half(obs, radar, mask, rng)
                if np.isfinite(cond).sum() < cfg["patches"]["min_cond_points"] or not np.isfinite(check).any():
                    continue                      # nothing to condition on or nothing to score
            arrays["surface"].append(ds["surface"].values[sl])
            arrays["obs_bed"].append(obs)
            arrays["cond_bed"].append(cond)
            arrays["check_bed"].append(check)
            arrays["mask"].append(mask)
            arrays["bm_bed"].append(ds["bed"].values[sl])
            arrays["x"].append(ds.x.values[sl[1]])
            arrays["y"].append(ds.y.values[sl[0]])
            kept.append(idx)
        if kept:
            out[split] = {k: np.array(v, dtype=np.float32) for k, v in arrays.items()}
            out[split]["index"] = np.array(kept)
    return out


def first_n(arrays, n):
    """Keep only the first n patches of one split (dry runs, M1). Taking the
    FIRST n keeps index alignment and seeds (patch i -> seed base + i) identical
    to the full run, so a dry-run patch gives the same result as in the real run."""
    if n is None:
        return arrays
    return {k: v[:n] for k, v in arrays.items()}


def save_patches(cfg, df, patches):
    """In a dry run (cfg['_max_patches']) only the first N patches per split are
    saved; index.csv always lists every candidate window."""
    d = resolve_path(cfg, "patches_dir")
    df.to_csv(d / "index.csv", index=False)
    for split, arrays in patches.items():
        np.savez_compressed(d / f"patches_{split}.npz", **first_n(arrays, cfg.get("_max_patches")))


def load_patches(cfg, split):
    d = resolve_path(cfg, "patches_dir")
    with np.load(d / f"patches_{split}.npz") as f:
        return first_n({k: f[k] for k in f.files}, cfg.get("_max_patches"))


def split_summary(cfg, index_df=None):
    """Patch counts per split (notebook 04, M2 'done when' check).

    candidate_windows: windows in index.csv with that split label.
    saved_patches:     patches actually in patches_<split>.npz (val/test windows
                       are dropped if too few points stay visible after hiding half).
    non_overlapping:   independent 16 km windows. Train windows half-overlap
                       (stride = size/2), so only those on the stride-`size`
                       lattice count; val/test are non-overlapping already.
    """
    d = resolve_path(cfg, "patches_dir")
    df = pd.read_csv(d / "index.csv") if index_df is None else index_df
    size = cfg["patches"]["size"]
    rows = []
    for split in ["train", "val", "test"]:
        w = df[df.split == split]
        f = d / f"patches_{split}.npz"
        saved = 0
        if f.exists():
            with np.load(f) as z:
                saved = len(z["surface"])
        nonov = int(((w.row % size == 0) & (w.col % size == 0)).sum()) if split == "train" else saved
        rows.append({"split": split, "candidate_windows": len(w), "saved_patches": saved,
                     "non_overlapping": nonov})
    out = pd.DataFrame(rows)
    out["pct_of_non_overlapping"] = (100 * out.non_overlapping / max(1, out.non_overlapping.sum())).round(1)
    return out


# ---------------------------------------------------------------------------
# M6: patches inside an arbitrary box (scripts/compare_region.py)
# ---------------------------------------------------------------------------
def _overlaps(a, b):
    """Boolean matrix: window footprint a[i] overlaps b[j] (touching edges do not count)."""
    return ((a.x_min.values[:, None] < b.x_max.values[None]) & (a.x_max.values[:, None] > b.x_min.values[None])
            & (a.y_min.values[:, None] < b.y_max.values[None]) & (a.y_max.values[:, None] > b.y_min.values[None]))


def windows_in_box(index_df, box, saved_index=None, allow_train_overlap=False, log=print):
    """Choose the evaluation windows wholly inside `box` (EPSG:3031 metres).

    index_df: data/patches/index.csv (every usable window + its split).
    saved_index: {split: index array of patches_<split>.npz} for val/test.
    Rules (same protocol as the test split, Lab 4's block hold-out):
      1. windows already saved as val/test patches are reused as they are (same hidden
         half, same seeds), so a box equal to test box B reproduces the test split;
      2. val/test windows that the patch stage dropped (no visible data or nothing to
         score) stay dropped;
      3. other windows (buffer, or outside any box) are added if they overlap neither a
         chosen window nor each other (greedy, like _non_overlapping);
      4. TRAINING windows are never used, and if any chosen window overlaps a training
         window (the model has seen that bed), raise -- or only warn with
         allow_train_overlap=True.
    Returns a DataFrame of chosen windows with columns source ('val', 'test' or
    'region') and position (row in patches_<source>.npz, or k among new windows).
    """
    saved_index = saved_index or {}
    inside = index_df[_inside(index_df, box)].copy()
    if inside.empty:
        raise ValueError(f"no usable windows lie wholly inside the box {box}")
    chosen = []
    for split in ("test", "val"):
        idx = saved_index.get(split)
        if idx is None:
            continue
        pos = {int(r): k for k, r in enumerate(idx)}
        for row in inside.index:
            if row in pos:
                chosen.append({"index_row": row, "source": split, "position": pos[row]})
    taken = inside.loc[[c["index_row"] for c in chosen]]
    rest = inside[~inside.split.isin(["train", "val", "test"]) & ~inside.index.isin(taken.index)]
    new_rows = []
    for row in _non_overlapping(rest) if len(rest) else []:
        cand = rest.loc[[row]]
        if len(taken) and _overlaps(cand, taken).any():
            continue
        taken = pd.concat([taken, cand])
        new_rows.append(row)
    chosen += [{"index_row": r, "source": "region", "position": k} for k, r in enumerate(new_rows)]
    if not chosen:
        raise ValueError(f"no evaluation windows in the box {box} (all usable windows are training windows?)")
    out = pd.DataFrame(chosen)
    out = pd.concat([out, index_df.loc[out.index_row].reset_index(drop=True)], axis=1)
    train = index_df[index_df.split == "train"]
    if len(train):
        hit = _overlaps(out, train).any(1)
        if hit.any():
            msg = (f"{int(hit.sum())} of {len(out)} windows in the box overlap TRAINING windows (index rows "
                   f"{list(out.index_row[hit])[:10]}{' ...' if hit.sum() > 10 else ''}): the model has seen that bed")
            if not allow_train_overlap:
                raise ValueError(msg + ". Choose a box away from the training area, or pass --allow-train-overlap "
                                       "to continue anyway (results there are NOT a fair test).")
            log("  WARNING: " + msg + " (continuing because --allow-train-overlap)")
    n_train_inside = int((inside.split == "train").sum())
    log(f"  box: {len(inside)} usable windows inside, {n_train_inside} of them training windows (skipped); "
        f"chosen {len(out)}: " + ", ".join(f"{s} {int((out.source == s).sum())}" for s in ("test", "val", "region")
                                           if (out.source == s).any()))
    return out


def mosaic(values, x, y):
    """Place per-patch maps on one region grid (compare_region.py mosaics).

    values (N, H, W), x (N, W), y (N, H) pixel-centre coordinates of each patch
    (row 0 = north). Returns (grid with NaN where no patch, extent_km for imshow).
    Patches must lie on one 500 m grid (they do: all are windows of region.nc)."""
    res = float(abs(x[0][1] - x[0][0]))
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    W = int(round((xmax - xmin) / res)) + 1
    H = int(round((ymax - ymin) / res)) + 1
    grid = np.full((H, W), np.nan, dtype=np.float32)
    for v, xi, yi in zip(values, x, y):
        c0 = int(round((xi[0] - xmin) / res))
        r0 = int(round((ymax - yi[0]) / res))
        grid[r0:r0 + v.shape[0], c0:c0 + v.shape[1]] = v
    extent = ((xmin - res / 2) / 1000, (xmax + res / 2) / 1000, (ymin - res / 2) / 1000, (ymax + res / 2) / 1000)
    return grid, extent
