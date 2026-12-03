"""
data_io.py -- STAGE 1: raw files -> one tidy region dataset          (from Lab 1)
=================================================================================
INPUT : BedMachineAntarctica-v3.nc + bedmap3_raw_thick_compilation.npy
OUTPUT: data/interim/region.nc, an xarray Dataset on BedMachine's 500 m grid:

    surface    ice surface elevation (m)                  <- model INPUT
    bed        BedMachine bed (m)                         <- reference only, never a target
    thickness  BedMachine ice thickness (m)
    mask       0 ocean, 1 ice-free land, 2 grounded ice, 3 floating ice, 4 Lake Vostok
    errbed     BedMachine bed error (m)
    radar_bed  surface - radar thickness, on grounded ice only (NaN elsewhere)
    obs_bed    HARD DATA = radar_bed on grounded ice + bed on ice-free rock
               (the same idea as Lab 1's cond_bed, restricted to land)
    in_region  True inside the Peninsula lat/lon limits

Lab 1 lineage and the intentional differences:
  * same radar grid, slicing and double flip as Lab 1 (orientation checked automatically);
  * radar pixels with thickness <= 0 on grounded ice are dropped (D16);
  * the radar slice is shifted by config `radar_shift` = [1, 1] (one pixel north,
    one east). Lab 1 used [0, 0]; the M2 alignment check showed [1, 1] matches
    BedMachine ~8% better (D18). lab1_comparison() shows both side by side.

Why obs_bed includes ice-free rock: where there is no ice, the bed IS the
surface, measured exactly. Those pixels are real Peninsula terrain, which is
the realism we want the generators to learn.
"""
import numpy as np
import xarray as xr
from pyproj import Transformer

from .config import resolve_path

_TO_PS = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
_TO_LL = Transformer.from_crs("EPSG:3031", "EPSG:4326", always_xy=True)


def snap_to_edge(v, res=500):
    """Snap a coordinate to a pixel EDGE (values ending in 250), as Lab 1 used."""
    return int(np.round((v - 250) / res) * res + 250)


def region_bounds(cfg):
    """Polar-stereographic box (xmin, xmax, ymin, ymax) enclosing the lat/lon limits."""
    r = cfg["region"]
    n = 60
    lons = np.concatenate([np.linspace(r["lon_min"], r["lon_max"], n),
                           np.full(n, r["lon_min"]), np.full(n, r["lon_max"])])
    lats = np.concatenate([np.full(n, r["lat_min"]),
                           np.linspace(r["lat_min"], -60, n), np.linspace(r["lat_min"], -60, n)])
    bx, by = _TO_PS.transform(lons, lats)
    res = cfg["radar_grid"]["res"]
    return (snap_to_edge(bx.min(), res), snap_to_edge(bx.max(), res),
            snap_to_edge(by.min(), res), snap_to_edge(by.max(), res))


def load_radar_thickness(cfg, xmin, xmax, ymin, ymax, shift=(0, 0)):
    """Cut the region out of the continent-wide radar array (Lab 1 method).

    mmap_mode='r' reads only the region from disk instead of the whole continent.
    Returns rows in ASCENDING y order (row 0 = ymin), exactly like Lab 1 after
    its first np.flip; apply_orientation() then matches BedMachine.

    shift = (dy, dx) in pixels moves the slice by whole radar pixels, for the
    half-pixel alignment check (M2). (0, 0) is exactly Lab 1's slicing. dy = +1
    reads the radar row one step further north (+500 m); dx = +1 one step east.
    """
    g = cfg["radar_grid"]
    dy, dx = shift
    xs = np.arange(g["xmin"], g["xmax"] + g["res"], g["res"])
    ys = np.arange(g["ymin"], g["ymax"] + g["res"], g["res"])
    xi0, xi1 = np.where(xs == xmin)[0][0] + dx, np.where(xs == xmax)[0][0] + dx
    yi0, yi1 = np.where(ys == ymin)[0][0] + dy, np.where(ys == ymax)[0][0] + dy
    if min(xi0, yi0) < 0 or xi1 > len(xs) or yi1 > len(ys):
        # numpy would silently return a short/empty slice here
        raise ValueError(f"radar shift {shift} moves the box outside the radar grid")
    full = np.load(resolve_path(cfg, "radar"), mmap_mode="r")
    return np.array(np.flip(full, axis=0)[yi0:yi1, xi0:xi1], dtype=np.float32)


def apply_orientation(radar_thk, orientation):
    return np.flipud(radar_thk) if orientation == "flipud" else radar_thk


def check_radar_orientation(surface, bm_bed, mask, radar_thk):
    """Compare both flips with BedMachine; the right one agrees closely.

    Returns {"none": median_abs_diff, "flipud": median_abs_diff}.
    """
    out = {}
    for name in ["none", "flipud"]:
        thk = apply_orientation(radar_thk, name)
        valid = np.isfinite(thk) & (thk > 0) & (mask == 2)
        diff = (surface - thk)[valid] - bm_bed[valid]
        out[name] = float(np.median(np.abs(diff))) if valid.any() else np.inf
    return out


def _load_bedmachine_box(cfg, xmin, xmax, ymin, ymax):
    """BedMachine variables inside a box whose edges end in 250 (pixel centres inside)."""
    ds = xr.open_dataset(resolve_path(cfg, "bedmachine"))
    xs = slice(xmin, xmax) if ds.x[0] < ds.x[-1] else slice(xmax, xmin)
    ys = slice(ymin, ymax) if ds.y[0] < ds.y[-1] else slice(ymax, ymin)
    return ds[["surface", "bed", "thickness", "mask", "errbed"]].sel(x=xs, y=ys).load()


def alignment_check(cfg, boxes, shifts=(-1, 0, 1)):
    """Half-pixel alignment check (M2): does Lab 1's radar slicing line up with BedMachine?

    The radar grid has 13,334 nodes on pixel EDGES, BedMachine 13,333 pixel CENTRES,
    so an off-by-one is possible. For each box and each (dy, dx) shift, compare
    radar bed (surface - shifted radar thickness) with BedMachine bed on grounded
    ice. The right alignment gives the smallest median |difference|, because
    BedMachine was built from this radar. Shift (0, 0) is Lab 1's alignment.

    boxes: {name: {xmin, xmax, ymin, ymax}} with edges ending in 250.
    Returns a DataFrame: box, dy, dx, n_pixels, median_abs_m.
    """
    import pandas as pd
    rows = []
    for name, b in boxes.items():
        bm = _load_bedmachine_box(cfg, b["xmin"], b["xmax"], b["ymin"], b["ymax"])
        mask, surface, bed = bm["mask"].values, bm["surface"].values, bm["bed"].values
        for dy in shifts:
            for dx in shifts:
                thk = load_radar_thickness(cfg, b["xmin"], b["xmax"], b["ymin"], b["ymax"], shift=(dy, dx))
                thk = apply_orientation(thk, cfg["radar_orientation"])
                valid = np.isfinite(thk) & (thk > 0) & (mask == 2)
                d = np.abs(surface - thk - bed)[valid]
                rows.append({"box": name, "dy": dy, "dx": dx, "n_pixels": int(valid.sum()),
                             "median_abs_m": float(np.median(d)) if valid.any() else np.nan})
    return pd.DataFrame(rows)


def add_derived_variables(ds, cfg):
    """Add obs_bed and in_region to a dataset that already has radar_bed.

    Shared by the real loader and the synthetic demo, so both give identical output.
    """
    mask = ds["mask"].values
    obs = np.where(mask == 2, ds["radar_bed"].values, np.nan)
    obs = np.where(mask == 1, ds["bed"].values, obs)            # exposed rock = exact bed
    ds["obs_bed"] = (("y", "x"), obs.astype(np.float32))
    X, Y = np.meshgrid(ds.x.values, ds.y.values)
    lon, lat = _TO_LL.transform(X, Y)
    r = cfg["region"]
    ds["in_region"] = (("y", "x"), (lat >= r["lat_min"]) & (lon >= r["lon_min"]) & (lon <= r["lon_max"]))
    return ds


def load_region(cfg, log=print):
    """STAGE 1 (real data): BedMachine + radar -> region Dataset (see module docstring)."""
    xmin, xmax, ymin, ymax = region_bounds(cfg)
    reg = _load_bedmachine_box(cfg, xmin, xmax, ymin, ymax)

    shift = tuple(cfg.get("radar_shift", (0, 0)))          # (0, 0) = Lab 1; M2 chose (1, 1), D18
    thk = load_radar_thickness(cfg, xmin, xmax, ymin, ymax, shift=shift)
    assert thk.shape == reg["surface"].shape, (
        f"radar {thk.shape} vs BedMachine {reg['surface'].shape}: check radar_grid in config")
    check = check_radar_orientation(reg["surface"].values, reg["bed"].values, reg["mask"].values, thk)
    best = min(check, key=check.get)
    if best != cfg["radar_orientation"]:
        log(f"WARNING: radar orientation '{best}' fits better than config's "
              f"'{cfg['radar_orientation']}' ({check}). Update config.yaml.")
    thk = apply_orientation(thk, cfg["radar_orientation"])

    grounded = reg["mask"].values == 2
    valid = np.isfinite(thk) & (thk > 0) & grounded
    reg["radar_bed"] = (("y", "x"), np.where(valid, reg["surface"].values - thk, np.nan).astype(np.float32))
    reg = add_derived_variables(reg, cfg)
    # Bookkeeping kept in region.nc attributes (D16 count + orientation diagnostic).
    # Counted inside the Peninsula lat/lon limits, which is what later stages use.
    inr = reg["in_region"].values
    reg.attrs.update({
        "radar_orientation_used": cfg["radar_orientation"],
        "radar_shift_rows_cols": list(shift),
        "orientation_median_abs_none_m": check["none"],
        "orientation_median_abs_flipud_m": check["flipud"],
        "n_radar_grounded_finite": int((np.isfinite(thk) & grounded & inr).sum()),
        "n_radar_zero_dropped": int((np.isfinite(thk) & (thk <= 0) & grounded & inr).sum()),
        "n_radar_kept": int((valid & inr).sum()),
    })
    return reg


def lab1_comparison(cfg):
    """Compare the project's radar bed with Lab 1's saved meridian_glacier.nc (notebook 02).

    Rebuilds radar_bed on Lab 1's Meridian box twice: with Lab 1's alignment
    (shift 0, 0) and with the project's `radar_shift`. Compared on grounded-ice
    pixels with radar thickness > 0 (Lab 1 also kept zero-thickness pixels; D16
    drops them, so only pixels both methods keep are compared).

    Returns (table, maps): a DataFrame with one row per alignment, and a dict of
    2-D arrays {"lab1": ..., "project": ..., "x": ..., "y": ...} for plotting.
    """
    import pandas as pd
    b = cfg["region"]["lab1_box"]
    lab1 = xr.open_dataset(resolve_path(cfg, "lab1_meridian")).load()
    bm = _load_bedmachine_box(cfg, b["xmin"], b["xmax"], b["ymin"], b["ymax"])
    if not (np.array_equal(lab1.x, bm.x) and np.array_equal(lab1.y, bm.y)):
        raise ValueError("Lab 1 file and lab1_box are not on the same grid")
    mask, surface = bm["mask"].values, bm["surface"].values
    rows, maps = [], {"lab1": lab1["radar_bed"].values, "x": bm.x.values, "y": bm.y.values}
    shift = tuple(cfg.get("radar_shift", (0, 0)))
    for name, sh in [("Lab 1 alignment (0, 0)", (0, 0)), (f"project radar_shift {shift}", shift)]:
        thk = apply_orientation(load_radar_thickness(cfg, b["xmin"], b["xmax"], b["ymin"], b["ymax"], shift=sh),
                                cfg["radar_orientation"])
        valid = np.isfinite(thk) & (thk > 0) & (mask == 2)
        rb = np.where(valid, surface - thk, np.nan)
        both = valid & np.isfinite(maps["lab1"])
        d = np.abs(rb - maps["lab1"])[both]
        rows.append({"alignment": name, "pixels_compared": int(both.sum()),
                     "identical_pixels": int((d < 1e-3).sum()),
                     "median_abs_diff_m": float(np.median(d)), "max_abs_diff_m": float(d.max()),
                     "median_abs_vs_bedmachine_m": float(np.median(np.abs(rb - bm["bed"].values)[valid]))})
        if sh == shift:
            maps["project"] = rb
    return pd.DataFrame(rows), maps


def alignment_summary(df, current):
    """One row per box from alignment_check(): Lab 1 (0, 0) vs the config shift vs the best shift."""
    import pandas as pd
    rows = []
    for box, g in df.groupby("box", sort=False):
        at = lambda dy, dx: float(g[(g.dy == dy) & (g.dx == dx)].median_abs_m.iloc[0])
        best = g.loc[g.median_abs_m.idxmin()]
        lab1, cur = at(0, 0), at(*current)
        rows.append({"box": box, "lab1_0_0_m": round(lab1, 1), f"config_{tuple(current)}_m": round(cur, 1),
                     "change_vs_lab1_pct": round(100 * (cur / lab1 - 1), 1),
                     "best_shift": (int(best.dy), int(best.dx)), "best_m": round(float(best.median_abs_m), 1)})
    return pd.DataFrame(rows)
