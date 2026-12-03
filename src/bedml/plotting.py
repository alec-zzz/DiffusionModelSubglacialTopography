"""
plotting.py -- STAGE 8: every figure in the project            (from 3D_Figures.ipynb)
=====================================================================================
Functions take arrays/DataFrames and a save path; none of them compute results.

  region_overview      mask + radar + patch outlines coloured by split
  variogram_fit        pooled experimental variogram and the fitted model
  training_loss        diffusion loss curves (train + val, best epoch; M4)
  overfit_check        M4: SGS targets vs raw-weight and EMA samples on training patches
  patch_comparison     truth / visible data / mean / std / realizations, SGS vs diffusion
  realization_grid     inputs + 8 realizations + mean + std per method, one patch (figures/realizations/)
  metrics_bars         the results table as bar charts
  variogram_comparison held-out radar vs realizations (Lab 3's comparison plot)
  animate_realizations GIF cycling through realizations (the "uncertainty" animation)
  block_3d             PyVista 3D block (your final version, now with real coordinates)
  context_map          Cartopy map of Antarctica with the study area boxed
  alignment_heatmaps   M2 radar shift check: median mismatch per (dy, dx), one panel per box
  lab1_radar_maps      Lab 1's radar bed next to the project's (Meridian box)
  patch_gallery        surface / visible data / hidden radar for a few patches
  variogram_vs_lab     M3: project variogram (surface trend + NST) next to Lab 2/3's (coarsen trend, metres)
  realizations_vs_radar M3: one patch's radar next to its SGS realizations, mean and spread
  steps_comparison     M5: diffusion quality vs seconds per realization, one point per steps setting
  timing_bars          M5: end-to-end time per method for the whole box, with speed-ups
  -- M6 poster (results/figures/poster/, 300 dpi) --
  quality_vs_time      headline: CRPS (95% CI) vs seconds per realization, SGS +/-10% band, speed-ups
  closeness_plot       forest plot of the pre-registered closeness test (D27)
  metrics_ci_bars      scores with 95% CI whiskers and the close / not close tag
  error_by_distance    metrics vs distance to the nearest visible data
  study_area_map       Antarctica + Peninsula zoom with training windows, val and test boxes (3D_Figures map style)
  block_3d_pair        poster still: SGS vs diffusion 3D block of one test patch
  video_3d             MP4 + GIF + still: realizations cycling in 3D with a slow orbit
  region_mosaic        compare_region.py maps: radar, mean / std / realization per method
  improvement_vs_terrain  per-patch CRPS gain of diffusion over SGS vs terrain (D29, exploratory)
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# BedMachine mask colours: 0 ocean, 1 ice-free rock, 2 grounded ice, 3 ice shelf, 4 lake
MASK_CMAP = matplotlib.colors.ListedColormap(["#cfe3f3", "#8c7b6b", "#f4f6f8", "#a9c9e0", "#6a9fd0"])

SPLIT_COLORS = {"train": "tab:blue", "val": "tab:orange", "test": "tab:red", "buffer": "lightgrey"}


def _save(fig, path, dpi=150, tight=True):
    """Save and close; with path=None return the figure instead (for notebooks).
    Poster figures pass dpi=300 (config figures.poster_dpi); print-size figures pass
    tight=False so the file keeps exactly the size it will be placed at."""
    if path is None:
        return fig
    fig.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None)
    plt.close(fig)


def region_overview(ds, index_df, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    x, y = ds.x.values / 1000, ds.y.values / 1000
    ax.pcolormesh(x, y, ds["mask"].values, cmap=MASK_CMAP, vmin=-0.5, vmax=4.5, shading="auto")
    ry, rx = np.nonzero(np.isfinite(ds["radar_bed"].values))
    ax.scatter(x[rx], y[ry], s=0.3, c="k", alpha=0.4, label="radar")
    for _, r in index_df.iterrows():
        if r.split == "buffer":
            continue
        ax.add_patch(Rectangle((r.x_min / 1000, r.y_min / 1000), (r.x_max - r.x_min) / 1000,
                               (r.y_max - r.y_min) / 1000, fill=False, lw=0.8, ec=SPLIT_COLORS[r.split]))
    for s, c in SPLIT_COLORS.items():
        if s != "buffer" and (index_df.split == s).any():
            ax.plot([], [], c=c, label=f"{s} patches ({(index_df.split == s).sum()})")
    ax.set_aspect("equal"); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
    ax.set_title("Region: mask (brown = ice-free rock, blue = ocean), radar, patches")
    ax.legend(loc="upper right", fontsize=8, markerscale=10)
    return _save(fig, path)


def variogram_fit(geo, path):
    from skgstat import models
    e = geo.info["experimental"]
    _, nugget, r, _, sill, _ = geo.vario
    h = np.linspace(0, max(e["lags"]), 200)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter(np.array(e["lags"]) / 1000, e["gamma"], c="k", s=14, label="experimental (normal scores)")
    ax.plot(h / 1000, models.exponential(h, r, sill - nugget, nugget), label=f"exponential, range {r/1000:.1f} km")
    ax.set_xlabel("Lag (km)"); ax.set_ylabel("Semivariance"); ax.legend(); ax.set_title("Pooled training variogram")
    return _save(fig, path)


def training_loss(losses, path=None):
    """Loss curves. `losses` is loss.csv as a DataFrame (M4: train_loss, val_loss),
    an old loss.csv with a single `loss` column, or a plain list of train losses."""
    import pandas as pd
    df = losses if isinstance(losses, pd.DataFrame) else pd.DataFrame({"train_loss": np.asarray(losses)})
    if "train_loss" not in df and "loss" in df:
        df = df.rename(columns={"loss": "train_loss"})
    ep = df["epoch"].values if "epoch" in df else np.arange(1, len(df) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(ep, df["train_loss"], label="train (random noise, augmented)", lw=1.2)
    if "val_loss" in df and df["val_loss"].notna().any():
        ax.plot(ep, df["val_loss"], label="val (fixed noise, EMA weights)", lw=1.6)
        b = int(np.nanargmin(df["val_loss"].values))
        ax.scatter([ep[b]], [df["val_loss"].values[b]], c="k", zorder=3, s=25,
                   label=f"best: epoch {ep[b]} ({df['val_loss'].values[b]:.4f})")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (MSE, scaled units)"); ax.set_title("Diffusion training loss")
    ax.legend(fontsize=8, loc="upper right")
    if "lr" in df:                                    # M4: learning-rate schedule on a second axis
        ax2 = ax.twinx()
        ax2.plot(ep, df["lr"], c="grey", ls=":", lw=1)
        ax2.set_ylabel("learning rate (dotted)", color="grey"); ax2.tick_params(axis="y", colors="grey")
        ax2.set_ylim(0, df["lr"].max() * 1.1)
    return _save(fig, path)


def overfit_check(cond_bed, targets, samples, near_rmse, yardstick, path=None, n_rows=4):
    """M4 overfit check: can the network reproduce its own training targets?

    cond_bed (N, H, W); targets (N, R, H, W) SGS realizations it trained on;
    samples {"raw": (N, S, H, W), "EMA": ...}; near_rmse {"raw": (N, S), ...}
    RMSE of each sample to its closest target; yardstick = median RMSE between two
    SGS realizations. Raw AND EMA samples are shown, so a lagging EMA can neither
    hide nor fake a successful overfit.
    """
    names = list(samples)
    rows = min(n_rows, len(targets))
    ncol = 3 + 2 * len(names)
    fig, axes = plt.subplots(rows, ncol, figsize=(2.1 * ncol, 2.2 * rows + 0.9), squeeze=False)
    for r in range(rows):
        vmin, vmax = np.nanpercentile(targets[r], [1, 99])
        panels = [(cond_bed[r], "radar seen", "terrain", vmin, vmax),
                  (targets[r, 0], "SGS target 1", "terrain", vmin, vmax),
                  (targets[r, min(1, targets.shape[1] - 1)], "SGS target 2", "terrain", vmin, vmax)]
        for n in names:
            panels.append((samples[n][r, 0], f"{n} sample\nnearest RMSE {near_rmse[n][r, 0]:.0f} m",
                           "terrain", vmin, vmax))
        for n in names:
            d = samples[n][r, 0][None] - targets[r]
            k = int(np.argmin(np.sqrt((d ** 2).mean(axis=(1, 2)))))
            panels.append((np.abs(d[k]), f"|{n} - nearest target| (m)", "magma", 0, None))
        for ax, (img, t, cmap, lo, hi) in zip(axes[r], panels):
            im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"patch {r}: {t}" if ax is axes[r][0] else t, fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
            if cmap == "magma":
                plt.colorbar(im, ax=ax, fraction=0.046)
    summary = " | ".join(f"{n}: median nearest-target RMSE {np.median(near_rmse[n]):.0f} m" for n in names)
    fig.suptitle(f"Overfit check on {len(targets)} training patches -- {summary} "
                 f"| two SGS realizations differ by {yardstick:.0f} m (median)", fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def patch_comparison(patches, i, ensembles, path=None, n_show=3, dpi=150):
    """One test (or val) patch: what each method produced. path=None returns the figure."""
    truth = patches["bm_bed"][i]
    vis = patches["cond_bed"][i]
    check = patches["check_bed"][i]
    vmin, vmax = np.nanpercentile(truth, 1), np.nanpercentile(truth, 99)
    names = list(ensembles)
    ncol = 4 + n_show
    fig, axes = plt.subplots(len(names), ncol, figsize=(2.3 * ncol, 2.5 * len(names) + 0.5), squeeze=False)
    for row, name in enumerate(names):
        ens = ensembles[name][i]
        panels = [(truth, "BedMachine (ref.)"), (vis, "visible data"), (ens.mean(0), "ensemble mean"),
                  (ens.std(0), "ensemble std")] + [(ens[k], f"realization {k + 1}") for k in range(n_show)]
        for col, (img, title) in enumerate(panels):
            ax = axes[row, col]
            is_std = title == "ensemble std"
            im = ax.imshow(img, cmap="magma" if is_std else "terrain",
                           vmin=None if is_std else vmin, vmax=None if is_std else vmax)
            if title == "visible data":
                cy, cx = np.nonzero(np.isfinite(check))
                ax.scatter(cx, cy, s=2, c="red", label="held-out radar")
            ax.set_title(title if row == 0 else "", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            if is_std:
                plt.colorbar(im, ax=ax, fraction=0.046)
        axes[row, 0].set_ylabel(name, fontsize=11)
    fig.suptitle("Held-out radar in red (hidden from both methods)", fontsize=11)
    fig.tight_layout()
    return _save(fig, path, dpi)


def realization_grid(patches, i, ensembles, path=None, n_show=8, title="", dpi=200):
    """Uncertainty at a glance for one patch (figures/realizations/, quick demo).

    Top row: the inputs (ice surface, radar the methods saw with the hidden radar in
    red, BedMachine as a reference only). One row per method: n_show realizations,
    the ensemble mean and the ensemble standard deviation. All bed panels share one
    colour scale, and both std panels share another, so the methods compare directly.
    """
    names = list(ensembles)
    ens = {k: v[i] for k, v in ensembles.items()}
    vis, check, ref = patches["cond_bed"][i], patches["check_bed"][i], patches["bm_bed"][i]
    beds = np.concatenate([e[:n_show].ravel() for e in ens.values()] + [vis[np.isfinite(vis)]])
    vmin, vmax = np.nanpercentile(beds, 1), np.nanpercentile(beds, 99)
    smax = max(float(e.std(0).max()) for e in ens.values())
    ncol = n_show + 2
    fig, axes = plt.subplots(1 + len(names), ncol, figsize=(1.55 * ncol + 1.2, 1.75 * (1 + len(names)) + 0.6),
                             squeeze=False)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    a = axes[0]
    a[0].imshow(patches["surface"][i], cmap="Greys_r", interpolation="nearest")
    a[0].set_title("ice surface", fontsize=9)
    a[1].set_facecolor("#eeeeee")
    im_bed = a[1].imshow(vis, cmap="terrain", vmin=vmin, vmax=vmax, interpolation="nearest")
    cy, cx = np.nonzero(np.isfinite(check))
    a[1].scatter(cx, cy, s=3, c="red", lw=0)
    a[1].set_title("radar seen", fontsize=9)
    a[2].imshow(ref, cmap="terrain", vmin=vmin, vmax=vmax, interpolation="nearest")
    a[2].set_title("BedMachine (ref.)", fontsize=9)
    for ax in a[3:]:
        ax.axis("off")
    a[3].text(0, 0.5, "Every realization matches the radar it saw exactly.\n"
                      "Where they disagree (bright in the std map), the bed is uncertain.\n"
                      "Red points: hidden radar, used only for scoring.\n"
                      "BedMachine is shown for reference only (it was built from all radar).",
              transform=a[3].transAxes, fontsize=9, va="center")
    for row, name in enumerate(names, start=1):
        e = ens[name]
        for k in range(n_show):
            axes[row, k].imshow(e[k], cmap="terrain", vmin=vmin, vmax=vmax, interpolation="nearest")
            if row == 1:
                axes[row, k].set_title(f"realization {k + 1}", fontsize=9)
        axes[row, n_show].imshow(e.mean(0), cmap="terrain", vmin=vmin, vmax=vmax, interpolation="nearest")
        im_std = axes[row, n_show + 1].imshow(e.std(0), cmap="magma", vmin=0, vmax=smax, interpolation="nearest")
        if row == 1:
            axes[row, n_show].set_title(f"mean of {e.shape[0]}", fontsize=9)
            axes[row, n_show + 1].set_title(f"std of {e.shape[0]}", fontsize=9)
        axes[row, 0].set_ylabel(name, fontsize=11)
    fig.subplots_adjust(left=0.03, right=0.9, top=0.86, bottom=0.03, wspace=0.06, hspace=0.18)
    cb1 = fig.add_axes([0.915, 0.36, 0.012, 0.5]); fig.colorbar(im_bed, cax=cb1).set_label("bed elevation (m)", fontsize=9)
    cb2 = fig.add_axes([0.915, 0.04, 0.012, 0.25]); fig.colorbar(im_std, cax=cb2).set_label("std (m)", fontsize=9)
    fig.suptitle((title + ": " if title else "") + "SGS vs diffusion realizations (each panel 16 x 16 km)",
                 fontsize=12)
    return _save(fig, path, dpi, tight=False)


def metrics_bars(summary, path):
    cols = [("rmse_mean", "RMSE of mean (m)", None), ("crps", "CRPS (m)", None),
            ("coverage", "5-95% coverage", 0.90), ("roughness", "roughness ratio", 1.0)]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.3))
    colors = plt.cm.tab10(np.arange(len(summary)))
    for ax, (c, label, target) in zip(axes, cols):
        ax.bar(summary.method, summary[c], color=colors)
        if target is not None:
            ax.axhline(target, ls="--", c="k", lw=1)
        ax.set_title(label); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    _save(fig, path)


def variogram_comparison(curves, bins, path=None, dpi=150):
    """curves: {name: gamma array}; 'held-out radar' is the reference."""
    mid = (bins[:-1] + bins[1:]) / 2 / 1000
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name, g in curves.items():
        style = dict(c="k", marker="o", lw=2) if name == "held-out radar" else dict(marker=".")
        ax.plot(mid, g, label=name, **style)
    ax.set_xlabel("Lag (km)"); ax.set_ylabel("Semivariance (m$^2$)")
    ax.set_title("Spatial structure at held-out radar"); ax.legend()
    return _save(fig, path, dpi)


def animate_realizations(ens, path, title="", fps=4):
    """GIF cycling through realizations of one patch."""
    import imageio.v2 as imageio
    vmin, vmax = np.percentile(ens, [1, 99])
    frames = []
    for k in range(len(ens)):
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        ax.imshow(ens[k], cmap="terrain", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title} realization {k + 1}/{len(ens)}", fontsize=9); ax.axis("off")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    imageio.mimsave(path, frames, duration=1 / fps, loop=0)


# --- 3D figures: the final PyVista cell of notebooks/archive/3D_Figures.ipynb -------------------
# Same settings everywhere (block_3d, block_3d_pair, video_3d): black bedrock base 200 m below the
# deepest bed, 'terrain' colormap on the bed, translucent light-blue ice (opacity 0.3), horizontal
# colorbar at the bottom, Easting/Northing/Elevation bounds, white background, camera 'yz' turned
# 30 deg in azimuth and 15 deg in elevation, zoom 1.2, vertical exaggeration 5. Real EPSG:3031 x/y.
PV_BAR = dict(title_font_size=14, label_font_size=12, color="black", position_x=0.25, position_y=0.02,
              width=0.5, height=0.06, vertical=False, fmt="%.0f", n_labels=5)


def _pv_block(p, surface, bed, x, y, title="", clim=None, z_exaggeration=5.0, zoom=1.2, base=None,
              radar_visible=None, radar_hidden=None, bar_title="Bedrock Elevation (m)", bounds_z=None,
              show_bar=True, title_size=14):
    """Draw one bed/ice block into the active PyVista (sub)plot. Meshes are named,
    so calling it again with a new bed REPLACES them (used by the video)."""
    import pyvista as pv
    X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
    bed = np.asarray(bed, float)
    surface = np.asarray(surface, float)
    base = float(np.nanmin(bed) - 200) if base is None else base
    stack = lambda a, b: np.stack([a, b], axis=-1).astype(float)
    # the black base stops a few metres below the coloured bed: if both share one surface, the GPU
    # flickers between them and black triangles show through the terrain colours (z-fighting)
    gap = max(2.0, 0.004 * float(np.nanmax(bed) - np.nanmin(bed)))
    bedrock = pv.StructuredGrid(stack(X, X), stack(Y, Y), stack(np.full_like(bed, base), bed - gap))
    ice = pv.StructuredGrid(stack(X, X), stack(Y, Y), stack(bed, np.maximum(surface, bed)))
    top = pv.StructuredGrid(X, Y, bed)
    top["Elevation (m)"] = bed.flatten(order="F")
    p.add_mesh(bedrock, color="black", name="bedrock")
    p.add_mesh(top, scalars="Elevation (m)", cmap="terrain", clim=clim, name="top", show_scalar_bar=show_bar,
               scalar_bar_args=dict(title=bar_title, **PV_BAR))
    p.add_mesh(ice, color="lightblue", opacity=0.3, name="ice")
    for key, pts, color in (("radar_vis", radar_visible, "white"), ("radar_hid", radar_hidden, "red")):
        if pts is not None and len(pts):
            p.add_mesh(pv.PolyData(np.asarray(pts, float)), color=color, point_size=7,
                       render_points_as_spheres=True, name=key)
    p.set_background("white")
    p.set_scale(zscale=z_exaggeration)
    if title:
        p.add_text(title, position="upper_edge", color="black", font_size=title_size, name="title")
    return base


def _pv_frame(p, zoom=1.2, bounds=None):
    """Axes grid + the notebook's camera (yz, azimuth 30, elevation 15, zoom)."""
    _pv_axes(p, bounds, n_labels=None)
    p.camera_position = "yz"; p.camera.azimuth = 30; p.camera.elevation = 15; p.camera.zoom(zoom)


def _pv_axes(p, bounds=None, n_labels=3, font_size=11, km_edges=False, zscale=1.0):
    """Axes grid with titles and units. n_labels (per axis) keeps tick labels apart;
    None = PyVista's default count.

    km_edges=True (poster 3D): only the elevation axis gets ticks (round values, from
    nice_z_range bounds); the two front edges get a "16 km" label each on the white
    background instead of long EPSG:3031 ticks, which collided at the box corners and
    disappeared against the black base (the real position goes in the caption)."""
    kw = dict(grid="front", location="outer", all_edges=False, xtitle="Easting (m)", ytitle="Northing (m)",
              ztitle="Elevation (m)", color="black", fmt="%.0f", font_size=font_size)
    if n_labels:
        kw.update(n_xlabels=n_labels, n_ylabels=n_labels, n_zlabels=n_labels)
    if bounds is not None:
        kw["bounds"] = bounds
    if km_edges and bounds is not None:
        b = [float(v) for v in bounds]
        kw.update(xtitle=" ", ytitle=" ", show_xlabels=False, show_ylabels=False,
                  n_zlabels=nice_z_range(b[4], b[5])[2])
        p.show_bounds(**kw)
        pad = 0.12 * (b[1] - b[0])
        z = (b[4] - 0.15 * (b[5] - b[4])) * zscale     # below the base: on white, not on the black block
        pts = np.array([[b[1] + pad, (b[2] + b[3]) / 2, z], [(b[0] + b[1]) / 2, b[3] + pad, z]])
        lab = [f"{(b[3] - b[2]) / 1000:.0f} km", f"{(b[1] - b[0]) / 1000:.0f} km"]
        p.add_point_labels(pts, lab, text_color="black", font_size=int(font_size * 1.4), shape=None,
                           show_points=False, always_visible=True)
        return
    p.show_bounds(**kw)


def nice_z_range(lo, hi, max_labels=3):
    """Round elevation bounds that contain [lo, hi] and give round tick values:
    (zmin, zmax, n_labels), at most max_labels ticks, spaced by a multiple of 500 m."""
    for n in range(max_labels, 1, -1):                 # prefer more ticks, then the tightest bounds
        for step in (500, 1000, 2000, 5000):
            zmin, zmax = np.floor(lo / step) * step, np.ceil(hi / step) * step
            k = int(round((zmax - zmin) / step))      # number of step intervals
            if k % (n - 1) == 0:
                return float(zmin), float(zmax), n
    return float(lo), float(hi), 2


def _view_dir(azimuth, elevation):
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])


def fit_camera_distance(bounds, azimuth, elevation, view_angle=30.0, aspect=1.0, fill=0.75,
                        orbit_degrees=0.0, n_orbit=13):
    """Camera distance from the box centre at which the whole box (xmin, xmax, ymin, ymax,
    zmin, zmax; z already exaggerated) fits the view, for every azimuth from `azimuth` to
    `azimuth + orbit_degrees` (so an orbiting video never crops it). `fill` = the share of
    the view the box may take (room for the title, colourbar and axis labels);
    aspect = viewport width / height."""
    b = np.asarray(bounds, float)
    half = (b[1::2] - b[0::2]) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    tv = np.tan(np.radians(view_angle) / 2) * fill
    th = tv * aspect
    dist = 0.0
    for az in np.linspace(azimuth, azimuth + orbit_degrees, n_orbit if orbit_degrees else 1):
        d = _view_dir(az, elevation)
        up = np.array([0.0, 0.0, 1.0]) - d[2] * d
        up /= np.linalg.norm(up)
        right = np.cross(d, up)
        depth = corners @ d
        dist = max(dist, float(np.max(depth + np.abs(corners @ right) / th)),
                   float(np.max(depth + np.abs(corners @ up) / tv)))
    return dist


def _pv_fit_camera(p, bounds, azimuth=30.0, elevation=32.0, aspect=1.0, fill=0.75, orbit_degrees=0.0,
                   raise_frac=0.12):
    """Look at the centre of `bounds` (z exaggerated) from azimuth/elevation, at the
    distance where the whole block fits (fit_camera_distance). No cropping, no guessing a zoom.
    raise_frac moves the block up by that share of the half view height (room for the
    colourbar and legend below it; the top only holds the titles)."""
    b = np.asarray(bounds, float)
    c = (b[0::2] + b[1::2]) / 2
    dist = fit_camera_distance(b, azimuth, elevation, p.camera.view_angle, aspect, fill, orbit_degrees)
    d = _view_dir(azimuth, elevation)
    up = np.array([0.0, 0.0, 1.0]) - d[2] * d
    up /= np.linalg.norm(up)
    c = c - raise_frac * dist * np.tan(np.radians(p.camera.view_angle) / 2) * up
    p.camera.focal_point = tuple(c)
    p.camera.position = tuple(c + dist * d)
    p.camera.up = (0.0, 0.0, 1.0)
    p.renderer.ResetCameraClippingRange()


DOT_LEGEND = [["radar the methods saw", "white"], ["hidden radar (used for scoring)", "red"],
              ["ice (translucent blue)", "lightblue"]]


def _block_bounds(surface, beds, x, y, base, z_exaggeration):
    """(bounds, exaggerated bounds) of the block; z rounded by nice_z_range, so the black
    base (draw it at bounds[4]) and the elevation ticks sit on round numbers."""
    zmax = float(max(np.nanmax(surface), *(np.nanmax(b) for b in beds)))
    zmin, zmax, _ = nice_z_range(base, zmax)
    xy = (float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y)))
    return xy + (zmin, zmax), xy + (zmin * z_exaggeration, zmax * z_exaggeration)


def _overlay_rgba(size, clim, bar_title="Bed elevation (m)", legend=True, note=None, cmap="terrain", font_scale=1.0,
                  bar_box=(0.37, 0.075, 0.29, 0.03)):
    """Full-frame RGBA layer (matplotlib) laid over a PyVista render: one shared horizontal
    colourbar (bottom centre), the dot legend (bottom right) and a note (bottom left).
    Drawn once and reused for every video frame."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    w, h = size
    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    fig.patch.set_alpha(0)
    canvas = FigureCanvasAgg(fig)
    fs = h / 60 * font_scale
    if bar_box is not None:                     # bar_box=None: no colourbar
        cax = fig.add_axes(list(bar_box))
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(*clim), cmap=cmap)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(bar_title, fontsize=fs * 1.1, labelpad=4)
        cb.ax.tick_params(labelsize=fs)
        cb.locator = matplotlib.ticker.MaxNLocator(5)
        cb.update_ticks()
    if legend:
        handles = [Line2D([], [], ls="none", marker="o", ms=fs * 0.9, mfc=c, mec="0.2", mew=1, label=t)
                   for t, c in DOT_LEGEND]
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 0.03), fontsize=fs,
                   frameon=True, facecolor=(0.9, 0.9, 0.9), edgecolor="0.6", framealpha=1)
    if note:
        parts = note.split(" · ")
        if len(parts) > 2:                      # two lines, so it ends before the colourbar
            k = (len(parts) + 1) // 2
            note = " · ".join(parts[:k]) + "\n" + " · ".join(parts[k:])
        fig.text(0.012, 0.03, note, fontsize=fs * 0.95, color="0.15", va="bottom", ha="left", linespacing=1.4)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba()).astype(np.float32) / 255.0
    if rgba.shape[:2] != (h, w):                  # figsize w/100 can round 1 px short (e.g. 10.2 in)
        out = np.zeros((h, w, 4), np.float32)
        hh, ww = min(h, rgba.shape[0]), min(w, rgba.shape[1])
        out[:hh, :ww] = rgba[:hh, :ww]
        rgba = out
    return rgba


def _composite(img, rgba):
    """img (H, W, 3 or 4) uint8 render + rgba overlay (H, W, 4) float -> (H, W, 3) uint8."""
    rgb = np.asarray(img)[..., :3].astype(np.float32)
    a = rgba[..., 3:4]
    return (rgb * (1 - a) + rgba[..., :3] * 255.0 * a).round().astype(np.uint8)


def radar_points(bed_values, x, y, lift=10.0):
    """(n, 3) points (x, y, z) at the finite pixels of a (H, W) map, lifted a little
    above the bed so they are not hidden inside the surface."""
    r, c = np.nonzero(np.isfinite(bed_values))
    return np.column_stack([np.asarray(x)[c], np.asarray(y)[r], bed_values[r, c] + lift])


def block_3d(surface, bed, x, y, path=None, z_exaggeration=5.0, zoom=1.2,
             title="3D Topography Realization", radar_visible=None, radar_hidden=None, window_size=(1000, 800)):
    """Your final PyVista block (3D_Figures.ipynb), now using real easting/northing.

    Requires pyvista. Saves a PNG if `path` is given, otherwise shows it in the notebook.
    radar_visible / radar_hidden: optional (n, 3) points (see radar_points), white / red.
    """
    import pyvista as pv
    p = pv.Plotter(off_screen=path is not None, window_size=list(window_size))
    _pv_block(p, surface, bed, x, y, title, z_exaggeration=z_exaggeration,
              radar_visible=radar_visible, radar_hidden=radar_hidden)
    _pv_frame(p, zoom)
    if path:
        p.screenshot(path)
        p.close()
    else:
        p.show(jupyter_backend="static")


def block_3d_pair(surface, beds, x, y, path=None, cond_bed=None, check_bed=None, z_exaggeration=5.0,
                  zoom=1.2, window_size=(2400, 1100), suptitle=None, elevation=32.0, azimuth=30.0,
                  legend=True, bar_title="Bed elevation (m)", fill=0.8, font_scale=1.0, axes=True,
                  bar_box=(0.37, 0.075, 0.29, 0.03), vtk_font_scale=None):
    """Poster still: the same patch, one realization per method, side by side
    (beds = {"SGS": (H, W), "Diffusion": (H, W)}), same colour scale, linked cameras.
    The camera is fitted to the block's bounds (no cropping) at `elevation` degrees.
    One shared colourbar, the dot legend and `suptitle` (as a note) are drawn by matplotlib
    over the render. Easting/northing are labelled in km from the patch corner.
    path=None returns the image array. `zoom` is kept for old calls and ignored.
    Print-size use (poster_print): font_scale enlarges all text; axes=False drops the
    km/elevation labels (too small to read once the image is placed small)."""
    import pyvista as pv
    import imageio.v2 as imageio
    names = list(beds)
    clim = (float(min(np.nanmin(b) for b in beds.values())), float(max(np.nanmax(b) for b in beds.values())))
    base = clim[0] - 200
    bounds, sbounds = _block_bounds(surface, beds.values(), x, y, base, z_exaggeration)
    base = bounds[4]
    p = pv.Plotter(off_screen=True, window_size=list(window_size), shape=(1, len(names)), border=False)
    vis = radar_points(cond_bed, x, y) if cond_bed is not None else None
    hid = radar_points(check_bed, x, y) if check_bed is not None else None
    fs = max(10, int(window_size[1] / 70 * (font_scale if vtk_font_scale is None else vtk_font_scale)))
    for j, name in enumerate(names):
        p.subplot(0, j)
        _pv_block(p, surface, beds[name], x, y, name, clim=clim, z_exaggeration=z_exaggeration, base=base,
                  radar_visible=vis, radar_hidden=hid, show_bar=False, title_size=int(fs * 1.9))
        if axes:
            _pv_axes(p, bounds, font_size=int(fs * 1.25), km_edges=True, zscale=z_exaggeration)
    p.link_views()
    p.subplot(0, 0)
    _pv_fit_camera(p, sbounds, azimuth, elevation, aspect=window_size[0] / len(names) / window_size[1], fill=fill)
    img = p.screenshot(return_img=True)
    p.close()
    over = _overlay_rgba(tuple(window_size), clim, bar_title, legend and (vis is not None or hid is not None),
                         suptitle, font_scale=font_scale, bar_box=bar_box)
    out = _composite(img, over)
    if path is None:
        return out
    imageio.imwrite(str(path), out)


def video_3d(surface, ensembles, x, y, path, cond_bed=None, check_bed=None, n_real=24, seconds=20, fps=30,
             size=(1920, 1080), orbit_degrees=60, z_exaggeration=5.0, zoom=1.2, log=print, elevation=32.0,
             azimuth=30.0, note=None, bar_title="Bed elevation (m)", fill=0.78):
    """M6 3D video: one patch, the methods side by side (titled by their names), cycling
    through n_real realizations each while the camera orbits slowly. White points =
    radar both methods saw, red = hidden radar used for scoring. The camera distance fits
    the block at every orbit angle, so nothing is cropped; colourbar, legend and `note`
    are a matplotlib layer over every frame.

    Writes path (.mp4, needs ffmpeg via imageio-ffmpeg), a GIF fallback next to it
    (half size, one frame per realization) and a full-size PNG still of frame 0.
    Returns the list of files written. Without pyvista it logs and returns [].
    `zoom` is kept for old calls and ignored.
    """
    try:
        import pyvista as pv
    except ImportError:
        log("  pyvista not installed: 3D video skipped")
        return []
    import imageio.v2 as imageio
    from pathlib import Path
    path = Path(path)
    names = list(ensembles)
    n_real = min(n_real, *(e.shape[0] for e in ensembles.values()))
    allb = np.concatenate([e[:n_real].ravel() for e in ensembles.values()])
    clim = (float(np.nanmin(allb)), float(np.nanmax(allb)))
    base = clim[0] - 200
    bounds, sbounds = _block_bounds(surface, [allb], x, y, base, z_exaggeration)
    base = bounds[4]
    vis = radar_points(cond_bed, x, y) if cond_bed is not None else None
    hid = radar_points(check_bed, x, y) if check_bed is not None else None
    p = pv.Plotter(off_screen=True, window_size=list(size), shape=(1, len(names)), border=False)
    fs = max(10, int(size[1] / 70))

    def draw(k):
        for j, name in enumerate(names):
            p.subplot(0, j)
            _pv_block(p, surface, ensembles[name][k], x, y, name, clim=clim, z_exaggeration=z_exaggeration,
                      base=base, radar_visible=vis, radar_hidden=hid, show_bar=False, title_size=int(fs * 1.9))
            p.add_text(f"realization {k + 1} of {n_real}", position="upper_left", color="dimgray",
                       font_size=fs, name="counter")

    draw(0)
    for j in range(len(names)):
        p.subplot(0, j)
        _pv_axes(p, bounds, font_size=int(fs * 1.25), km_edges=True, zscale=z_exaggeration)
    p.link_views()
    p.subplot(0, 0)
    _pv_fit_camera(p, sbounds, azimuth, elevation, aspect=size[0] / len(names) / size[1],
                   orbit_degrees=orbit_degrees, fill=fill)
    over = _overlay_rgba(tuple(size), clim, bar_title, vis is not None or hid is not None, note)
    frame = lambda: _composite(p.screenshot(return_img=True), over)
    written = []
    still = path.with_name(path.stem + "_still.png")
    imageio.imwrite(str(still), frame()); written.append(still)
    n_frames = max(int(seconds * fps), n_real)
    step = orbit_degrees / n_frames
    writer = None
    try:
        import imageio_ffmpeg  # noqa: F401
        writer = imageio.get_writer(str(path), fps=fps, quality=8, macro_block_size=8)   # 1080 = 8 x 135
    except Exception as err:                    # no ffmpeg -> GIF only
        log(f"  MP4 skipped ({err}); writing the GIF only")
    gif_frames, shown = [], -1
    for f in range(n_frames):
        k = f * n_real // n_frames
        new_k = k != shown
        if new_k:
            draw(k); shown = k
        img = frame()
        if new_k:
            gif_frames.append(img[::2, ::2].copy())
        if writer is not None:
            writer.append_data(img)
        p.camera.azimuth += step
        p.renderer.ResetCameraClippingRange()
    p.close()
    if writer is not None:
        writer.close()
        written.append(path)
    gif = path.with_suffix(".gif")
    imageio.mimsave(gif, gif_frames, duration=max(seconds / n_real, 0.3), loop=0)
    written.append(gif)
    log(f"  3D video: {n_frames} frames, {n_real} realizations per method -> " + ", ".join(w.name for w in written))
    return written


def _ne(kind):
    """Natural Earth 50m physical feature. 50m is what is cached on the owner's Mac
    (~/.local/share/cartopy); cfeature.LAND/OCEAN default to 110m, which would need a download."""
    import cartopy.feature as cfeature
    return cfeature.NaturalEarthFeature("physical", kind, "50m")


_TEXT_BOX = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9)   # 3D_Figures map labels


def _map_axes(ax, ccrs):
    """The 3D_Figures.ipynb map look: grey land, aliceblue ocean, black coastlines, dashed DMS gridlines."""
    ax.add_feature(_ne("land"), facecolor="lightgrey", edgecolor="black", linewidth=0.6)
    ax.add_feature(_ne("ocean"), facecolor="aliceblue")
    ax.coastlines(resolution="50m", color="black", linewidth=0.8)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, color="gray",
                      linestyle="--", alpha=0.7)
    gl.top_labels = False
    gl.right_labels = False
    return gl


def context_map(box_m, path, label="Study area"):
    """Antarctica in South Polar Stereographic with a polar-stereographic box (xmin, xmax, ymin, ymax)."""
    import cartopy.crs as ccrs
    proj = ccrs.SouthPolarStereo(true_scale_latitude=-71)        # = EPSG:3031
    fig = plt.figure(figsize=(8, 8))
    ax = plt.axes(projection=proj)
    ax.set_extent([-180, 180, -90, -60], ccrs.PlateCarree())
    _map_axes(ax, ccrs)
    xmin, xmax, ymin, ymax = box_m
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, transform=proj,
                           ec="red", fc="none", lw=2, zorder=10))
    ax.text(xmax + 1e5, (ymin + ymax) / 2, label, transform=proj, color="darkred", fontweight="bold",
            bbox=_TEXT_BOX)
    _save(fig, path)


def study_area_map(index_df, boxes, path=None, region_limits=None, dpi=150, title=None):
    """Poster study-area map in the style of 3D_Figures.ipynb (SouthPolarStereo = EPSG:3031,
    coastlines, lat/lon gridlines, labelled boxes). Left: Antarctica with the study region.
    Right: zoom on the region with the training windows, the val box and the test box.

    index_df: data/patches/index.csv; boxes: {label: (box dict xmin/xmax/ymin/ymax, colour)};
    region_limits: (lat_min, lon_min, lon_max) of the region, drawn as a lat/lon outline.
    """
    import cartopy.crs as ccrs
    proj = ccrs.SouthPolarStereo(true_scale_latitude=-71)
    fig = plt.figure(figsize=(15, 7.5))
    ax0 = fig.add_subplot(1, 2, 1, projection=proj)
    ax0.set_extent([-180, 180, -90, -60], ccrs.PlateCarree())
    _map_axes(ax0, ccrs)
    xs = np.concatenate([index_df.x_min, index_df.x_max] + [[b["xmin"], b["xmax"]] for b, _ in boxes.values()])
    ys = np.concatenate([index_df.y_min, index_df.y_max] + [[b["ymin"], b["ymax"]] for b, _ in boxes.values()])
    pad = max(60e3, 0.12 * max(xs.max() - xs.min(), ys.max() - ys.min()))
    zoom = [xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad]
    if region_limits is not None:
        lat_min, lon_min, lon_max = region_limits
        lon = np.r_[np.linspace(lon_min, lon_max, 50), np.full(50, lon_max), np.linspace(lon_max, lon_min, 50),
                    np.full(50, lon_min)]
        lat = np.r_[np.full(50, lat_min), np.linspace(lat_min, -60, 50), np.full(50, -60),
                    np.linspace(-60, lat_min, 50)]
        ax0.plot(lon, lat, transform=ccrs.PlateCarree(), color="red", lw=2, zorder=10)
    else:
        ax0.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2], transform=proj,
                                ec="red", fc="none", lw=2.5, zorder=10))
    ax0.text(zoom[1] + 9e5, (zoom[2] + zoom[3]) / 2, "Study area\n(Antarctic Peninsula)", transform=proj,
             fontsize=11, fontweight="bold", color="darkred", bbox=_TEXT_BOX)
    ax0.set_title("Antarctica", fontsize=13)

    ax1 = fig.add_subplot(1, 2, 2, projection=proj)
    ax1.set_extent(zoom, crs=proj)
    _map_axes(ax1, ccrs)
    train = index_df[index_df.split == "train"]
    for _, r in train.iterrows():
        ax1.add_patch(Rectangle((r.x_min, r.y_min), r.x_max - r.x_min, r.y_max - r.y_min, transform=proj,
                                fc=SPLIT_COLORS["train"], ec="none", alpha=0.25, zorder=5))
    ax1.plot([], [], "s", color=SPLIT_COLORS["train"], alpha=0.4, ms=10, label=f"training windows ({len(train)})")
    for label, (b, color) in boxes.items():
        ax1.add_patch(Rectangle((b["xmin"], b["ymin"]), b["xmax"] - b["xmin"], b["ymax"] - b["ymin"],
                                transform=proj, ec=color, fc="none", lw=2.5, zorder=10))
        ax1.text(b["xmax"] + 0.02 * (zoom[1] - zoom[0]), (b["ymin"] + b["ymax"]) / 2, label, transform=proj,
                 fontsize=10, fontweight="bold", color=color, bbox=_TEXT_BOX, zorder=11, va="center")
    ax1.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax1.set_title("Training area and held-out boxes (EPSG:3031)", fontsize=13)
    fig.suptitle(title or "Study area", fontsize=16)
    fig.tight_layout()
    return _save(fig, path, dpi)


def sgs_chunk_map(region, patches, chunk_size, done, out, split="train"):
    """Map of an SGS run: which patches are done (filled, coloured by chunk),
    which chunk is next (red outline) and which are still waiting (grey).

    region  : the region Dataset (for the mask background) or None
    patches : dict with 'x', 'y' arrays of shape (N, size) -- from patches_<split>.npz
    done    : set of finished chunk numbers
    """
    from matplotlib.patches import Rectangle
    from matplotlib import colormaps
    N = len(patches["x"])
    n_chunks = int(np.ceil(N / chunk_size))
    todo = [k for k in range(n_chunks) if k not in done]
    nxt = todo[0] if todo else None
    cmap = colormaps["tab20"]

    fig, ax = plt.subplots(figsize=(8, 8))
    if region is not None:
        m = region["mask"].values.astype(float)
        if "in_region" in region:
            m = np.where(region["in_region"].values, m, np.nan)
        ax.pcolormesh(region.x / 1000, region.y / 1000, m, cmap=MASK_CMAP, vmin=-0.5, vmax=4.5,
                      shading="auto", zorder=0)
    half = (patches["x"][0, 1] - patches["x"][0, 0]) / 2
    for i in range(N):
        k = i // chunk_size
        x0, x1 = (patches["x"][i].min() - half) / 1000, (patches["x"][i].max() + half) / 1000
        y0, y1 = (patches["y"][i].min() - half) / 1000, (patches["y"][i].max() + half) / 1000
        if k in done:
            style = dict(facecolor=cmap(k % 20), edgecolor="none", alpha=0.45, zorder=2)
        elif k == nxt:
            style = dict(facecolor="none", edgecolor="red", lw=1.8, zorder=4)
        else:
            style = dict(facecolor="none", edgecolor="0.55", lw=0.5, zorder=1)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **style))
    title = f"SGS {split}: {len(done)}/{n_chunks} chunks done"
    title += f" | next = chunk {nxt + 1} (red)" if nxt is not None else " | finished"
    ax.set_title(title + "\nfilled = done (colour = chunk), grey = waiting", fontsize=10)
    ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)"); ax.set_aspect("equal")
    ax.autoscale_view()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def alignment_heatmaps(df, path=None, current=(0, 0)):
    """df from data_io.alignment_check. Lab 1's (0, 0) is boxed in black, the
    best shift per box gets a star, `current` (config radar_shift) is boxed in red."""
    boxes = list(dict.fromkeys(df.box))
    fig, axes = plt.subplots(1, len(boxes), figsize=(3.1 * len(boxes), 3.2), squeeze=False)
    for ax, b in zip(axes[0], boxes):
        g = df[df.box == b].pivot(index="dy", columns="dx", values="median_abs_m").sort_index(ascending=False)
        im = ax.imshow(g.values, cmap="viridis_r")
        for i, dy in enumerate(g.index):
            for j, dx in enumerate(g.columns):
                ax.text(j, i, f"{g.values[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="w" if g.values[i, j] > np.nanmean(g.values) else "k")
        def outline(dy, dx, c):
            i, j = list(g.index).index(dy), list(g.columns).index(dx)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=c, lw=2))
        outline(0, 0, "k")
        if tuple(current) != (0, 0):
            outline(*current, "tab:red")
        i, j = np.unravel_index(np.nanargmin(g.values), g.shape)
        ax.plot(j, i - 0.3, marker="*", c="gold", ms=9, mec="k")
        ax.set_xticks(range(len(g.columns)), g.columns); ax.set_yticks(range(len(g.index)), g.index)
        ax.set_xlabel("dx (px, + = east)"); ax.set_title(b, fontsize=9)
    axes[0, 0].set_ylabel("dy (px, + = north)")
    fig.suptitle("Median |radar bed - BedMachine bed| (m); black = Lab 1 (0,0), red = config, star = best",
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def lab1_radar_maps(maps, path=None):
    """maps from data_io.lab1_comparison."""
    x, y = maps["x"] / 1000, maps["y"] / 1000
    ext = [x[0] - .25, x[-1] + .25, y[-1] - .25, y[0] + .25]
    vals = np.concatenate([maps["lab1"][np.isfinite(maps["lab1"])], maps["project"][np.isfinite(maps["project"])]])
    vmin, vmax = np.percentile(vals, [2, 98])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, (k, t) in zip(axes, [("lab1", "Lab 1 radar_bed (meridian_glacier.nc)"),
                                 ("project", "project radar_bed (radar_shift, zeros dropped)")]):
        im = ax.imshow(maps[k], extent=ext, cmap="terrain", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(t, fontsize=10); ax.set_xlabel("Easting (km)")
    axes[0].set_ylabel("Northing (km)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="bed elevation (m)")
    return _save(fig, path)


def patch_gallery(patches, idx, path=None, title=""):
    """Rows = patches; columns = surface, visible data (cond_bed), hidden radar (check_bed)."""
    idx = list(idx)
    fig, axes = plt.subplots(len(idx), 3, figsize=(8, 2.5 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        bed = np.concatenate([patches["obs_bed"][i][np.isfinite(patches["obs_bed"][i])], [np.nan]])
        vmin, vmax = (np.nanpercentile(bed, [2, 98]) if np.isfinite(bed).any() else (None, None))
        for c, (k, t) in enumerate([("surface", "surface"), ("cond_bed", "visible data"),
                                    ("check_bed", "hidden radar (scoring only)")]):
            ax = axes[r, c]
            im = ax.imshow(patches[k][i], cmap="terrain", interpolation="nearest",
                           vmin=None if k == "surface" else vmin, vmax=None if k == "surface" else vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(t, fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.046)
        axes[r, 0].set_ylabel(f"patch {i}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def variogram_vs_lab(geo, lab, path=None, lab3=None):
    """Three panels: Lab 2/3-style fit (metres^2), the project's fit (normal scores),
    and both divided by their sill so the SHAPES (range, nugget) can be compared.
    lab3: optional {"range_m", "sill"} typed into Lab 3 by hand, drawn as a dashed line."""
    from skgstat import models
    fits = [("Lab 2/3 method", lab, "semivariance (m$^2$)", "tab:green"),
            ("Project (surface trend + NST)", geo.info, "semivariance (normal scores)", "tab:blue")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (name, info, ylab, c) in zip(axes[:2], fits):
        e, v = info["experimental"], info["variogram"]
        h = np.linspace(0, max(e["lags"]), 200)
        model = models.exponential(h, v["range_m"], v["sill"] - v["nugget"], v["nugget"])
        ax.scatter(np.array(e["lags"]) / 1000, e["gamma"], c="k", s=12, label="experimental")
        ax.plot(h / 1000, model, c=c, label=f"exponential, range {v['range_m'] / 1000:.1f} km")
        axes[2].plot(h / 1000, model / v["sill"], c=c, label=f"{name}: range {v['range_m'] / 1000:.1f} km")
        axes[2].scatter(np.array(e["lags"]) / 1000, np.array(e["gamma"]) / v["sill"], c=c, s=10)
        ax.set_title(f"{name}\n({info['n_points']:,} points)", fontsize=10)
        ax.set_xlabel("Lag (km)"); ax.set_ylabel(ylab); ax.legend(fontsize=8)
    if lab3:
        h = np.linspace(0, max(lab["experimental"]["lags"]), 200)
        axes[0].plot(h / 1000, models.exponential(h, lab3["range_m"], lab3["sill"], 0), "k--", lw=1,
                     label=f"Lab 3 notebook values, range {lab3['range_m'] / 1000:.1f} km")
        axes[0].legend(fontsize=8)
    axes[2].axhline(1, c="grey", lw=0.8, ls=":")
    axes[2].set_title("Shapes compared (each divided by its own sill)", fontsize=10)
    axes[2].set_xlabel("Lag (km)"); axes[2].set_ylabel("semivariance / sill"); axes[2].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def realizations_vs_radar(patches, sims, i, n_show=4, path=None, title="", method="SGS"):
    """One patch: surface, radar the model saw (cond_bed, red dots = hidden radar for
    val/test), n_show SGS realizations, ensemble mean and std. BedMachine is shown
    last as a visual reference only (it is never used to fit anything)."""
    vis, check = patches["cond_bed"][i], patches["check_bed"][i]
    ens = sims[i]
    vmin, vmax = np.nanpercentile(np.concatenate([ens.ravel(), vis[np.isfinite(vis)]]), [1, 99])
    panels = ([(patches["surface"][i], "ice surface", "Blues_r", None, None),
               (vis, f"radar seen by {method}", "terrain", vmin, vmax)]
              + [(ens[k], f"realization {k + 1}", "terrain", vmin, vmax) for k in range(min(n_show, len(ens)))]
              + [(ens.mean(0), f"mean of {len(ens)}", "terrain", vmin, vmax),
                 (ens.std(0), "std (m)", "magma", None, None),
                 (patches["bm_bed"][i], "BedMachine (ref. only)", "terrain", vmin, vmax)])
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.9))
    for ax, (img, t, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        if t.startswith("radar seen") and np.isfinite(check).any():
            cy, cx = np.nonzero(np.isfinite(check))
            ax.scatter(cx, cy, s=1.5, c="red")
            t += "\n(red: hidden radar)"
        ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        if cmap != "terrain" or t.startswith("BedMachine"):
            plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title or f"patch {i}: radar vs {method} realizations (bed elevation, m)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# M5: sampling-steps comparison and the timing comparison
# ---------------------------------------------------------------------------
# Fixed colour per METHOD (never per rank): validated categorical slots 1 and 2.
METHOD_COLORS = {"Diffusion": "#257de0", "SGS": "#f47230"}


def _method_color(name):
    return METHOD_COLORS["SGS"] if name.startswith("SGS") else METHOD_COLORS["Diffusion"]


def steps_comparison(df, sgs_row=None, path=None,
                     metrics_shown=(("rmse_mean", "RMSE of mean (m)", None), ("crps", "CRPS (m)", None),
                                    ("coverage", "5-95% coverage", 0.90), ("spread_skill", "spread / skill", 1.0))):
    """M5: quality vs sampling time. df: one row per steps setting with columns
    steps, sec_per_realization and the metrics; sgs_row: the SGS row (same metrics)
    drawn as a dashed reference line. One small panel per metric, shared x = time."""
    df = df.sort_values("sec_per_realization")
    fig, axes = plt.subplots(1, len(metrics_shown), figsize=(3.4 * len(metrics_shown), 3.2), squeeze=False)
    for ax, (col, label, target) in zip(axes[0], metrics_shown):
        ax.plot(df.sec_per_realization, df[col], "-o", color=METHOD_COLORS["Diffusion"], lw=2, ms=6,
                label="Diffusion")
        for _, r in df.iterrows():
            ax.annotate(f"{int(r.steps)}", (r.sec_per_realization, r[col]), textcoords="offset points",
                        xytext=(4, 5), fontsize=7, color="0.25")
        if sgs_row is not None:
            ax.axhline(sgs_row[col], ls="--", lw=1.5, color=METHOD_COLORS["SGS"], label="SGS")
        if target is not None:
            ax.axhline(target, ls=":", lw=1, color="0.5", label=f"ideal {target:g}")
        ax.set_xscale("log")
        ax.set_xlabel("seconds per realization (log)", fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Diffusion quality vs sampling time (labels = number of steps)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def timing_bars(df, path=None, title="", dpi=150):
    """M5: end-to-end time for the whole box, one bar per method (log scale),
    labelled with the time and, for diffusion, the speed-up vs gstatsim / fast SGS.
    Scaled rows (timed on a subset of patches) are hatched and marked '(scaled)'."""
    df = df.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(df) + 1.4))
    y = np.arange(len(df))[::-1]
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.barh(yi, r.total_seconds, height=0.6, color=_method_color(r.method),
                hatch="//" if r.scaled else None, edgecolor="white", linewidth=0.8)
        txt = _fmt_seconds(r.total_seconds)
        if r.method.startswith("Diffusion"):
            parts = [_fmt_speedup(r[f"speedup_vs_{e}"], e) for e in ("gstatsim", "fast")
                     if f"speedup_vs_{e}" in r and np.isfinite(r[f"speedup_vs_{e}"])]
            txt += ("  (" + ", ".join(parts) + ")") if parts else ""
        ax.text(r.total_seconds * 1.08, yi, txt, va="center", fontsize=8, color="0.2")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m} [{d}]{' (scaled)' if s else ''}"
                        for m, d, s in zip(df.method, df.device, df.scaled)], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(df.total_seconds.min() / 3, df.total_seconds.max() * 40)
    ax.set_xlabel("end-to-end time for the whole box (s, log scale)", fontsize=8)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    r0 = df.iloc[0]
    ax.set_title(title or f"{int(r0.n_patches_box)} patches x {int(r0.realizations_per_patch)} realizations "
                          f"each, same Mac (hatched = timed on a subset, scaled)", fontsize=9)
    fig.tight_layout()
    return _save(fig, path, dpi)


def _fmt_speedup(x, engine):
    """12.3 -> '12x faster than gstatsim'; 0.08 -> '12x slower than fast'."""
    if x >= 1:
        return f"{x:.0f}x faster than {engine}" if x >= 10 else f"{x:.1f}x faster than {engine}"
    return f"{1 / x:.0f}x slower than {engine}" if 1 / x >= 10 else f"{1 / x:.1f}x slower than {engine}"


def _fmt_seconds(s):
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.1f} s"


# ---------------------------------------------------------------------------
# M6 poster figures (all take the tables written by stage_evaluate / compare_region)
# ---------------------------------------------------------------------------
_REF_GREY = "#9a9a9a"
_LABELS = {"rmse_mean": "RMSE of mean (m)", "mae_mean": "MAE of mean (m)", "crps": "CRPS (m)",
           "coverage": "5-95% coverage", "spread_skill": "spread / skill", "roughness": "roughness ratio"}
_GAP_LABELS = {"coverage": "coverage gap |cov - 0.90|", "spread_skill": "spread/skill gap |s/s - 1|",
               "roughness": "roughness gap |r - 1|"}


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25, lw=0.5)


def _color(method):
    if method.startswith("BedMachine"):
        return _REF_GREY
    return _method_color(method)


def metrics_ci_bars(ci, paired=None, path=None, dpi=150,
                    metrics_shown=("rmse_mean", "crps", "coverage", "spread_skill")):
    """Bars = pooled metric, whiskers = 95% bootstrap CI over patches. SGS and Diffusion
    in colour, BedMachine (ref., contains the hidden radar) in grey. If `paired` is given,
    each panel carries the pre-registered close / not close verdict."""
    ideal = {"coverage": 0.90, "spread_skill": 1.0, "roughness": 1.0}
    verdict = dict(zip(paired.metric, paired.verdict)) if paired is not None and len(paired) else {}
    fig, axes = plt.subplots(1, len(metrics_shown), figsize=(3.3 * len(metrics_shown), 3.6), squeeze=False)
    for ax, m in zip(axes[0], metrics_shown):
        d = ci[(ci.metric == m) & np.isfinite(ci.value)]
        xs = np.arange(len(d))
        ax.bar(xs, d.value, color=[_color(n) for n in d.method], width=0.65)
        err = np.vstack([d.value - d.lo, d.hi - d.value])
        ax.errorbar(xs, d.value, yerr=np.clip(err, 0, None), fmt="none", ecolor="k", capsize=4, lw=1.2)
        if m in ideal:
            ax.axhline(ideal[m], ls="--", c="k", lw=1)
            ax.text(xs[-1] + 0.45, ideal[m], f"ideal {ideal[m]:g}", fontsize=7, va="bottom", ha="right")
        ax.set_xticks(xs)
        ax.set_xticklabels([n.replace(" (ref.)", "\n(ref.)") for n in d.method], fontsize=8)
        ax.set_title(_LABELS[m], fontsize=10)
        if m in verdict:
            v = verdict[m]
            ax.text(0.5, 1.13, v.upper(), transform=ax.transAxes, ha="center", fontsize=9, fontweight="bold",
                    color="#1a7f37" if v == "close" else "#b42318")
        _clean(ax)
    fig.suptitle("Scores on held-out radar (whiskers = 95% CI over patches; tag = pre-registered verdict)",
                 fontsize=10, y=1.06)
    fig.tight_layout()
    return _save(fig, path, dpi)


def closeness_plot(paired, margin=0.10, gap=0.05, path=None, dpi=150):
    """Forest plot of the pre-registered closeness test (D27). Top: relative paired
    difference (diffusion - SGS) / SGS for RMSE, MAE, CRPS with the +/-margin band.
    Bottom: gap difference for coverage and spread/skill with the +/-gap band.
    Dot = estimate, bar = 95% CI; left of 0 = diffusion better."""
    rel = paired[paired.kind == "relative"]
    gp = paired[(paired.kind == "gap") & (paired.verdict != "not pre-registered")]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 0.55 * (len(rel) + len(gp)) + 2.6),
                             gridspec_kw=dict(height_ratios=[max(len(rel), 1), max(len(gp), 1)]))
    for ax, d, band, scale, unit, labels in ((axes[0], rel, margin, 100, "%", _LABELS),
                                             (axes[1], gp, gap, 1, "", _GAP_LABELS)):
        y = np.arange(len(d))[::-1]
        ax.axvspan(-band * scale, band * scale, color="#2da44e", alpha=0.12, lw=0)
        ax.axvline(0, c="k", lw=1)
        ax.axvline(band * scale, c="#2da44e", lw=1, ls="--")
        for yi, (_, r) in zip(y, d.iterrows()):
            c = "#1a7f37" if r.verdict == "close" else "#b42318"
            ax.plot([r.lo * scale, r.hi * scale], [yi, yi], c=c, lw=3, solid_capstyle="round")
            ax.plot(r["diff"] * scale, yi, "o", c="white", mec=c, mew=2, ms=8, zorder=3)
            ax.text(1.02, yi, r.verdict, transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                    fontweight="bold", color=c)
        ax.set_yticks(y)
        ax.set_yticklabels([labels.get(m, m) for m in d.metric], fontsize=9)
        lim = max(band * scale * 2, np.nanmax(np.abs(np.r_[d.lo, d.hi])) * scale * 1.1 if len(d) else 1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.7, len(d) - 0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", alpha=0.25, lw=0.5)
    axes[0].set_xlabel(f"(diffusion - SGS) / SGS  (%)   |   close if the CI ends below +{margin * 100:.0f}%",
                       fontsize=8)
    axes[1].set_xlabel(f"diffusion's distance from ideal - SGS's   |   close if the CI ends at or below +{gap:g}",
                       fontsize=8)
    fig.suptitle("Is diffusion close to SGS? (pre-registered test; left of 0 = diffusion better)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)


def quality_vs_time(points, margin=0.10, path=None, dpi=150, title=None):
    """Headline poster figure: CRPS (lower = better) vs seconds per realization (log).

    points: DataFrame with columns label, kind ('sgs_gstatsim', 'sgs_fast', 'diffusion'),
    steps, sec_per_realization, crps, crps_lo, crps_hi, speedup_vs_gstatsim (diffusion rows),
    time_source. Diffusion settings are joined into a curve; the shaded band is the SGS
    CRPS +/- margin (the pre-registered closeness band)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    sgs = points[points.kind.str.startswith("sgs")]
    if len(sgs):
        c0 = float(sgs.crps.iloc[0])
        ax.axhspan(c0 * (1 - margin), c0 * (1 + margin), color=METHOD_COLORS["SGS"], alpha=0.12, lw=0,
                   label=f"SGS CRPS ±{margin * 100:.0f}%")
    dif = points[points.kind == "diffusion"].sort_values("sec_per_realization")
    est = points[points.kind == "diffusion_val"]
    if len(dif) and len(est):        # dotted link to settings whose quality comes from the val curve
        last = dif.iloc[-1]
        for _, r in est.iterrows():
            ax.plot([last.sec_per_realization, r.sec_per_realization], [last.crps, r.crps], ":",
                    c=METHOD_COLORS["Diffusion"], lw=1.2, zorder=2)
    if len(dif):
        ax.plot(dif.sec_per_realization, dif.crps, "-", c=METHOD_COLORS["Diffusion"], lw=1.5, zorder=2)
    marker = {"sgs_gstatsim": "s", "sgs_fast": "D", "diffusion": "o", "diffusion_val": "o"}
    for _, r in points.iterrows():
        c = METHOD_COLORS["SGS"] if r.kind.startswith("sgs") else METHOD_COLORS["Diffusion"]
        yerr = [[max(r.crps - r.crps_lo, 0)], [max(r.crps_hi - r.crps, 0)]] if np.isfinite(r.crps_lo) else None
        ax.errorbar(r.sec_per_realization, r.crps, yerr=yerr, fmt=marker[r.kind], c=c, ms=8, capsize=3,
                    mfc="white" if r.kind in ("sgs_gstatsim", "diffusion_val") else c, mew=2, zorder=3)
        if r.kind.startswith("diffusion"):
            txt = f"{int(r.steps)} steps"
            src = str(r.get("time_source", ""))
            if r.kind == "diffusion_val":
                txt += " (quality from val curve)"
            if src.startswith("estimated"):
                txt += " (time est.)"
            sp = r.get("speedup_vs_gstatsim", np.nan)
            if np.isfinite(sp):
                txt += "\n" + _fmt_speedup(sp, "gstatsim")
            k = int(np.searchsorted(np.sort(points[points.kind.str.startswith("diffusion")].sec_per_realization.values),
                                    r.sec_per_realization))
            ax.annotate(txt, (r.sec_per_realization, r.crps), textcoords="offset points",
                        xytext=(6, 6) if k % 2 == 0 else (6, -24), fontsize=7, color="0.2")   # alternate: no overlap
        else:
            ax.annotate(r.label, (r.sec_per_realization, r.crps), textcoords="offset points", xytext=(8, -34),
                        fontsize=8, color=c, fontweight="bold")
    ax.plot([], [], "s", c=METHOD_COLORS["SGS"], mfc="white", mew=2, label="SGS, gstatsim (Lab 3 tool)")
    ax.plot([], [], "D", c=METHOD_COLORS["SGS"], label="SGS, fast engine (same maths)")
    ax.plot([], [], "-o", c=METHOD_COLORS["Diffusion"], label="Diffusion (labels = sampling steps)")
    if len(est):
        ax.plot([], [], "o", c=METHOD_COLORS["Diffusion"], mfc="white", mew=2,
                label="Diffusion, timed only (quality from val curve)")
    ax.set_xscale("log")
    ax.set_xlabel("seconds per realization, end to end (log scale)  ←  faster", fontsize=9)
    ax.set_ylabel("CRPS at held-out radar (m)  ↓ better", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="best")
    _clean(ax)
    ax.set_title(title or "Quality vs computation time (CRPS whiskers = 95% CI over patches)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)


def error_by_distance(bd, path=None, dpi=150, metrics_shown=("rmse_mean", "crps", "coverage")):
    """Metrics vs distance from the hidden point to the nearest visible data in its
    patch (bins 0-4, 4-8, 8-16 km), CI whiskers, number of points under each bin.
    The '>16 km' bin (few points) is left out."""
    d = bd[~bd.bin.str.startswith(">")]
    bins = list(dict.fromkeys(d.bin))
    methods = list(dict.fromkeys(d.method))
    fig, axes = plt.subplots(1, len(metrics_shown), figsize=(3.6 * len(metrics_shown), 3.5), squeeze=False)
    w = 0.8 / len(methods)
    for ax, m in zip(axes[0], metrics_shown):
        for k, meth in enumerate(methods):
            g = d[d.method == meth].set_index("bin").reindex(bins)
            if not np.isfinite(g[m]).any():
                continue
            xs = np.arange(len(bins)) + (k - (len(methods) - 1) / 2) * w
            err = np.clip(np.vstack([g[m] - g[f"{m}_lo"], g[f"{m}_hi"] - g[m]]), 0, None)
            ax.errorbar(xs, g[m], yerr=err, fmt="o-", c=_color(meth), capsize=3, ms=5, lw=1.5, label=meth)
        if m == "coverage":
            ax.axhline(0.90, ls="--", c="k", lw=1)
        n = d.groupby("bin", sort=False).n_points.first().reindex(bins)
        ax.set_xticks(np.arange(len(bins)))
        ax.set_xticklabels([f"{b}\n(n={int(v)})" for b, v in zip(bins, n)], fontsize=8)
        ax.set_title(_LABELS[m], fontsize=10)
        _clean(ax)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Error vs distance to the nearest visible data (whiskers = 95% CI over patches)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)


def region_mosaic(panels, extent_km, path=None, dpi=150, title="", note=None):
    """Side-by-side region maps (compare_region.py). panels: list of rows, each a list of
    (title, 2-D array with NaN outside patches, kind) with kind 'bed', 'std' or 'radar'.
    extent_km = (xmin, xmax, ymin, ymax) for imshow. All 'bed' panels share one colour scale."""
    beds = np.concatenate([a[np.isfinite(a)] for row in panels for _, a, k in row if k in ("bed", "radar")])
    vmin, vmax = np.percentile(beds, [1, 99])
    stds = [a[np.isfinite(a)] for row in panels for _, a, k in row if k == "std"]
    smax = np.percentile(np.concatenate(stds), 99) if stds else None
    nr, nc = len(panels), max(len(r) for r in panels)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.6 * nr + 0.8), squeeze=False)
    for i, row in enumerate(panels):
        for j in range(nc):
            ax = axes[i, j]
            if j >= len(row):
                ax.axis("off"); continue
            t, a, kind = row[j]
            if kind == "std":
                im = ax.imshow(a, cmap="magma", vmin=0, vmax=smax, extent=extent_km)
            elif kind == "radar":
                ax.set_facecolor("0.93")
                im = ax.imshow(a, cmap="terrain", vmin=vmin, vmax=vmax, extent=extent_km, interpolation="nearest")
            else:
                im = ax.imshow(a, cmap="terrain", vmin=vmin, vmax=vmax, extent=extent_km)
            plt.colorbar(im, ax=ax, fraction=0.046, label="m")
            ax.set_title(t, fontsize=9)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("Northing (km)", fontsize=8)
            if i == nr - 1:
                ax.set_xlabel("Easting (km)", fontsize=8)
    fig.suptitle(title, fontsize=11)
    if note:
        fig.text(0.5, 0.005, note, ha="center", fontsize=8, style="italic", color="0.3")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _save(fig, path, dpi)


def improvement_vs_terrain(df, stats, path=None, dpi=150, holds=None,
                           xcols=(("surf_bed_corr", "within-patch correlation: surface vs visible radar bed"),
                                  ("ice_thickness_m", "mean ice thickness (m, BedMachine)"))):
    """Per-patch CRPS improvement of diffusion over SGS, (SGS - Diff) / SGS, against
    terrain descriptors, val and test patches coloured by split (D29, exploratory).
    df: columns split, improvement, n_points and the xcols; stats: {xcol: {"pooled": .., "val": .., "test": ..}}
    with rho/lo/hi/n (metrics.spearman_ci). Dashed line = least-squares trend of all
    patches. holds: optional {xcol: bool} (metrics.terrain_holds_up) shown as panel titles. The y-axis is clipped at the 2nd percentile; clipped points sit on the edge."""
    ylo = min(-0.5, float(np.nanpercentile(df.improvement, 2)))
    fig, axes = plt.subplots(1, len(xcols), figsize=(5.6 * len(xcols), 4.4), squeeze=False)
    for ax, (col, label) in zip(axes[0], xcols):
        for split in ("val", "test"):
            g = df[df.split == split]
            y = g.improvement.clip(lower=ylo)
            ax.scatter(g[col], y, s=10 + 0.4 * g.n_points.clip(upper=150), c=SPLIT_COLORS[split], alpha=0.55,
                       edgecolors="none", label=f"{split} ({len(g)} patches)")
        ok = np.isfinite(df[col]) & np.isfinite(df.improvement)
        if ok.sum() > 2:
            b, a = np.polyfit(df[col][ok], df.improvement[ok], 1)
            xs = np.linspace(df[col][ok].min(), df[col][ok].max(), 50)
            ax.plot(xs, a + b * xs, "k--", lw=1.4, label="trend (least squares, all)")
        ax.axhline(0, c="grey", lw=0.8)
        ax.set_ylim(ylo - 0.03, 1.0)
        ax.set_xlabel(label, fontsize=9)
        st = stats[col]
        txt = "\n".join(f"{k}: \u03c1 = {v['rho']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]  n={v['n']}"
                        for k, v in st.items())
        ax.text(0.02, 0.98, "Spearman (95% bootstrap CI)\n" + txt, transform=ax.transAxes, va="top", fontsize=7.5,
                family="monospace", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9))
        if holds is not None and col in holds:
            ax.set_title("holds up (D29 rule)" if holds[col] else "does NOT hold up (D29 rule)", fontsize=9,
                         color="darkgreen" if holds[col] else "darkred")
        _clean(ax)
    axes[0][0].set_ylabel("CRPS improvement of diffusion over SGS\n(SGS - Diffusion) / SGS   (>0 = diffusion better)",
                          fontsize=9)
    axes[0][-1].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Where does diffusion beat SGS? Per-patch CRPS gain vs terrain (exploratory, val + test patches)",
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)


# ---------------------------------------------------------------------------
# Poster final set (results/figures/poster_final/): larger fonts, plain language
# ---------------------------------------------------------------------------
POSTER_RC = {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 14,
             "ytick.labelsize": 14, "legend.fontsize": 13}
VIS_DOT = dict(s=22, c="white", edgecolors="black", linewidths=0.6, zorder=3)
HID_DOT = dict(s=22, c="red", edgecolors="black", linewidths=0.6, zorder=3)


def _dot_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], ls="none", marker="o", ms=9, mfc="white", mec="black", label="radar the methods saw"),
            Line2D([], [], ls="none", marker="o", ms=9, mfc="red", mec="black",
                   label="hidden radar (used only for scoring)")]


def patch_panels_2d(data, i, ensembles, path=None, dpi=300, title=None, realizations=(0, 1)):
    """Main explanatory poster figure (top-down). One row per method (ensembles =
    {"SGS": (N, R, H, W), "Diffusion": ...}); columns: radar points | realization 1 |
    realization 2 | ensemble mean | ensemble std. Bed panels share one colour scale and
    colourbar, std panels another. Radar panel: ice surface in grey, white dots = radar
    both methods saw, red = hidden radar used only for scoring. Axes in km from the
    patch's south-west corner."""
    names = list(ensembles)
    x, y = np.asarray(data["x"][i], float), np.asarray(data["y"][i], float)
    ext = (0, (x.max() - x.min() + 500) / 1000, 0, (y.max() - y.min() + 500) / 1000)   # pixel edges
    rows_y = (y.max() - y) / 1000 if y[0] > y[-1] else (y - y.min()) / 1000
    xs = (x - x.min()) / 1000 + 0.25
    ys = ext[3] - ((y[0] - y) / 1000 + 0.25) if y[0] > y[-1] else (y - y.min()) / 1000 + 0.25
    del rows_y
    beds = [ensembles[n][i] for n in names]
    show = np.concatenate([np.r_[b[list(realizations)].ravel(), b.mean(0).ravel()] for b in beds])
    vmin, vmax = np.nanpercentile(show, [1, 99])
    smax = float(np.nanpercentile(np.concatenate([b.std(0).ravel() for b in beds]), 99))
    cols = ["radar points"] + [f"realization {k + 1}" for k in realizations] + ["ensemble mean", "ensemble std"]
    with plt.rc_context(POSTER_RC):
        nr, nc = len(names), len(cols)
        fig = plt.figure(figsize=(3.6 * nc + 1.2, 3.75 * nr + 1.9))
        gs = fig.add_gridspec(nr + 1, nc, height_ratios=[1] * nr + [0.075], wspace=0.08, hspace=0.14,
                              left=0.08, right=0.99, top=0.9 if title else 0.94, bottom=0.12)
        axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(nc)] for r in range(nr)])
        for r, (name, ens) in enumerate(zip(names, beds)):
            for c, col in enumerate(cols):
                ax = axes[r, c]
                if col == "radar points":
                    ax.imshow(data["surface"][i], cmap="Greys", extent=ext, alpha=0.55)
                    for key, kw in (("cond_bed", VIS_DOT), ("check_bed", HID_DOT)):
                        rr, cc = np.nonzero(np.isfinite(data[key][i]))
                        ax.scatter(xs[cc], ys[rr], **kw)
                    ax.set_facecolor("0.85")
                elif col == "ensemble std":
                    im_s = ax.imshow(ens.std(0), cmap="magma", vmin=0, vmax=smax, extent=ext)
                else:
                    img = ens.mean(0) if col == "ensemble mean" else ens[int(col.split()[-1]) - 1]
                    im_b = ax.imshow(img, cmap="terrain", vmin=vmin, vmax=vmax, extent=ext)
                ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
                ax.set_xticks([0, 8, 16]); ax.set_yticks([0, 8, 16])
                if r < nr - 1:
                    ax.set_xticklabels([])
                if c > 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel("km", labelpad=2)
                if r == 0:
                    ax.set_title(col)
            axes[r, 0].text(-0.36, 0.5, name, transform=axes[r, 0].transAxes, rotation=90, ha="center",
                            va="center", fontsize=21, fontweight="bold", color=METHOD_COLORS.get(name, "black"))
        cb = fig.colorbar(im_b, cax=fig.add_subplot(gs[nr, 1:4]), orientation="horizontal")
        cb.set_label("bed elevation (m), same scale in every panel")
        cs = fig.colorbar(im_s, cax=fig.add_subplot(gs[nr, 4]), orientation="horizontal")
        cs.set_label("spread between\nrealizations (m)")
        cs.locator = matplotlib.ticker.MaxNLocator(3); cs.update_ticks()
        lax = fig.add_subplot(gs[nr, 0]); lax.axis("off")
        lax.legend(handles=_dot_handles(), loc="upper left", bbox_to_anchor=(-0.25, 1.4), frameon=False,
                   fontsize=13.5, handletextpad=0.3)
        if title:
            fig.suptitle(title, fontsize=19, y=0.985)
    return _save(fig, path, dpi)


def method_diagram(path=None, dpi=300):
    """Poster method diagram: BedMachine surface + Bedmap3 radar -> patches -> SGS
    realizations (baseline + training targets) -> conditional diffusion -> both scored
    on hidden radar in test box B."""
    from matplotlib.patches import FancyBboxPatch
    data_c, sgs_c, dif_c, score_c = "#e8eef4", "#fde3d2", "#d6e7fb", "#dff3e4"
    with plt.rc_context(POSTER_RC):
        fig, ax = plt.subplots(figsize=(19.45, 6.6))
        ax.set_xlim(0, 19.45); ax.set_ylim(0, 6.6); ax.axis("off")

        def box(x0, y0, w, h, head, body, fc, ec="0.35"):
            ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                        fc=fc, ec=ec, lw=2))
            ax.text(x0 + w / 2, y0 + h - 0.32, head, ha="center", va="top", fontsize=17, fontweight="bold")
            ax.text(x0 + w / 2, y0 + h - 0.85, body, ha="center", va="top", fontsize=13.5, linespacing=1.35,
                    color="0.15")
            return (x0, y0, w, h)

        def arrow(p0, p1, text=None, rad=0.0, dy=0.18, ls="-", color="0.25", ha="center"):
            ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", lw=2.2, color=color, ls=ls,
                                                    mutation_scale=22, shrinkA=2, shrinkB=2,
                                                    connectionstyle=f"arc3,rad={rad}"))
            if text:
                ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, text, ha=ha, va="bottom",
                        fontsize=12.5, color=color, style="italic")

        bm = box(0.2, 3.9, 3.3, 2.3, "BedMachine v3", "ice-surface elevation\n500 m grid", data_c)
        rd = box(0.2, 0.5, 3.3, 2.3, "Bedmap3 radar", "ice thickness along\nflight lines → radar bed", data_c)
        pa = box(4.5, 1.7, 3.5, 3.3, "Patches", "16 × 16 km windows\ntraining: all radar\ntest box B: half the\nradar hidden", data_c)
        sg = box(8.9, 2.0, 2.8, 2.7, "SGS", "geostatistical\nsimulation\n(Lab 3 method)", sgs_c, "#f47230")
        df = box(13.2, 3.75, 3.0, 2.65, "Conditional\ndiffusion", "\nU-Net, sees surface\n+ visible radar\n50 realizations\nper test patch",
                 dif_c, "#257de0")
        bl = box(13.2, 0.25, 3.0, 2.45, "SGS baseline", "50 realizations\nper test patch", sgs_c, "#f47230")
        sc = box(16.9, 1.7, 2.4, 3.3, "Scored", "on hidden radar\nin test box B\n\nerror, calibration\n+ computer time",
                 score_c, "#2da44e")
        arrow((3.5, 5.05), (4.5, 4.2))
        arrow((3.5, 1.65), (4.5, 2.5))
        arrow((8.0, 3.35), (8.9, 3.35))
        arrow((11.7, 4.0), (13.2, 5.0), "training targets\n(train patches)", dy=0.38)
        arrow((11.7, 2.7), (13.2, 1.6), "baseline\n(test patches)", dy=-1.0)
        arrow((6.25, 5.0), (13.2, 5.75), "conditioning: surface + visible radar", rad=-0.18, dy=0.62, ls="--")
        arrow((16.2, 5.0), (16.9, 4.4))
        arrow((16.2, 1.5), (16.9, 2.3))
        del bm, rd, pa, sg, df, bl, sc
    return _save(fig, path, dpi)


def quality_vs_time_poster(points, margin=0.10, path=None, dpi=300, chosen_steps=None, title=None):
    """Poster version of quality_vs_time: larger fonts, plain-language axes, the SGS
    +/-margin band labelled "within 10% of SGS", only the chosen setting carries its
    speed-up. Same input table (pipeline.quality_time_table)."""
    sgs = points[points.kind.str.startswith("sgs")]
    dif = points[points.kind == "diffusion"].sort_values("sec_per_realization")
    est = points[points.kind == "diffusion_val"]
    with plt.rc_context(POSTER_RC):
        fig, ax = plt.subplots(figsize=(10, 6.4))
        if len(sgs):
            c0 = float(sgs.crps.iloc[0])
            ax.axhspan(c0 * (1 - margin), c0 * (1 + margin), color=METHOD_COLORS["SGS"], alpha=0.14, lw=0)
            ax.axhline(c0, color=METHOD_COLORS["SGS"], lw=1, ls=":")
        if len(dif):
            ax.plot(dif.sec_per_realization, dif.crps, "-", c=METHOD_COLORS["Diffusion"], lw=2.5, zorder=2)
        if len(dif) and len(est):
            last = dif.iloc[-1]
            for _, r in est.iterrows():
                ax.plot([last.sec_per_realization, r.sec_per_realization], [last.crps, r.crps], ":",
                        c=METHOD_COLORS["Diffusion"], lw=1.8, zorder=2)
        marker = {"sgs_gstatsim": "s", "sgs_fast": "D", "diffusion": "o", "diffusion_val": "o"}
        names = {"sgs_gstatsim": "SGS, gstatsim\n(Lab 3 tool)", "sgs_fast": "SGS, fast\nengine"}
        for _, r in points.iterrows():
            is_sgs = r.kind.startswith("sgs")
            c = METHOD_COLORS["SGS"] if is_sgs else METHOD_COLORS["Diffusion"]
            yerr = [[max(r.crps - r.crps_lo, 0)], [max(r.crps_hi - r.crps, 0)]] if np.isfinite(r.crps_lo) else None
            chosen = chosen_steps is not None and r.kind == "diffusion" and int(r.steps) == int(chosen_steps)
            ax.errorbar(r.sec_per_realization, r.crps, yerr=yerr, fmt=marker[r.kind], c=c, ms=15 if chosen else 11,
                        capsize=4, mfc="white" if r.kind in ("sgs_gstatsim", "diffusion_val") else c, mew=2.5,
                        elinewidth=1.8, zorder=4 if chosen else 3)
            if is_sgs:
                ax.annotate(names[r.kind], (r.sec_per_realization, r.crps), textcoords="offset points",
                            xytext=(12, -14), ha="left", va="top", fontsize=14, color=c, fontweight="bold")
            else:
                txt = f"{int(r.steps)} steps" + (" (quality est.)" if r.kind == "diffusion_val" else "")
                sp = r.get("speedup_vs_gstatsim", np.nan)
                if chosen and np.isfinite(sp):
                    txt += f"\n{sp:.1f}× faster than gstatsim"
                up = r.kind == "diffusion_val" or int(r.steps) in (20, 100)
                ax.annotate(txt, (r.sec_per_realization, r.crps), textcoords="offset points",
                            xytext=(10, 12) if up else (10, -30), fontsize=13.5 if chosen else 12.5,
                            fontweight="bold" if chosen else "normal", color="0.1" if chosen else "0.3")
        if len(sgs):
            x_lo = float(points.sec_per_realization.min()) * 1.3      # just right of the leftmost marker
            ax.text(x_lo, c0 * (1 + margin) - 1.5, f"within {margin * 100:.0f}%\nof SGS", va="top", ha="left",
                    fontsize=14, color="#b4541c", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(points.sec_per_realization.min() * 0.6, points.sec_per_realization.max() * 2.2)
        ax.set_xlabel("computer time per bed map (seconds, log scale)\n← faster")
        ax.set_ylabel("error at hidden radar (CRPS, m)\n↓ better")
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], c=METHOD_COLORS["Diffusion"], marker="o", lw=2.5, ms=10,
                                  label="diffusion (number of sampling steps)"),
                           Line2D([], [], c=METHOD_COLORS["SGS"], marker="s", ls="none", ms=10, mfc="white", mew=2.5,
                                  label="SGS (same quality for both engines)")],
                  loc="upper right", frameon=False)
        _clean(ax)
        ax.set_title(title or "Quality vs computer time", loc="left", fontweight="bold")
        fig.tight_layout()
    return _save(fig, path, dpi)


_PLAIN = {"rmse_mean": "typical error (RMSE)", "mae_mean": "average error (MAE)",
          "crps": "ensemble error (CRPS)", "coverage": "hidden radar inside\nthe 90% range",
          "spread_skill": "spread matches\nthe error"}


def closeness_poster(paired, margin=0.10, gap=0.05, path=None, dpi=300, title=None):
    """Poster version of closeness_plot (D27): plain-language metric names, larger
    fonts, the bands labelled "within 10% of SGS" / "within 0.05 of SGS"."""
    rel = paired[paired.kind == "relative"]
    gp = paired[(paired.kind == "gap") & (paired.verdict != "not pre-registered")]
    with plt.rc_context(POSTER_RC):
        fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2),
                                 gridspec_kw=dict(height_ratios=[max(len(rel), 1), max(len(gp), 1)], hspace=0.75))
        specs = ((axes[0], rel, margin, 100, f"within {margin * 100:.0f}% of SGS",
                  "diffusion error compared with SGS (%)", "Error"),
                 (axes[1], gp, gap, 1, f"within {gap:g} of SGS",
                  "diffusion's distance from the ideal, minus SGS's", "Uncertainty calibration"))
        for ax, d, band, scale, band_txt, xlabel, head in specs:
            y = np.arange(len(d))[::-1]
            ax.axvspan(-band * scale, band * scale, color="#2da44e", alpha=0.13, lw=0)
            ax.axvline(0, c="k", lw=1.2)
            ax.axvline(band * scale, c="#2da44e", lw=1.5, ls="--")
            for yi, (_, r) in zip(y, d.iterrows()):
                c = "#1a7f37" if r.verdict == "close" else "#b42318"
                ax.plot([r.lo * scale, r.hi * scale], [yi, yi], c=c, lw=5, solid_capstyle="round")
                ax.plot(r["diff"] * scale, yi, "o", c="white", mec=c, mew=3, ms=13, zorder=3)
                ax.text(1.02, yi, r.verdict, transform=ax.get_yaxis_transform(), va="center", fontsize=16,
                        fontweight="bold", color=c)
            ax.set_yticks(y)
            ax.set_yticklabels([_PLAIN.get(m, m) for m in d.metric])
            lim = max(band * scale * 2, np.nanmax(np.abs(np.r_[d.lo, d.hi])) * scale * 1.15 if len(d) else 1)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-0.7, len(d) - 0.3)
            ax.text(band * scale, len(d) - 0.3, band_txt + " ", ha="right", va="bottom", fontsize=13.5,
                    color="#1a7f37", fontweight="bold")
            ax.text(-lim, -0.7 - 0.55 * max(len(d), 1) ** 0.3, "← diffusion better", ha="left", va="top",
                    fontsize=12.5, color="0.35", transform=ax.transData)
            ax.text(lim, -0.7 - 0.55 * max(len(d), 1) ** 0.3, "SGS better →", ha="right", va="top", fontsize=12.5,
                    color="0.35", transform=ax.transData)
            ax.set_xlabel(xlabel, labelpad=26)
            ax.set_title(head, loc="left", fontweight="bold")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="x", alpha=0.25, lw=0.5)
        if title:
            fig.suptitle(title, fontsize=18, fontweight="bold", x=0.02, ha="left")
    return _save(fig, path, dpi)


# ---------------------------------------------------------------------------
# Poster final set, round 2 (08-12): profile, predicted vs measured, variogram,
# SGS training data, diffusion denoising strip
# ---------------------------------------------------------------------------
def _patch_extent_km(x, y):
    return (0, (x.max() - x.min() + 500) / 1000, 0, (y.max() - y.min() + 500) / 1000)


def _px_to_km(x, y, rows, cols):
    """Pixel (row, col) -> km from the patch's south-west corner (row 0 = north)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xs = (x[cols] - x.min()) / 1000 + 0.25
    ys = (y[rows] - y.min()) / 1000 + 0.25
    return xs, ys


def profile_poster(data, i, ensembles, line, path=None, dpi=300, interval=(5, 95), title=None):
    """08_profile_test: the bed along a straight radar line (metrics.hidden_radar_transect)
    that runs from radar the methods saw into the hidden half. Black line = hidden radar
    (measured bed neither method saw); white dots = radar the methods saw; shaded bands =
    each method's 5-95% range over its realizations, solid lines = ensemble means.
    Distance runs from the visible end. Inset map shows where the line is."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from . import metrics as _m
    x, y = np.asarray(data["x"][i], float), np.asarray(data["y"][i], float)
    px_km = abs(x[1] - x[0]) / 1000
    rows, cols, tp = _m.transect_pixels(line, data["surface"][i].shape)
    flip = abs(line["h0"] - line["t0"]) < abs(line["t1"] - line["h1"])   # hidden run at the t0 end -> flip
    ref = line["t1"] if flip else line["t0"]

    def dist(t):
        return np.abs(np.asarray(t) - ref) * px_km

    th, vh = _m.transect_radar(line, data["check_bed"][i])
    tv, vv = _m.transect_radar(line, data["cond_bed"][i])
    with plt.rc_context(POSTER_RC):
        fig = plt.figure(figsize=(15, 6.6))
        gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1], wspace=0.12, left=0.07, right=0.98, top=0.86, bottom=0.14)
        ax, axm = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        d = dist(tp)
        o = np.argsort(d)
        hd0, hd1 = sorted(dist([line["h0"], line["h1"]]))
        ax.axvspan(hd0, hd1, color="0.9", lw=0, zorder=0)
        for name, ens in ensembles.items():
            v = ens[i][:, rows, cols]
            lo, hi = np.percentile(v, interval, axis=0)
            c = METHOD_COLORS.get(name, "0.4")
            ax.fill_between(d[o], lo[o], hi[o], color=c, alpha=0.22, lw=0, zorder=1)
            ax.plot(d[o], v.mean(0)[o], c=c, lw=2.6, zorder=2)
        if len(th):                                           # break the line at gaps
            dh = dist(th); oo = np.argsort(dh); dh, vhs = dh[oo], vh[oo]
            gap = np.r_[False, np.diff(dh) > 1.6 * px_km]
            dh = np.insert(dh, np.nonzero(gap)[0], np.nan); vhs = np.insert(vhs, np.nonzero(gap)[0], np.nan)
            ax.plot(dh, vhs, c="k", lw=3, zorder=4)
        if len(tv):
            ax.scatter(dist(tv), vv, s=55, c="white", edgecolors="black", linewidths=1.2, zorder=5)
        ax.text((hd0 + hd1) / 2, 0.97, "hidden half of the patch", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=14, color="0.35", fontweight="bold")
        ax.set_xlim(0, d.max()); ax.set_xlabel("distance along the radar line (km)")
        ax.set_ylabel("bed elevation (m)")
        lo_pct, hi_pct = interval
        ax.legend(handles=[Line2D([], [], c="k", lw=3, label="measured bed, not seen by either method"),
                           Line2D([], [], ls="none", marker="o", ms=9, mfc="white", mec="black", mew=1.2,
                                  label="measured bed the methods saw")]
                  + [Line2D([], [], c=METHOD_COLORS.get(n, "0.4"), lw=2.6, label=f"{n}: average of all realizations")
                     for n in ensembles]
                  + [Patch(fc=METHOD_COLORS.get(n, "0.4"), alpha=0.3, label=f"{n}: {lo_pct}-{hi_pct}% range")
                     for n in ensembles],
                  loc="lower left", frameon=True, framealpha=0.9, fontsize=12.5, ncol=2)
        _clean(ax)
        ext = _patch_extent_km(x, y)
        axm.imshow(data["surface"][i], cmap="Greys", extent=ext, alpha=0.55)
        for key, kw in (("cond_bed", VIS_DOT), ("check_bed", HID_DOT)):
            rr, cc = np.nonzero(np.isfinite(data[key][i]))
            xs, ys = _px_to_km(x, y, rr, cc)
            axm.scatter(xs, ys, **{**kw, "s": 12})
        xs, ys = _px_to_km(x, y, rows[o], cols[o])
        axm.plot(xs, ys, c="#ffd400", lw=4, alpha=0.9, zorder=4)
        axm.annotate("0 km", (xs[0], ys[0]), xytext=(6, 6), textcoords="offset points", fontsize=12,
                     fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        axm.set_xlim(ext[:2]); axm.set_ylim(ext[2:]); axm.set_facecolor("0.85")
        axm.set_xticks([0, 8, 16]); axm.set_yticks([0, 8, 16]); axm.set_xlabel("km"); axm.set_ylabel("km", labelpad=0)
        axm.set_title("where the line is (yellow)", fontsize=14)
        if title:
            fig.suptitle(title, fontsize=19, fontweight="bold", x=0.02, ha="left", y=0.97)
    return _save(fig, path, dpi)


def pred_vs_obs_poster(data, ensembles, path=None, dpi=300, title=None):
    """09_pred_vs_obs_test: ensemble mean vs hidden radar at every hidden point of the
    split, one panel per method, 1:1 line, RMSE (pooled over all points) in each panel.
    Returns the figure path (or figure) and {method: rmse}."""
    ok = np.isfinite(data["check_bed"])
    obs = data["check_bed"][ok]
    rmse = {}
    with plt.rc_context(POSTER_RC):
        fig, axes = plt.subplots(1, len(ensembles), figsize=(6.4 * len(ensembles), 6.6), sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        means = {n: e.mean(1)[ok] for n, e in ensembles.items()}
        lo, hi = np.nanpercentile(np.r_[obs, *means.values()], [0.2, 99.8])
        pad = 0.04 * (hi - lo); lo, hi = lo - pad, hi + pad
        for ax, (name, pred) in zip(axes, means.items()):
            c = METHOD_COLORS.get(name, "0.4")
            r = float(np.sqrt(np.mean((pred - obs) ** 2))); rmse[name] = r
            ax.scatter(obs, pred, s=5, c=c, alpha=0.25, lw=0, rasterized=True)
            ax.plot([lo, hi], [lo, hi], c="k", lw=1.5, ls="--")
            ax.text(0.04, 0.96, f"{name}\nRMSE = {r:.0f} m", transform=ax.transAxes, va="top", fontsize=17,
                    fontweight="bold", color=c)
            ax.text(0.96, 0.04, "1:1 line", transform=ax.transAxes, ha="right", fontsize=13, color="0.3")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            ax.set_xlabel("measured bed, hidden radar (m)")
            ax.grid(alpha=0.25, lw=0.5)
        axes[0].set_ylabel("predicted bed, average of\nall realizations (m)")
        fig.text(0.5, -0.02, f"{ok.sum():,} hidden radar points in {len(data['check_bed'])} test patches",
                 ha="center", fontsize=13, color="0.35")
        if title:
            fig.suptitle(title, fontsize=19, fontweight="bold", x=0.02, ha="left")
        fig.tight_layout()
    return _save(fig, path, dpi), rmse


def variogram_poster(curves, bins, path=None, dpi=300, title=None, interval=(5, 95)):
    """10_variogram_test: semivariogram at the hidden radar points. curves = {"hidden radar":
    (n_bins,), method: (n_realizations, n_bins)}; methods are drawn as the mean over
    realizations with a shaded 5-95% band across realizations."""
    mid = (bins[:-1] + bins[1:]) / 2 / 1000
    with plt.rc_context(POSTER_RC):
        fig, ax = plt.subplots(figsize=(10, 6.4))
        for name, g in curves.items():
            g = np.asarray(g, float) / 1e3
            if g.ndim == 1:
                ax.plot(mid, g, c="k", lw=3.2, marker="o", ms=9, label="hidden radar (measured)", zorder=4)
            else:
                c = METHOD_COLORS.get(name, "0.4")
                lo, hi = np.nanpercentile(g, interval, axis=0)
                ax.fill_between(mid, lo, hi, color=c, alpha=0.2, lw=0)
                ax.plot(mid, np.nanmean(g, 0), c=c, lw=2.6, marker="o", ms=7,
                        label=f"{name} (average of {len(g)} realizations,\nband = {interval[0]}-{interval[1]}% range)")
        ax.set_xlim(0, bins[-1] / 1000); ax.set_ylim(bottom=0)
        ax.set_xlabel("distance (km)")
        ax.set_ylabel("how much the bed varies at that distance\n(semivariance, thousand m²)")
        ax.legend(loc="upper left", frameon=False)
        _clean(ax)
        ax.set_title(title or "Does the bed vary like the real bed?", loc="left", fontweight="bold")
        fig.tight_layout()
    return _save(fig, path, dpi)


def sgs_training_poster(data, sims, j, path=None, dpi=300, n_show=4, title=None, note=None):
    """11_sgs_training_data: one training patch: the ice surface with all its radar (what
    the model is given) and n_show SGS realizations (what it learns to produce), bed
    panels on one colour scale."""
    x, y = np.asarray(data["x"][j], float), np.asarray(data["y"][j], float)
    ext = _patch_extent_km(x, y)
    beds = sims[j][:n_show]
    vmin, vmax = np.nanpercentile(beds, [1, 99])
    with plt.rc_context(POSTER_RC):
        nc = n_show + 1
        fig = plt.figure(figsize=(3.6 * nc + 0.6, 5.6))
        gs = fig.add_gridspec(2, nc, height_ratios=[1, 0.06], wspace=0.08, hspace=0.3, left=0.05, right=0.99,
                              top=0.8, bottom=0.12)
        ax0 = fig.add_subplot(gs[0, 0])
        im_s = ax0.imshow(data["surface"][j], cmap="Greys", extent=ext, alpha=0.55)
        rr, cc = np.nonzero(np.isfinite(data["cond_bed"][j]))
        xs, ys = _px_to_km(x, y, rr, cc)
        ax0.scatter(xs, ys, **VIS_DOT)
        ax0.set_facecolor("0.85")
        ax0.set_title("given: ice surface\n+ radar (white dots)")
        for k in range(n_show):
            ax = fig.add_subplot(gs[0, k + 1])
            im = ax.imshow(beds[k], cmap="terrain", vmin=vmin, vmax=vmax, extent=ext)
            ax.set_title(f"SGS bed map {k + 1}")
            ax.set_yticklabels([])
        for ax in fig.axes:
            ax.set_xticks([0, 8, 16]); ax.set_yticks([0, 8, 16])
            ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
        ax0.set_ylabel("km", labelpad=2)
        for ax in fig.axes[1:]:
            ax.set_yticklabels([])
        del im_s
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 1:]), orientation="horizontal")
        cb.set_label("bed elevation (m), same scale in every bed map")
        nax = fig.add_subplot(gs[1, 0]); nax.axis("off")
        if note:
            nax.text(0, 0.5, note, fontsize=12.5, va="center", ha="left", color="0.25", transform=nax.transAxes)
        if title:
            fig.suptitle(title, fontsize=19, fontweight="bold", x=0.02, ha="left", y=0.98)
    return _save(fig, path, dpi)


def denoising_strip_poster(steps_kept, states, estimates, final, n_steps, cond_bed=None, x=None, y=None,
                           path=None, dpi=300, title=None):
    """12_diffusion_denoising_strip: top row = the noisy bed map after each kept step
    (k = -1 is the starting noise), bottom row = the model's clean-bed guess at that
    step; the last column is the finished bed map. One colour scale, from the final map."""
    K = len(steps_kept)
    vmin, vmax = np.nanpercentile(final, [1, 99])
    ext = _patch_extent_km(np.asarray(x, float), np.asarray(y, float)) if x is not None else None
    with plt.rc_context(POSTER_RC):
        fig = plt.figure(figsize=(3.3 * K, 7.9))
        gs = fig.add_gridspec(3, K, height_ratios=[1, 1, 0.07], wspace=0.06, hspace=0.18, left=0.07, right=0.99,
                              top=0.86, bottom=0.08)
        for c, k in enumerate(steps_kept):
            label = "start: random noise" if k < 0 else (f"after {k + 1} of {n_steps} steps" if k < n_steps - 1
                                                          else f"finished ({n_steps} steps)")
            for r, (img, row) in enumerate(((states[c], "noisy bed map"), (estimates[c], "model's guess"))):
                ax = fig.add_subplot(gs[r, c])
                if k == n_steps - 1:
                    img = final
                if np.isfinite(img).any():
                    im = ax.imshow(img, cmap="terrain", vmin=vmin, vmax=vmax, extent=ext)
                else:
                    ax.set_facecolor("0.95")
                    ax.text(0.5, 0.5, "no guess yet", transform=ax.transAxes, ha="center", va="center",
                            fontsize=13, color="0.45")
                if k == n_steps - 1 and cond_bed is not None and x is not None:
                    rr, cc = np.nonzero(np.isfinite(cond_bed))
                    xs, ys = _px_to_km(x, y, rr, cc)
                    ax.scatter(xs, ys, **{**VIS_DOT, "s": 8, "linewidths": 0.4})
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(label, fontsize=14.5, fontweight="bold" if k == n_steps - 1 else "normal")
                if c == 0:
                    ax.set_ylabel(row, fontsize=16)
                if k == n_steps - 1:
                    for s in ax.spines.values():
                        s.set_edgecolor(METHOD_COLORS["Diffusion"]); s.set_linewidth(3)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[2, 1:K - 1]), orientation="horizontal")
        cb.set_label("bed elevation (m); noisy values beyond the scale are shown at its ends")
        if title:
            fig.suptitle(title, fontsize=19, fontweight="bold", x=0.02, ha="left", y=0.98)
    return _save(fig, path, dpi)


# ---------------------------------------------------------------------------
# Print-size poster figures (results/figures/poster_print/): each figure is drawn at
# EXACTLY the size it is placed on the 48 x 36 in poster (figsize in inches, 300 dpi),
# so a font size here is the printed size. All text >= 24 pt. Colours default to the
# poster scheme (owner's draft: SGS accent3, diffusion accent2).
# ---------------------------------------------------------------------------
PRINT_PT = 24
LAST_PLOT_H = None                     # plot-area height of the last variogram_rms_print (in)
PRINT_COLORS = {"SGS": "#C2571A", "Diffusion": "#2456A6"}


def _print_rc(pt=PRINT_PT):
    return {"font.family": "Arial", "font.size": pt, "axes.titlesize": pt, "axes.labelsize": pt,
            "xtick.labelsize": pt, "ytick.labelsize": pt, "legend.fontsize": pt, "axes.linewidth": 1.5}


def _px_points(data, i, key):
    x, y = np.asarray(data["x"][i], float), np.asarray(data["y"][i], float)
    rr, cc = np.nonzero(np.isfinite(data[key][i]))
    return _px_to_km(x, y, rr, cc)


def data_map_print(index_df, boxes, figsize, path=None, dpi=300, n_test=None, region_limits=None, labels=True):
    """Training area with the val box and test box B, plus a small Antarctica inset
    (top-right). No gridline labels (they would print tiny); box labels at print size."""
    import cartopy.crs as ccrs
    proj = ccrs.SouthPolarStereo(true_scale_latitude=-71)
    fw, fh = figsize
    with plt.rc_context(_print_rc()):
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes([0, 0, 1, 1], projection=proj)
        xs = np.concatenate([index_df.x_min, index_df.x_max] + [[b["xmin"], b["xmax"]] for b, _ in boxes.values()])
        ys = np.concatenate([index_df.y_min, index_df.y_max] + [[b["ymin"], b["ymax"]] for b, _ in boxes.values()])
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half_w = (xs.max() - xs.min()) / 2 * 1.06
        half_h = (ys.max() - ys.min()) / 2 * 1.06
        if half_w / half_h < fw / fh:                 # match the slot's aspect ratio (no stretching)
            half_w = half_h * fw / fh
        else:
            half_h = half_w * fh / fw
        cx += 0.12 * half_w                            # room on the left for nothing; inset on the right
        ax.set_extent([cx - half_w, cx + half_w, cy - half_h, cy + half_h], crs=proj)
        ax.add_feature(_ne("land"), facecolor="lightgrey", edgecolor="black", linewidth=0.8)
        ax.add_feature(_ne("ocean"), facecolor="aliceblue")
        ax.coastlines(resolution="50m", color="black", linewidth=1.0)
        train = index_df[index_df.split == "train"]
        for _, r in train.iterrows():
            ax.add_patch(Rectangle((r.x_min, r.y_min), r.x_max - r.x_min, r.y_max - r.y_min, transform=proj,
                                   fc=SPLIT_COLORS["train"], ec="none", alpha=0.35, zorder=5))
        for label, (b, color) in boxes.items():
            ax.add_patch(Rectangle((b["xmin"], b["ymin"]), b["xmax"] - b["xmin"], b["ymax"] - b["ymin"],
                                   transform=proj, ec=color, fc="none", lw=4, zorder=10))
            if not labels:                             # boxes only (the caption explains the colours)
                continue
            # labels anchored just inside the map's left edge (never cut off), level with the box
            lx = cx - half_w + 0.03 * half_w
            if label.lower().startswith("val"):        # just below the box, over the ocean
                ax.text(lx, b["ymin"] - 0.04 * half_h, label, transform=proj, ha="left", va="top",
                        fontsize=PRINT_PT, fontweight="bold", color=color, bbox=_TEXT_BOX, zorder=11)
            else:
                ax.text(lx, (b["ymin"] + b["ymax"]) / 2, label, transform=proj, ha="left", va="center",
                        fontsize=PRINT_PT, fontweight="bold", color=color, bbox=_TEXT_BOX, zorder=11)
        ax.spines["geo"].set_linewidth(1.5)
        # Antarctica inset, top right (the Weddell Sea side is open ocean)
        s = 0.36
        ins = fig.add_axes([1 - s * fh / fw - 0.01, 1 - s - 0.01, s * fh / fw, s], projection=proj)
        ins.set_extent([-180, 180, -90, -62], ccrs.PlateCarree())
        ins.add_feature(_ne("land"), facecolor="lightgrey", edgecolor="black", linewidth=0.5)
        ins.add_feature(_ne("ocean"), facecolor="white")
        ins.add_patch(Rectangle((cx - half_w, cy - half_h), 2 * half_w, 2 * half_h, transform=proj,
                                ec="red", fc="none", lw=3, zorder=10))
        ins.spines["geo"].set_linewidth(1.5)
    return _save(fig, path, dpi, tight=False)


def sgs_training_print(data, sims, j, figsize, path=None, dpi=300, n_show=4):
    """One training patch: big input panel (surface + radar) and a 2 x 2 grid of SGS
    realizations on one colour scale, vertical colourbar. Print-size fonts."""
    x, y = np.asarray(data["x"][j], float), np.asarray(data["y"][j], float)
    ext = _patch_extent_km(x, y)
    beds = sims[j][:n_show]
    vmin, vmax = np.nanpercentile(beds, [1, 99])
    fw, fh = figsize
    with plt.rc_context(_print_rc()):
        fig = plt.figure(figsize=figsize)
        top, bot = 0.86, 0.02
        ph = (top - bot) * fh                          # input panel side (in)
        g = 0.12                                       # gap between small panels (in)
        sp = (ph - g) / 2                              # small panel side
        cbw, cbl = 0.22, 1.25                          # colourbar width + its tick labels (in)
        used = ph + 0.35 + 2 * sp + g + 0.15 + cbw + cbl
        x0 = (fw - used) / 2 / fw
        ax0 = fig.add_axes([x0, bot, ph / fw, ph / fh])
        ax0.imshow(data["surface"][j], cmap="Greys", extent=ext, alpha=0.55)
        xs, ys = _px_points(data, j, "cond_bed")
        ax0.scatter(xs, ys, s=18, c="white", edgecolors="black", linewidths=0.6, zorder=3)
        ax0.set_facecolor("0.85"); ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_xlim(ext[:2]); ax0.set_ylim(ext[2:])
        ax0.set_title("given: surface + radar", pad=8)
        gx = x0 + (ph + 0.35) / fw
        for k in range(n_show):
            r, c = divmod(k, 2)
            ax = fig.add_axes([gx + c * (sp + g) / fw, bot + (1 - r) * (sp + g) / fh, sp / fw, sp / fh])
            im = ax.imshow(beds[k], cmap="terrain", vmin=vmin, vmax=vmax, extent=ext)
            ax.set_xticks([]); ax.set_yticks([])
        fig.text(gx + (2 * sp + g) / 2 / fw, top + 0.01, "4 SGS bed maps", ha="center", va="bottom")
        cax = fig.add_axes([gx + (2 * sp + g + 0.15) / fw, bot, cbw / fw, (2 * sp + g) / fh])
        cb = fig.colorbar(im, cax=cax)
        cb.locator = matplotlib.ticker.MaxNLocator(4); cb.update_ticks()
        cb.set_label("bed (m)", labelpad=4)
    return _save(fig, path, dpi, tight=False)


def denoising_print(steps_kept, states, estimates, final, n_steps, figsize, path=None, dpi=300, cols=None):
    """Denoising strip at print size: top row noisy map, bottom row the model's guess,
    columns = steps (short labels), horizontal colourbar underneath."""
    cols = list(range(len(steps_kept))) if cols is None else cols
    vmin, vmax = np.nanpercentile(final, [1, 99])
    fw, fh = figsize
    K = len(cols)
    with plt.rc_context(_print_rc()):
        fig = plt.figure(figsize=figsize)
        lab_w, g, m = 1.25, 0.1, 0.15                  # row-label column, gap, outer margin (in)
        title_h, cb_h = 0.5, 1.3                       # column titles; colourbar + its labels (in)
        side = min((fw - 2 * m - lab_w - g * (K - 1)) / K, (fh - 2 * m - title_h - cb_h - g) / 2)
        x0 = (fw - lab_w - K * side - g * (K - 1)) / 2 + lab_w
        block_h = title_h + 2 * side + g + cb_h
        y_top = fh - (fh - block_h) / 2 - title_h - side
        for c, k in enumerate(cols):
            step = steps_kept[k]
            label = "noise" if step < 0 else (f"{step + 1}" if step < n_steps - 1 else f"{n_steps}: done")
            for r, img in enumerate((states[k], estimates[k])):
                if step == n_steps - 1:
                    img = final
                ax = fig.add_axes([(x0 + c * (side + g)) / fw, (y_top - r * (side + g)) / fh, side / fw, side / fh])
                if np.isfinite(img).any():
                    im = ax.imshow(img, cmap="terrain", vmin=vmin, vmax=vmax)
                else:
                    ax.set_facecolor("0.93")
                    ax.text(0.5, 0.5, "–", transform=ax.transAxes, ha="center", va="center", color="0.4")
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(label, pad=6, fontweight="bold" if step == n_steps - 1 else "normal")
                if c == 0:
                    ax.set_ylabel(["noisy", "guess"][r], labelpad=8)
                if step == n_steps - 1:
                    for sp_ in ax.spines.values():
                        sp_.set_edgecolor(PRINT_COLORS["Diffusion"]); sp_.set_linewidth(4)
        fig.text(x0 / fw - 0.01, (y_top + side + title_h / 2) / fh, "step", ha="right", va="center")
        cb_y = y_top - side - g - 0.45
        cax = fig.add_axes([(x0 + side) / fw, cb_y / fh, (K - 2) * (side + g) / fw, 0.22 / fh])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.locator = matplotlib.ticker.MaxNLocator(5); cb.update_ticks()
        cb.set_label("bed (m)", labelpad=2)
    return _save(fig, path, dpi, tight=False)


_PRINT_NAMES = {"rmse_mean": "RMSE", "mae_mean": "MAE", "crps": "CRPS", "coverage": "coverage",
                "spread_skill": "spread/skill"}


def closeness_print(paired, figsize, path=None, dpi=300):
    """Compact closeness plot at print size: every pre-registered measure on ONE axis,
    as diffusion-minus-SGS divided by its allowed margin (10% for errors, 0.05 for
    calibration gaps), so the band is -1..+1 for all; close = upper end of the 95% CI < 1."""
    d = paired[paired.verdict != "not pre-registered"].copy()
    d["s"] = d["threshold"].astype(float)
    with plt.rc_context(_print_rc()):
        fig, ax = plt.subplots(figsize=figsize)
        y = np.arange(len(d))[::-1]
        ax.axvspan(-1, 1, color="#13707F", alpha=0.12, lw=0)
        ax.axvline(0, c="k", lw=1.5)
        ax.axvline(1, c="#13707F", lw=2.5, ls="--")
        for yi, (_, r) in zip(y, d.iterrows()):
            c = "#13707F" if r.verdict == "close" else "#4A5A66"
            ax.plot([r.lo / r.s, r.hi / r.s], [yi, yi], c=c, lw=7, solid_capstyle="round")
            ax.plot(r["diff"] / r.s, yi, "o", c="white", mec=c, mew=3.5, ms=15, zorder=3)
            ax.text(1.01, yi, r.verdict, transform=ax.get_yaxis_transform(), va="center", fontweight="bold",
                    color=c)
        ax.set_yticks(y)
        ax.set_yticklabels([_PRINT_NAMES.get(m, m) for m in d.metric])
        lim = max(1.6, float(np.nanmax(np.abs(np.r_[d.lo / d.s, d.hi / d.s]))) * 1.1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_xlabel("diffusion − SGS, in units of the allowed margin")
        ax.text(-lim, len(d) - 0.4, "← diffusion better", va="bottom", ha="left", color="0.35")
        ax.text(lim, len(d) - 0.4, "SGS better →", va="bottom", ha="right", color="0.35")
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        fig.tight_layout(pad=0.3)
        fig.subplots_adjust(right=0.80)
    return _save(fig, path, dpi, tight=False)


def patch_print(data, i, ensembles, figsize, path=None, dpi=300, realizations=(0, 1)):
    """Patch comparison at print size: rows SGS / diffusion; columns radar | map 1 |
    map 2 | average | spread; vertical colourbars (bed, spread). No km ticks (16 x 16 km)."""
    names = list(ensembles)
    beds = [ensembles[n][i] for n in names]
    show = np.concatenate([np.r_[b[list(realizations)].ravel(), b.mean(0).ravel()] for b in beds])
    vmin, vmax = np.nanpercentile(show, [1, 99])
    smax = float(np.nanpercentile(np.concatenate([b.std(0).ravel() for b in beds]), 99))
    x, y = np.asarray(data["x"][i], float), np.asarray(data["y"][i], float)
    ext = _patch_extent_km(x, y)
    fw, fh = figsize
    cols = ["radar", "bed map 1", "bed map 2", "average", "spread"]
    with plt.rc_context(_print_rc()):
        fig = plt.figure(figsize=figsize)
        lab_w, g, title_h, mb = 0.75, 0.1, 0.5, 0.15
        cbw, cbl = 0.22, 1.75                          # colourbar strip + tick labels + its label (in)
        side = min((fh - title_h - g - mb) / 2, (fw - lab_w - 5 * g - 2 * (cbw + cbl + 0.1)) / 5)
        used = lab_w + 5 * side + 4 * g + 2 * (0.1 + cbw + cbl)
        x0 = (fw - used) / 2 + lab_w
        xpos, xx = [], x0
        for c in range(5):
            xpos.append(xx); xx += side + g
            if c == 3:                                 # bed colourbar after "average"
                xx += cbw + cbl + 0.1 - g
        for r, (name, ens) in enumerate(zip(names, beds)):
            yb = fh - title_h - (r + 1) * side - r * g
            for c, col in enumerate(cols):
                ax = fig.add_axes([xpos[c] / fw, yb / fh, side / fw, side / fh])
                if col == "radar":
                    ax.imshow(data["surface"][i], cmap="Greys", extent=ext, alpha=0.55)
                    for key, fc in (("cond_bed", "white"), ("check_bed", "red")):
                        px, py = _px_points(data, i, key)
                        ax.scatter(px, py, s=16, c=fc, edgecolors="black", linewidths=0.5, zorder=3)
                    ax.set_facecolor("0.85")
                elif col == "spread":
                    im_s = ax.imshow(ens.std(0), cmap="magma", vmin=0, vmax=smax, extent=ext)
                else:
                    img = ens.mean(0) if col == "average" else ens[int(col.split()[-1]) - 1]
                    im_b = ax.imshow(img, cmap="terrain", vmin=vmin, vmax=vmax, extent=ext)
                ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(col, pad=6)
                if c == 0:
                    ax.set_ylabel(name, fontweight="bold", color=PRINT_COLORS.get(name, "k"), labelpad=8)
        yb0 = fh - title_h - 2 * side - g
        cax = fig.add_axes([(xpos[3] + side + 0.1) / fw, yb0 / fh, cbw / fw, (2 * side + g) / fh])
        cb = fig.colorbar(im_b, cax=cax); cb.set_label("bed (m)", labelpad=2)
        cb.locator = matplotlib.ticker.MaxNLocator(5); cb.update_ticks()
        cax2 = fig.add_axes([(xpos[4] + side + 0.1) / fw, yb0 / fh, cbw / fw, (2 * side + g) / fh])
        cs = fig.colorbar(im_s, cax=cax2); cs.set_label("spread (m)", labelpad=2)
        cs.locator = matplotlib.ticker.MaxNLocator(4); cs.update_ticks()
    return _save(fig, path, dpi, tight=False)


def profile_print(data, i, ensembles, line, figsize, path=None, dpi=300, interval=(5, 95), simple=False):
    """Profile along the hidden radar line at print size (see profile_poster), no inset;
    one-row legend above the axes."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from . import metrics as _m
    x = np.asarray(data["x"][i], float)
    px_km = abs(x[1] - x[0]) / 1000
    rows, cols, tp = _m.transect_pixels(line, data["surface"][i].shape)
    flip = abs(line["h0"] - line["t0"]) < abs(line["t1"] - line["h1"])
    ref = line["t1"] if flip else line["t0"]

    def dist(t):
        return np.abs(np.asarray(t) - ref) * px_km
    th, vh = _m.transect_radar(line, data["check_bed"][i])
    tv, vv = _m.transect_radar(line, data["cond_bed"][i])
    with plt.rc_context(_print_rc()):
        fig, ax = plt.subplots(figsize=figsize)
        d = dist(tp); o = np.argsort(d)
        hd0, hd1 = sorted(dist([line["h0"], line["h1"]]))
        ax.axvspan(hd0, hd1, color="0.9", lw=0, zorder=0)
        for name, ens in ensembles.items():
            v = ens[i][:, rows, cols]
            lo, hi = np.percentile(v, interval, axis=0)
            c = PRINT_COLORS.get(name, "0.4")
            ax.fill_between(d[o], lo[o], hi[o], color=c, alpha=0.22, lw=0, zorder=1)
            if not simple:                             # simple: ranges only (one message: they contain the bed)
                ax.plot(d[o], v.mean(0)[o], c=c, lw=3.5, zorder=2)
        if len(th):
            dh = dist(th); oo = np.argsort(dh); dh, vhs = dh[oo], vh[oo]
            gap = np.r_[False, np.diff(dh) > 1.6 * px_km]
            dh = np.insert(dh, np.nonzero(gap)[0], np.nan); vhs = np.insert(vhs, np.nonzero(gap)[0], np.nan)
            ax.plot(dh, vhs, c="k", lw=4, zorder=4)
        if len(tv):
            ax.scatter(dist(tv), vv, s=110, c="white", edgecolors="black", linewidths=1.5, zorder=5)
        if not simple:                                 # headroom only for the in-plot "hidden half" label
            lo_, hi_ = ax.get_ylim()
            ax.set_ylim(lo_, hi_ + 0.22 * (hi_ - lo_))
        if not simple:
            ax.text((hd0 + hd1) / 2, 0.97, "hidden half", transform=ax.get_xaxis_transform(), ha="center",
                    va="top", color="0.35", fontweight="bold")
        ax.set_xlim(0, d.max()); ax.set_xlabel("distance along the radar line (km)")
        ax.set_ylabel("bed (m)")
        lo_, hi_ = ax.get_ylim()
        ax.set_yticks([t for t in (-1200, -600, 0) if lo_ <= t <= hi_])     # 0, -600, -1200 only
        if simple:
            pct = interval[1] - interval[0]
            handles = [Line2D([], [], c="k", lw=4, label="real bed"),
                       Line2D([], [], ls="none", marker="o", ms=11, mfc="white", mec="black", mew=1.5,
                              label="seen radar"),
                       Patch(fc="0.9", ec="0.7", label="hidden half"),
                       Patch(fc=PRINT_COLORS["SGS"], alpha=0.5, label=f"SGS {pct}% range"),
                       Patch(fc=PRINT_COLORS["Diffusion"], alpha=0.5, label=f"diffusion {pct}% range")]
            ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
                      handlelength=1.4, columnspacing=1.0, borderaxespad=0.1)
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
            fig.tight_layout(pad=0.3)
            return _save(fig, path, dpi, tight=False)
        handles = [Line2D([], [], c="k", lw=4, label="measured, hidden"),
                   Line2D([], [], ls="none", marker="o", ms=11, mfc="white", mec="black", mew=1.5, label="seen"),
                   Patch(fc=PRINT_COLORS["SGS"], alpha=0.5, label="SGS 5–95%"),
                   Patch(fc=PRINT_COLORS["Diffusion"], alpha=0.5, label="diffusion 5–95%")]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4 if figsize[0] >= 16 else 2,
                  frameon=False, handlelength=1.4, columnspacing=1.2, borderaxespad=0.1)   # 2 rows when narrow
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        fig.tight_layout(pad=0.3)
    return _save(fig, path, dpi, tight=False)


def denoising_row_print(steps_kept, states, final, n_steps, cond_bed, x, y, figsize, path=None, dpi=300,
                        show=(-1, 24, 49, 74, None)):
    """ONE row of panels: the noisy bed map at the starting noise and after steps 25, 50,
    75, then the final bed (None). The visible radar (white dots) is drawn on every panel:
    those values are held fixed through the whole chain. Short label under each panel,
    horizontal colourbar underneath."""
    vmin, vmax = np.nanpercentile(final, [1, 99])
    x, y = np.asarray(x, float), np.asarray(y, float)
    ext = _patch_extent_km(x, y)
    rr, cc = np.nonzero(np.isfinite(cond_bed))
    px, py = _px_to_km(x, y, rr, cc)
    fw, fh = figsize
    K = len(show)
    with plt.rc_context(_print_rc()):
        fig = plt.figure(figsize=figsize)
        g, lab_h, cb_h, m = 0.15, 0.55, 1.15, 0.05
        side = min((fw - 2 * m - g * (K - 1)) / K, fh - lab_h - cb_h - 2 * m)
        x0 = (fw - K * side - g * (K - 1)) / 2
        y0 = fh - m - side - (fh - 2 * m - side - lab_h - cb_h) / 2
        for c, st in enumerate(show):
            if st is None:
                img, label = final, "final bed"
            else:
                img = states[list(steps_kept).index(st)]
                label = "noise" if st < 0 else f"step {st + 1}"
            ax = fig.add_axes([(x0 + c * (side + g)) / fw, y0 / fh, side / fw, side / fh])
            im = ax.imshow(img, cmap="terrain", vmin=vmin, vmax=vmax, extent=ext)
            ax.scatter(px, py, s=10, c="white", edgecolors="black", linewidths=0.4, zorder=3)
            ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(label, labelpad=6, fontweight="bold" if st is None else "normal")
            if st is None:
                for sp_ in ax.spines.values():
                    sp_.set_edgecolor(PRINT_COLORS["Diffusion"]); sp_.set_linewidth(4)
        cax = fig.add_axes([(x0 + side + g) / fw, (y0 - lab_h - 0.42) / fh, (3 * side + 2 * g) / fw, 0.22 / fh])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.locator = matplotlib.ticker.MaxNLocator(5); cb.update_ticks()
        cb.set_label("bed (m); white dots = radar, fixed at every step", labelpad=2)
    return _save(fig, path, dpi, tight=False)


def patch_simple_print(data, i, ensembles, figsize, path=None, dpi=300, realization=0):
    """Simpler patch figure at print size: rows SGS / diffusion; columns one bed map (white =
    radar the methods saw, red = hidden radar, drawn on it) | average | spread; shared
    colour scales with vertical colourbars."""
    names = list(ensembles)
    beds = [ensembles[n][i] for n in names]
    n_real = beds[0].shape[0]
    show = np.concatenate([np.r_[b[realization].ravel(), b.mean(0).ravel()] for b in beds])
    vmin, vmax = np.nanpercentile(show, [1, 99])
    smax = float(np.nanpercentile(np.concatenate([b.std(0).ravel() for b in beds]), 99))
    x, y = np.asarray(data["x"][i], float), np.asarray(data["y"][i], float)
    ext = _patch_extent_km(x, y)
    fw, fh = figsize
    cols = ["one bed map", f"average of {n_real}", "spread"]
    with plt.rc_context(_print_rc()):
        fig = plt.figure(figsize=figsize)
        lab_w, g, title_h, mb = 0.75, 0.12, 0.5, 0.1
        cbw, cbl = 0.22, 1.55
        side = min((fh - title_h - g - mb) / 2, (fw - lab_w - 2 * g - 2 * (0.1 + cbw + cbl)) / 3)
        used = lab_w + 3 * side + g + 2 * (0.1 + cbw + cbl) + 0.1
        x0 = (fw - used) / 2 + lab_w
        xpos = [x0, x0 + side + g, x0 + 2 * side + g + 0.1 + cbw + cbl + 0.1]
        y_top = fh - title_h - side - (fh - title_h - 2 * side - g - mb) / 2
        for r, (name, ens) in enumerate(zip(names, beds)):
            yb = y_top - r * (side + g)
            for c, col in enumerate(cols):
                ax = fig.add_axes([xpos[c] / fw, yb / fh, side / fw, side / fh])
                if c == 2:
                    im_s = ax.imshow(ens.std(0), cmap="magma", vmin=0, vmax=smax, extent=ext)
                else:
                    im_b = ax.imshow(ens[realization] if c == 0 else ens.mean(0), cmap="terrain", vmin=vmin,
                                     vmax=vmax, extent=ext)
                if c == 0:
                    for key, fc in (("cond_bed", "white"), ("check_bed", "red")):
                        px, py = _px_points(data, i, key)
                        ax.scatter(px, py, s=14, c=fc, edgecolors="black", linewidths=0.5, zorder=3)
                    ax.set_ylabel(name, fontweight="bold", color=PRINT_COLORS.get(name, "k"), labelpad=8)
                ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(col, pad=6)
        yb0 = y_top - side - g
        cax = fig.add_axes([(xpos[1] + side + 0.1) / fw, yb0 / fh, cbw / fw, (2 * side + g) / fh])
        cb = fig.colorbar(im_b, cax=cax); cb.set_label("bed (m)", labelpad=2)
        cb.locator = matplotlib.ticker.MaxNLocator(5); cb.update_ticks()
        cax2 = fig.add_axes([(xpos[2] + side + 0.1) / fw, yb0 / fh, cbw / fw, (2 * side + g) / fh])
        cs = fig.colorbar(im_s, cax=cax2); cs.set_label("spread (m)", labelpad=2)
        cs.locator = matplotlib.ticker.MaxNLocator(4); cs.update_ticks()
    return _save(fig, path, dpi, tight=False)


def variogram_rms_print(curves, bins, figsize, path=None, dpi=300, interval=(5, 95), same_until_km=6.0,
                        pt=28):
    """Test-region variogram at print size, as a typical height difference between two
    points, sqrt(2 * semivariance) (m), against distance apart (km). Real bed from the
    hidden radar (black), SGS and diffusion means over realizations with 5-95% bands
    (bands across realizations, computed after the transform). No title; annotations."""
    from matplotlib.lines import Line2D
    mid = (bins[:-1] + bins[1:]) / 2 / 1000
    with plt.rc_context(_print_rc(pt)):
        fig, ax = plt.subplots(figsize=figsize)
        handles = []
        for name, g in curves.items():
            g = np.sqrt(2 * np.asarray(g, float))
            if g.ndim == 1:
                ax.plot(mid, g, c="k", lw=7, marker="o", ms=17, zorder=6)          # real bed: thickest, on top
                handles.append(Line2D([], [], c="k", lw=6, marker="o", ms=16, label="real bed"))
            else:
                c = PRINT_COLORS.get(name, "0.4")
                lo, hi = np.nanpercentile(g, interval, axis=0)
                ax.fill_between(mid, lo, hi, color=c, alpha=0.25, lw=0, zorder=1)
                ax.plot(mid, np.nanmean(g, 0), c=c, lw=5, marker="o", ms=13, zorder=3)
                handles.append(Line2D([], [], c=c, lw=5, marker="o", ms=13,
                                      label=name if name == "SGS" else name.lower()))
        ax.set_xlim(0, bins[-1] / 1000)
        ymax = max(np.nanmax(np.sqrt(2 * np.asarray(g, float))) for g in curves.values())
        ymin = min(np.nanmin(np.sqrt(2 * np.asarray(g, float))) for g in curves.values())
        ax.set_ylim(max(0, np.floor((ymin - 20) / 50) * 50), ymax * 1.05)   # from ~150 m so the curves separate
        ax.axvline(same_until_km, c="0.45", lw=2, ls="--", zorder=1)
        ybot, ytop = ax.get_ylim()
        # the curves rise left to right: upper-left and lower-right corners are empty
        ax.text(same_until_km - 0.25, ytop - 0.03 * (ytop - ybot), f"same texture\nup to ~{same_until_km:g} km", ha="right",
                va="top", color="0.25", fontweight="bold")
        # lower-right corner is empty: "diffusion smoother beyond" just under the blue band, legend under that
        dif = np.sqrt(2 * np.asarray(curves["Diffusion"], float))
        band_lo = np.nanpercentile(dif, interval[0], axis=0)
        y_anno = float(np.nanmin(band_lo[mid > same_until_km + 2])) - 0.03 * (ytop - ybot)
        ax.text(bins[-1] / 1000 - 0.2, y_anno, "diffusion smoother beyond", ha="right", va="top",
                color=PRINT_COLORS["Diffusion"], fontweight="bold")
        ax.set_xlabel("distance apart (km)")
        ax.set_ylabel("height difference (m)", labelpad=6)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
                  handlelength=1.2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)   # one row above
        ax.set_xticks(np.arange(0, bins[-1] / 1000 + 0.1, 4))
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        fig.tight_layout(pad=0.3)
        fig.subplots_adjust(right=1 - 0.4 / figsize[0])   # room for the last tick label
        global LAST_PLOT_H
        LAST_PLOT_H = ax.get_position().height * figsize[1]     # plot-area height (in), for the report
    return _save(fig, path, dpi, tight=False)
