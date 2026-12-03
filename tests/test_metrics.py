"""
test_metrics.py -- M6: CIs, paired differences, closeness verdict, distance bins,
compare_region box selection, poster figures          run:  pytest tests/test_metrics.py
==================================================================================
Tiny synthetic patches (16 x 16, 500 m pixels). Checks:
  * per-patch sums pooled over all patches reproduce score_method exactly (summary table)
  * bootstrap CIs are deterministic, contain the estimate, and are [0, 0] for a perfect ensemble
  * a method paired with itself differs by exactly 0; paired resamples share patch indices
  * the PRE-REGISTERED closeness verdict (D27): 5% worse -> close, 20% worse -> not close,
    coverage gap boundary cases
  * distance to visible data on a hand-built patch; bins add up
  * windows_in_box: reuses saved test patches in order, refuses training overlap (or warns)
  * mosaic places patches on the right grid cells
  * timing refactor: load= / keep_sims / per-patch seeds
  * poster figures write PNGs
  * D29 (exploratory): per-patch CRPS improvement sign, terrain descriptors use visible radar
    only, Spearman CI, the holds-up rule, improvement_vs_terrain PNG
"""
import numpy as np
import pandas as pd
import pytest

from bedml import metrics, patches, plotting

QUIET = lambda *a, **k: None
RES = 500.0


def toy(n=6, size=16, R=8, seed=0, err_scale=50.0, spread=60.0):
    """Patches with visible data on the left half and hidden radar on the right half,
    plus an ensemble around the truth."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(500, 200, (n, size, size)).astype(np.float32)
    cond = np.full_like(truth, np.nan)
    cond[:, :, : size // 2] = truth[:, :, : size // 2]
    check = np.full_like(truth, np.nan)
    check[:, ::2, size // 2:] = truth[:, ::2, size // 2:]
    x = np.tile(np.arange(size) * RES, (n, 1)).astype(np.float32)
    y = np.tile((np.arange(size) * -RES)[None], (n, 1)).astype(np.float32)
    p = {"cond_bed": cond, "check_bed": check, "x": x, "y": y, "bm_bed": truth + rng.normal(0, 5, truth.shape)}
    bias = rng.normal(0, err_scale, (n, 1, size, size))
    ens = (truth[:, None] + bias + rng.normal(0, spread, (n, R, size, size))).astype(np.float32)
    return p, ens


CFG = {"evaluation": {"interval": [5, 95], "bootstrap_n": 300, "bootstrap_seed": 0, "ci": 95,
                      "distance_bins_km": [0, 4, 8, 16], "closeness_margin": 0.10, "closeness_gap": 0.05}}


def test_pooled_sums_reproduce_score_method():
    p, ens = toy()
    ensembles = {"A": ens, "B": ens[:, :4] + 10, "ref": p["bm_bed"][:, None]}
    pp = metrics.per_patch(ensembles, p, CFG)
    for name, e in ensembles.items():
        want = metrics.score_method(e, p, (5, 95))
        got = metrics.pooled(pp[(pp.method == name) & (pp.bin == "all")])
        for m in metrics.METRICS:
            if np.isnan(want[m]):
                assert np.isnan(got[m]), (name, m)
            else:
                assert got[m] == pytest.approx(want[m], rel=1e-5), (name, m)   # score_method works in float32
    ci = metrics.bootstrap_ci(pp, CFG)
    for name, e in ensembles.items():
        want = metrics.score_method(e, p, (5, 95))
        row = ci[(ci.method == name) & (ci.metric == "crps")].iloc[0]
        assert row.value == pytest.approx(want["crps"], rel=1e-5)


def test_bootstrap_deterministic_and_contains_estimate():
    p, ens = toy()
    pp = metrics.per_patch({"A": ens}, p, CFG)
    a, b = metrics.bootstrap_ci(pp, CFG), metrics.bootstrap_ci(pp, CFG)
    pd.testing.assert_frame_equal(a, b)
    ok = a.dropna()
    assert ((ok.lo <= ok.value + 1e-9) & (ok.value <= ok.hi + 1e-9)).all()
    perfect = np.repeat(p["check_bed"][:, None], 4, axis=1)
    perfect = np.where(np.isfinite(perfect), perfect, 0)
    ci = metrics.bootstrap_ci(metrics.per_patch({"P": perfect}, p, CFG), CFG)
    r = ci[ci.metric == "rmse_mean"].iloc[0]
    assert r.value == 0 and r.lo == 0 and r.hi == 0


def test_bootstrap_indices_are_shared():
    i1 = metrics.bootstrap_indices(7, 50, seed=3)
    i2 = metrics.bootstrap_indices(7, 50, seed=3)
    assert i1.shape == (50, 7) and np.array_equal(i1, i2)


def test_paired_difference_with_itself_is_zero():
    p, ens = toy()
    pp = metrics.per_patch({"Diffusion": ens, "SGS": ens.copy()}, p, CFG)
    d = metrics.paired_difference(pp, CFG)
    assert np.allclose(d[["diff", "lo", "hi"]].to_numpy(), 0)
    assert set(d.verdict[d.metric != "roughness"]) == {"close"}


def _scaled(p, ens, factor):
    """An ensemble whose errors are `factor` x those of ens (same truth, same spread pattern)."""
    truth = np.nan_to_num(p["check_bed"])[:, None]
    return (truth + (ens - truth) * factor).astype(np.float32)


def test_closeness_verdict_relative_metrics():
    p, ens = toy(n=12, err_scale=50, spread=40)
    for factor, want in ((1.05, "close"), (1.20, "not close")):
        pp = metrics.per_patch({"Diffusion": _scaled(p, ens, factor), "SGS": ens}, p, CFG)
        d = metrics.paired_difference(pp, CFG).set_index("metric")
        # scaling every error by `factor` scales RMSE exactly -> CI collapses to factor - 1
        assert d.loc["rmse_mean", "diff"] == pytest.approx(factor - 1, rel=1e-6)
        assert d.loc["rmse_mean", "hi"] == pytest.approx(factor - 1, rel=1e-6)
        assert d.loc["rmse_mean", "verdict"] == want
        assert d.loc["mae_mean", "verdict"] == want


def test_closeness_verdict_gap_boundaries():
    """Gap rows: close if CI upper end <= closeness_gap; checked on the verdict rule directly."""
    pp = pd.DataFrame()
    p, ens = toy(n=12)
    pp = metrics.per_patch({"Diffusion": ens, "SGS": ens}, p, CFG)
    d = metrics.paired_difference(pp, {**CFG, "evaluation": {**CFG["evaluation"], "closeness_gap": 0.0}})
    # identical methods: gap difference 0 <= 0 -> still close at the boundary
    assert d.set_index("metric").loc["coverage", "verdict"] == "close"
    wide = np.repeat(ens.mean(1, keepdims=True), 8, 1) + (ens - ens.mean(1, keepdims=True)) * 10
    pp = metrics.per_patch({"Diffusion": wide.astype(np.float32), "SGS": ens}, p, CFG)
    d = metrics.paired_difference(pp, CFG).set_index("metric")
    assert d.loc["spread_skill", "diff"] > 0.05 and d.loc["spread_skill", "verdict"] == "not close"
    assert d.loc["roughness", "verdict"] == "not pre-registered"


def test_distance_to_visible_and_bins():
    p, ens = toy(n=2)
    dist = metrics.distance_to_visible(p)
    # visible = columns 0..7 -> column 8 is 1 px (500 m) away, column 15 is 8 px (4 km)
    assert dist[0, 3, 7] == 0 and dist[0, 3, 8] == 500 and dist[0, 3, 15] == 4000
    pp = metrics.per_patch({"A": ens}, p, CFG)
    tot = pp[pp.bin == "all"].n_points.sum()
    assert pp[pp.bin != "all"].n_points.sum() == tot
    assert set(pp.bin) >= {"0-4 km", "4-8 km"}
    bd = metrics.by_distance(pp, CFG)
    assert {"rmse_mean", "rmse_mean_lo", "rmse_mean_hi", "n_points"} <= set(bd.columns)


def _index():
    """index.csv-like windows on a 16-px grid of 8 km windows: training on the left,
    a test box on the right."""
    rows = []
    for k, (x0, split) in enumerate([(0, "train"), (8000, "train"), (24000, "test"), (32000, "test"),
                                     (28000, "buffer"), (48000, "buffer")]):
        rows.append({"row": 0, "col": int(x0 / RES), "x_min": x0, "x_max": x0 + 8000, "y_min": 0,
                     "y_max": 8000, "split": split})
    return pd.DataFrame(rows)


def test_windows_in_box_reuses_test_patches_in_order():
    idx = _index()
    saved = {"test": np.array([2, 3])}
    w = patches.windows_in_box(idx, dict(xmin=24000, xmax=40000, ymin=0, ymax=8000), saved, log=QUIET)
    assert list(w.source) == ["test", "test"] and list(w.position) == [0, 1] and list(w.index_row) == [2, 3]
    # a box further right: a non-saved buffer window becomes a 'region' window
    w = patches.windows_in_box(idx, dict(xmin=48000, xmax=56000, ymin=0, ymax=8000), saved, log=QUIET)
    assert list(w.source) == ["region"] and list(w.index_row) == [5]


def test_windows_in_box_refuses_training_overlap():
    idx = _index()
    idx.loc[len(idx)] = {"row": 0, "col": 12, "x_min": 4000, "x_max": 12000, "y_min": 0, "y_max": 8000,
                         "split": "buffer"}                      # overlaps both training windows
    box = dict(xmin=4000, xmax=12000, ymin=0, ymax=8000)
    with pytest.raises(ValueError, match="TRAINING"):
        patches.windows_in_box(idx, box, {}, log=QUIET)
    msgs = []
    w = patches.windows_in_box(idx, box, {}, allow_train_overlap=True, log=msgs.append)
    assert len(w) == 1 and any("WARNING" in m for m in msgs)


def test_mosaic_places_patches():
    v = np.stack([np.full((2, 2), 1.0), np.full((2, 2), 2.0)])
    x = np.array([[0, 500], [1000, 1500]], float)
    y = np.array([[500, 0], [500, 0]], float)
    grid, ext = patches.mosaic(v, x, y)
    assert grid.shape == (2, 4)
    assert np.array_equal(grid, [[1, 1, 2, 2], [1, 1, 2, 2]])
    assert ext == (-0.25, 1.75, -0.25, 0.75)


def test_timing_load_and_keep_sims(monkeypatch):
    """time_sgs with load= and per-patch seeds returns the sims and the usual row fields."""
    from bedml import timing, geostats
    calls = {}

    def fake_split(sub, geo, R, cfg, seed=0, seeds=None):
        calls["seeds"] = seeds
        return np.zeros((len(sub["surface"]), R, 2, 2), np.float32)

    monkeypatch.setattr(geostats, "simulate_split", fake_split)
    monkeypatch.setattr(geostats.GeoModel, "load", staticmethod(lambda path: None))
    cfg = {"geostats": {"n_realizations_eval": 3, "engine": "fast", "n_jobs": 1},
           "diffusion": {"n_realizations": 3}, "timing": {"n_jobs": 1},
           "paths": {"sgs_dir": "x"}, "_root": "."}
    monkeypatch.setattr(timing, "resolve_path", lambda c, k: __import__("pathlib").Path("."))
    data = {"surface": np.zeros((4, 2, 2), np.float32)}
    row, sims = timing.time_sgs(cfg, "test", "fast", None, QUIET, load=lambda: data, seed=[5, 6, 7, 8],
                                keep_sims=True)
    assert sims.shape == (4, 3, 2, 2) and calls["seeds"] == [5, 6, 7, 8]
    assert row["n_patches_box"] == 4 and not row["scaled"]


def test_poster_figures_write_pngs(tmp_path):
    p, ens = toy(n=8)
    pp = metrics.per_patch({"SGS": ens, "Diffusion": ens[:, :, ::-1], "BedMachine (ref.)": p["bm_bed"][:, None]},
                           p, CFG)
    ci = metrics.bootstrap_ci(pp, CFG)
    paired = metrics.paired_difference(pp, CFG)
    bd = metrics.by_distance(pp, CFG)
    plotting.metrics_ci_bars(ci, paired, tmp_path / "a.png")
    plotting.closeness_plot(paired, 0.10, 0.05, tmp_path / "b.png")
    plotting.error_by_distance(bd, tmp_path / "c.png")
    pts = pd.DataFrame([
        {"label": "SGS gstatsim", "kind": "sgs_gstatsim", "steps": np.nan, "sec_per_realization": 4.0,
         "crps": 100, "crps_lo": 80, "crps_hi": 120, "speedup_vs_gstatsim": np.nan, "time_source": "t"},
        {"label": "SGS fast", "kind": "sgs_fast", "steps": np.nan, "sec_per_realization": 0.1,
         "crps": 100, "crps_lo": 80, "crps_hi": 120, "speedup_vs_gstatsim": np.nan, "time_source": "t"},
        {"label": "D 50", "kind": "diffusion", "steps": 50, "sec_per_realization": 0.05,
         "crps": 105, "crps_lo": 90, "crps_hi": 115, "speedup_vs_gstatsim": 80.0, "time_source": "t"},
        {"label": "D 20", "kind": "diffusion", "steps": 20, "sec_per_realization": 0.02,
         "crps": 110, "crps_lo": 95, "crps_hi": 125, "speedup_vs_gstatsim": 200.0, "time_source": "t"}])
    plotting.quality_vs_time(pts, 0.10, tmp_path / "d.png")
    idx = _index()
    plotting.study_area_map(idx.assign(x_min=idx.x_min - 2.1e6, x_max=idx.x_max - 2.1e6,
                                       y_min=idx.y_min + 9e5, y_max=idx.y_max + 9e5),
                            {"test": (dict(xmin=-2.076e6, xmax=-2.06e6, ymin=9e5, ymax=9.08e5), "tab:red")},
                            tmp_path / "e.png")
    for f in "abcde":
        assert (tmp_path / f"{f}.png").stat().st_size > 10_000


def test_block_3d_pair_writes_png(tmp_path):
    pytest.importorskip("pyvista")
    p, ens = toy(n=1)
    surf = ens[0, 0] + 800
    try:
        plotting.block_3d_pair(surf, {"SGS": ens[0, 0], "Diffusion": ens[0, 1]}, p["x"][0], p["y"][0],
                               str(tmp_path / "b.png"), p["cond_bed"][0], p["check_bed"][0], window_size=(600, 300))
    except Exception as err:                       # no off-screen OpenGL on this machine
        pytest.skip(f"off-screen rendering unavailable: {err}")
    assert (tmp_path / "b.png").stat().st_size > 5_000


def test_crps_improvement_and_terrain_descriptors(tmp_path):
    p, ens = toy(n=8)
    truth = np.where(np.isfinite(p["check_bed"]), p["check_bed"], 0)[:, None]
    better = ens * 0.5 + truth * 0.5                       # pulled halfway to the truth at hidden points
    pp = metrics.per_patch({"SGS": ens, "Diffusion": better.astype(np.float32)}, p, CFG)
    imp = metrics.crps_improvement(pp)
    assert len(imp) == 8 and (imp.improvement > 0).all()
    assert np.allclose(imp.improvement, (imp.crps_SGS - imp.crps_Diffusion) / imp.crps_SGS)
    # surface = 2 x visible bed + 100 -> correlation 1; hidden radar is ignored
    q = dict(p)
    q["surface"] = np.where(np.isfinite(p["cond_bed"]), 2 * p["cond_bed"] + 100, 3000).astype(np.float32)
    q["mask"] = np.where(np.isfinite(p["cond_bed"]) | np.isfinite(p["check_bed"]), 2, 0)
    q["bm_bed"] = q["surface"] - 400.0
    t = metrics.patch_terrain(q, min_radar=10)
    assert np.allclose(t.surf_bed_corr, 1.0) and np.allclose(t.ice_thickness_m, 400.0)
    assert metrics.patch_terrain(q, min_radar=10_000).surf_bed_corr.isna().all()   # too few radar pixels


def test_spearman_ci_and_holds_up_rule():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    s1 = metrics.spearman_ci(x, x ** 3, n_boot=200, seed=0)
    assert s1["rho"] == pytest.approx(1.0) and s1["lo"] == pytest.approx(1.0) and s1["n"] == 60
    y = x + rng.normal(size=60)
    assert metrics.spearman_ci(x, y, 200, 0) == metrics.spearman_ci(x, y, 200, 0)   # deterministic with the seed
    noise = metrics.spearman_ci(x, rng.normal(size=60), 200, 0)
    assert noise["lo"] < noise["rho"] < noise["hi"]
    pos = {"rho": 0.4, "lo": 0.2, "hi": 0.6}
    assert metrics.terrain_holds_up(pos, {"rho": 0.1, "lo": -0.2, "hi": 0.4})        # same sign in test
    assert not metrics.terrain_holds_up(pos, {"rho": -0.1, "lo": -0.3, "hi": 0.1})   # sign flips in test
    assert not metrics.terrain_holds_up({"rho": 0.1, "lo": -0.1, "hi": 0.3}, pos)    # pooled CI includes 0


def test_improvement_vs_terrain_png(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"split": ["val"] * 20 + ["test"] * 40, "improvement": rng.normal(0, 0.3, 60),
                       "n_points": rng.integers(5, 100, 60), "surf_bed_corr": rng.uniform(-0.5, 1, 60),
                       "ice_thickness_m": rng.uniform(100, 1500, 60)})
    st = {c: {k: metrics.spearman_ci(g[c], g.improvement, 100, 0)
              for k, g in (("pooled", df), ("val", df[df.split == "val"]), ("test", df[df.split == "test"]))}
          for c in ("surf_bed_corr", "ice_thickness_m")}
    plotting.improvement_vs_terrain(df, st, tmp_path / "t.png", holds={"surf_bed_corr": True, "ice_thickness_m": False})
    assert (tmp_path / "t.png").stat().st_size > 10_000


# --- poster final set (2026-11-28) ---------------------------------------------
def test_nice_z_range_round_ticks():
    zmin, zmax, n = plotting.nice_z_range(-2282, 767)
    assert (zmin, zmax, n) == (-3000.0, 1000.0, 3)            # ticks -3000, -1000, 1000
    zmin, zmax, n = plotting.nice_z_range(-180, 420)
    assert zmin <= -180 and zmax >= 420 and ((zmax - zmin) / (n - 1)) % 500 == 0


def test_fit_camera_distance_fits_every_corner():
    """Every box corner projects inside the view (scaled by fill) at the fitted distance,
    also at the end of an orbit."""
    b = (0, 16000, 0, 16000, -6000, 2000)
    for az in (30.0, 90.0):
        dist = plotting.fit_camera_distance(b, 30.0, 32.0, view_angle=30, aspect=0.9, fill=0.8, orbit_degrees=60)
        d = plotting._view_dir(az, 32.0)
        up = np.array([0, 0, 1.0]) - d[2] * d; up /= np.linalg.norm(up)
        right = np.cross(d, up)
        half = (np.array(b[1::2]) - np.array(b[0::2])) / 2
        tv = np.tan(np.radians(15)) * 0.8
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    v = np.array([sx, sy, sz]) * half
                    depth = dist - v @ d
                    assert abs(v @ up) / depth <= tv + 1e-9
                    assert abs(v @ right) / depth <= tv * 0.9 + 1e-9


def test_poster_final_figures_write_pngs(tmp_path):
    p, ens = toy(n=4)
    pp = metrics.per_patch({"SGS": ens, "Diffusion": ens[:, :, ::-1]}, p, CFG)
    paired = metrics.paired_difference(pp, CFG)
    p["surface"] = p["bm_bed"] + 800
    plotting.patch_panels_2d(p, 0, {"SGS": ens, "Diffusion": ens[:, ::-1]}, tmp_path / "a.png", dpi=60, title="t")
    plotting.method_diagram(tmp_path / "b.png", dpi=60)
    plotting.closeness_poster(paired, 0.10, 0.05, tmp_path / "c.png", dpi=60)
    pts = pd.DataFrame([
        {"label": "SGS gstatsim", "kind": "sgs_gstatsim", "steps": np.nan, "sec_per_realization": 4.0,
         "crps": 100, "crps_lo": 80, "crps_hi": 120, "speedup_vs_gstatsim": np.nan, "time_source": "t"},
        {"label": "SGS fast", "kind": "sgs_fast", "steps": np.nan, "sec_per_realization": 0.1,
         "crps": 100, "crps_lo": 80, "crps_hi": 120, "speedup_vs_gstatsim": np.nan, "time_source": "t"},
        {"label": "D 100", "kind": "diffusion", "steps": 100, "sec_per_realization": 0.5,
         "crps": 105, "crps_lo": 90, "crps_hi": 115, "speedup_vs_gstatsim": 8.0, "time_source": "t"},
        {"label": "D 1000", "kind": "diffusion_val", "steps": 1000, "sec_per_realization": 5.0,
         "crps": 104, "crps_lo": np.nan, "crps_hi": np.nan, "speedup_vs_gstatsim": 0.8, "time_source": "t"}])
    plotting.quality_vs_time_poster(pts, 0.10, tmp_path / "d.png", dpi=60, chosen_steps=100)
    for f in "abcd":
        assert (tmp_path / f"{f}.png").stat().st_size > 5_000


def line_patch(size=32):
    """A diagonal radar line from the north-east corner (visible, north half) into the
    hidden south half, plus scattered hidden noise pixels."""
    cond = np.full((size, size), np.nan); check = np.full((size, size), np.nan)
    for r in range(size):
        c = size - 1 - r
        (cond if r < size // 2 else check)[r, c] = 100.0 + r
    check[size // 2 + 3, 2] = check[size - 2, size - 3] = 5.0          # isolated hidden pixels
    return cond, check


def test_hidden_radar_transect_finds_the_line():
    cond, check = line_patch()
    L = metrics.hidden_radar_transect(check, cond)
    assert L is not None and L["n_hidden"] == 16 and L["n_visible"] >= 3
    assert abs(np.degrees(L["theta"]) % 180 - 135) < 3                    # down-left diagonal
    rows, cols, tp = metrics.transect_pixels(L, cond.shape)
    assert np.all(np.diff(tp) > 0) and len(rows) >= 30
    t, v = metrics.transect_radar(L, check)
    assert len(t) == 16 and np.all(np.diff(t) > 0)
    assert metrics.hidden_radar_transect(check, np.full_like(cond, np.nan)) is None   # needs visible radar


def test_poster_round2_figures_write_pngs(tmp_path):
    from bedml import pipeline
    cond, check = line_patch()
    rng = np.random.default_rng(0)
    n, size, R = 3, 32, 6
    truth = np.where(np.isfinite(cond), cond, np.where(np.isfinite(check), check, 50.0))
    p = {"cond_bed": np.repeat(cond[None], n, 0), "check_bed": np.repeat(check[None], n, 0),
         "surface": rng.normal(800, 50, (n, size, size)),
         "x": np.tile(np.arange(size) * RES, (n, 1)), "y": np.tile((np.arange(size) * -RES)[None], (n, 1))}
    ens = {"SGS": truth[None, None] + rng.normal(0, 30, (n, R, size, size)),
           "Diffusion": truth[None, None] + rng.normal(0, 40, (n, R, size, size))}
    L = metrics.hidden_radar_transect(check, cond)
    plotting.profile_poster(p, 0, ens, L, tmp_path / "a.png", dpi=60, title="t")
    _, rmse = plotting.pred_vs_obs_poster(p, ens, tmp_path / "b.png", dpi=60)
    assert 0 < rmse["SGS"] < rmse["Diffusion"]                             # 30 m vs 40 m noise, averaged
    curves, bins = pipeline.variogram_realizations(p, ens, n_real=4)
    assert curves["SGS"].shape == (4, len(bins) - 1)
    plotting.variogram_poster(curves, bins, tmp_path / "c.png", dpi=60)
    j = pipeline.training_figure_patch(p, ens["SGS"])
    assert 0 <= j < n
    plotting.sgs_training_poster(p, ens["SGS"], j, tmp_path / "d.png", dpi=60, note="n")
    st = rng.normal(0, 300, (3, size, size)); est = st.copy(); est[0] = np.nan
    plotting.denoising_strip_poster([-1, 1, 4], st, est, truth, 5, cond, p["x"][0], p["y"][0],
                                    tmp_path / "e.png", dpi=60, title="t")
    for f in "abcde":
        assert (tmp_path / f"{f}.png").stat().st_size > 5_000


def test_print_figures_have_exact_placed_size(tmp_path):
    """poster_print figures are drawn at exactly the size they are placed on the poster
    (300 dpi, no tight cropping), so their font sizes are the printed sizes."""
    from PIL import Image
    cond, check = line_patch()
    rng = np.random.default_rng(1)
    n, size, R = 2, 32, 5
    truth = np.where(np.isfinite(cond), cond, np.where(np.isfinite(check), check, 50.0))
    p = {"cond_bed": np.repeat(cond[None], n, 0), "check_bed": np.repeat(check[None], n, 0),
         "surface": rng.normal(800, 50, (n, size, size)),
         "x": np.tile(np.arange(size) * RES, (n, 1)), "y": np.tile((np.arange(size) * -RES)[None], (n, 1))}
    ens = {"SGS": truth[None, None] + rng.normal(0, 30, (n, R, size, size)),
           "Diffusion": truth[None, None] + rng.normal(0, 40, (n, R, size, size))}
    toy_p, toy_e = toy(n=4)
    paired = metrics.paired_difference(metrics.per_patch({"SGS": toy_e, "Diffusion": toy_e[:, :, ::-1]}, toy_p, CFG), CFG)
    L = metrics.hidden_radar_transect(check, cond)
    st = rng.normal(0, 300, (3, size, size)); est = st.copy(); est[0] = np.nan
    cases = {"a": (lambda f, sz: plotting.patch_print(p, 0, ens, sz, f, dpi=50), (12.0, 4.0)),
             "b": (lambda f, sz: plotting.profile_print(p, 0, ens, L, sz, f, dpi=50), (12.0, 3.0)),
             "c": (lambda f, sz: plotting.closeness_print(paired, sz, f, dpi=50), (8.0, 3.0)),
             "d": (lambda f, sz: plotting.denoising_print([-1, 1, 4], st, est, truth, 5, sz, f, dpi=50), (9.0, 4.5)),
             "e": (lambda f, sz: plotting.sgs_training_print(p, ens["SGS"], 0, sz, f, dpi=50), (9.0, 4.0))}
    for k, (fn, sz) in cases.items():
        f = tmp_path / f"{k}.png"
        fn(f, sz)
        assert Image.open(f).size == (round(sz[0] * 50), round(sz[1] * 50)), k
