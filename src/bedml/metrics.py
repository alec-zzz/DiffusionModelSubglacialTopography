"""
metrics.py -- STAGE 7: score ensembles against HELD-OUT radar
=============================================================
Everything is measured only at check_bed pixels: radar that no method saw.
Each method provides an ensemble (N_patches, R, H, W). Single maps such as
BedMachine are treated as an ensemble of one.

Per method we report:
  rmse_mean    RMSE of the ensemble mean               (is it centred right?)
  crps         continuous ranked probability score    (accuracy AND spread; lower = better)
  coverage     share of held-out radar inside the 5-95% band   (target ~0.90)
  spread_skill mean ensemble std / RMSE                (~1 = honest uncertainty)
  roughness    RMS slope of realizations / RMS slope of radar, along radar lines
               (1 = as rough as reality, <1 = too smooth, >1 = too noisy)
  time_s       seconds per realization (filled in by the pipeline)

M6 (D27): per_patch -> additive sums per patch (and per distance bin); pooled ->
the summary metrics from those sums; bootstrap_ci -> 95% CIs over patches;
paired_difference -> diffusion - SGS on the same resampled patches, with the
PRE-REGISTERED closeness verdict; by_distance -> the same per distance bin.
M6 extra (D29, exploratory, NOT pre-registered): patch_terrain -> per-patch
surface-vs-visible-radar-bed correlation and mean ice thickness; crps_improvement
-> per-patch (SGS - Diffusion) / SGS; spearman_ci -> Spearman rho with a bootstrap
CI over patches; terrain_holds_up -> the rule fixed before looking at the result.

NOTE on BedMachine: it was built from ALL radar, including the held-out lines,
so its score is an optimistic reference, not a fair competitor.
"""
import numpy as np
import pandas as pd


def _check_points(patches):
    return np.isfinite(patches["check_bed"])


def roughness_ratio(ens, truth, ok):
    """RMS slope of realizations / RMS slope of held-out radar, over adjacent radar pixels.

    ens (N, R, H, W), truth (N, H, W), ok (N, H, W) = held-out radar pixels.
    """
    d_true, d_ens = [], []
    pairs = [(np.s_[:, :-1, :], np.s_[:, 1:, :]), (np.s_[:, :, :-1], np.s_[:, :, 1:])]  # along y, along x
    for a, b in pairs:
        both = ok[a] & ok[b]
        if not both.any():
            continue
        d_true.append((truth[b] - truth[a])[both])
        de = ens[:, :, 1:, :] - ens[:, :, :-1, :] if a[1] == slice(None, -1) else ens[:, :, :, 1:] - ens[:, :, :, :-1]
        d_ens.append(np.moveaxis(de, 1, -1)[both].ravel())
    if not d_true:
        return np.nan
    return float(np.sqrt(np.mean(np.concatenate(d_ens) ** 2)) / np.sqrt(np.mean(np.concatenate(d_true) ** 2)))


def score_method(ens, patches, interval=(5, 95)):
    """ens: (N, R, H, W) in metres."""
    import properscoring as ps
    ok = _check_points(patches)
    truth = patches["check_bed"]
    vals = np.moveaxis(ens, 1, -1)[ok]                   # (n_points, R)
    obs = truth[ok]
    mean = vals.mean(1)
    lo, hi = np.percentile(vals, interval, axis=1)
    rmse = np.sqrt(np.mean((mean - obs) ** 2))
    R = ens.shape[1]
    return {
        "n_points": int(ok.sum()), "n_realizations": R,
        "rmse_mean": rmse,
        "mae_mean": np.mean(np.abs(mean - obs)),
        "crps": float(np.mean(ps.crps_ensemble(obs, vals))) if R > 1 else float(np.mean(np.abs(mean - obs))),
        "coverage": float(np.mean((obs >= lo) & (obs <= hi))) if R > 1 else np.nan,
        "spread_skill": float(vals.std(1).mean() / rmse) if R > 1 else np.nan,
        "roughness": roughness_ratio(ens, truth, ok),
    }


def evaluate(ensembles, patches, cfg):
    """ensembles: {method_name: (N, R, H, W)} -> summary DataFrame (one row per method)."""
    interval = tuple(cfg["evaluation"]["interval"])
    rows = [{"method": name, **score_method(ens, patches, interval)} for name, ens in ensembles.items()]
    return pd.DataFrame(rows)


def semivariogram_at_checks(values, patches, bins):
    """Experimental semivariogram from held-out pixels, pairs taken within each patch.

    values: (N, H, W) field to evaluate at check pixels (truth or one realization).
    """
    ok = _check_points(patches)
    gam, cnt = np.zeros(len(bins) - 1), np.zeros(len(bins) - 1)
    for i in range(len(ok)):
        r, c = np.nonzero(ok[i])
        if len(r) < 2:
            continue
        x, y = patches["x"][i][c], patches["y"][i][r]
        z = values[i][r, c]
        d = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
        dz2 = 0.5 * (z[:, None] - z[None]) ** 2
        iu = np.triu_indices(len(z), 1)
        h, g = d[iu], dz2[iu]
        idx = np.digitize(h, bins) - 1
        for b in range(len(bins) - 1):
            m = idx == b
            gam[b] += g[m].sum(); cnt[b] += m.sum()
    with np.errstate(invalid="ignore"):
        return gam / cnt


# ---------------------------------------------------------------------------
# M4 overfit check (training data, NOT held-out radar: a debugging check only)
# ---------------------------------------------------------------------------
def nearest_target_rmse(samples, targets):
    """For each sample, RMSE (m) to the CLOSEST of the SGS targets of the same patch.

    samples (N, S, H, W), targets (N, R, H, W) -> (N, S). A model that has
    memorised its training data reproduces one of the R targets, so this should
    be much smaller than between_realization_rmse.
    """
    d = samples[:, :, None] - targets[:, None]                       # (N, S, R, H, W)
    return np.sqrt((d ** 2).mean(axis=(-2, -1))).min(axis=2)


def between_realization_rmse(targets):
    """Median RMSE (m) between two different SGS realizations of the same patch:
    how far apart 'different but equally likely' beds are (the overfit yardstick)."""
    N, R = targets.shape[:2]
    if R < 2:
        return float("nan")
    vals = [np.sqrt(((targets[:, a] - targets[:, b]) ** 2).mean(axis=(-2, -1)))
            for a in range(R) for b in range(a + 1, R)]
    return float(np.median(np.concatenate(vals)))


def recommend_steps(table, crps_tol=0.05, coverage_tol=0.05):
    """M5: pick the FASTEST sampling-steps setting that is about as good as the slowest.

    table: one row per steps setting (columns steps, crps, coverage, sec_per_realization).
    Reference = the setting with the most steps. A setting qualifies if its CRPS is at
    most (1 + crps_tol) x the reference CRPS and its coverage is within coverage_tol of
    the reference coverage. Returns (steps, reason).
    """
    t = table.sort_values("steps")
    ref = t.iloc[-1]
    ok = t[(t.crps <= ref.crps * (1 + crps_tol)) & ((t.coverage - ref.coverage).abs() <= coverage_tol)]
    best = ok.sort_values("sec_per_realization").iloc[0] if len(ok) else ref
    reason = (f"{int(best.steps)} steps: CRPS {best.crps:.1f} m vs {ref.crps:.1f} m at {int(ref.steps)} steps "
              f"(tolerance +{100 * crps_tol:.0f}%), coverage {best.coverage:.2f} vs {ref.coverage:.2f}, "
              f"{ref.sec_per_realization / best.sec_per_realization:.1f}x faster than {int(ref.steps)} steps")
    return int(best.steps), reason


# ---------------------------------------------------------------------------
# M6: per-patch sums -> pooled metrics, bootstrap CIs over patches, paired
# differences (diffusion - SGS) with the pre-registered closeness verdict, and
# metrics by distance to the nearest visible data (D27).
#
# Why sums? Every metric above is a function of a few SUMS over hidden points
# (squared error, |error|, CRPS, points inside the band, ensemble std, roughness
# slopes). Store those sums per patch and any set of patches gives exactly the
# pooled metric: the full set reproduces summary_<split>.csv, and a bootstrap
# resample of patches is the same metric on a resampled set of patches.
# ---------------------------------------------------------------------------
SUM_COLS = ["n_points", "sse", "sae", "crps_sum", "covered", "std_sum",
            "rough_ens_sq", "rough_ens_n", "rough_true_sq", "rough_true_n"]
METRICS = ["rmse_mean", "mae_mean", "crps", "coverage", "spread_skill", "roughness"]
METRIC_LABELS = {"rmse_mean": "RMSE of mean (m)", "mae_mean": "MAE of mean (m)", "crps": "CRPS (m)",
                 "coverage": "5-95% coverage", "spread_skill": "spread / skill", "roughness": "roughness ratio"}


def _eval_cfg(cfg):
    e = (cfg or {}).get("evaluation", {})
    return {"interval": tuple(e.get("interval", (5, 95))), "n_boot": int(e.get("bootstrap_n", 1000)),
            "seed": int(e.get("bootstrap_seed", 0)), "ci": float(e.get("ci", 95)),
            "bins_km": list(e.get("distance_bins_km", [0, 4, 8, 16])),
            "margin": float(e.get("closeness_margin", 0.10)), "gap": float(e.get("closeness_gap", 0.05))}


def ideal_coverage(interval=(5, 95)):
    """Coverage a perfectly calibrated ensemble would have: 0.90 for the 5-95% band."""
    return (interval[1] - interval[0]) / 100


def distance_to_visible(patches):
    """(N, H, W) distance in metres from every pixel to the nearest VISIBLE data
    (finite cond_bed) in the same patch. Each method only sees its own patch, so
    distance is measured inside the patch. A patch without visible data -> inf."""
    from scipy.ndimage import distance_transform_edt
    cond = patches["cond_bed"]
    res = float(abs(patches["x"][0][1] - patches["x"][0][0]))
    out = np.full(cond.shape, np.inf, dtype=np.float64)
    for i in range(len(cond)):
        known = np.isfinite(cond[i])
        if known.any():
            out[i] = distance_transform_edt(~known) * res
    return out


def _roughness_sums(ens, truth, ok):
    """Per patch: sum of squared slopes (realizations, radar) and their counts,
    over adjacent pairs of held-out radar pixels (the sums behind roughness_ratio)."""
    N, R = ens.shape[:2]
    out = {k: np.zeros(N) for k in ("rough_ens_sq", "rough_ens_n", "rough_true_sq", "rough_true_n")}
    for axis in (1, 2):                                     # along y, along x (patch arrays are (N, H, W))
        sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3
        sl_a[axis] = slice(None, -1); sl_b[axis] = slice(1, None)
        both = ok[tuple(sl_a)] & ok[tuple(sl_b)]
        dt = np.where(both, truth[tuple(sl_b)] - truth[tuple(sl_a)], 0.0)
        de = np.diff(ens, axis=axis + 1)                    # (N, R, ...) slope of every realization
        de = np.where(both[:, None], de, 0.0)
        n = both.sum((1, 2))
        out["rough_true_sq"] += (dt.astype(np.float64) ** 2).sum((1, 2))
        out["rough_true_n"] += n
        out["rough_ens_sq"] += (de.astype(np.float64) ** 2).sum((1, 2, 3))
        out["rough_ens_n"] += n * R
    return out


def per_patch(ensembles, patches, cfg=None):
    """Additive sums per (method, patch, distance bin) at the held-out radar.

    ensembles: {method: (N, R, H, W)}. Returns a long DataFrame with columns
    method, patch, bin (\"all\" or e.g. \"0-4 km\"), the SUM_COLS sums, and the
    readable per-patch metrics (METRICS). Roughness sums are filled on the \"all\"
    rows only (slopes join two pixels, which may sit in different bins).
    Points farther than the last bin edge appear in a bin called \">16 km\".
    """
    import properscoring as ps
    e = _eval_cfg(cfg)
    ok = _check_points(patches)
    truth = patches["check_bed"]
    N = len(truth)
    pid = np.nonzero(ok)[0]
    obs = truth[ok].astype(np.float64)
    dist_km = distance_to_visible(patches)[ok] / 1000
    edges = np.asarray(e["bins_km"], float)
    labels = [f"{edges[k]:g}-{edges[k + 1]:g} km" for k in range(len(edges) - 1)] + [f">{edges[-1]:g} km"]
    b = np.clip(np.digitize(dist_km, edges) - 1, 0, None)          # bin index; len(edges)-1 = beyond last edge
    rows = []
    for name, ens in ensembles.items():
        vals = np.moveaxis(ens, 1, -1)[ok].astype(np.float64)      # (n_points, R)
        R = vals.shape[1]
        mean = vals.mean(1)
        err = mean - obs
        if R > 1:
            lo, hi = np.percentile(vals, e["interval"], axis=1)
            crps = ps.crps_ensemble(obs, vals)
            covered = ((obs >= lo) & (obs <= hi)).astype(float)
            std = vals.std(1)
        else:                                                      # single map (BedMachine): CRPS = |error|
            crps, covered, std = np.abs(err), np.full_like(err, np.nan), np.full_like(err, np.nan)
        point = {"n_points": np.ones_like(err), "sse": err ** 2, "sae": np.abs(err), "crps_sum": crps,
                 "covered": covered, "std_sum": std}
        rough = _roughness_sums(ens, truth, ok)
        for bin_name, sel in [("all", np.ones_like(b, bool))] + [(labels[k], b == k) for k in range(len(labels))]:
            sums = {k: np.bincount(pid[sel], weights=v[sel], minlength=N) if not np.isnan(v).all()
                    else np.full(N, np.nan) for k, v in point.items()}
            for k in ("rough_ens_sq", "rough_ens_n", "rough_true_sq", "rough_true_n"):
                sums[k] = rough[k] if bin_name == "all" else np.zeros(N)
            df = pd.DataFrame(sums)
            df.insert(0, "bin", bin_name); df.insert(0, "patch", np.arange(N)); df.insert(0, "method", name)
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out = out[(out.bin == "all") | (out.n_points > 0) | (out.bin != labels[-1])]   # drop empty '>16 km' rows
    met = _metrics_from_sums({c: out[c].to_numpy(float) for c in SUM_COLS})
    for m in METRICS:
        out[m] = met[m]
    return out.reset_index(drop=True)


def _metrics_from_sums(s):
    """Metrics from summed columns (numbers or arrays of equal shape)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.asarray(s["n_points"], float)
        rmse = np.sqrt(s["sse"] / n)
        return {"rmse_mean": rmse, "mae_mean": s["sae"] / n, "crps": s["crps_sum"] / n,
                "coverage": s["covered"] / n, "spread_skill": (s["std_sum"] / n) / rmse,
                "roughness": np.sqrt(s["rough_ens_sq"] / s["rough_ens_n"]) / np.sqrt(s["rough_true_sq"] / s["rough_true_n"])}


def pooled(df):
    """Pooled metrics of a set of per-patch rows (one method, one bin) -> dict.
    For the full set this equals score_method (test)."""
    return {k: float(v) for k, v in _metrics_from_sums({c: df[c].to_numpy(float).sum() for c in SUM_COLS}).items()}


def _sums_matrix(pp, method, bin_name, patch_ids):
    """(P,) arrays of every sum for one method/bin, aligned to patch_ids (missing -> 0)."""
    d = pp[(pp.method == method) & (pp.bin == bin_name)].set_index("patch").reindex(patch_ids)
    return {c: d[c].fillna(0.0).to_numpy(float) if not d[c].isna().all() else np.full(len(patch_ids), np.nan)
            for c in SUM_COLS}


def bootstrap_indices(n_patches, n_boot=1000, seed=0):
    """(n_boot, n_patches) patch indices drawn with replacement; ONE draw shared by
    every method so differences are paired."""
    return np.random.default_rng(seed).integers(0, n_patches, size=(n_boot, n_patches))


def _boot(sums, idx):
    """Metric arrays (n_boot,) for resamples idx of the per-patch sums."""
    return _metrics_from_sums({c: v[idx].sum(1) for c, v in sums.items()})


def _patches_with_points(pp):
    a = pp[pp.bin == "all"]
    return np.sort(a[a.n_points > 0].patch.unique())


def bootstrap_ci(pp, cfg=None, bin_name="all"):
    """95% CIs over patches for every method and metric (one bin).
    Returns method, metric, value (pooled, = summary), lo, hi, n_patches."""
    e = _eval_cfg(cfg)
    ids = _patches_with_points(pp)
    idx = bootstrap_indices(len(ids), e["n_boot"], e["seed"])
    q = [(100 - e["ci"]) / 2, 100 - (100 - e["ci"]) / 2]
    rows = []
    for method in pp.method.unique():
        sums = _sums_matrix(pp, method, bin_name, ids)
        value = _metrics_from_sums({c: v.sum() for c, v in sums.items()})
        boot = _boot(sums, idx)
        for m in METRICS:
            b = boot[m]
            lo, hi = (np.nanpercentile(b, q) if np.isfinite(b).any() else (np.nan, np.nan))
            rows.append({"method": method, "bin": bin_name, "metric": m, "value": float(value[m]),
                         "lo": float(lo), "hi": float(hi), "n_patches": len(ids),
                         "n_points": float(sums["n_points"].sum())})
    return pd.DataFrame(rows)


def paired_difference(pp, cfg=None, a="Diffusion", b="SGS"):
    """Paired differences a - b with 95% CIs (same resampled patches for both) and
    the PRE-REGISTERED closeness verdict (D27).

    RMSE, MAE, CRPS: relative difference (a - b) / b; close if the CI upper end < +margin.
    coverage, spread/skill: gap difference |a - ideal| - |b - ideal|; close if CI upper end <= gap.
    roughness: gap difference reported, verdict 'not pre-registered'.
    """
    e = _eval_cfg(cfg)
    ids = _patches_with_points(pp)
    idx = bootstrap_indices(len(ids), e["n_boot"], e["seed"])
    q = [(100 - e["ci"]) / 2, 100 - (100 - e["ci"]) / 2]
    sa, sb = _sums_matrix(pp, a, "all", ids), _sums_matrix(pp, b, "all", ids)
    va = _metrics_from_sums({c: v.sum() for c, v in sa.items()})
    vb = _metrics_from_sums({c: v.sum() for c, v in sb.items()})
    ba, bb = _boot(sa, idx), _boot(sb, idx)
    ideal = {"coverage": ideal_coverage(e["interval"]), "spread_skill": 1.0, "roughness": 1.0}
    rows = []
    for m in METRICS:
        if m in ideal:
            kind, f = "gap", (lambda x, y, t=ideal[m]: np.abs(x - t) - np.abs(y - t))
            thr = e["gap"]
        else:
            kind, f, thr = "relative", (lambda x, y: (x - y) / y), e["margin"]
        diff, boot = float(f(va[m], vb[m])), f(ba[m], bb[m])
        lo, hi = np.nanpercentile(boot, q)
        if m == "roughness":
            verdict = "not pre-registered"
        elif kind == "relative":
            verdict = "close" if hi < thr else "not close"
        else:
            verdict = "close" if hi <= thr else "not close"
        rows.append({"metric": m, "kind": kind, f"value_{a}": float(va[m]), f"value_{b}": float(vb[m]),
                     "diff": diff, "lo": float(lo), "hi": float(hi), "threshold": thr,
                     "ci_excludes_0": bool(lo > 0 or hi < 0), "verdict": verdict, "n_patches": len(ids)})
    return pd.DataFrame(rows)


def by_distance(pp, cfg=None):
    """CIs per distance bin for every method: method, bin, n_points, and for each
    metric value / lo / hi (wide), in bin order. '>16 km' points are listed but
    the figure leaves them out."""
    bins = [x for x in pp.bin.unique() if x != "all"]
    out = []
    for bn in bins:
        ci = bootstrap_ci(pp, cfg, bn)
        for method, g in ci.groupby("method", sort=False):
            row = {"method": method, "bin": bn, "n_points": int(g.n_points.iloc[0])}
            for _, r in g.iterrows():
                if r.metric == "roughness":
                    continue
                row[r.metric] = r.value; row[f"{r.metric}_lo"] = r.lo; row[f"{r.metric}_hi"] = r.hi
            out.append(row)
    return pd.DataFrame(out)


def evaluation_tables(ensembles, patches, cfg):
    """Everything stage_evaluate writes for M6: per_patch, ci, paired (if SGS and
    Diffusion are both present) and by_distance DataFrames."""
    pp = per_patch(ensembles, patches, cfg)
    ci = bootstrap_ci(pp, cfg)
    paired = paired_difference(pp, cfg) if {"SGS", "Diffusion"} <= set(ensembles) else pd.DataFrame()
    return {"per_patch": pp, "ci": ci, "paired": paired, "by_distance": by_distance(pp, cfg)}


# ---------------------------------------------------------------------------
# M6 extra (D29): where does diffusion beat SGS?  Exploratory, not pre-registered.
# ---------------------------------------------------------------------------
def patch_terrain(patches, min_radar=30):
    """Per-patch terrain descriptors: DataFrame patch, surf_bed_corr, ice_thickness_m.

    surf_bed_corr: Pearson correlation between the surface and the radar bed at the
    VISIBLE radar pixels only (cond_bed where mask == 2), so it never uses the hidden
    points the CRPS is scored on; NaN with fewer than min_radar pixels or a flat patch.
    ice_thickness_m: mean of surface - BedMachine bed (a descriptor, like the
    coastline on the map; BedMachine is never a model input or target)."""
    surf, cond, mask = patches["surface"], patches["cond_bed"], patches["mask"]
    rows = []
    for i in range(len(surf)):
        ok = np.isfinite(cond[i]) & (mask[i] == 2) & np.isfinite(surf[i])
        r = np.nan
        if ok.sum() >= min_radar and surf[i][ok].std() > 1 and cond[i][ok].std() > 1:
            r = float(np.corrcoef(surf[i][ok], cond[i][ok])[0, 1])
        thick = float(np.nanmean(np.clip(surf[i] - patches["bm_bed"][i], 0, None)))
        rows.append({"patch": i, "surf_bed_corr": r, "ice_thickness_m": thick})
    return pd.DataFrame(rows)


def crps_improvement(pp, a="Diffusion", b="SGS"):
    """Per-patch CRPS improvement of a over b, (CRPS_b - CRPS_a) / CRPS_b, from the
    'all' rows of per_patch. Positive = a better. DataFrame patch, crps_<a>, crps_<b>,
    n_points, improvement (patches without hidden points are dropped)."""
    g = pp[(pp.bin == "all") & pp.method.isin([a, b])]
    w = g.pivot(index="patch", columns="method", values="crps_sum")
    n = g[g.method == b].set_index("patch").n_points
    w = w[n > 0]
    out = pd.DataFrame({"patch": w.index, f"crps_{a}": (w[a] / n[w.index]).values,
                        f"crps_{b}": (w[b] / n[w.index]).values, "n_points": n[w.index].values})
    out["improvement"] = (out[f"crps_{b}"] - out[f"crps_{a}"]) / out[f"crps_{b}"]
    return out.reset_index(drop=True)


def spearman_ci(x, y, n_boot=1000, seed=0, ci=95):
    """Spearman rho of (x, y) with a percentile bootstrap CI over the pairs (patches).
    NaN pairs are dropped first. Returns dict rho, lo, hi, n."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return {"rho": np.nan, "lo": np.nan, "hi": np.nan, "n": int(len(x))}
    rho = float(spearmanr(x, y)[0])
    idx = bootstrap_indices(len(x), n_boot, seed)
    boots = np.array([spearmanr(x[k], y[k])[0] for k in idx])
    a = (100 - ci) / 2
    lo, hi = np.nanpercentile(boots, [a, 100 - a])
    return {"rho": rho, "lo": float(lo), "hi": float(hi), "n": int(len(x))}


def terrain_holds_up(pooled_stat, test_stat):
    """D29 rule, fixed BEFORE looking at the result: the relationship holds up if the
    pooled (val + test) Spearman CI excludes 0 AND the test patches alone have the same
    sign (so it is not just 'val box vs test box')."""
    if not np.isfinite(pooled_stat["rho"]) or not np.isfinite(test_stat["rho"]):
        return False
    excl = pooled_stat["lo"] > 0 or pooled_stat["hi"] < 0
    return bool(excl and np.sign(test_stat["rho"]) == np.sign(pooled_stat["rho"]))


# ---------------------------------------------------------------------------
# Poster round 2: a straight transect along hidden radar (figure 08_profile_test)
# ---------------------------------------------------------------------------
def _runs(t, max_gap):
    """(start, end) index pairs of runs in sorted t with steps <= max_gap."""
    br = np.nonzero(np.diff(t) > max_gap)[0]
    return list(zip(np.r_[0, br + 1], np.r_[br, len(t) - 1]))


def hidden_radar_transect(check, cond, tol=0.75, max_gap=1.6, angle_step=2.0, min_visible=3):
    """Longest straight run of hidden radar whose flight line continues into radar the
    methods saw (so the profile shows where the line leaves the visible data).

    Pixel coordinates p = (col, row); a line is direction u = (cos th, sin th) and
    offset s = p . n with n = (-sin th, cos th); a pixel is on it if |p . n - s| <= tol.
    A run allows gaps up to max_gap pixels. The transect is the run of ANY radar
    (hidden or visible) along the line that contains the hidden run; it must hold at
    least min_visible visible pixels. Returns None if no line qualifies, else a dict:
    theta, offset, t0, t1 (transect extent along u, pixels), h0, h1 (hidden run),
    n_hidden, n_visible."""
    hid, vis = np.isfinite(check), np.isfinite(cond)
    rh, ch = np.nonzero(hid)
    rv, cv = np.nonzero(vis)
    PH, PV = np.c_[ch, rh].astype(float), np.c_[cv, rv].astype(float)
    best = None
    for th in np.radians(np.arange(0, 180, angle_step)):
        u, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        sh, th_ = PH @ n, PH @ u
        sv, tv = PV @ n, PV @ u
        for off in np.unique(np.round(sh * 4) / 4):
            mh = np.abs(sh - off) <= tol
            if mh.sum() < 3:
                continue
            mv = np.abs(sv - off) <= tol
            if mv.sum() < min_visible:
                continue
            t_all = np.r_[th_[mh], tv[mv]]
            is_h = np.r_[np.ones(mh.sum(), bool), np.zeros(mv.sum(), bool)]
            o = np.argsort(t_all, kind="stable")
            t_all, is_h = t_all[o], is_h[o]
            for a, b in _runs(t_all, max_gap):            # runs of any radar along the line
                seg_t, seg_h = t_all[a:b + 1], is_h[a:b + 1]
                if not seg_h.any() or seg_h.all() or (~seg_h).sum() < min_visible:
                    continue
                tt = seg_t[seg_h]
                for c0, c1 in _runs(tt, max_gap):          # hidden runs inside it
                    L, cnt = tt[c1] - tt[c0], c1 - c0 + 1
                    key = (round(float(L), 6), int(cnt))
                    if best is None or key > best[0]:
                        best = (key, dict(theta=float(th), offset=float(off), t0=float(seg_t[0]),
                                          t1=float(seg_t[-1]), h0=float(tt[c0]), h1=float(tt[c1]),
                                          n_hidden=int(cnt), n_visible=int((~seg_h).sum())))
    return None if best is None else best[1]


def transect_pixels(line, shape, step=0.5):
    """Pixels (rows, cols) under the transect, sampled every `step` pixels along it
    (nearest pixel, consecutive duplicates dropped), with t (pixels along the line)."""
    th, off = line["theta"], line["offset"]
    u, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    t = np.arange(line["t0"], line["t1"] + 1e-9, step)
    p = t[:, None] * u + off * n
    cols, rows = np.clip(np.round(p[:, 0]).astype(int), 0, shape[1] - 1), np.clip(np.round(p[:, 1]).astype(int), 0, shape[0] - 1)
    keep = np.r_[True, (np.diff(rows) != 0) | (np.diff(cols) != 0)]
    rows, cols = rows[keep], cols[keep]
    tp = np.c_[cols, rows].astype(float) @ u
    return rows, cols, tp


def transect_radar(line, values, tol=0.75):
    """Radar pixels of `values` (H, W, NaN = none) on the line: (t, value), sorted by t."""
    th, off = line["theta"], line["offset"]
    u, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    r, c = np.nonzero(np.isfinite(values))
    P = np.c_[c, r].astype(float)
    m = (np.abs(P @ n - off) <= tol) & (P @ u >= line["t0"] - 1e-9) & (P @ u <= line["t1"] + 1e-9)
    t, v = (P @ u)[m], values[r[m], c[m]]
    o = np.argsort(t)
    return t[o], v[o]
