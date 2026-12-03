"""
geostats.py -- STAGES 3-4: the geostatistical side                  (Labs 2-3)
==============================================================================
STAGE 3  fit_geomodel(train patches)  -> data/sgs/geomodel.pkl
         One model for the whole training region:
           trend      bed ~ a + b * surface      (links the bed to the surface)
           NST        normal score transform of the residuals (SGS assumes Gaussian)
           variogram  exponential, fitted with scikit-gstat on the normal scores

STAGE 4  simulate_patch(patch)  -> N SGS realizations honouring the hard data
           residual = bed - trend  ->  NST  ->  SGS  ->  inverse NST  ->  + trend

Why a SURFACE trend instead of Lab 2's coarsen-and-interpolate trend:
  1. it can be computed in hidden areas (the surface is known everywhere), so
     test patches get a sensible trend even where radar was withheld;
  2. it makes the SGS realizations depend on the surface, so a diffusion model
     trained on them has a real surface-bed relationship to learn.
  (Co-simulation, gstatsim's cosim_mm1, is a possible upgrade later.)

Why one pooled variogram instead of one per patch: a 32 x 32 patch holds only a
few dozen radar points, too few for a stable variogram. Pooling the whole
training region gives one robust fit. Coordinates stay absolute, so pairs from
distant patches simply fall beyond maxlag.

lab_style_variogram() redoes Lab 2's variogram exactly (coarsen-x10 trend of the
hard data, residuals in metres, no normal-score transform, same maxlag/n_lags) on
any box, so notebook 03 can put the project's fit next to the lab's. It is for
COMPARISON only; nothing in the pipeline uses it.

Two SGS engines, same maths (ordinary-kriging SGS, random path):
  "gstatsim"  gs.Interpolation.okrige_sgs, exactly as in Lab 3 (~4 s / 32x32 patch)
  "fast"      the numpy version below (~20x faster, isotropic only)
tests/test_geostats.py checks that both honour the data and agree statistically.
"""
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


@dataclass
class GeoModel:
    trend_a: float
    trend_b: float
    nst: QuantileTransformer
    vario: list                    # gstatsim format: [azimuth, nugget, major_range, minor_range, sill, vtype]
    k: int = 16
    radius: float = 20000.0
    info: dict = field(default_factory=dict)

    def trend(self, surface):
        return self.trend_a + self.trend_b * surface

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# STAGE 3: fit trend + normal score + variogram on pooled training data
# ---------------------------------------------------------------------------
def pooled_hard_data(patches):
    """All conditioning points of a split, with duplicates from overlapping windows removed."""
    N, H, W = patches["cond_bed"].shape
    X = np.repeat(patches["x"][:, None, :], H, axis=1)
    Y = np.repeat(patches["y"][:, :, None], W, axis=2)
    ok = np.isfinite(patches["cond_bed"])
    df = pd.DataFrame({"x": X[ok], "y": Y[ok], "z": patches["cond_bed"][ok], "surface": patches["surface"][ok]})
    return df.drop_duplicates(subset=["x", "y"]).reset_index(drop=True)


def fit_geomodel(train, cfg, seed=0):
    import skgstat as skg
    g = cfg["geostats"]
    df = pooled_hard_data(train)

    b, a = np.polyfit(df.surface, df.z, 1)              # bed ~ a + b * surface
    resid = (df.z - (a + b * df.surface)).values[:, None]

    nst = QuantileTransformer(n_quantiles=min(1000, len(resid)), output_distribution="normal",
                              subsample=200_000, random_state=seed).fit(resid)
    ns = nst.transform(resid).ravel()

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(df), min(g["max_points_for_variogram"], len(df)), replace=False)
    V = skg.Variogram(df[["x", "y"]].values[pick], ns[pick], model=g["variogram_model"],
                      maxlag=g["maxlag"], n_lags=g["n_lags"], normalize=False)
    rng_eff, sill, nugget = V.parameters[:3]             # scikit-gstat: [effective range, sill, nugget]
    vario = [0, float(nugget), float(rng_eff), float(rng_eff), float(sill + nugget),
             g["variogram_model"].capitalize()]
    info = {"n_points": len(df), "trend": f"bed = {a:.1f} + {b:.3f} * surface",
            "variogram": {"range_m": rng_eff, "sill": sill + nugget, "nugget": nugget},
            "experimental": {"lags": V.bins.tolist(), "gamma": V.experimental.tolist()}}
    return GeoModel(float(a), float(b), nst, vario, g["k_neighbors"], g["search_radius"], info)


def lab_style_variogram(ds, box, cfg, factor=10, seed=0):
    """Lab 2's variogram on one box of the region, for comparison with fit_geomodel.

    Lab 2 recipe: trend = hard data coarsened `factor` x `factor` (mean) and
    interpolated back linearly; residual = data - trend, in METRES (Lab 2/3
    did not normal-score transform); keep grounded ice / ice-free land (mask 1, 2);
    isotropic skgstat variogram, even bins, maxlag/n_lags from config (= Lab 2),
    exponential model. Returns a dict like GeoModel.info.

    Data = obs_bed (radar + exposed rock), the project's version of Lab 1's
    cond_bed. Differences from Lab 1's cond_bed: zero-thickness radar is dropped
    (D16) and the radar is read with radar_shift (D18). As in Lab 2, radar pixels
    whose coarse trend cell is empty get no trend (NaN) and are left out.
    """
    import skgstat as skg
    g = cfg["geostats"]
    sub = ds.sel(x=slice(box["xmin"], box["xmax"]), y=slice(box["ymax"], box["ymin"]))  # y runs north->south
    bed = sub["obs_bed"]
    trend = bed.coarsen(x=factor, y=factor, boundary="trim").mean().interp(x=bed.x, y=bed.y, method="linear")
    resid = (bed - trend).values
    ok = np.isin(sub["mask"].values, [1, 2]) & np.isfinite(resid)
    X, Y = np.meshgrid(sub.x.values, sub.y.values)
    xy, z = np.column_stack([X[ok], Y[ok]]).astype(float), resid[ok]
    if len(z) > g["max_points_for_variogram"]:          # big boxes: same subsampling as fit_geomodel
        pick = np.random.default_rng(seed).choice(len(z), g["max_points_for_variogram"], replace=False)
        xy, z = xy[pick], z[pick]
    V = skg.Variogram(xy, z, model=g["variogram_model"], bin_func="even",
                      maxlag=g["maxlag"], n_lags=g["n_lags"], normalize=False)
    rng_eff, sill, nugget = V.parameters[:3]
    return {"n_points": int(len(z)), "units": "m^2", "residual_std_m": float(np.std(z)),
            "variogram": {"range_m": float(rng_eff), "sill": float(sill + nugget), "nugget": float(nugget)},
            "experimental": {"lags": V.bins.tolist(), "gamma": V.experimental.tolist()}}


# ---------------------------------------------------------------------------
# Fast ordinary-kriging SGS (numpy)
# ---------------------------------------------------------------------------
def _cov(h, nugget, sill, rng_eff, vtype):
    structured = sill - nugget
    if vtype == "Gaussian":
        c = structured * np.exp(-3 * (h / rng_eff) ** 2)
    elif vtype == "Spherical":
        r = np.minimum(h / rng_eff, 1)
        c = structured * (1 - 1.5 * r + 0.5 * r ** 3)
    else:                                                # Exponential (gstatsim's convention)
        c = structured * np.exp(-3 * h / rng_eff)
    return c + nugget * (h == 0)


def sgs_fast(grid_xy, known, values, vario, k, radius, rng):
    """One SGS realization on grid_xy.

    known  : boolean array over grid nodes that hold data
    values : normal-score values at those nodes (len == known.sum())
    """
    _, nugget, rng_eff, _, sill, vtype = vario
    n = len(grid_xy)
    z = np.full(n, np.nan)
    z[known] = values
    filled = known.copy()
    for i in rng.permutation(np.flatnonzero(~known)):    # random path over unknown nodes
        idx = np.flatnonzero(filled)
        if idx.size:
            d = np.hypot(*(grid_xy[idx] - grid_xy[i]).T)
            near = d <= radius
            idx, d = idx[near], d[near]
        if idx.size == 0:                                # nothing nearby: unconditional draw
            z[i] = rng.normal(0, np.sqrt(sill))
        else:
            if idx.size > k:
                sel = np.argpartition(d, k)[:k]
                idx, d = idx[sel], d[sel]
            pts = grid_xy[idx]
            dd = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
            m = idx.size
            A = np.ones((m + 1, m + 1)); A[m, m] = 0
            A[:m, :m] = _cov(dd, nugget, sill, rng_eff, vtype)
            rhs = np.ones(m + 1)
            rhs[:m] = _cov(d, nugget, sill, rng_eff, vtype)
            sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
            w, mu = sol[:m], sol[m]
            mean = w @ z[idx]
            var = max(sill - w @ rhs[:m] - mu, 0.0)
            z[i] = rng.normal(mean, np.sqrt(var))
        filled[i] = True
    return z


# ---------------------------------------------------------------------------
# STAGE 4: SGS realizations for one patch
# ---------------------------------------------------------------------------
def simulate_patch(surface, cond_bed, x, y, geo, n_real, seed=0, engine="fast"):
    """N realizations (n_real, H, W) in metres that match cond_bed exactly where it exists."""
    H, W = surface.shape
    X, Y = np.meshgrid(x, y)
    grid_xy = np.column_stack([X.ravel(), Y.ravel()])
    trend = geo.trend(surface).ravel()
    known = np.isfinite(cond_bed).ravel()
    ns = geo.nst.transform((cond_bed.ravel()[known] - trend[known])[:, None]).ravel()

    rng = np.random.default_rng(seed)
    out = np.empty((n_real, H * W), dtype=np.float32)
    for r in range(n_real):
        if engine == "gstatsim":
            import gstatsim as gs
            df = pd.DataFrame({"X": grid_xy[known, 0], "Y": grid_xy[known, 1], "Z": ns})
            sim = gs.Interpolation.okrige_sgs(grid_xy, df, "X", "Y", "Z", geo.k, geo.vario,
                                              geo.radius, seed=int(rng.integers(1e9)), quiet=True)
        else:
            sim = sgs_fast(grid_xy, known, ns, geo.vario, geo.k, geo.radius, rng)
        res = geo.nst.inverse_transform(np.asarray(sim)[:, None]).ravel()
        res[known] = cond_bed.ravel()[known] - trend[known]       # exact data (undo NST clipping)
        out[r] = res + trend
    return out.reshape(n_real, H, W)


def simulate_split(patches, geo, n_real, cfg, seed=0, seeds=None):
    """SGS for every patch in a split, in parallel. Returns (N, n_real, H, W).
    Patch i uses seed + i, or seeds[i] if a list of seeds is given (M6 compare_region)."""
    from joblib import Parallel, delayed
    g = cfg["geostats"]
    N = len(patches["surface"])
    seeds = [seed + i for i in range(N)] if seeds is None else [int(s) for s in seeds[:N]]
    jobs = (delayed(simulate_patch)(patches["surface"][i], patches["cond_bed"][i], patches["x"][i],
                                    patches["y"][i], geo, n_real, seeds[i], g["engine"])
            for i in range(N))
    return np.stack(Parallel(n_jobs=g["n_jobs"])(jobs))
