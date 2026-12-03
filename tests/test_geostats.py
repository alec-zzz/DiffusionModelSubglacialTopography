"""
test_geostats.py -- checks on the SGS side            run:  pytest tests/
===============================================================================
1. Every SGS realization matches the hard data exactly (the defining property of
   conditional simulation).
2. The fast numpy engine and gstatsim (Lab 3's library) produce statistically
   similar realizations, so using "fast" for speed doesn't change the science.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import QuantileTransformer

from bedml.geostats import GeoModel, simulate_patch


def toy_patch(n=16, seed=0):
    """Small patch: smooth bed, surface above it, two radar lines."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    x = np.arange(n) * 500.0
    y = np.arange(n)[::-1] * 500.0
    bed = gaussian_filter(rng.normal(size=(n, n)), 2) * 800
    surface = bed + 800
    cond = np.full((n, n), np.nan)
    cond[4, :] = bed[4, :]
    cond[:, 11] = bed[:, 11]
    return surface, cond, x, y


def toy_geomodel(cond, surface):
    resid = (cond - (surface - 800))[np.isfinite(cond)][:, None]
    nst = QuantileTransformer(n_quantiles=len(resid), output_distribution="normal").fit(resid)
    return GeoModel(trend_a=-800.0, trend_b=1.0, nst=nst,
                    vario=[0, 0.0, 3000.0, 3000.0, 1.0, "Exponential"], k=12, radius=10000.0)


@pytest.mark.parametrize("engine", ["fast", "gstatsim"])
def test_realizations_honour_data(engine):
    surface, cond, x, y = toy_patch()
    geo = toy_geomodel(cond, surface)
    sims = simulate_patch(surface, cond, x, y, geo, n_real=2, seed=1, engine=engine)
    known = np.isfinite(cond)
    assert sims.shape == (2, *surface.shape)
    assert np.all(np.isfinite(sims))
    np.testing.assert_allclose(sims[:, known], np.broadcast_to(cond[known], (2, known.sum())), atol=1e-3)


def test_engines_agree_statistically():
    surface, cond, x, y = toy_patch(seed=3)
    geo = toy_geomodel(cond, surface)
    unknown = ~np.isfinite(cond)
    fast = simulate_patch(surface, cond, x, y, geo, n_real=6, seed=1, engine="fast")[:, unknown]
    lab3 = simulate_patch(surface, cond, x, y, geo, n_real=6, seed=1, engine="gstatsim")[:, unknown]
    # Same mean and spread within sampling noise (generous: only 6 realizations each)
    assert abs(fast.mean() - lab3.mean()) < 0.5 * lab3.std()
    assert 0.6 < fast.std(0).mean() / lab3.std(0).mean() < 1.6


def test_lab_style_variogram_recovers_a_known_range():
    """lab_style_variogram (Lab 2's recipe) runs on an xarray box and finds a
    range of the right size for a field with a known ~3 km correlation length."""
    import xarray as xr
    from scipy.ndimage import gaussian_filter
    from bedml.geostats import lab_style_variogram
    rng = np.random.default_rng(0)
    n = 120
    x = np.arange(n) * 500.0 + 250
    y = (np.arange(n) * 500.0 + 250)[::-1]                          # row 0 = north
    field = gaussian_filter(rng.normal(size=(n, n)), 3) * 1000        # sigma 3 px = 1.5 km
    ds = xr.Dataset({"obs_bed": (("y", "x"), field), "mask": (("y", "x"), np.full((n, n), 2))},
                    coords={"x": x, "y": y})
    cfg = {"geostats": {"variogram_model": "exponential", "maxlag": 20000, "n_lags": 20,
                        "max_points_for_variogram": 3000}}
    out = lab_style_variogram(ds, {"xmin": x[0], "xmax": x[-1], "ymin": y[-1], "ymax": y[0]}, cfg)
    assert out["n_points"] == 3000 and out["units"] == "m^2"
    assert 1000 < out["variogram"]["range_m"] < 10000
