"""
demo_data.py -- STAGE 1* (tests only): a synthetic stand-in for the real region
================================================================================
Builds a 96 x 96 km region near Meridian Glacier's coordinates with exactly the
variables data_io.load_region() returns. Everything downstream (patches, SGS,
diffusion, metrics, figures) can't tell the difference, so the tests exercise
the real code paths (used when the config sets `demo: true`, as
tests/synthetic_config.yaml does).

The terrain is made to look loosely Peninsula-like:
  * multi-scale rough bedrock with a deep glacial trough
  * a smoother ice surface draped over it
  * mountain tops poking through the ice  -> ice-free rock (mask 1)
  * a strip of ocean along the south edge  -> mask 0
  * ~10 straight "flight lines" of radar with 10 m noise

None of these numbers are real. They only exist to test the pipeline.
"""
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

from .data_io import add_derived_variables

DEMO_X_EDGE = -2_200_250       # west edge of the synthetic region (m)
DEMO_Y_EDGE = 976_250          # north edge (m)


def _noise(shape, sigma, rng):
    f = gaussian_filter(rng.normal(size=shape), sigma)
    return f / f.std()


def make_demo_region(cfg, n=192, res=500, seed=0):
    rng = np.random.default_rng(seed)
    x = DEMO_X_EDGE + res / 2 + np.arange(n) * res          # pixel centres, west -> east
    y = DEMO_Y_EDGE - res / 2 - np.arange(n) * res          # north -> south (descending, like BedMachine)
    X, Y = np.meshgrid(np.arange(n), np.arange(n))
    xn, yn = X / (n - 1), Y / (n - 1)

    # --- bedrock: several length scales of roughness + regional slope + trough ---
    bed = sum(w * _noise((n, n), s, rng) for s, w in [(30, 700), (12, 350), (5, 150), (2, 40)])
    bed += 900 * (1 - xn)                                   # high plateau to the west
    d = np.abs((Y - 0.55 * n) - 0.35 * (X - 0.5 * n)) / np.hypot(1, 0.35)
    bed -= 900 * np.exp(-(d / 10) ** 2)                     # glacial trough (~5 km half-width)

    # --- ice surface: smooth drape over the bed ---
    surface = gaussian_filter(bed, 8) + 350 + 250 * (1 - xn)
    thickness = surface - bed

    # --- mask: ice-free where ice would be thin, ocean along the south edge ---
    mask = np.full((n, n), 2, dtype=np.int8)
    ice_free = thickness < 120
    mask[ice_free] = 1
    surface = np.where(ice_free, bed, surface)
    ocean = (yn > 0.92) & (xn < 0.6)
    mask[ocean] = 0
    surface = np.where(ocean, 0.0, surface)
    thickness = np.where(mask == 2, surface - bed, 0.0)

    # --- radar flight lines (grounded ice only), 10 m measurement noise ---
    radar = np.full((n, n), np.nan)
    for _ in range(10):
        x0, y0 = rng.uniform(0, n, 2)
        ang = rng.uniform(0, np.pi)
        t = np.arange(-1.5 * n, 1.5 * n, 0.5)
        cols = np.round(x0 + t * np.cos(ang)).astype(int)
        rows = np.round(y0 + t * np.sin(ang)).astype(int)
        ok = (cols >= 0) & (cols < n) & (rows >= 0) & (rows < n)
        radar[rows[ok], cols[ok]] = bed[rows[ok], cols[ok]]
    radar += rng.normal(0, 10, radar.shape)
    radar[mask != 2] = np.nan

    f32 = lambda a: a.astype(np.float32)
    ds = xr.Dataset(
        {"surface": (("y", "x"), f32(surface)),
         "bed": (("y", "x"), f32(bed)),
         "thickness": (("y", "x"), f32(thickness)),
         "mask": (("y", "x"), mask),
         "errbed": (("y", "x"), np.full((n, n), 100, np.float32)),
         "radar_bed": (("y", "x"), f32(radar))},
        coords={"x": x, "y": y},
        attrs={"note": "SYNTHETIC demo data -- not real topography"})
    ds = add_derived_variables(ds, cfg)
    ds["in_region"][:] = True                               # whole demo box counts as region
    return ds
