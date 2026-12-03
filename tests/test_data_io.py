"""Tests for data_io (stage 1) on tiny synthetic files shaped like the real ones."""
import numpy as np
import xarray as xr

from bedml.data_io import alignment_check, load_radar_thickness


def _tiny_files(tmp_path, true_shift=(1, 1)):
    """A 41 x 41 'BedMachine' (pixel centres ending in 000, y descending) and a
    42 x 42 'radar' on the edge grid (ending in 250), built so that the radar
    lines up with BedMachine exactly at `true_shift`."""
    rng = np.random.default_rng(0)
    xs = np.arange(-10000, 10001, 500)
    ys = xs[::-1]
    T = (500 + 300 * rng.random((41, 41))).astype(np.float32)          # true thickness
    surface = (1000 + 50 * rng.random((41, 41))).astype(np.float32)
    bm = xr.Dataset({"surface": (("y", "x"), surface), "bed": (("y", "x"), surface - T),
                     "thickness": (("y", "x"), T), "mask": (("y", "x"), np.full((41, 41), 2, np.int8)),
                     "errbed": (("y", "x"), np.zeros((41, 41), np.float32))}, coords={"x": xs, "y": ys})
    bm.to_netcdf(tmp_path / "bm.nc")
    dy, dx = true_shift
    asc = np.full((42, 42), np.nan, np.float32)        # radar in ascending-y order (Lab 1 after its first flip)
    asc[dy:dy + 41, dx:dx + 41] = np.flipud(T)          # config orientation 'flipud' undoes this
    np.save(tmp_path / "radar.npy", np.flip(asc, axis=0))
    cfg = {"_root": tmp_path, "paths": {"bedmachine": "bm.nc", "radar": "radar.npy"},
           "radar_grid": {"xmin": -10250, "xmax": 10250, "ymin": -10250, "ymax": 10250, "res": 500},
           "radar_orientation": "flipud"}
    # interior box, so every -1/0/+1 shift stays on the radar grid
    return cfg, {"inner": {"xmin": -8250, "xmax": 8250, "ymin": -8250, "ymax": 8250}}


def test_alignment_check_finds_the_true_shift(tmp_path):
    cfg, boxes = _tiny_files(tmp_path, true_shift=(1, 1))
    df = alignment_check(cfg, boxes)
    best = df.loc[df.median_abs_m.idxmin()]
    assert (best.dy, best.dx) == (1, 1)
    assert best.median_abs_m < 1e-3
    assert len(df) == 9


def test_zero_shift_is_lab1_slicing(tmp_path):
    """shift=(0,0) must give exactly the Lab 1 slice (no behaviour change by default)."""
    cfg, _ = _tiny_files(tmp_path, true_shift=(0, 0))
    a = load_radar_thickness(cfg, -10250, 10250, -10250, 10250)
    full = np.load(tmp_path / "radar.npy")
    np.testing.assert_array_equal(a, np.flip(full, axis=0)[0:41, 0:41])


def test_shift_off_the_grid_is_an_error(tmp_path):
    import pytest
    cfg, _ = _tiny_files(tmp_path)
    with pytest.raises(ValueError, match="outside the radar grid"):
        load_radar_thickness(cfg, -10250, 10250, -10250, 10250, shift=(-1, 0))


def test_all_configs_have_identical_keys():
    """config.yaml, config_sample.yaml and the synthetic test config keep identical keys (two levels deep)."""
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1]
    a = yaml.safe_load(open(root / "config.yaml")); a.pop("demo", None)   # only the synthetic config sets `demo: true`
    for name in ["config_sample.yaml", "tests/synthetic_config.yaml"]:
        b = yaml.safe_load(open(root / name)); b.pop("demo", None)
        assert set(a) == set(b), name
        for k in a:
            if isinstance(a[k], dict) and isinstance(b[k], dict):
                assert set(a[k]) == set(b[k]), (name, k)


def test_lab1_comparison_reproduces_lab1_at_zero_shift(tmp_path):
    """A 'Lab 1 file' made with shift (0, 0) is matched exactly by the Lab 1 row."""
    from bedml.data_io import _load_bedmachine_box, apply_orientation, lab1_comparison
    cfg, boxes = _tiny_files(tmp_path, true_shift=(1, 1))
    b = boxes["inner"]
    bm = _load_bedmachine_box(cfg, b["xmin"], b["xmax"], b["ymin"], b["ymax"])
    thk = apply_orientation(load_radar_thickness(cfg, b["xmin"], b["xmax"], b["ymin"], b["ymax"]), "flipud")
    lab1 = bm.copy()
    lab1["radar_bed"] = (("y", "x"), bm["surface"].values - thk)
    lab1.to_netcdf(tmp_path / "lab1.nc")
    cfg["paths"]["lab1_meridian"] = "lab1.nc"
    cfg["region"] = {"lab1_box": b}
    cfg["radar_shift"] = [1, 1]
    table, maps = lab1_comparison(cfg)
    lab_row, proj_row = table.iloc[0], table.iloc[1]
    assert lab_row.identical_pixels == lab_row.pixels_compared > 0
    assert proj_row.median_abs_vs_bedmachine_m < 1e-3 < lab_row.median_abs_vs_bedmachine_m
    assert maps["project"].shape == maps["lab1"].shape


def test_split_summary_counts(tmp_path):
    import pandas as pd
    from bedml.patches import split_summary
    idx = pd.DataFrame({"split": ["train"] * 4 + ["test", "buffer"],
                        "row": [0, 0, 16, 32, 0, 0], "col": [0, 16, 0, 32, 64, 96]})
    np.savez(tmp_path / "patches_train.npz", surface=np.zeros((4, 32, 32)))
    np.savez(tmp_path / "patches_test.npz", surface=np.zeros((1, 32, 32)))
    cfg = {"_root": tmp_path, "paths": {"patches_dir": "."}, "patches": {"size": 32}}
    s = split_summary(cfg, idx).set_index("split")
    assert s.loc["train", "non_overlapping"] == 2          # (0,0) and (32,32) only
    assert s.loc["test", "saved_patches"] == 1 and s.loc["val", "saved_patches"] == 0


def test_alignment_heatmaps_draws(tmp_path):
    import pandas as pd
    from bedml.plotting import alignment_heatmaps
    df = pd.DataFrame([{"box": b, "dy": dy, "dx": dx, "median_abs_m": abs(dy - 1) + abs(dx - 1) + 1.0}
                       for b in ["a", "b"] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    alignment_heatmaps(df, tmp_path / "h.png", current=(1, 1))
    assert (tmp_path / "h.png").exists()


def test_alignment_summary_picks_best():
    import pandas as pd
    from bedml.data_io import alignment_summary
    df = pd.DataFrame([{"box": "a", "dy": dy, "dx": dx, "median_abs_m": 10 + abs(dy - 1) + abs(dx - 1)}
                       for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    s = alignment_summary(df, (1, 1)).iloc[0]
    assert s.best_shift == (1, 1) and s.lab1_0_0_m == 12 and s.change_vs_lab1_pct < 0
