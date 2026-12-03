"""
test_pipeline.py -- checks on patches, diffusion and metrics      run:  pytest tests/
=====================================================================================
These guard the things that would silently ruin the results:
  * no test patch overlaps (or sits next to) a training patch   -> no leakage
  * test patches have hidden radar to score on, and models can't see it
  * the diffusion model's shapes and scaling round-trip correctly
  * the metrics give the right answer on cases where we know the answer
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from bedml.config import load_config
from bedml.demo_data import make_demo_region
from bedml import patches as P
from bedml import metrics
from bedml.diffusion import UNet, GaussianDiffusion, ResidualScaler

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo():
    cfg = load_config(ROOT / "tests" / "synthetic_config.yaml")
    ds = make_demo_region(cfg)
    df = P.assign_splits(P.find_windows(ds, cfg), cfg)
    return cfg, ds, df, P.extract_patches(ds, df, cfg)


def test_no_leakage_between_train_and_test(demo):
    cfg, _, df, _ = demo
    gap = cfg["patches"]["buffer_px"] * cfg["radar_grid"]["res"]
    train, test = df[df.split == "train"], df[df.split == "test"]
    assert len(train) and len(test)
    for _, t in test.iterrows():
        dx = np.maximum(0, np.maximum(train.x_min - t.x_max, t.x_min - train.x_max))
        dy = np.maximum(0, np.maximum(train.y_min - t.y_max, t.y_min - train.y_max))
        assert np.all((dx >= gap - 1e-6) | (dy >= gap - 1e-6))   # separated by >= buffer in x or y


def test_held_out_radar_is_hidden(demo):
    _, _, _, arrays = demo
    test = arrays["test"]
    check = np.isfinite(test["check_bed"])
    assert check.any(axis=(1, 2)).all()                       # every test patch has something to score
    assert not np.any(check & np.isfinite(test["cond_bed"]))  # ...and the models never see it


def test_unet_and_sampler_shapes():
    unet = UNet(base_channels=16)
    diff = GaussianDiffusion(unet, timesteps=5)
    cond = torch.zeros(3, 3, 32, 32)
    assert unet(torch.zeros(3, 4, 32, 32), torch.zeros(3, dtype=torch.long)).shape == (3, 1, 32, 32)
    assert diff.sample(cond).shape == (3, 1, 32, 32)


def test_residual_scaler_round_trip():
    s = ResidualScaler(trend_a=-800, trend_b=1.3, resid_std=250, surf_std=300)
    surface = np.random.default_rng(0).uniform(200, 1500, (2, 32, 32))
    bed = surface - 600
    np.testing.assert_allclose(s.unscale_bed(s.scale_bed(bed, surface), surface), bed, rtol=1e-6)


def test_metrics_on_known_cases():
    rng = np.random.default_rng(0)
    truth = rng.normal(0, 100, (4, 8, 8))
    patches = {"check_bed": truth, "x": np.tile(np.arange(8) * 500.0, (4, 1)),
               "y": np.tile(np.arange(8) * 500.0, (4, 1))}
    perfect = metrics.score_method(truth[:, None], patches)
    assert perfect["rmse_mean"] < 1e-9

    # Ensemble drawn from the right distribution: coverage ~90%, spread/skill ~1
    ens = truth[:, None] + rng.normal(0, 50, (4, 400, 8, 8))
    honest = metrics.score_method(ens - rng.normal(0, 50, (4, 1, 8, 8)), patches)
    assert 0.8 < honest["coverage"] < 0.97
    assert 0.8 < honest["spread_skill"] < 1.25
