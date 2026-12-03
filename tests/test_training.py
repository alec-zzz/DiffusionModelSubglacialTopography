"""
test_training.py -- M4: training that survives long runs        run:  pytest tests/test_training.py
====================================================================================================
Tiny U-Net (8 channels, 10 noise steps) on synthetic 16 x 16 patches, on the CPU
(BEDML_DEVICE=cpu: MPS is not bit-for-bit deterministic). Checks:
  * killed-and-resumed training is IDENTICAL to an uninterrupted run
  * a checkpoint made with other settings is refused; fresh=True starts over
  * last.pt / best.pt / loss.csv are written completely, with no leftovers
  * EMA: warm-up follows the model early on; EMA weights differ from raw ones
  * the val loss uses fixed noise (same weights -> same number)
  * the overfit setting really drives the loss down
  * n_realizations_per_patch uses the FIRST n realizations of each patch
  * the lr schedule (warm-up + cosine to 10%) has the right shape and resumes exactly
"""
import numpy as np
import pandas as pd
import pytest
import torch

from bedml import diffusion as D
from bedml import metrics
from bedml.geostats import GeoModel

QUIET = lambda *a, **k: None


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("BEDML_DEVICE", "cpu")


def toy(n=4, r=3, size=16, seed=0):
    rng = np.random.default_rng(seed)
    surface = rng.uniform(500, 1500, (n, size, size)).astype(np.float32)
    cond = np.full_like(surface, np.nan)
    cond[:, ::4, ::4] = surface[:, ::4, ::4] - 600
    patches = {"surface": surface, "cond_bed": cond}
    sims = (surface[:, None] - 600 + rng.normal(0, 50, (n, r, size, size))).astype(np.float32)
    return patches, sims


def toy_cfg(epochs=4, **kw):
    d = {"seed": 0, "batch_size": 4, "base_channels": 8, "timesteps": 10, "schedule": "cosine",
         "prediction": "eps", "lr": 1e-3, "epochs": epochs, "ema_decay": 0.999, "grad_clip": 1.0,
         "n_realizations_per_patch": 2, "best_by": "val_loss",
         "lr_schedule": "cosine", "lr_warmup_steps": 3, "lr_min_frac": 0.1}
    d.update(kw)
    return {"diffusion": d}


GEO = GeoModel(trend_a=-600.0, trend_b=1.0, nst=None, vario=[])      # only the trend is used


def ctrl_c_after(epoch):
    """A log callback that interrupts training right after `epoch` is saved, exactly
    like Ctrl+C or a crash: same settings, last.pt already on disk."""
    def log(msg):
        if f"epoch {epoch}/" in msg:
            raise KeyboardInterrupt
    return log


def test_resume_after_interrupt_is_identical(tmp_path):
    train, sims = toy()
    val, sgs_val = toy(n=2, r=4, seed=1)
    full, _, l_full = D.train_model(train, sims, GEO, toy_cfg(4), ckpt_dir=tmp_path / "a",
                                    val=val, sgs_val=sgs_val, log=QUIET)
    # interrupted after epoch 2 (same 4-epoch settings), then the same command again
    with pytest.raises(KeyboardInterrupt):
        D.train_model(train, sims, GEO, toy_cfg(4), ckpt_dir=tmp_path / "b", val=val, sgs_val=sgs_val,
                      log=ctrl_c_after(2))
    assert len(pd.read_csv(tmp_path / "b" / "loss.csv")) == 2
    msgs = []
    res, _, l_res = D.train_model(train, sims, GEO, toy_cfg(4), ckpt_dir=tmp_path / "b",
                                  val=val, sgs_val=sgs_val, log=msgs.append)
    assert any("continuing at epoch 3" in m for m in msgs)
    assert l_res == l_full                                              # bit-identical losses
    for (k, a), b in zip(full.model.state_dict().items(), res.model.state_dict().values()):
        assert torch.equal(a, b), k
    a = pd.read_csv(tmp_path / "a" / "loss.csv"); b = pd.read_csv(tmp_path / "b" / "loss.csv")
    assert list(b.columns) == ["epoch", "train_loss", "val_loss", "seconds", "lr"]
    assert b.epoch.tolist() == [1, 2, 3, 4]                             # no duplicated rows
    assert np.array_equal(a[["train_loss", "val_loss", "lr"]].values, b[["train_loss", "val_loss", "lr"]].values)


def test_changed_settings_refused_and_fresh_restarts(tmp_path):
    train, sims = toy()
    D.train_model(train, sims, GEO, toy_cfg(1), ckpt_dir=tmp_path, log=QUIET)
    with pytest.raises(RuntimeError, match="--fresh"):
        D.train_model(train, sims, GEO, toy_cfg(2, lr=5e-4), ckpt_dir=tmp_path, log=QUIET)
    msgs = []
    D.train_model(train, sims, GEO, toy_cfg(2, lr=5e-4), ckpt_dir=tmp_path, fresh=True, log=msgs.append)
    assert not any("resuming" in m for m in msgs)
    assert pd.read_csv(tmp_path / "loss.csv").epoch.tolist() == [1, 2]
    # more epochs is NOT a different run: it continues
    D.train_model(train, sims, GEO, toy_cfg(3, lr=5e-4), ckpt_dir=tmp_path, log=QUIET)
    assert len(pd.read_csv(tmp_path / "loss.csv")) == 3


def test_fingerprint_ignores_unset_settings():
    """Bug found in the M4 demo: adding an optional setting (steps_per_epoch=None)
    changed the fingerprint of an otherwise identical run, and the error listed no
    changed setting. Unset entries must not count; real changes must be named."""
    base = {"lr": 1e-3, "epochs_unused": 1}
    assert D.fingerprint(base) == D.fingerprint({**base, "steps_per_epoch": None})
    assert D.fingerprint(base) != D.fingerprint({**base, "steps_per_epoch": 10})
    assert D.settings_diff(base, {**base, "steps_per_epoch": 10}) == {"steps_per_epoch": (None, 10)}
    assert D.settings_diff({**base, "old_key": 3}, base) == {"old_key": (3, None)}


def test_checkpoint_files_complete_and_loadable(tmp_path):
    train, sims = toy()
    val, sgs_val = toy(n=2, r=4, seed=1)
    D.train_model(train, sims, GEO, toy_cfg(2), ckpt_dir=tmp_path, val=val, sgs_val=sgs_val, log=QUIET)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pt", "last.pt", "loss.csv"]   # no *.tmp
    last = torch.load(tmp_path / "last.pt", weights_only=False)
    for key in ("model", "ema", "optimizer", "epoch", "rng", "scaler", "fingerprint", "history"):
        assert key in last
    best = torch.load(tmp_path / "best.pt", weights_only=False)
    assert best["weights"] == "ema" and best["best_by"] == "val_loss"
    df = pd.read_csv(tmp_path / "loss.csv")
    assert best["epoch"] == int(df.epoch[df.val_loss.idxmin()])
    model, scaler = D.load_checkpoint(tmp_path / "best.pt")
    ens = D.sample_ensembles(model, scaler, train, 2, log=QUIET)
    known = np.isfinite(train["cond_bed"])
    assert ens.shape == (4, 2, 16, 16) and np.allclose(ens[:, 0][known], train["cond_bed"][known])


def test_ema_warmup_tracks_model_early_and_differs_later():
    """Each step shrinks every weight by 10% (p <- 0.9 p). After 3 steps the
    warmed-up EMA is within ~3% of the model; a plain 0.999 EMA would still sit
    ~37% away, at the random initial weights."""
    torch.manual_seed(0)
    net = D.UNet(base_channels=8)
    ema = D.EMA(net, decay=0.999)
    init = {k: v.clone() for k, v in net.state_dict().items()}
    assert ema.current_decay() == pytest.approx(0.1)                    # step 0: (1+0)/(10+0)
    for _ in range(3):
        with torch.no_grad():
            for prm in net.parameters():
                prm.mul_(0.9)
        ema.update(net)
    raw = net.state_dict()
    rel = lambda a: max(float((a[k] - raw[k]).norm() / raw[k].norm()) for k in raw if raw[k].norm() > 0)
    assert rel(ema.shadow) < 0.05, f"EMA should follow the model during warm-up ({rel(ema.shadow):.3f})"
    assert rel(init) > 0.3                                               # where a no-warm-up EMA would be
    assert ema.current_decay() == pytest.approx(4 / 13)
    assert any(not torch.equal(ema.shadow[k], raw[k]) for k in raw)     # an average, not a copy


def test_trained_ema_differs_from_raw(tmp_path):
    train, sims = toy()
    model, _, _ = D.train_model(train, sims, GEO, toy_cfg(3), ckpt_dir=tmp_path, log=QUIET)
    raw = model.model.state_dict()
    assert any(not torch.equal(model.ema.shadow[k], raw[k]) for k in raw)
    best = torch.load(tmp_path / "best.pt", weights_only=False)["model"]
    assert all(torch.equal(best[k], model.ema.shadow[k]) for k in raw) or \
        torch.load(tmp_path / "best.pt", weights_only=False)["epoch"] < 3   # best.pt holds EMA weights


def test_val_loss_uses_fixed_noise():
    val, sgs_val = toy(n=2, r=4, seed=1)
    scaler = D.ResidualScaler.fit(GEO, sgs_val, val["surface"])
    vs = D.FixedValSet(D.TrainingPairs(val, sgs_val, scaler, augment=False), timesteps=10, seed=0)
    torch.manual_seed(0)
    diff = D.GaussianDiffusion(D.UNet(base_channels=8), 10)
    a = D.fixed_val_loss(diff, vs, batch_size=3)
    torch.randn(100)                                                     # global RNG moves on...
    b = D.fixed_val_loss(diff, vs, batch_size=5)                         # ...and batch size changes
    assert a == pytest.approx(b, rel=1e-6)


def test_overfit_drives_loss_down(tmp_path):
    train, sims = toy(n=4, r=1)
    cfg = toy_cfg(150, n_realizations_per_patch=1, lr=3e-3, batch_size=4)
    _, _, losses = D.train_model(train, sims, GEO, cfg, ckpt_dir=tmp_path, augment=False, log=QUIET)
    assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:5])


def test_pairs_use_first_n_realizations_scaled_per_item():
    train, sims = toy(n=3, r=4)
    scaler = D.ResidualScaler.fit(GEO, sims, train["surface"])
    pairs = D.TrainingPairs(train, sims, scaler, augment=False, n_per_patch=2)
    assert len(pairs) == 6
    for k in range(6):
        i, j = divmod(k, 2)
        expected = scaler.scale_bed(sims[i, j], train["surface"][i])
        assert np.allclose(pairs[k][0][0].numpy(), expected, atol=1e-5)
    with pytest.raises(ValueError):
        D.TrainingPairs(train, sims, scaler, n_per_patch=5)


def test_overfit_metrics():
    t = np.zeros((1, 2, 4, 4)); t[0, 1] = 10.0
    s = np.full((1, 1, 4, 4), 9.0)
    assert metrics.nearest_target_rmse(s, t)[0, 0] == pytest.approx(1.0)
    assert metrics.between_realization_rmse(t) == pytest.approx(10.0)


def test_lr_schedule_shape():
    f = lambda step: D.lr_factor(step, total_steps=100, schedule="cosine", warmup_steps=10, min_frac=0.1)
    warm = [f(k) for k in range(10)]
    assert warm[0] == pytest.approx(0.1) and warm[-1] == pytest.approx(1.0)
    assert all(b > a for a, b in zip(warm, warm[1:]))                   # rising during warm-up
    decay = [f(k) for k in range(10, 101)]
    assert all(b <= a for a, b in zip(decay, decay[1:]))                # then never rising
    assert f(55) == pytest.approx(0.55)                                 # cosine midpoint: (1 + 0.1) / 2
    assert f(100) == pytest.approx(0.1) and f(500) == pytest.approx(0.1)   # floor at 10%, never below
    assert D.lr_factor(7, 100, "constant") == 1.0
    with pytest.raises(ValueError):
        D.lr_factor(0, 100, "linear")


def test_resume_restores_scheduler(tmp_path):
    """Interrupted after 2 of 4 epochs: the resumed run must pick the lr curve up
    where it stopped (not restart the warm-up) and end at lr_min_frac x lr."""
    train, sims = toy()                         # 4 patches x 2 realizations / batch 4 = 2 steps per epoch
    with pytest.raises(KeyboardInterrupt):
        D.train_model(train, sims, GEO, toy_cfg(4), ckpt_dir=tmp_path, log=ctrl_c_after(2))
    assert torch.load(tmp_path / "last.pt", weights_only=False)["scheduler"]["last_epoch"] == 4   # 2 x 2 steps
    D.train_model(train, sims, GEO, toy_cfg(4), ckpt_dir=tmp_path, log=QUIET)
    lr = pd.read_csv(tmp_path / "loss.csv").lr.values
    expected = [1e-3 * D.lr_factor(2 * (e + 1), 8, "cosine", 3, 0.1) for e in range(4)]   # lr after each epoch
    assert lr == pytest.approx(expected)                                # one unbroken 8-step curve
    assert lr[-1] == pytest.approx(1e-4)                                # 10% of lr at the end
    assert torch.load(tmp_path / "last.pt", weights_only=False)["scheduler"]["last_epoch"] == 8
