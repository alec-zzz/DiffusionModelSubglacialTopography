"""
test_tools.py -- dry runs, log files and small-data training     run:  pytest tests/
=====================================================================================
  * --max-patches rewrites ONLY the output folders, into *_dryrun folders, and
    never changes the original settings          -> dry runs can't overwrite real results
  * a dry run keeps the FIRST N patches          -> same patches/seeds as the real run
  * a dry run of stages patches -> sgs on the demo writes only to the dry-run tree
  * run_log copies printed lines and tracebacks into logs/<time>_<name>.log
"""
from pathlib import Path

import numpy as np
import pytest

from bedml import patches as P
from bedml import pipeline
from bedml.config import apply_dry_run, load_config, resolve_path
from bedml.runlog import run_log

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["config.yaml", "config_sample.yaml", "tests/synthetic_config.yaml"])
def test_dry_run_redirects_only_outputs(name):
    cfg = load_config(ROOT / name)
    dry = apply_dry_run(cfg, 5)
    assert dry["_max_patches"] == 5 and "_max_patches" not in cfg           # original untouched
    for key in ("patches_dir", "sgs_dir", "results_dir"):
        assert dry["paths"][key] != cfg["paths"][key]
        assert "_dryrun" in dry["paths"][key]
    for key in ("interim_dir", "bedmachine", "radar", "course_dir", "logs_dir"):
        assert dry["paths"][key] == cfg["paths"][key]                       # inputs + region shared


def test_dry_run_folder_names():
    cfg = load_config(ROOT / "config.yaml")
    dry = apply_dry_run(cfg, 1)["paths"]
    assert dry["patches_dir"] == "data_dryrun/patches"
    assert dry["results_dir"] == "results_dryrun"
    demo = apply_dry_run(load_config(ROOT / "tests" / "synthetic_config.yaml"), 1)["paths"]
    assert demo["sgs_dir"] == "demo_output/data_dryrun/sgs"
    with pytest.raises(ValueError):
        apply_dry_run(cfg, 0)


def test_first_n_keeps_the_first_patches():
    arrays = {"surface": np.arange(10)[:, None], "index": np.arange(10) + 100}
    out = P.first_n(arrays, 3)
    assert out["index"].tolist() == [100, 101, 102]
    assert P.first_n(arrays, None) is arrays
    assert len(P.first_n(arrays, 50)["index"]) == 10                       # N larger than split: keep all


def test_dry_run_pipeline_writes_only_to_dryrun_tree(tmp_path):
    cfg = load_config(ROOT / "tests" / "synthetic_config.yaml")
    cfg["_root"] = str(tmp_path)                    # all relative paths now resolve inside tmp_path
    cfg["geostats"]["n_jobs"] = 1
    quiet = lambda *a, **k: None
    pipeline.run(cfg, "region", log=quiet)
    dry = apply_dry_run(cfg, 3)
    pipeline.run(dry, "patches,geomodel,sgs", log=quiet)

    real = tmp_path / "demo_output" / "data"
    assert not (real / "patches").exists() and not (real / "sgs").exists()   # nothing in the real tree
    for split in ("train", "test"):
        p = P.load_patches(dry, split)
        assert len(p["surface"]) == 3
        sims = np.load(resolve_path(dry, "sgs_dir") / f"sgs_{split}.npz")["sims"]
        assert sims.shape[0] == 3
        known = np.isfinite(p["cond_bed"])
        assert np.allclose(sims[:, 0][known], p["cond_bed"][known])           # hard data honoured


def test_run_log_writes_output_and_errors(tmp_path, capsys):
    cfg = {"_root": str(tmp_path), "paths": {"logs_dir": "logs"}}
    with run_log(cfg, "stage a,b") as path:
        print("hello from the run")
    text = path.read_text()
    assert "hello from the run" in text and "finished:" in text
    assert "stage-a-b" in path.name
    assert "hello from the run" in capsys.readouterr().out                   # still shown live

    with pytest.raises(RuntimeError):
        with run_log(cfg, "broken") as path2:
            raise RuntimeError("boom")
    text = path2.read_text()
    assert "RuntimeError: boom" in text and "FAILED:" in text


def test_run_log_survives_writes_after_close(tmp_path, capsys):
    """M5 regression: colorama (imported by skgstat during a run) keeps a reference
    to sys.stdout = our _Tee and writes through it at exit, after the file is closed."""
    import sys
    from bedml.runlog import RunLog
    cfg = {"_root": str(tmp_path), "paths": {"logs_dir": "logs"}}
    real_out, real_err = sys.stdout, sys.stderr
    with run_log(cfg, "atexit") as path:
        held = sys.stdout                       # what colorama would wrap
    assert sys.stdout is real_out and sys.stderr is real_err   # streams restored
    held.write("written after the run\n")        # used to raise ValueError (closed file)
    held.flush()
    assert "written after the run" in capsys.readouterr().out
    assert "written after the run" not in path.read_text()

    rl = RunLog(tmp_path / "logs" / "twice.log")
    rl.close()
    rl.close()                                   # second close is a no-op
    assert sys.stdout is real_out


def test_training_works_with_fewer_pairs_than_one_batch():
    """Bug found by the first --max-patches 5 demo run: 5 patches x 4 realizations
    = 20 pairs < batch_size 32, and drop_last=True gave 0 batches -> ZeroDivisionError."""
    from bedml.diffusion import train_model
    from bedml.geostats import GeoModel
    rng = np.random.default_rng(0)
    surface = rng.uniform(500, 1500, (2, 32, 32)).astype(np.float32)
    train = {"surface": surface, "cond_bed": np.full_like(surface, np.nan), "mask": np.full_like(surface, 2)}
    train["cond_bed"][:, ::8, ::8] = surface[:, ::8, ::8] - 600
    sims = (surface[:, None] - 600 + rng.normal(0, 50, (2, 3, 32, 32))).astype(np.float32)
    geo = GeoModel(trend_a=-600.0, trend_b=1.0, nst=None, vario=[])   # only the trend is used
    cfg = {"diffusion": {"seed": 0, "batch_size": 32, "base_channels": 8, "timesteps": 5,
                         "schedule": "cosine", "prediction": "eps", "lr": 1e-3, "epochs": 2}}
    _, _, losses = train_model(train, sims, geo, cfg, log=lambda *a: None)
    assert len(losses) == 2 and np.all(np.isfinite(losses))
