"""download_data.py: clear failure while the Zenodo record is TBD; checksums cover every file."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts/download_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fails_clearly_while_record_is_tbd(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["zenodo_record"] = "TBD"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/download_data.py"), "--config", str(tmp_path / "config.yaml")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "not published yet" in r.stderr


def test_every_file_has_a_checksum_and_a_known_folder():
    d = _module()
    assert len(d.FILES) == 7
    for name, (key, _sub, size, md5) in d.FILES.items():
        assert key in ("interim_dir", "sgs_dir", "results_dir") and size > 0 and len(md5) == 32, name
