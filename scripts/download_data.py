"""
download_data.py -- fetch the large processed files from Zenodo into the right folders
=====================================================================================
    python scripts/download_data.py                    # all 7 files (~411 MB), skips files already present
    python scripts/download_data.py --only sgs_test.npz diffusion_test_steps100.npz
    python scripts/download_data.py --record 1234567   # override zenodo_record from config.yaml
    python scripts/download_data.py --list             # what would be downloaded where

GitHub cannot hold these files (some exceed 100 MB), so they are archived on Zenodo.
The record number is `zenodo_record` in config.yaml. Every file is checked against
the md5 checksum below (computed from the files that produced the published
results), so a broken or altered download is refused, and never unpickled.

After downloading, every stage after `sgs` runs on the full data without the raw
BedMachine/Bedmap3 files, e.g.
    python scripts/run_pipeline.py --config config.yaml --stages evaluate,figures --split test
The trained model (best.pt) is in the repository (sample_data/); it is copied to
results/checkpoints/ if that folder has none, so the sample stage works too.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bedml.config import load_config, resolve_path

# file name -> (config path key, sub-folder, size in bytes, md5)
FILES = {
    "region.nc":                   ("interim_dir", "",          166_265_585, "b5121bea9526e1f77fa54d2bfa695677"),
    "geomodel.pkl":                ("sgs_dir",     "",               17_272, "f7f2447341138685e14af1913182471a"),
    "sgs_train.npz":               ("sgs_dir",     "",          174_773_040, "15fe8d0112ada8b8aa85ece92f474a6c"),
    "sgs_val.npz":                 ("sgs_dir",     "",            6_511_654, "68f747bbbf31b6b774224890f1246f71"),
    "sgs_test.npz":                ("sgs_dir",     "",           28_424_557, "cd5bab134a59678ade6dfed29ed05972"),
    "diffusion_val_steps100.npz":  ("results_dir", "ensembles",   6_504_035, "e07646f1161992e9638f743c6425e57f"),
    "diffusion_test_steps100.npz": ("results_dir", "ensembles",  28_370_704, "92bcfe192a00cd5ed252119465d5aade"),
}
URL = "https://zenodo.org/records/{record}/files/{name}?download=1"


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def destination(cfg, name):
    key, sub, _, _ = FILES[name]
    folder = resolve_path(cfg, key) / sub
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def download(url, dest, size):
    """Stream to dest.part, then rename, so an interrupted download never looks finished."""
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "peninsula-bed-ml-downloader"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        done = 0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            print(f"\r    {done / 1e6:7.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    part.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--record", help="Zenodo record number (default: zenodo_record in the config)")
    ap.add_argument("--only", nargs="+", choices=sorted(FILES), help="download only these files")
    ap.add_argument("--force", action="store_true", help="download again even if a valid file exists")
    ap.add_argument("--list", action="store_true", help="show the files and destinations, download nothing")
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = args.only or list(FILES)

    if args.list:
        for n in names:
            print(f"  {n:30s} {FILES[n][2] / 1e6:8.1f} MB -> {destination(cfg, n).relative_to(ROOT)}")
        return

    record = str(args.record or cfg.get("zenodo_record") or "TBD").strip()
    if record.upper() == "TBD" or not record.isdigit():
        sys.exit("The Zenodo record is not published yet: zenodo_record in config.yaml is "
                 f"{record!r}.\nOnce the record exists, set `zenodo_record: <number>` in config.yaml "
                 "(or pass --record <number>) and run this again.\nWithout the download you can still run "
                 "the quick demo (python scripts/run_quick_demo.py) on the bundled sample data.")

    failed = []
    for n in names:
        dest, (_, _, size, md5) = destination(cfg, n), FILES[n]
        if dest.exists() and not args.force:
            if md5sum(dest) == md5:
                print(f"  {n}: already present and verified")
                continue
            print(f"  {n}: present but checksum differs, downloading again")
        print(f"  {n} -> {dest.relative_to(ROOT)}")
        try:
            download(URL.format(record=record, name=n), dest, size)
        except (urllib.error.URLError, OSError) as e:
            print(f"    FAILED: {e}")
            failed.append(n)
            continue
        if md5sum(dest) != md5:
            bad = dest.with_name(dest.name + ".bad")
            dest.replace(bad)
            print(f"    FAILED: md5 mismatch (kept as {bad.name} for inspection)")
            failed.append(n)
        else:
            print("    md5 ok")

    ck = resolve_path(cfg, "results_dir") / "checkpoints"
    sample_ck = ROOT / "sample_data/results/checkpoints/best.pt"
    if not (ck / "best.pt").exists() and sample_ck.exists():
        ck.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sample_ck, ck / "best.pt")
        print(f"  best.pt copied from sample_data/ -> {(ck / 'best.pt').relative_to(ROOT)}")

    if failed:
        sys.exit(f"\n{len(failed)} file(s) failed: {', '.join(failed)}. Run the same command again to retry.")
    print("\nAll files verified.")


if __name__ == "__main__":
    main()
