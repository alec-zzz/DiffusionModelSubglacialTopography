"""
check_env.py -- is this Python environment ready for the project?
=================================================================
    python scripts/check_env.py

Checks, in order:
  1. which Python is running (it should be the geostats2026 environment)
  2. every package in environment.yml can be imported (prints the exact
     install command for anything missing)
  3. `import bedml` works (needs `pip install -e .` once)
  4. ffmpeg (only needed for MP4 animations; GIFs work without it)
  5. the Mac GPU (MPS) for PyTorch
  6. the geostats2026 Jupyter kernel is registered (notebooks use it)
Exit code 0 = ready, 1 = something required is missing.
"""
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ENV_NAME = "geostats2026"

# import name : (package name, how to install it). Same list as environment.yml.
NEEDED = {
    "numpy": ("numpy", "conda"), "pandas": ("pandas", "conda"), "xarray": ("xarray", "conda"),
    "netCDF4": ("netcdf4", "conda"), "pyproj": ("pyproj", "conda"), "scipy": ("scipy", "conda"),
    "yaml": ("pyyaml", "conda"), "joblib": ("joblib", "conda"), "tqdm": ("tqdm", "conda"),
    "sklearn": ("scikit-learn", "conda"), "skgstat": ("scikit-gstat", "conda"),
    "torch": ("pytorch", "conda"), "matplotlib": ("matplotlib", "conda"),
    "pyvista": ("pyvista", "conda"), "cartopy": ("cartopy", "conda"), "imageio": ("imageio", "conda"),
    "imageio_ffmpeg": ("imageio-ffmpeg", "conda"), "ipykernel": ("ipykernel", "conda"),
    "jupyterlab": ("jupyterlab", "conda"), "pytest": ("pytest", "conda"),
    "gstatsim": ("gstatsim", "pip"), "properscoring": ("properscoring", "pip"),
}


def find_ffmpeg():
    """ffmpeg on PATH, next to this Python (the env's bin/, often not on PATH when
    a script is started by full path), or bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg") or shutil.which("ffmpeg", path=str(Path(sys.executable).parent))
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:          # not installed, or installed without its binary
        return None


def jupyter_kernels():
    """{kernel name: python it runs} from `jupyter kernelspec list --json`, or None."""
    try:
        out = subprocess.run([sys.executable, "-m", "jupyter", "kernelspec", "list", "--json"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    specs = json.loads(out)["kernelspecs"]
    return {k: v["spec"]["argv"][0] for k, v in specs.items()}


def main():
    problems = []
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    if f"envs/{ENV_NAME}" not in sys.executable:
        print(f"  NOTE     this is not the {ENV_NAME} environment: run `conda activate {ENV_NAME}` first,")
        print(f"           or call /opt/miniconda3/envs/{ENV_NAME}/bin/python directly")

    print("\nPackages")
    missing = {"conda": [], "pip": []}
    for mod, (pkg, how) in NEEDED.items():
        try:
            m = importlib.import_module(mod)
            print(f"  ok       {mod:15s} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  MISSING  {mod:15s} (package {pkg}, {how})")
            missing[how].append(pkg)

    try:
        import bedml
        print(f"  ok       {'bedml':15s} {bedml.__version__}  ({Path(bedml.__file__).parent})")
    except ImportError:
        print(f"  MISSING  {'bedml':15s} -> from the project folder run: pip install -e .")
        problems.append("bedml")

    print("\nTools")
    ff = find_ffmpeg()
    print(f"  ok       ffmpeg          {ff}" if ff else
          "  optional ffmpeg          not found (only for MP4 animations): conda install -c conda-forge imageio-ffmpeg")

    try:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from bedml.diffusion import get_device
        mps, cuda = torch.backends.mps.is_available(), torch.cuda.is_available()
        print(f"  ok       PyTorch device  {get_device()} (set by BEDML_DEVICE; default cpu)  "
              f"| GPUs here: CUDA {cuda}, MPS {mps}")
        if (mps or cuda) and get_device().type == "cpu":
            print("           a GPU is available: export BEDML_DEVICE=mps (Apple) or cuda (NVIDIA) to use it")
    except ImportError:
        pass

    print("\nJupyter")
    kernels = jupyter_kernels()
    if kernels is None:
        print("  MISSING  jupyter kernelspec list failed (is jupyter installed in this environment?)")
        problems.append("jupyter")
    elif ENV_NAME in kernels:
        print(f"  ok       kernel '{ENV_NAME}' -> {kernels[ENV_NAME]}")
    else:
        print(f"  MISSING  kernel '{ENV_NAME}' -> python -m ipykernel install --user "
              f"--name {ENV_NAME} --display-name {ENV_NAME}")
        problems.append("kernel")

    print()
    if missing["conda"]:
        print(f"To install: conda install -n {ENV_NAME} -c conda-forge {' '.join(missing['conda'])}")
    if missing["pip"]:
        print(f"To install: {Path(sys.executable).parent}/pip install {' '.join(missing['pip'])}")
    ok = not (missing["conda"] or missing["pip"] or problems)
    print("Everything required is present." if ok else "Something required is missing (see above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
