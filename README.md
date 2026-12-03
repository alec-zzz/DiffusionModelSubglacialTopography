<img src="figures/gator_glaciology_logo.png" alt="Gator Glaciology Lab logo" width="110" align="right">

# Conditional Diffusion Models for Antarctic Peninsula Subglacial Topography

We know the surface of the Antarctic ice sheet everywhere, but the bed beneath it only along radar flight lines. Between those lines the bed is uncertain, so instead of drawing one "best" map this project generates **ensembles**: many equally likely bed maps that all match the radar exactly, look like real terrain, and disagree where there is no data. It compares the standard geostatistical tool, **Sequential Gaussian Simulation (SGS)**, with a **conditional diffusion model** trained on SGS output, and scores both on radar that neither was allowed to see. The question: can diffusion match SGS in quality while generating beds much faster?

## 🎯 Objectives

- **Generate** ensembles of realistic, equally likely subglacial bed maps for the Antarctic Peninsula with SGS and with a conditional diffusion model, both honouring the radar exactly.
- **Evaluate** both fairly on hidden radar in a region never used for training, with a pre-registered "close to SGS" criterion and 95% confidence intervals.
- **Compare speed** end to end, against gstatsim (the SGS tool used in the course labs) and a vectorized SGS.

## 🗺️ Study area

<img src="figures/02_study_area_map.png" alt="Study area map: training windows, Meridian validation box and test box B on the Antarctic Peninsula" width="720">

- **Training:** 2,647 overlapping 16 × 16 km patches across the Peninsula (north of 75°S), each ≥ 90% grounded ice or exposed rock.
- **Validation:** 38 patches in a 144 km box around Meridian Glacier, used only for tuning (e.g. the number of sampling steps).
- **Test:** 159 patches in *test box B*, southern Palmer Land (296 × 312 km), separated from training patches by a 16 km buffer. Every reported score comes from here.

## 🔬 Methods

```
                 ┌──────────────────────── INPUTS ────────────────────────┐
                 │  BedMachine v3 (surface, mask)   Bedmap3 radar (bed)   │
                 └──────────────┬─────────────────────────────┬───────────┘
                                │                             │
                   radar in TRAINING region            radar in TEST region
                                │                       ┌─────┴──────┐
                                ▼                   visible half   hidden half
                 ┌──────────────────────────┐          │              │
                 │ SGS (geostatistics)      │          │              │
                 │ trend + NST + variogram  │          │              │
                 │ → 20 realizations/patch  │          │              │
                 └───────┬──────────────────┘          │              │
                         │ training targets            │              │
                         ▼                             │              │
                 ┌──────────────────────────┐          │              │
                 │ Conditional diffusion    │          │              │
                 │ (U-Net + DDPM/DDIM)      │          │              │
                 └───────┬──────────────────┘          │              │
                         ▼                             ▼              │
           ┌───────────────────────────────────────────────────┐      │
           │ Both methods generate 50 beds per TEST patch,     │      │
           │ seeing only the visible half of the radar         │      │
           └───────────────────────┬───────────────────────────┘      │
                                   ▼                                  ▼
                       ┌──────────────────────────────────────────────────┐
                       │ SCORE against hidden radar (the ground truth):   │
                       │ RMSE · CRPS · coverage · spread/skill · roughness│
                       │ · variograms · speed                             │
                       └──────────────────────────────────────────────────┘
```

- **SGS** (as in GStatSim): bed = surface-based trend + a residual simulated from a variogram fitted on the training region, after a normal-score transform.
- **Diffusion:** a U-Net learns to turn noise into a bed residual, guided by the ice surface and the radar; it is trained on 10 SGS realizations per training patch (2.5 h on a laptop GPU).
- **Sampling** uses 100 DDIM steps; the radar is enforced at every step and copied back exactly at the end, as in SGS.
- **Fair test:** inside each test patch, half of the radar is hidden from both methods and used only for scoring. BedMachine is shown as a reference, never as a target.

![SGS training data](figures/11_sgs_training_data.png)
*Training data: one training patch with its radar (white dots) and four of its SGS realizations, the targets the diffusion model learns from.*

![Diffusion denoising](figures/12_diffusion_denoising_strip.png)
*How diffusion makes one bed map: from noise to a finished realization in 100 steps, guided by the surface and the visible radar.*

<details>
<summary><b>Pipeline stages</b> (what each stage reads and writes)</summary>

Each stage reads files from earlier stages and writes its own, so any stage can be re-run alone (`--stages train,sample,evaluate,figures`).

| # | Stage | Module | Reads | Writes | Run time (Apple-silicon Mac) |
|---|---|---|---|---|---|
| 1 | `region` | `data_io.py` | BedMachine `.nc`, Bedmap3 `.npy` | `data/interim/region.nc` | ~1 min |
| 2 | `patches` | `patches.py` | `region.nc` | `data/patches/index.csv`, `patches_{train,val,test}.npz` | seconds |
| 3 | `geomodel` | `geostats.py` | `patches_train.npz` | `data/sgs/geomodel.pkl` | seconds |
| 4 | `sgs` | `sgs_runner.py` | patches + geomodel | `data/sgs/sgs_{train,val,test}.npz` (chunked, resumable) | under 1 h (fast engine) |
| 5 | `train` | `diffusion.py` | train patches + SGS + geomodel | `results/checkpoints/best.pt` (EMA), `last.pt`, `loss.csv` | ~2.5 h (resumable) |
| 6 | `sample` | `diffusion.py` | val/test patches + `best.pt` | `results/ensembles/diffusion_<split>_steps<N>.npz` | ~20 min at 100 steps |
| 7 | `evaluate` | `metrics.py` | patches + both ensembles | `results/metrics/*.csv` (scores, 95% CIs, paired test) | seconds |
| 8 | `figures` | `plotting.py` | everything above | `results/figures/` | minutes |

</details>

<details>
<summary><b>Data contract</b> (what is inside a patch file)</summary>

`patches_<split>.npz` holds arrays of shape `(N, 32, 32)` (coordinates `(N, 32)`); ensembles are `(N, R, 32, 32)` in metres.

| Key | Meaning | Used by |
|---|---|---|
| `surface` | ice-surface elevation (m) | both methods (condition) |
| `obs_bed` | all hard data: radar on grounded ice + bed on exposed rock | reference |
| `cond_bed` | hard data the methods may **see** (test/val: one half hidden) | both methods |
| `check_bed` | hidden **radar**, for scoring only (NaN in train) | metrics only |
| `mask` | BedMachine mask (0 ocean, 1 rock, 2 grounded ice, 3 floating ice) | filters |
| `bm_bed` | BedMachine bed (m) | reference only |
| `x`, `y` | pixel-centre coordinates (EPSG:3031, m) | SGS, plots |

</details>

<details>
<summary><b>Key design decisions</b></summary>

1. **Antarctic Peninsula only** (north of 75°S, 80°W–54°W): thin ice and steep terrain; a regional model is a feasible scope.
2. **32 × 32 patches (16 km)** suit narrow Peninsula valleys and give the most independent patches.
3. **Split by region with a buffer**, never at random (bed elevation is autocorrelated): test patches lie wholly inside test box B (southern Palmer Land), separated from training patches by a 32-pixel buffer. A validation box around Meridian Glacier is used for tuning.
4. **Inside each test patch, half the observations are hidden.** Methods condition on the visible half and are scored on the hidden radar, at realistic distances (0–16 km) from data they did see.
5. **Surface-based trend** (`bed ≈ a + b·surface`), so the trend exists where radar is hidden and the diffusion model has a real relationship to learn.
6. **One pooled variogram** over the training region (a single patch has too few points).
7. **Diffusion works in residual space** (`(bed − trend) / σ`, roughly N(0, 1)), the same quantity SGS simulates.
8. **Observations enforced** at every sampling step and copied back exactly, so diffusion realizations match the data exactly, like SGS.
9. **Exposed rock counts as hard data** (where there is no ice, the bed *is* the surface).
10. **Two SGS engines, same maths:** `gstatsim` (~0.7 s per realization) and a vectorized numpy version (~45× faster); tests check they agree.
11. **Pre-registered comparison:** the "close to SGS" criterion (upper 95% CI of the relative difference below +10%) was fixed before any real result.

</details>

## 📊 Results

![SGS vs diffusion realizations of test patch 152](figures/realizations/realizations_patch152.png)
*Test patch #152 (never seen in training). Top: inputs (hidden radar in red). Rows: 8 of 50 realizations per method, their mean and standard deviation. Every realization honours the radar it saw; the spread grows away from the radar lines.*

Scores at 9,802 hidden radar points in test box B (159 patches, 50 realizations each). "Close" = pre-registered criterion met (upper 95% CI of the difference below +10% of SGS, or within 0.05 of SGS's distance from the ideal).

| Metric | SGS | Diffusion | Diffusion − SGS [95% CI] | Verdict |
|---|---:|---:|---|---|
| RMSE of the ensemble mean (m) | 364 | 372 | +2.3% [−3.5, +9.4] | ✅ close |
| MAE of the ensemble mean (m) | 247 | 268 | +8.6% [+1.9, +15.9] | ❌ not close |
| CRPS (m, whole ensemble) | 190 | 196 | +3.4% [−2.5, +9.99] | ✅ close |
| 5–95% coverage (ideal 0.90) | 0.86 | 0.88 | distance to ideal −0.02 [−0.04, +0.01] | ✅ close |
| Spread / skill (ideal 1) | 0.86 | 0.93 | distance to ideal −0.07 [−0.12, +0.00] | ✅ close |

**Speed:** diffusion makes a bed map in **0.16 s** (100 steps, Apple-silicon GPU), **4.4× faster than gstatsim** (0.69 s on 8 CPU cores), after 2.5 h of one-time training; a vectorized numpy SGS is faster still (0.015 s).

<img src="figures/10_variogram_test.png" alt="Semivariogram at the hidden radar: radar, SGS and diffusion" width="620">

**Texture:** both methods vary like the real bed up to ~6 km; beyond that, diffusion is smoother than the radar (and than SGS). At the pixel scale both are rougher than the radar: roughness ratio 1.42 (diffusion) vs 1.53 (SGS), where 1 = like the radar. More figures and captions: [figures/README.md](figures/README.md); all numbers: [`results/metrics/`](results/metrics/).

## 🎞️ Realizations in 3D

<img src="figures/animations/video_3d_patch152.gif" alt="3D animation of SGS and diffusion realizations of test patch 152" width="720">

*Patch #152 in 3D (vertical exaggeration ×2): SGS (left) and diffusion (right) cycle through 24 realizations each. White dots = radar both methods saw; red = hidden radar used only for scoring.*

## ⚖️ Scope and limitations

- **Two statistical generators, no physics:** neither method enforces mass conservation or ice flow; adding such a constraint is future work.
- **No seafloor conditioning:** patches are ≥ 90% grounded ice or exposed rock, so the bed is never conditioned on ocean bathymetry.
- **Texture is checked, not assumed:** variograms and a roughness metric at the hidden radar; diffusion is smoother than the radar beyond ~6 km.
- **Uncertainty from 50 realizations per test patch:** enough for the scores above; rare extremes (the tails) would need larger ensembles.
- **Speed depends on the baseline:** diffusion beats gstatsim, but a vectorized SGS is about 10× faster than diffusion on this patch size.

## 🚀 Quick start

No data download needed; about 10 minutes including the install.

**Prerequisites:** [Git](https://git-scm.com/downloads) and [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (or Anaconda). Run the commands below in a terminal (macOS/Linux) or Anaconda Prompt (Windows).

```bash
git clone https://github.com/alec-zzz/DiffusionModelSubglacialTopography.git
cd DiffusionModelSubglacialTopography
conda env create -f environment.yml        # creates "geostats2026" and installs this package (pip -e .)
conda activate geostats2026
python scripts/run_quick_demo.py           # SGS + diffusion on 6 bundled test patches, scored on hidden radar (1-5 min)
pytest tests                               # 89 tests, ~1 min
```

- **Notebook version:** `jupyter lab notebooks/08_quick_demo.ipynb` (saved with outputs, so it reads on GitHub without running). Outputs of the script go to `quick_demo_output/`.
- **Runs on the CPU by default**, so nothing can crash a Mac GPU (recent PyTorch builds abort on Apple GPUs under macOS 14). To use a GPU: `export BEDML_DEVICE=mps` (Apple silicon) or `cuda` (NVIDIA). Results are the same; diffusion sampling is faster.
- **Problems?** `python scripts/check_env.py` lists missing packages, the PyTorch device and the Jupyter kernel.

## 📦 Dependencies

Python 3.10–3.12; everything is in [`environment.yml`](environment.yml) (conda-forge). The published results used Python 3.12, NumPy 1.26 and PyTorch 2.2.2 on macOS.

| Package | Used for |
|---|---|
| numpy, scipy, pandas | arrays (incl. the vectorized SGS), distances and statistics, tables |
| xarray, netCDF4 | reading BedMachine and the region cut-out |
| pyproj | latitude/longitude ↔ EPSG:3031 polar stereographic |
| scikit-learn | normal-score transform (QuantileTransformer) |
| scikit-gstat | experimental variograms |
| gstatsim | SGS as in the course labs (reference engine) |
| torch (PyTorch) | U-Net and diffusion training and sampling |
| properscoring | CRPS for scoring ensembles |
| matplotlib, cartopy | figures and maps |
| pyvista | 3D blocks and the 3D animation |
| pytest | test suite |

## 💾 Data

- **In this repository:** `sample_data/` (27 MB: 6 test patches, the fitted geostatistical model, the trained model `best.pt`, and the full run's 50-member ensembles for those patches), `data/patches/` (15 MB: every patch) and the scores in `results/metrics/`. The quick demo and the tests need nothing else.
- **On Zenodo** (DOI: <https://doi.org/10.5281/zenodo.24769772>): the Peninsula cut-out, all SGS realizations and the diffusion ensembles (7 files, 411 MB). `python scripts/download_data.py` puts them in the right folders and checks md5 checksums.
- **Raw data** (only to rebuild stages 1–4; put them in `data/raw/`): **BedMachine Antarctica v3** (NSIDC-0756, <https://nsidc.org/data/nsidc-0756/versions/3>, doi:[10.5067/FPSU0V1MWUB6](https://doi.org/10.5067/FPSU0V1MWUB6)) and the **Bedmap3** radar ice thickness as a gridded 500 m array, provided through the GLY4930 course (Lab 1) and derived from Bedmap3 ([Pritchard et al., 2025](https://doi.org/10.1038/s41597-025-04672-y)).

## 🔁 Reproducing the full run

```bash
python scripts/download_data.py                                                   # or rebuild stages 1-4 from raw data:
python scripts/run_pipeline.py --config config.yaml --stages region,patches,geomodel,sgs   # ~1 h; resumable
python scripts/run_pipeline.py --config config.yaml --stages train                         # ~2.5 h; resumable (best.pt is included)
python scripts/run_pipeline.py --config config.yaml --stages sample,evaluate,figures --split test --sample-steps 100
python scripts/compare_timing.py --config config.yaml --split test                         # fair timing (leave the machine idle)
```

Set `export BEDML_DEVICE=mps` (or `cuda`) for training and sampling on a GPU. Every run writes a log to `logs/`; `--max-patches 5` makes a quick dry run. Notebooks `00` and `02`–`07` walk through each stage with figures.

## 🧪 Testing

`pytest tests` runs 89 tests in about a minute: SGS honours the data and the fast engine matches gstatsim; interrupted and resumed runs give identical results; no train/test leakage and the hidden radar stays hidden; DDIM equals DDPM at full steps; metrics, confidence intervals and the closeness verdict; the quick demo end to end; the download checks.

## 📁 Repository contents

```
DiffusionModelSubglacialTopography/
├── src/bedml/       the package: one module per pipeline stage
├── scripts/         run_quick_demo, run_pipeline, download_data, figure scripts, ...
├── notebooks/       00, 02-07: one notebook per stage; 08: quick demo
├── tests/           pytest suite
├── config.yaml      all settings (config_sample.yaml: the same for the bundled sample)
├── sample_data/     6 test patches + trained model for the quick demo
├── data/patches/    all patch arrays
├── results/         scores and timing (CSV)
└── figures/         realizations, animations, poster figures
```

**Every file is described in [FILES.md](FILES.md).**

<details>
<summary><b>Connection to the course labs</b></summary>

| Lab | Project code | Main change |
|---|---|---|
| Lab 1: region cut-out, radar bed | `data_io.py` | Peninsula-wide; radar orientation and a one-pixel shift tested against BedMachine |
| Lab 2: detrending, variogram (skgstat) | `geostats.fit_geomodel` | surface-based trend; one pooled variogram on normal scores |
| Lab 3: kriging, SGS (gstatsim), variogram comparison | `geostats.simulate_patch`, `plotting.variogram_comparison` | normal-score transform; many realizations; scored on hidden radar |
| Lab 4: spatial block hold-out | `patches.assign_splits` | test box + buffer; hidden half inside each test patch |
| earlier diffusion notebook | `diffusion.py` (`notebooks/archive/`) | conditioning, residual scaling, observation enforcement, DDIM, EMA |

</details>

## 🙏 Acknowledgements

Developed by Alec Zamudio in the Gator Glaciology Lab, University of Florida, advised by Dr. Emma "Mickey" MacKie. Code was developed with AI assistance (Claude Code) under my direction.

## 📚 References

- Morlighem, M. (2022). *MEaSUREs BedMachine Antarctica, Version 3* (NSIDC-0756). NASA NSIDC DAAC. https://doi.org/10.5067/FPSU0V1MWUB6
- Morlighem, M., et al. (2020). Deep glacial troughs and stabilizing ridges unveiled beneath the margins of the Antarctic ice sheet. *Nature Geoscience*, 13, 132–137. https://doi.org/10.1038/s41561-019-0510-8
- Pritchard, H. D. et al. (2025) Bedmap3 updated ice bed, surface and thickness gridded datasets for Antarctica. *Scientific Data* 12:414, doi:[10.1038/s41597-025-04672-y](https://doi.org/10.1038/s41597-025-04672-y)
- MacKie, E. J., Field, M., Wang, L., Yin, Z., Schoedl, N., Hibbs, M., & Zhang, A. (2023). GStatSim V1.0: a Python package for geostatistical interpolation and conditional simulation. *Geoscientific Model Development*, 16, 3765–3783. https://doi.org/10.5194/gmd-16-3765-2023
- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS 33*.
- Song, J., Meng, C., & Ermon, S. (2021). Denoising diffusion implicit models. *ICLR*.
- Lugmayr, A., Danelljan, M., Romero, A., Yu, F., Timofte, R., & Van Gool, L. (2022). RePaint: Inpainting using denoising diffusion probabilistic models. *CVPR*, 11461–11471.

## 📜 License

Code: [MIT](LICENSE) © 2026 Alec Zamudio. Data on Zenodo: CC BY 4.0. Source datasets keep their own terms; please cite them (above).
