# Files in this repository

One line per file and folder. **Bold** = start here. Files that are *not* in the repository (too big or
generated) are listed at the end with the command that rebuilds them.

## Top level

| Path | Description |
|---|---|
| **[README.md](README.md)** | Project overview, results, quick start, how the pipeline works, data, references |
| [FILES.md](FILES.md) | This file: a description of every file and folder |
| [LICENSE](LICENSE) | MIT licence for the code |
| [.gitignore](.gitignore) | What stays out of git (raw data, large outputs, caches), with exceptions for `sample_data/` and `data/patches/` |
| **[environment.yml](environment.yml)** | Conda environment `geostats2026` (any OS, Python 3.10-3.12, minimum versions); also installs this package with `pip -e .` |
| [pyproject.toml](pyproject.toml) | Makes `src/bedml` installable (`pip install -e .`), so scripts, notebooks and tests can `import bedml` |
| [config.yaml](config.yaml) | All settings of the real Antarctic Peninsula run: paths, region and boxes, patch filters, SGS, diffusion, evaluation, figures, Zenodo record |
| [config_sample.yaml](config_sample.yaml) | Same settings as `config.yaml`, paths pointing to `sample_data/` (quick demo, notebook 08) |

## src/bedml/ — the package (all the real logic)

| Path | Description |
|---|---|
| [src/](src/) | Source folder (`pyproject.toml` installs the package from here) |
| [src/bedml/](src/bedml/) | Python package `bedml`: one module per pipeline stage |
| [src/bedml/\_\_init\_\_.py](src/bedml/__init__.py) | Package overview: which module owns which stage |
| [src/bedml/config.py](src/bedml/config.py) | Reads a config file; resolves paths; dry-run settings (`--max-patches`) |
| [src/bedml/runlog.py](src/bedml/runlog.py) | Copies a terminal run's output and errors into `logs/<time>_<name>.log` |
| [src/bedml/data_io.py](src/bedml/data_io.py) | Stage 1: BedMachine + Bedmap3 radar → Peninsula cut-out (`region.nc`); radar orientation and alignment checks (Lab 1) |
| [src/bedml/demo_data.py](src/bedml/demo_data.py) | Stage 1 for the tests: a synthetic region with the same variables (used when a config sets `demo: true`) |
| [src/bedml/patches.py](src/bedml/patches.py) | Stage 2: 32 × 32 windows, quality filters, region split with buffer, hidden half in test/val patches (Lab 4) |
| [src/bedml/geostats.py](src/bedml/geostats.py) | Stages 3–4: surface trend, normal-score transform, pooled variogram, SGS (gstatsim and fast numpy engine) (Labs 2–3) |
| [src/bedml/sgs_runner.py](src/bedml/sgs_runner.py) | Stage 4: long SGS runs in chunks with progress and resume; per-split seeds |
| [src/bedml/chunking.py](src/bedml/chunking.py) | Shared chunk / resume / merge recipe for SGS and diffusion sampling |
| [src/bedml/diffusion.py](src/bedml/diffusion.py) | Stages 5–6: conditional U-Net, DDPM training (EMA, resume, validation loss), DDIM sampling with observation enforcement |
| [src/bedml/metrics.py](src/bedml/metrics.py) | Stage 7: scores on hidden radar (RMSE, MAE, CRPS, coverage, spread/skill, roughness), bootstrap CIs, paired test, error by distance |
| [src/bedml/timing.py](src/bedml/timing.py) | Fair end-to-end timing of SGS (both engines) and diffusion |
| [src/bedml/plotting.py](src/bedml/plotting.py) | Stage 8: every figure (maps, variograms, realization grids, 3D blocks and video, poster figures) |
| [src/bedml/pipeline.py](src/bedml/pipeline.py) | Runs the stages in order, file in → file out; poster figure sets |
| [src/bedml/quick_demo.py](src/bedml/quick_demo.py) | Both methods on the bundled sample data in 1-5 minutes on a CPU (not a pipeline stage) |

## scripts/ — terminal entry points

| Path | Description |
|---|---|
| [scripts/](scripts/) | Thin command-line wrappers around `bedml` |
| **[scripts/run_quick_demo.py](scripts/run_quick_demo.py)** | SGS + diffusion on the 6 sample patches, scored on hidden radar; writes `quick_demo_output/` |
| [scripts/run_pipeline.py](scripts/run_pipeline.py) | Any stages with any config (`--stages`, `--split`, `--sample-steps`, `--max-patches`, `--fresh`, `--overfit`) |
| [scripts/download_data.py](scripts/download_data.py) | Downloads the large processed files from Zenodo into the config folders and verifies md5 checksums |
| [scripts/make_sample_data.py](scripts/make_sample_data.py) | Rebuilds `sample_data/` from the full run |
| [scripts/make_realization_figures.py](scripts/make_realization_figures.py) | Rebuilds `figures/realizations/` from `sample_data/` |
| [scripts/compare_timing.py](scripts/compare_timing.py) | Fair timing comparison on the test box (writes `results/metrics/timing_test.csv`) |
| [scripts/compare_region.py](scripts/compare_region.py) | SGS vs diffusion on any box (`--box xmin xmax ymin ymax`, EPSG:3031) → `results/compare/<name>/` |
| [scripts/check_env.py](scripts/check_env.py) | Reports missing packages (with the install command), ffmpeg, GPU (CUDA/MPS) and the Jupyter kernel |

## notebooks/ — explanations with figures (they import `bedml`)

| Path | Description |
|---|---|
| [notebooks/](notebooks/) | One notebook per stage or milestone; saved without outputs except notebook 08 |
| [notebooks/00_explore_peninsula.ipynb](notebooks/00_explore_peninsula.ipynb) | Phase 0: radar orientation, how many usable patches per size and threshold (raw data in `data/raw/`) |
| [notebooks/02_pilot_meridian.ipynb](notebooks/02_pilot_meridian.ipynb) | Stages 1–2 on the Meridian Glacier validation box; radar alignment; comparison with Lab 1 |
| [notebooks/03_sgs_baseline.ipynb](notebooks/03_sgs_baseline.ipynb) | Stages 3–4: trend, variogram, SGS realizations on the validation patches |
| [notebooks/04_build_patches.ipynb](notebooks/04_build_patches.ipynb) | Stage 2 over the whole Peninsula: split map and patch counts |
| [notebooks/05_train_diffusion.ipynb](notebooks/05_train_diffusion.ipynb) | Stage 5: overfit check, loss curves, first samples |
| [notebooks/06_evaluation.ipynb](notebooks/06_evaluation.ipynb) | Stages 6–7: sampling steps vs quality, timing, confidence intervals, paired verdict, error by distance |
| [notebooks/07_figures_presentation.ipynb](notebooks/07_figures_presentation.ipynb) | Every poster figure and the 3D video |
| **[notebooks/08_quick_demo.ipynb](notebooks/08_quick_demo.ipynb)** | Beginner-friendly quick demo on the sample data, saved with outputs |
| [notebooks/archive/](notebooks/archive/) | The author's earlier course notebooks, reference only |
| [notebooks/archive/README.md](notebooks/archive/README.md) | What the archive is |
| [notebooks/archive/Diffusion_Model.ipynb](notebooks/archive/Diffusion_Model.ipynb) | First diffusion-model notebook (became `diffusion.py`) |
| [notebooks/archive/3D_Figures.ipynb](notebooks/archive/3D_Figures.ipynb) | First 3D figure and map notebook (became parts of `plotting.py`); outputs cleared |
| [notebooks/scratch/](notebooks/scratch/) | Place for throwaway experiments |
| [notebooks/scratch/README.md](notebooks/scratch/README.md) | What the scratch folder is |

## tests/ — pytest suite (`pytest tests`)

| Path | Description |
|---|---|
| [tests/](tests/) | Fast checks on synthetic data and the sample; 89 tests |
| [tests/synthetic_config.yaml](tests/synthetic_config.yaml) | Test fixture: same keys as `config.yaml` with tiny numbers and `demo: true`, so the real stages run on a synthetic 96 × 96 km region in seconds |
| [tests/test_data_io.py](tests/test_data_io.py) | Radar alignment finds the true shift; Lab 1 slicing; config files keep identical keys |
| [tests/test_geostats.py](tests/test_geostats.py) | SGS honours the data; the fast engine agrees with gstatsim |
| [tests/test_sgs_runner.py](tests/test_sgs_runner.py) | Interrupted + resumed SGS = identical result; stale chunks refused |
| [tests/test_training.py](tests/test_training.py) | Training resumes exactly; EMA, validation loss, learning-rate schedule |
| [tests/test_sampling.py](tests/test_sampling.py) | DDIM = DDPM at full steps; data honoured; resumed sampling identical; timing maths; CPU is the default device |
| [tests/test_metrics.py](tests/test_metrics.py) | CIs, paired differences, closeness verdict, distance bins, box selection, poster figures |
| [tests/test_pipeline.py](tests/test_pipeline.py) | No train/test leakage; hidden radar stays hidden; shapes; metrics |
| [tests/test_tools.py](tests/test_tools.py) | Dry runs stay in their own folders; log files; tiny-dataset training |
| [tests/test_quick_demo.py](tests/test_quick_demo.py) | Sample data consistent; quick demo end to end on one patch; realization figures |
| [tests/test_download_data.py](tests/test_download_data.py) | Download script fails clearly while the record is TBD; every file has a checksum |

## sample_data/ — small dataset for the quick demo (27 MB)

| Path | Description |
|---|---|
| [sample_data/](sample_data/) | 6 test patches from test box B (positions 152, 61, 119, 130, 16, 46 of the test split), same order in every file |
| [sample_data/patches/](sample_data/patches/) | The sample patch arrays and window table |
| [sample_data/patches/patches_test.npz](sample_data/patches/patches_test.npz) | The 6 patches: surface, visible radar `cond_bed`, hidden radar `check_bed`, `obs_bed`, mask, BedMachine bed, x/y, `index`, `test_pos` |
| [sample_data/patches/index.csv](sample_data/patches/index.csv) | Window table (copy of `data/patches/index.csv`; `index` points into it) |
| [sample_data/sgs/](sample_data/sgs/) | Geostatistical model and SGS realizations for the sample |
| [sample_data/sgs/geomodel.pkl](sample_data/sgs/geomodel.pkl) | Fitted trend, normal-score transform and variogram (training region) |
| [sample_data/sgs/sgs_test.npz](sample_data/sgs/sgs_test.npz) | Full run's 50 SGS realizations per sample patch, (6, 50, 32, 32) m |
| [sample_data/results/](sample_data/results/) | Trained model and diffusion realizations for the sample |
| [sample_data/results/checkpoints/](sample_data/results/checkpoints/) | The trained diffusion model |
| [sample_data/results/checkpoints/best.pt](sample_data/results/checkpoints/best.pt) | Trained diffusion model (EMA weights, best of 50 epochs); 25 MB |
| [sample_data/results/ensembles/](sample_data/results/ensembles/) | Diffusion realizations from the full run |
| [sample_data/results/ensembles/diffusion_test_steps100.npz](sample_data/results/ensembles/diffusion_test_steps100.npz) | Full run's 50 diffusion realizations per sample patch (100 DDIM steps) |

## data/patches/ — all patch arrays (15 MB)

| Path | Description |
|---|---|
| [data/](data/) | Data folder; only `patches/` is tracked (`raw/`, `interim/`, `sgs/` are created or downloaded) |
| [data/patches/](data/patches/) | Output of stage 2 on the real data (inputs for geomodel, SGS, training, sampling) |
| [data/patches/patches_train.npz](data/patches/patches_train.npz) | 2,647 training patches (32 × 32; keys as in the data contract in README) |
| [data/patches/patches_val.npz](data/patches/patches_val.npz) | 38 validation patches (Meridian Glacier box), half the radar hidden |
| [data/patches/patches_test.npz](data/patches/patches_test.npz) | 159 test patches (test box B), half the radar hidden |
| [data/patches/index.csv](data/patches/index.csv) | Every candidate window: position, bounds (EPSG:3031), ice / radar / rock fractions, split |
| [data/patches/phase0_settings.txt](data/patches/phase0_settings.txt) | Settings of the Phase 0 patch count (notebook 00) |
| [data/patches/phase0_candidates_32px_half-overlap.csv](data/patches/phase0_candidates_32px_half-overlap.csv) | Phase 0 candidate windows, 32 px, half-overlapping |
| [data/patches/phase0_candidates_32px_non-overlapping.csv](data/patches/phase0_candidates_32px_non-overlapping.csv) | Phase 0 candidate windows, 32 px, non-overlapping |
| [data/patches/phase0_candidates_64px_half-overlap.csv](data/patches/phase0_candidates_64px_half-overlap.csv) | Phase 0 candidate windows, 64 px, half-overlapping |
| [data/patches/phase0_candidates_64px_non-overlapping.csv](data/patches/phase0_candidates_64px_non-overlapping.csv) | Phase 0 candidate windows, 64 px, non-overlapping |

## results/ — scores from the full run (small CSVs only)

| Path | Description |
|---|---|
| [results/](results/) | Evidence behind the reported numbers (checkpoints, ensembles and figures are generated, not tracked) |
| [results/checkpoints/](results/checkpoints/) | Training record (model files themselves are not tracked) |
| [results/checkpoints/loss.csv](results/checkpoints/loss.csv) | Training and validation loss per epoch (best epoch = `best.pt`) |
| [results/metrics/](results/metrics/) | Scores on hidden radar, val and test splits |
| [results/metrics/summary_test.csv](results/metrics/summary_test.csv) | **Headline table**: test box B, 159 patches, SGS vs diffusion (100 steps) vs BedMachine reference |
| [results/metrics/summary.csv](results/metrics/summary.csv) | Copy of the latest summary (identical to `summary_test.csv`) |
| [results/metrics/summary_val.csv](results/metrics/summary_val.csv) | Same for the validation box (Meridian) |
| [results/metrics/summary_test_steps20.csv](results/metrics/summary_test_steps20.csv) | Test scores with 20 sampling steps |
| [results/metrics/summary_test_steps50.csv](results/metrics/summary_test_steps50.csv) | Test scores with 50 sampling steps |
| [results/metrics/summary_test_steps100.csv](results/metrics/summary_test_steps100.csv) | Test scores with 100 sampling steps (the chosen setting) |
| [results/metrics/summary_test_steps200.csv](results/metrics/summary_test_steps200.csv) | Test scores with 200 sampling steps |
| [results/metrics/summary_val_steps50.csv](results/metrics/summary_val_steps50.csv) | Validation scores with 50 steps |
| [results/metrics/summary_val_steps100.csv](results/metrics/summary_val_steps100.csv) | Validation scores with 100 steps |
| [results/metrics/summary_val_steps200.csv](results/metrics/summary_val_steps200.csv) | Validation scores with 200 steps |
| [results/metrics/summary_val_steps1000.csv](results/metrics/summary_val_steps1000.csv) | Validation scores with 1000 steps (full DDPM) |
| [results/metrics/ci_test.csv](results/metrics/ci_test.csv) | Every metric with its 95% bootstrap CI over patches, test |
| [results/metrics/ci_val.csv](results/metrics/ci_val.csv) | Same, validation |
| [results/metrics/paired_test.csv](results/metrics/paired_test.csv) | Diffusion − SGS on the same patches with the pre-registered close / not close verdict, test |
| [results/metrics/paired_val.csv](results/metrics/paired_val.csv) | Same, validation |
| [results/metrics/by_distance_test.csv](results/metrics/by_distance_test.csv) | Metrics by distance to the nearest visible radar (0–4, 4–8, 8–16 km), test |
| [results/metrics/by_distance_val.csv](results/metrics/by_distance_val.csv) | Same, validation |
| [results/metrics/per_patch_test.csv](results/metrics/per_patch_test.csv) | Additive per-patch sums behind every test metric (and per distance bin) |
| [results/metrics/per_patch_val.csv](results/metrics/per_patch_val.csv) | Same, validation |
| [results/metrics/timing_test.csv](results/metrics/timing_test.csv) | End-to-end times for the whole test box: gstatsim, fast SGS, diffusion at 1000/100/50 steps, speed-ups |
| [results/metrics/quality_time_test.csv](results/metrics/quality_time_test.csv) | CRPS (with CI) vs seconds per realization for every method and steps setting |
| [results/metrics/improvement_vs_terrain.csv](results/metrics/improvement_vs_terrain.csv) | Per-patch CRPS gain of diffusion over SGS with terrain descriptors (exploratory) |
| [results/metrics/improvement_vs_terrain_stats.csv](results/metrics/improvement_vs_terrain_stats.csv) | Spearman correlations of that gain with terrain, with CIs and the holds-up check |
| [results/diagnostics/](results/diagnostics/) | Data checks |
| [results/diagnostics/alignment_check.csv](results/diagnostics/alignment_check.csv) | Radar vs BedMachine mismatch for radar shifts of −1/0/+1 px in five boxes (chose shift [1, 1]) |
| [results/diagnostics/alignment_check_wide.csv](results/diagnostics/alignment_check_wide.csv) | Same, wider range of shifts |
| [results/compare/](results/compare/) | Region comparisons (`scripts/compare_region.py`) |
| [results/compare/testboxB/](results/compare/testboxB/) | `compare_region.py` on test box B (159 test + 3 extra patches) |
| [results/compare/testboxB/README.txt](results/compare/testboxB/README.txt) | The command and what each file holds |
| [results/compare/testboxB/metrics.csv](results/compare/testboxB/metrics.csv) | Pooled metrics with 95% CIs per method |
| [results/compare/testboxB/paired.csv](results/compare/testboxB/paired.csv) | Diffusion − SGS with the close / not close verdict |
| [results/compare/testboxB/by_distance.csv](results/compare/testboxB/by_distance.csv) | Metrics by distance to visible radar |
| [results/compare/testboxB/per_patch.csv](results/compare/testboxB/per_patch.csv) | Per-patch sums |
| [results/compare/testboxB/timing.csv](results/compare/testboxB/timing.csv) | End-to-end times and speed-ups for the box |
| [results/compare/testboxB/windows.csv](results/compare/testboxB/windows.csv) | The windows used and where each came from |

## figures/ — images (captions in [figures/README.md](figures/README.md))

| Path | Description |
|---|---|
| [figures/](figures/) | Selected figures from the full run |
| [figures/README.md](figures/README.md) | Caption for every figure |
| **[figures/realizations/](figures/realizations/)** | Multiple realizations per patch (uncertainty) |
| [figures/realizations/realizations_patch152.png](figures/realizations/realizations_patch152.png) | Patch #152: inputs, 8 SGS + 8 diffusion realizations, mean and std of 50 |
| [figures/realizations/realizations_patch61.png](figures/realizations/realizations_patch61.png) | Same for patch #61 (most hidden radar among the sample patches) |
| [figures/animations/](figures/animations/) | Animated realizations |
| [figures/animations/realizations_sgs.gif](figures/animations/realizations_sgs.gif) | SGS realizations of one test patch, one per frame |
| [figures/animations/realizations_diffusion.gif](figures/animations/realizations_diffusion.gif) | Diffusion realizations of the same patch |
| [figures/animations/video_3d_patch152.gif](figures/animations/video_3d_patch152.gif) | 3D view of patch #152, SGS and diffusion realizations cycling with a slow orbit |
| [figures/01_method_diagram.png](figures/01_method_diagram.png) | Method overview |
| [figures/02_study_area_map.png](figures/02_study_area_map.png) | Training windows, validation box and test box on the Antarctic Peninsula |
| [figures/03_patch_comparison_test.png](figures/03_patch_comparison_test.png) | Patch #152: radar, two realizations, mean and std per method |
| [figures/04_block3d_test.png](figures/04_block3d_test.png) | Patch #152 in 3D, one realization per method |
| [figures/06_quality_vs_time.png](figures/06_quality_vs_time.png) | CRPS vs seconds per bed map for every method and steps setting |
| [figures/07_closeness_test.png](figures/07_closeness_test.png) | Pre-registered closeness test: diffusion − SGS with 95% CIs |
| [figures/08_profile_test.png](figures/08_profile_test.png) | Bed along a radar line running into the hidden half, with 5–95% ranges |
| [figures/09_pred_vs_obs_test.png](figures/09_pred_vs_obs_test.png) | Predicted vs measured bed at every hidden radar point |
| [figures/10_variogram_test.png](figures/10_variogram_test.png) | Semivariogram at the hidden radar: radar vs both methods |
| [figures/11_sgs_training_data.png](figures/11_sgs_training_data.png) | A training patch and four of its SGS realizations (the diffusion model's targets) |
| [figures/12_diffusion_denoising_strip.png](figures/12_diffusion_denoising_strip.png) | How diffusion turns noise into a bed map over 100 steps |
| [figures/13_metrics_ci_test.png](figures/13_metrics_ci_test.png) | All scores with 95% CIs |
| [figures/14_error_by_distance_test.png](figures/14_error_by_distance_test.png) | Scores by distance to the nearest visible radar |
| [figures/gator_glaciology_logo.png](figures/gator_glaciology_logo.png) | Gator Glaciology Lab logo |

## Not in the repository (rebuild or download)

| Path | How to get it |
|---|---|
| `data/raw/` | BedMachine Antarctica v3 (NSIDC-0756 v3, doi:10.5067/FPSU0V1MWUB6) and the gridded Bedmap3 radar thickness `.npy` (provided through the GLY4930 course, Lab 1; derived from Bedmap3: Pritchard, H. D. et al. (2025) Bedmap3 updated ice bed, surface and thickness gridded datasets for Antarctica. Scientific Data 12:414, doi:10.1038/s41597-025-04672-y). Links in `config.yaml` |
| `data/interim/region.nc` | `python scripts/download_data.py` or `run_pipeline.py --stages region` (needs `data/raw/`) |
| `data/sgs/` (`geomodel.pkl`, `sgs_*.npz`) | `download_data.py` or `run_pipeline.py --stages geomodel,sgs` (~1 h) |
| `results/checkpoints/best.pt`, `last.pt` | `best.pt` is copied from `sample_data/` by `download_data.py`; retrain with `--stages train` (~2.5 h) |
| `results/ensembles/` | `download_data.py` (val/test at 100 steps) or `--stages sample --split test --sample-steps N` |
| `results/figures/` | `run_pipeline.py --stages figures` and notebook 07 |
| `quick_demo_output/` | `python scripts/run_quick_demo.py` |
| `logs/` | written by every `run_pipeline.py` run |
| `data_dryrun/`, `results_dryrun/` | `run_pipeline.py ... --max-patches 5` |
