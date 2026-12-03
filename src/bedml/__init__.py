"""
bedml -- bed-topography machine learning for the Antarctic Peninsula
=====================================================================

The package is organised as a PIPELINE of stages. Each module owns one job;
pipeline.py strings them together. Nothing in here makes plots except
plotting.py, and nothing reads raw files except data_io.py.

    config.py     load config.yaml; dry-run settings (--max-patches)  (used by everything)
    data_io.py    STAGE 1  raw BedMachine + Bedmap3 -> region cut-out      (Lab 1)
    demo_data.py  STAGE 1* synthetic region with the same variables (tests only)
    patches.py    STAGE 2  region -> 32x32 patches, train/val/test split    (Lab 4 idea)
    geostats.py   STAGE 3-4 trend, normal score, variogram, SGS              (Labs 2-3)
    sgs_runner.py STAGE 4  long SGS runs: chunks, progress, resume after a crash
    chunking.py   STAGE 4+6 the chunk/resume/merge recipe shared by SGS and sampling (M5)
    diffusion.py  STAGE 5-6 conditional U-Net + DDPM: train and sample (DDIM, batched, chunked: M5)
    metrics.py    STAGE 7  score ensembles against held-out radar
    plotting.py   STAGE 8  figures, 3D block, context map, animation
    pipeline.py   runs the stages in order, passing files between them
    runlog.py     copies a terminal run's output into logs/<time>_<name>.log
    timing.py     M5: fair end-to-end time comparison, SGS (gstatsim + fast) vs diffusion
    quick_demo.py both methods on the bundled sample_data/ in minutes (scripts/run_quick_demo.py, notebook 08)
"""
__version__ = "0.1.0"
