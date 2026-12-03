compare_region.py output for box testboxB
command: python scripts/compare_region.py --config <config> --box -1786250 -1490250 279250 591250 --name testboxB
162 patches (test: 159, region: 3), 50 realizations per patch, diffusion 100 steps.
metrics.csv: pooled metric + 95% CI (over patches) per method; paired.csv: diffusion - SGS with the
pre-registered close / not close verdict (D27); timing.csv: end-to-end times, speed-ups, break-even;
mosaic.png: region maps (patch seams expected).
