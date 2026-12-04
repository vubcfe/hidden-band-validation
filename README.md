# hidden-band-validation

Code and results for the article

> Cao Vu Bui, Thien-Nhat-Quang Le. *Is Wald's scale invariance safe for Sentinel-2 super-resolution? An in-sensor
> hidden-band test.* Submitted to Earth Science Informatics (2026).

**Hidden-band validation (HBV).** One of Sentinel-2's own 10 m bands is hidden, degraded to a synthetic 20 m band and
super-resolved with the remaining 10 m bands as guides. The network is trained under Wald's protocol (40 m -> 20 m) and
then applied at 20 m -> 10 m, where the measured 10 m band is the truth. The output is written as `U + alpha R`
(bicubic input plus scaled residual), and the gain that best matches the truth tells whether the network injects the
right amount of detail (alpha = 1) or too much (alpha < 1).

## Layout

| Path | Content |
|---|---|
| `hbv/hb.py` | Data packing, MTF-matched degradation (`--degr lanaras` for the degradation of Lanaras et al. 2018), DSen2 / EDSR-G / RCAN-G guided networks, Wald training, two-octave evaluation (`eval_oct`), per-tile sufficient statistics |
| `hbv/hb_v15.py` | Confirmatory evaluation on held-out blocks (V1-V3), truth shifts, frequency annuli, full-band RMSE, NDVI, reference-free criteria (D_s, D_rho, reprojection Q), in-sensor MTF fit of B8A (E1), public-model Wald check (E5) |
| `hbv/hb_v14.py` | PyTorch port of the public DSen2 model with a NumPy reference check, proxy evaluation |
| `hbv/hb_analyze.py`, `hb_controls.py`, `hb_cons.py`, `hb_conformal.py`, `hb_metrics.py`, `hb_v8.py`, `hb_v12.py`, `hb_v13c.py`, `hb_v14_analyze.py`, `hb_v15_analyze.py` | Analyses of the pre-registered stages v4-v15 (alpha optima, block bootstrap, sign-flip tests, Holm, conformal coverage, calibration transfer) |
| `hbv/remote_run.py` | Trains several seeds in parallel on one GPU host |
| `pilot/` | Stages v1-v3 (coherence-based gain estimators against cross-sensor references); these need per-tile statistics from an earlier study and are included for completeness |
| `paper/make_figs.py`, `paper/make_tables.py` | Result figures (Figs. 3, 4, 6, 7) and Tables 2 and 4-6 of the article, from `results/` only |
| `paper/Fig_pipeline.tex` | Fig. 1 of the article (method diagram, TikZ) |
| `paper/make_fig_map.py`, `paper/mapdata/` | Fig. 2 (study area: spatial blocks by split, SEN2NEON sites); `make_map_data.py` rebuilt `mapdata/blocks.json` from the packed patch file; borders from Natural Earth (public domain), NEON site coordinates from the NEON data portal |
| `paper/make_fig_example.py`, `paper/data/example_tile.npz` | Fig. 5 (visual example: DSen2, B8 hidden, the OOD tile with the median HP-RMSE change); `compute` re-runs inference and needs the packed data and a trained checkpoint, `plot` needs only the npz |
| `docs/online_resource_1.pdf` | Online Resource 1 of the article: register of all pre-registered tests with registration times, criteria, outcomes and deviations |
| `results/` | Summary JSON files of every stage and per-tile sufficient statistics (`*.csv.xz`) of stages v13-v15 |

The stage labels (v1-v15, V1-V4, E1-E6) follow the register of pre-registered tests in Online Resource 1 of the
article, which lists each test, its criterion as registered, its outcome and its source file.

## Reproduce the numbers, tables and figures (CPU, minutes)

```bash
pip install -r requirements.txt
xz -dk results/*/*.csv.xz                      # per-tile statistics
python -I hbv/hb_v15_analyze.py main results/v15/v15_summary.json results/v15 results/v13
python -I hbv/hb_v15_analyze.py v4 results/v15/v4_summary.json results/v15/v4_lan_s0.csv results/v15/v4_lan_s1.csv results/v15/v4_lan_s2.csv
python -I paper/make_tables.py                 # writes paper/tables/*.tex
python paper/make_figs.py                      # writes paper/figs/Fig3,4,6,7.{pdf,eps}
python paper/make_fig_map.py                   # Fig. 2
python paper/make_fig_example.py plot          # Fig. 5
(cd paper && pdflatex Fig_pipeline.tex)        # Fig. 1
```

## Retrain and re-evaluate (GPU)

The input data are Sentinel-2 Level-2A patches (256 x 256 px at 10 m) over three agricultural regions of Vietnam,
cut by spatial block into train / val / test / test_ood, plus the Sentinel-2 tiles of SEN2NEON
(Donike et al. 2026, doi:10.1109/LGRS.2026.3703947) and SEN2VENuS (Michel et al. 2022, doi:10.3390/data7070096).
The packed file (`hb_data.h5`, about 4 GB) is available from the authors on request.

```bash
python hbv/hb.py pack <patch_dir> <sen2neon_dir> <sen2venus_dir> hb_data.h5
python hbv/hb.py train hb_data.h5 runs/B08_s0 --hide B08 --seed 0 --iters 100000 [--arch edsr|rcan] [--degr lanaras]
python hbv/hb.py eval_oct hb_data.h5 runs/B08_s0/last.pt oct_B08_s0.csv
python hbv/hb_v15.py eval hb_data.h5 runs/B08_s0/last.pt v15_B08_s0.csv
```


## License

MIT (code). The result files are released under CC BY 4.0.
