# Greenland Ice-Marginal Lake Temperature PGDL Model

Physics-Guided Deep Learning (PGDL) framework for daily surface water temperature reconstruction across 468 Greenland ice-marginal lakes (`1980–2024`). It couples a two-layer freshwater and dynamic lake-ice 0D energy balance model with a 5-fold residual LSTM (Stage 1) and melt-season (`DOY 121–304`) `±14 d` Landsat temporal kernel assimilation (Stage 2).

## Model Workflow

![Model Workflow](docs/model_workflow.png)

## Repository Layout

- `config/default_n4_yearfold.json` — Model, QC, 5-fold CV, physical constraint, and Stage 2 parameters.
- `src/` — Core pipeline: `physics.py`, `data_io.py`, `model.py`, `train_cv.py`, `simulate_ensemble.py`, `post_calibration.py`, `validate_hobo_and_plot.py`.
- `examples/run_demo.py` — Self-contained synthetic smoke test (synthetic data only; not real Greenland observations).
- `scripts/extract/` — RACMO2.3p2 (`5.5 km` / `1 km`) and ITS_LIVE v2 extraction and merging scripts.
- `scripts/slurm/` — Parallel CPU SLURM scripts for JASMIN LOTUS.
- `docs/` — [FORCING_PROVENANCE.md](docs/FORCING_PROVENANCE.md), [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md), and workflow diagram (`model_workflow.png`/`.svg`).
- `outputs/figures/` — Summary validation and climatology figures (`300 DPI`).

## Setup & Usage

```bash
conda env create -f environment.yml
conda activate wp3-greenland-lakes-pgdl

# Quick end-to-end smoke test (uses synthetic test data only, ~15 s on CPU)
python examples/run_demo.py
```

Place merged forcing CSVs, `Landsat_merged_data_test_SW.csv`, `Lake_info_geo_lswt575.csv`, and `Train_lakeID.csv` under `inputs/` (see `docs/FORCING_PROVENANCE.md`), then run:

```bash
python src/train_cv.py --precompute --input-dir inputs --out-dir outputs --workers 8
python src/train_cv.py --all-folds --input-dir inputs --out-dir outputs
python src/simulate_ensemble.py --out-dir outputs
python src/post_calibration.py --out-dir outputs
python src/validate_hobo_and_plot.py --out-dir outputs --hobo-dir /path/to/HOBO_data
```

On JASMIN LOTUS (parallel CPU): `bash scripts/slurm/submit_jasmin_cpu_pipeline.sh`.

## Performance Summary (468 Lakes, 1980–2024)

| Product | N | R² | RMSE (°C) | MAE (°C) | Bias (°C) |
|---|---:|---:|---:|---:|---:|
| Stage 1 PGDL (`Predicted_PGDL_C`) | 36,096 | 0.919 | 0.72 | 0.51 | -0.01 |
| **Stage 2 Reanalysis (`LSWT_reanalysis_C`)** | **36,096** | **0.956** | **0.54** | **0.38** | **+0.01** |

## Validation & Summary Figures

![2024 HOBO and Landsat Validation](outputs/figures/fig1_hobo_landsat_validation_2024.png)

![Stage 2 Accuracy and Per-Lake Distributions](outputs/figures/fig2_overall_oof_accuracy.png)

![Spatial Performance and 1980-2024 Climatology](outputs/figures/fig3_spatial_skill_and_seasonal_cycle.png)

## Notes & License

- **Applicability**: Use `LSWT_reanalysis_C` for `1999–2024` gap-filled daily reconstruction (satellite-constrained) and `Predicted_PGDL_C` for consistent `1980–2024` trend analysis (`1980–1998` has no Landsat observations and reverts to climate-forced extrapolation).
- **Data policy**: This repository archives model code, configuration, figures, and evaluation metadata only; simulated daily lake temperature datasets are managed separately per NERC EIDC policy.
- **Funding**: Natural Environment Research Council (NERC), Grant `NE/X013537/1`.
- **License & Citation**: MIT License ([LICENSE](LICENSE)); citation metadata in [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json).
