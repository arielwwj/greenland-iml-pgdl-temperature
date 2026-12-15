# Output Data Dictionary

## Daily Time Series (`outputs/daily_timeseries_1980_2024/`)

One CSV per lake (`lake_<ID_L>_simulated_timeseries.csv`, `468` lakes), covering `1980-01-01` to `2024-12-31` (`16,437` daily rows, UTC).

| Column | Type | Unit | Description |
|---|---|---|---|
| `date` | `YYYY-MM-DD` | — | Calendar date |
| `LSWT_reanalysis_C` | `float` | `deg C` | Stage 2 daily surface temperature (Stage 1 PGDL + melt-season `±14 d` Landsat kernel assimilation) |
| `Predicted_PGDL_C` | `float` | `deg C` | Stage 1 5-fold PGDL ensemble daily surface temperature (climate-forced across `1980–2024`) |
| `Predicted_PGDL_std_C` | `float` | `deg C` | Inter-fold ensemble standard deviation across the 5 CV folds |
| `Ts_phys_C` | `float` | `deg C` | 0D two-layer freshwater + dynamic lake-ice energy balance surface temperature |
| `Ice_thickness_m` | `float` | `m` | 0D physical model lake-ice thickness (`0.0` = ice-free) |
| `Ice_cover_flag` | `int` (`0`/`1`) | — | `1` if `Ice_thickness_m > 0`, else `0` |
| `Observed_C` | `float` | `deg C` | QC-passed Landsat LSWT observation (`NaN` when unavailable) |

## Physical Post-Processing Rules

Both `Predicted_PGDL_C` and `LSWT_reanalysis_C` enforce:
1. Open water (`Ice_thickness_m == 0`): `T >= 0.0 deg C`.
2. Sub-freezing ice cover (`Ice_thickness_m > 0` and `Ts_phys_C < -0.05 deg C`): `T = Ts_phys_C` (ice-surface skin temperature; clamp `< 0` to `0.0 deg C` when computing liquid-water climatologies).
3. Cold-season foehn cap (Nov–Apr, `Ice_thickness_m >= 0.15 m`, `Ts_phys_C <= 0.05 deg C`): `T <= 0.0 deg C`.

## Evaluation Tables (`outputs/evaluation/`)

- `stage2_reanalysis_eval_points.csv`: Matched Landsat vs Stage 1/Stage 2/LOSO records (`N = 36,096`).
- `per_lake_stage2_metrics.csv`: Per-lake `R2`, `RMSE`, `MAE`, `Bias` (Stage 2 full and LOSO, `468` lakes).
- `per_lake_oof_metrics.csv`: Per-lake 5-fold whole-year OOF metrics for 0D physics and Stage 1 PGDL.
- `hobo_validation_metrics.csv`: Independent 2024 HOBO `0 m` logger validation (Chime & Caribou).
- `run_metadata.json`: Full configuration, data scope, and aggregated metrics.
