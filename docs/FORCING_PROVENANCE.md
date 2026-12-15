# Forcing and Static Input Provenance

All meteorological, hydrological, and glaciological inputs were extracted from NetCDF archives hosted on JASMIN and aligned to a continuous daily grid from `1980-01-01` to `2024-12-31` (`16,437` days) for `575` WP1 Greenland ice-marginal lakes (`468` eligible lakes with `>= 10` Landsat observations).

## Temporal Coverage Justification (1980–2024)

The start date is fixed at `1980-01-01` because the JASMIN downward longwave radiation archive (`lwsd/`) contains files for `1958`, `1959`, and `1980–2022` only (`1960–1979` is absent). All other forcing variables span `1957/1958–2024`. Restricting the simulation strictly to `1980–2024` avoids gap-filling or backward-filling missing pre-1980 radiation.

## Daily Dynamic Forcing Fields

| Canonical variable | Merged input file | Source product | Native grid / CRS | Extraction method | Native unit | Conversion in solver |
|---|---|---|---|---|---|---|
| `T2M` | `t2m_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated (`o_lat_p=18.0, o_lon_p=142.5`) | Nearest grid cell | `K` | `T2M - 273.15` for `deg C` |
| `U10U`, `U10V` | `10u_merged_output.csv`, `10v_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `m s-1` | `U10 = max(hypot(u, v), 0.1)` |
| `PSURF` | `psurf_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `Pa` | Direct SI |
| `Q2M` | `q2m_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `kg kg-1` | Direct SI |
| `SW_down` | `sr_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `W m-2` | Direct SI |
| `LW_down` | `lr_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `W m-2` | Direct SI |
| `PREC` | `prec_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `kg m-2 s-1` | Direct SI (no `/86400`) |
| `EVAP` | `evap_merged_output.csv` | KNMI/IMAU RACMO2.3p2 FGRN055 | 5.5 km rotated | Nearest grid cell | `kg m-2 s-1` | Retained for provenance |
| `RUNOFF` | `runoff_merged_output.csv` | IMAU RACMO2.3p2 downscaled (`runoffcorr`) | 1 km EPSG:3413 (`2700 x 1496`) | Lake polygon mean (nearest-valid fallback) | `mm w.e. day-1` | `/ 86400.0` -> `kg m-2 s-1` |
| `SNOWMELT` | `snowmelt_merged_output.csv` | IMAU RACMO2.3p2 downscaled (`snowmeltcorr`) | 1 km EPSG:3413 (`2700 x 1496`) | Lake polygon mean (nearest-valid fallback) | `mm w.e. day-1` | Retained for provenance |

### RACMO2.3p2 Epoch Composition and 2021–2024 Extension

- `1980–1989`: `BN_RACMO2.3p2_FGRN055`
- `1990–2022`: `BN_RACMO2.3p2_ERA5_3h_FGRN055`
- `2023–2024`: `BN_RACMO2.3p2_ERA5_3h_1940_FGRN055` (`RACMO2_ADD/`)

In `RACMO2_ADD/`, five variable files (`t2m`, `u10m`, `v10m`, `psurf`, `q2m`) carry an erroneous NetCDF time-unit header (`days since 1940-01-01` instead of `days since 1950-01-01`) while their raw integer day offsets (`25933..27393`, 1,461 days) and `dtg` variable (`2021010100..2024123100`) correspond to `2021-01-01..2024-12-31`. During merging (`scripts/extract/prepare_inputs.py`), these indices are shifted back by exact integer day offsets (`2021-01-01 + (t - 2011-01-01)`), preserving `2024-02-29` without leap-day drift. Overlap checks over `2021–2022` between the historical and `RACMO2_ADD` archives confirm continuity (`t2m` r = 0.9995, MAE = 0.16 K; `precip` r = 0.9923); historical series are prioritized through `2022-12-31` and `RACMO2_ADD` supplies `2023–2024`.

## Static Lake Attributes (`Lake_info_geo_lswt575.csv`)

Eight static descriptors are standardized and supplied to the network (`LakeID` and `ID_L` are dropped prior to scaling):

| Column | Description | Unit | Source |
|---|---|---|---|
| `Lat`, `Lon` | Lake centroid latitude and longitude | `deg` (WGS84) | WP1 lake inventory (`RGI05_Glacial_lake_2020_lswt575.shp`) |
| `Area` | Lake surface area | `km2` | WP1 lake inventory |
| `Perimeter` | Lake perimeter | `km` | WP1 lake inventory |
| `Elevation` | Lake surface elevation | `m a.s.l.` | WP1 lake inventory |
| `Volume` | Estimated lake volume | `10^6 m3` | WP1 lake inventory |
| `Depth` | Mean lake depth (`Volume / Area`) | `m` | WP1 lake inventory |
| `V_mean` | Mean glacier ice velocity over lake polygon | `m yr-1` | NASA MEaSUREs ITS_LIVE v2 (`ITS_LIVE_velocity_120m_RGI05A_0000_v02.nc`, 120 m, EPSG:3413) |

## Observation Datasets

1. **Satellite training/evaluation target (WP1)**: Daily water-only Landsat Lake Surface Water Temperature (`Landsat_merged_data_test_SW.csv`). Sample-level QC retains observations within `[-25, 20] deg C` and `|OBS - Ts_phys| <= 15 deg C`. Lakes with `< 10` observations (`107` of `575`) are excluded, leaving `468` modeled lakes.
2. **Independent in-situ validation (WP2)**: Surface (`0 m`) HOBO temperature loggers deployed at Chime Lake (`ID_L = 26851`, sensors `A1`, `A2`, `A3`) and Caribou Lake (`ID_L = 26843`, sensors `B1`, `B2`, `B3`) from `2024-07-06` to `2024-09-21`. Logger records are never used in model training, early stopping, or bias estimation.
