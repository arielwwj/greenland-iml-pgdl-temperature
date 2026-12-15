# -*- coding: utf-8 -*-
"""Fast, exact forcing/observation loading, QC, and parallel physics precomputation."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from physics import (
    BASIC_INPUT_COLS,
    PHYS_COLS_ORDER,
    T0_K,
    compute_phys_with_spinup,
    saturation_vapor_pressure_k,
)

STATIC_ID_COLS = ("LakeID", "ID_L", "Lake_ID")

# Exact filename -> canonical variable name mapping
EXACT_FILE_MAP = {
    "sr_merged_output.csv": "SW_down",
    "lr_merged_output.csv": "LW_down",
    "t2m_merged_output.csv": "T2M",
    "q2m_merged_output.csv": "Q2M",
    "psurf_merged_output.csv": "PSURF",
    "10u_merged_output.csv": "U10U",
    "10v_merged_output.csv": "U10V",
    "prec_merged_output.csv": "PREC",
    "runoff_merged_output.csv": "RUNOFF",
    "snowmelt_merged_output.csv": "SNOWMELT",
    "evap_merged_output.csv": "EVAP",
}

OBS_FILENAME = "Landsat_merged_data_test_SW.csv"


def humidity_to_qspec(h_vals: np.ndarray, t_k: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    """Convert humidity series to specific humidity (kg kg-1) if needed."""
    arr = np.asarray(h_vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full_like(arr, 0.003, dtype=np.float64)
    p95 = np.nanpercentile(finite, 95)
    p5 = np.nanpercentile(finite, 5)
    if p95 <= 0.08 and p5 >= 0.0:
        return np.clip(arr, 0.0, 0.05)
    rh = arr.copy()
    if np.nanmean(rh > 2.0) > 0.2:
        rh = rh / 100.0
    rh = np.clip(rh, 0.0, 1.0)
    es = saturation_vapor_pressure_k(t_k, over_ice=False)
    e = rh * es
    eps = 0.622
    q = (eps * e) / np.maximum(p_pa - (1.0 - eps) * e, 100.0)
    return np.clip(q, 0.0, 0.05)


def load_merged_tables(
    merged_dir: str | Path,
    start_date: str = "1980-01-01",
    end_date: str = "2024-12-31",
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DatetimeIndex]:
    """Load all merged forcing CSVs and Landsat observations using exact filenames."""
    merged_dir = Path(merged_dir)
    date_index = pd.date_range(start=start_date, end=end_date, freq="D")

    meteo: dict[str, pd.DataFrame] = {}
    for fname, var in EXACT_FILE_MAP.items():
        fpath = merged_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected forcing file missing: {fpath}")
        df = pd.read_csv(fpath, low_memory=False)
        dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        valid = dt.notna()
        df = df.loc[valid].copy()
        df.index = dt[valid]
        df = df.iloc[:, 1:]
        df = df[~df.index.duplicated(keep="first")].sort_index()
        df.columns = df.columns.astype(str)
        meteo[var] = df.reindex(date_index)

    obs_path = merged_dir / OBS_FILENAME
    if not obs_path.exists():
        raise FileNotFoundError(f"Expected Landsat observation file missing: {obs_path}")
    obsdf = pd.read_csv(obs_path, low_memory=False)
    obsdf.columns = obsdf.columns.astype(str)
    dt_o = pd.to_datetime(obsdf.iloc[:, 0], errors="coerce", dayfirst=True)
    valid_o = dt_o.notna()
    obsdf = obsdf.loc[valid_o].copy()
    obsdf.index = dt_o[valid_o]
    obsdf = obsdf.iloc[:, 1:]
    obsdf = obsdf[~obsdf.index.duplicated(keep="first")].sort_index()
    obsdf = obsdf.reindex(date_index)
    return meteo, obsdf, date_index


def load_static_attributes(
    lake_info_path: str | Path,
    eligible_ids: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Load static lake table aligned to eligible_ids, dropping identifier columns."""
    info = pd.read_csv(lake_info_path, index_col=0)
    info.index = info.index.astype(str)
    missing = [lid for lid in eligible_ids if lid not in info.index]
    if missing:
        raise KeyError(f"Static table missing {len(missing)} eligible lakes, e.g. {missing[:5]}")
    info = info.loc[eligible_ids].copy()
    dropped = [c for c in STATIC_ID_COLS if c in info.columns]
    if dropped:
        info = info.drop(columns=dropped)
    return info, dropped


def build_lake_raw_df(
    lid: str,
    meteo: dict[str, pd.DataFrame],
    obsdf: pd.DataFrame,
    date_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Assemble clean 1980-2024 daily meteorological + observation table for one lake."""
    out = pd.DataFrame(index=date_index)
    for var, df in meteo.items():
        out[var] = pd.to_numeric(df[lid], errors="coerce") if lid in df.columns else np.nan
    out["OBS_C"] = pd.to_numeric(obsdf[lid], errors="coerce") if lid in obsdf.columns else np.nan

    out["T2M"] = out["T2M"].ffill().bfill().fillna(T0_K)
    out["PSURF"] = out["PSURF"].ffill().bfill().fillna(9.0e4).clip(2e4, 1.5e5)
    q_arr = humidity_to_qspec(
        out["Q2M"].to_numpy(dtype=float),
        out["T2M"].to_numpy(dtype=float),
        out["PSURF"].to_numpy(dtype=float),
    )
    out["Q2M"] = pd.Series(q_arr, index=date_index).ffill().bfill().fillna(0.003).clip(0.0, 0.05)

    for col in ("SW_down", "LW_down", "PREC", "RUNOFF", "SNOWMELT", "EVAP"):
        if col not in out.columns:
            out[col] = 0.0
        out[col] = out[col].ffill().bfill().fillna(0.0)

    u = out["U10U"].ffill().bfill().fillna(0.0)
    v = out["U10V"].ffill().bfill().fillna(0.0)
    out["U10"] = np.hypot(u, v).clip(lower=0.1)
    return out


def _physics_worker(args):
    """ProcessPool worker computing spun-up physics and feature arrays for one lake."""
    idx_lake, lid, raw_df, depth_m, spinup_days, ctx_days, base_cols, raw_cols = args
    df_formal, df_ctx = compute_phys_with_spinup(
        raw_df, depth_m=depth_m, spinup_days=spinup_days, keep_context_days=ctx_days
    )
    base = df_ctx[base_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    phys_src = [c[:-4] for c in raw_cols]
    phys = df_ctx[phys_src].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

    return (
        idx_lake,
        base.to_numpy(dtype=np.float32),
        phys.to_numpy(dtype=np.float32),
        df_formal["OBS_C"].to_numpy(dtype=np.float32),
        df_formal["Ts_physC"].to_numpy(dtype=np.float32),
        df_formal["Ts_botC"].to_numpy(dtype=np.float32),
        df_formal["hmix0_ice"].to_numpy(dtype=np.float32),
        (df_formal["T2M"].to_numpy(dtype=np.float32) - np.float32(T0_K)),
    )


def precompute_and_cache(
    input_dir: str | Path,
    cache_dir: str | Path,
    cfg: dict,
    n_workers: int = 8,
) -> dict:
    """Precompute spun-up physical baselines and save fast memory-mappable arrays."""
    input_dir = Path(input_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    merged_dir = input_dir / "merged"
    train_id_csv = input_dir / "Train_lakeID.csv"
    lake_info_csv = input_dir / "Lake_info_geo_lswt575.csv"

    start_date = cfg["start_date"]
    end_date = cfg["end_date"]
    window_size = int(cfg["window_size"])
    spinup_days = int(cfg["spinup_days"])
    ctx_days = window_size - 1
    min_lake_obs = int(cfg["qc"]["min_landsat_obs_per_lake"])

    meteo, obsdf, date_index = load_merged_tables(merged_dir, start_date, end_date)

    # Diagnostic summary of forcing units/ranges
    forcing_summary = {}
    for var in ("T2M", "SW_down", "LW_down", "PREC", "RUNOFF", "SNOWMELT", "EVAP", "PSURF", "Q2M"):
        vals = meteo[var].to_numpy(dtype=float)
        forcing_summary[var] = {
            "min": float(np.nanmin(vals)),
            "median": float(np.nanmedian(vals)),
            "p99": float(np.nanpercentile(vals, 99)),
            "max": float(np.nanmax(vals)),
            "nan_frac": float(np.isnan(vals).mean()),
        }

    all_ids = pd.read_csv(train_id_csv)["Lake_ID"].astype(str).tolist()
    eligible = []
    for lid in all_ids:
        if lid in obsdf.columns:
            cnt = int(pd.to_numeric(obsdf[lid], errors="coerce").notna().sum())
            if cnt >= min_lake_obs:
                eligible.append(lid)
    eligible = sorted(eligible, key=lambda x: int(x) if x.isdigit() else x)

    lake_info_raw, dropped_id_cols = load_static_attributes(lake_info_csv, eligible)
    base_cols = sorted(BASIC_INPUT_COLS)
    raw_cols = sorted([c + "_raw" for c in PHYS_COLS_ORDER])

    n_lakes = len(eligible)
    n_days = len(date_index)
    n_ctx_total = n_days + ctx_days

    base_arr = np.empty((n_lakes, n_ctx_total, len(base_cols)), dtype=np.float32)
    phys_arr = np.empty((n_lakes, n_ctx_total, len(raw_cols)), dtype=np.float32)
    obs_arr = np.empty((n_lakes, n_days), dtype=np.float32)
    ts_arr = np.empty((n_lakes, n_days), dtype=np.float32)
    tb_arr = np.empty((n_lakes, n_days), dtype=np.float32)
    hi_arr = np.empty((n_lakes, n_days), dtype=np.float32)
    ta_arr = np.empty((n_lakes, n_days), dtype=np.float32)

    tasks = []
    for i, lid in enumerate(eligible):
        raw_df = build_lake_raw_df(lid, meteo, obsdf, date_index)
        depth_m = float(lake_info_raw.loc[lid, "Depth"])
        tasks.append((i, lid, raw_df, depth_m, spinup_days, ctx_days, base_cols, raw_cols))

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_physics_worker, tasks, chunksize=8):
                idx_l, b, p, o, ts, tb, hi, ta = res
                base_arr[idx_l] = b
                phys_arr[idx_l] = p
                obs_arr[idx_l] = o
                ts_arr[idx_l] = ts
                tb_arr[idx_l] = tb
                hi_arr[idx_l] = hi
                ta_arr[idx_l] = ta
    else:
        for t in tasks:
            idx_l, b, p, o, ts, tb, hi, ta = _physics_worker(t)
            base_arr[idx_l] = b
            phys_arr[idx_l] = p
            obs_arr[idx_l] = o
            ts_arr[idx_l] = ts
            tb_arr[idx_l] = tb
            hi_arr[idx_l] = hi
            ta_arr[idx_l] = ta

    np.save(cache_dir / "base_raw.npy", base_arr)
    np.save(cache_dir / "phys_raw.npy", phys_arr)
    np.save(cache_dir / "obs_c.npy", obs_arr)
    np.save(cache_dir / "ts_phys.npy", ts_arr)
    np.save(cache_dir / "ts_bot.npy", tb_arr)
    np.save(cache_dir / "hi.npy", hi_arr)
    np.save(cache_dir / "ta_c.npy", ta_arr)
    lake_info_raw.to_csv(cache_dir / "static_attributes_eligible.csv")

    meta = {
        "start_date": start_date,
        "end_date": end_date,
        "n_days": n_days,
        "ctx_days": ctx_days,
        "spinup_days": spinup_days,
        "n_lakes_total_extracted": len(all_ids),
        "n_lakes_eligible": n_lakes,
        "eligible_ids": eligible,
        "lake_index": {lid: i for i, lid in enumerate(eligible)},
        "base_cols": base_cols,
        "raw_cols": raw_cols,
        "feature_cols": base_cols + raw_cols,
        "static_cols": list(lake_info_raw.columns),
        "dropped_id_cols": dropped_id_cols,
        "forcing_summary": forcing_summary,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_qc_windows_from_cache(cache_dir: str | Path, cfg: dict):
    """Extract all QC-passed 60-day supervised windows strictly within 1980-2024."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))

    base_arr = np.load(cache_dir / "base_raw.npy", mmap_mode="r")
    phys_arr = np.load(cache_dir / "phys_raw.npy", mmap_mode="r")
    obs_arr = np.load(cache_dir / "obs_c.npy")
    ts_arr = np.load(cache_dir / "ts_phys.npy")
    hi_arr = np.load(cache_dir / "hi.npy")
    ta_arr = np.load(cache_dir / "ta_c.npy")
    static_df = pd.read_csv(cache_dir / "static_attributes_eligible.csv", index_col=0)
    static_df.index = static_df.index.astype(str)

    dates = pd.date_range(meta["start_date"], meta["end_date"], freq="D")
    window_size = int(cfg["window_size"])
    ctx_days = int(meta["ctx_days"])
    min_t = float(cfg["qc"]["min_abs_temp_C"])
    max_t = float(cfg["qc"]["max_abs_temp_C"])
    max_resid = float(cfg["qc"]["max_abs_obs_minus_phys_C"])
    phys_err_scale = float(cfg["phys_err_scale_C"])

    eligible = meta["eligible_ids"]
    n_base = len(meta["base_cols"])
    n_phys = len(meta["raw_cols"])
    n_feat = n_base + n_phys

    # Only formal dates >= window_size - 1 inside 1980..2024 (spin-up context never enters supervised training)
    min_day_idx = window_size - 1

    valid_mask = (
        np.isfinite(obs_arr)
        & np.isfinite(ts_arr)
        & (obs_arr >= min_t)
        & (obs_arr <= max_t)
        & (np.abs(obs_arr - ts_arr) <= max_resid)
    )
    valid_mask[:, :min_day_idx] = False

    lake_indices, day_indices = np.where(valid_mask)
    n_samples = len(lake_indices)

    X_raw = np.empty((n_samples, window_size, n_feat), dtype=np.float32)
    y_all = np.empty((n_samples, 1), dtype=np.float32)
    ts_all = np.empty((n_samples, 1), dtype=np.float32)
    ta_all = np.empty((n_samples, 1), dtype=np.float32)
    wp_all = np.empty((n_samples, 1), dtype=np.float32)
    hi_all = np.empty((n_samples,), dtype=np.float32)
    lids_all = np.empty((n_samples,), dtype=object)
    dates_all = np.empty((n_samples,), dtype="datetime64[ns]")

    static_vals = static_df.loc[eligible].to_numpy(dtype=np.float32)
    S_raw_all = static_vals[lake_indices]

    for k in range(n_samples):
        li = int(lake_indices[k])
        di = int(day_indices[k])
        # Position inside ctx-prepended array is di + ctx_days
        end_pos = di + ctx_days + 1
        start_pos = end_pos - window_size
        X_raw[k, :, :n_base] = base_arr[li, start_pos:end_pos, :]
        X_raw[k, :, n_base:] = phys_arr[li, start_pos:end_pos, :]
        yv = float(obs_arr[li, di])
        tsv = float(ts_arr[li, di])
        y_all[k, 0] = yv
        ts_all[k, 0] = tsv
        ta_all[k, 0] = float(ta_arr[li, di])
        wp_all[k, 0] = float(np.exp(-((abs(yv - tsv) / phys_err_scale) ** 2)))
        hi_all[k] = float(hi_arr[li, di])
        lids_all[k] = eligible[li]
        dates_all[k] = dates[di].to_datetime64()

    return {
        "meta": meta,
        "X_raw": X_raw,
        "y": y_all,
        "S_raw": S_raw_all,
        "Ts_phys": ts_all,
        "TaC": ta_all,
        "W_phys": wp_all,
        "hi": hi_all,
        "lake_idx": lake_indices.astype(np.int64),
        "lids": lids_all,
        "dates": pd.to_datetime(dates_all),
        "static_df": static_df,
    }
