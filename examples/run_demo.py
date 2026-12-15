# -*- coding: utf-8 -*-
"""End-to-end synthetic smoke test for the WP3 PGDL lake temperature model.

IMPORTANT:
  This script generates purely SYNTHETIC meteorological forcing and synthetic
  summer observations in memory solely to verify software installation and
  end-to-end pipeline execution (~5 seconds on CPU). It does NOT contain or
  represent real Greenland lake observations or model outputs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model import PGDL_LSTM, TimeSeriesDataset, pgdl_loss, predict_numpy
from physics import BASIC_INPUT_COLS, PHYS_COLS_ORDER, T0_K, compute_phys_with_spinup
from post_calibration import apply_stage2_assimilation
from simulate_ensemble import apply_physical_constraints
from train_cv import compute_metrics


def make_synthetic_lake(seed: int, depth_m: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate 2 years of synthetic Arctic lake forcing (test data only)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
    doy = dates.dayofyear.to_numpy(dtype=float)
    ang = 2.0 * np.pi * (doy - 200.0) / 365.25

    t2m = T0_K - 6.0 + 14.0 * np.cos(ang) + rng.normal(0.0, 2.0, len(dates))
    sw = np.clip(110.0 + 135.0 * np.cos(2.0 * np.pi * (doy - 172.0) / 365.25), 0.0, 320.0)
    lw = np.clip(235.0 + 55.0 * np.cos(ang) + rng.normal(0.0, 8.0, len(dates)), 150.0, 340.0)
    u10 = np.clip(rng.normal(4.5, 1.5, len(dates)), 0.5, 14.0)
    psurf = np.full(len(dates), 100500.0)
    q2m = np.clip(0.003 + 0.0025 * np.cos(ang), 0.0004, 0.009)
    prec = np.clip(rng.exponential(1.2e-5, len(dates)), 0.0, 2e-4)
    runoff = np.where((doy >= 140) & (doy <= 265), rng.uniform(0.5, 8.0, len(dates)), 0.0)

    raw_df = pd.DataFrame(
        {
            "T2M": t2m, "PSURF": psurf, "Q2M": q2m, "U10": u10,
            "SW_down": sw, "LW_down": lw, "PREC": prec, "RUNOFF": runoff,
        },
        index=dates,
    )
    static_vec = rng.normal(0.0, 1.0, size=8).astype(np.float32)
    return raw_df, static_vec


def main():
    t0 = time.time()
    print("=" * 68)
    print("SYNTHETIC SMOKE TEST ONLY (NOT REAL GREENLAND OBSERVATIONS)")
    print("=" * 68)

    cfg = json.loads((REPO_ROOT / "config" / "default_n4_yearfold.json").read_text(encoding="utf-8"))
    win = int(cfg["window_size"])
    feat_cols = list(BASIC_INPUT_COLS) + list(PHYS_COLS_ORDER)
    n_lakes = 3

    rng = np.random.default_rng(42)
    x_list, y_list, s_list, ts_list, ta_list, wp_list, id_list = [], [], [], [], [], [], []
    lake_records = []

    # 1. Run 0D physical solver with 1-year cyclic spin-up on synthetic lakes
    for li in range(n_lakes):
        raw_df, s_vec = make_synthetic_lake(seed=100 + li, depth_m=15.0 + 10.0 * li)
        df_formal, df_ctx = compute_phys_with_spinup(raw_df, depth_m=15.0 + 10.0 * li, spinup_days=365, keep_context_days=win - 1)

        ts = df_formal["Ts_physC"].to_numpy(float)
        hi = df_formal["hmix0_ice"].to_numpy(float)
        ta_c = df_formal["T2M"].to_numpy(float) - T0_K
        doy = df_formal.index.dayofyear.to_numpy(int)

        # Synthetic sparse summer observations (bias-shifted physics + noise)
        summer = (doy >= 150) & (doy <= 275) & (hi <= 0.05)
        obs = np.full(len(df_formal), np.nan)
        cand = np.where(summer)[0]
        pick = rng.choice(cand, size=min(25, len(cand)), replace=False)
        obs[pick] = np.clip(ts[pick] * 0.65 - 1.2 + rng.normal(0.0, 0.4, len(pick)), 0.0, 15.0)

        mat = df_ctx[feat_cols].to_numpy(dtype=np.float32)
        mat = (mat - mat.mean(axis=0)) / np.where(mat.std(axis=0) < 1e-6, 1.0, mat.std(axis=0))
        all_windows = np.stack([mat[t : t + win] for t in range(len(df_formal))], axis=0)
        lake_records.append((df_formal, all_windows, s_vec, ts, hi, obs))

        for t in pick:
            x_list.append(all_windows[t])
            y_list.append(obs[t])
            s_list.append(s_vec)
            ts_list.append(ts[t])
            ta_list.append(ta_c[t])
            wp_list.append(1.0)
            id_list.append(li)

    # 2. Train PGDL_LSTM briefly on CPU to verify forward/backward pass
    ds = TimeSeriesDataset(
        np.stack(x_list), np.array(y_list)[:, None], np.stack(s_list),
        np.array(ts_list)[:, None], np.array(ta_list)[:, None], np.array(wp_list)[:, None],
        np.array(id_list),
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    device = torch.device("cpu")
    model = PGDL_LSTM(input_size=len(feat_cols), static_dim=8, n_lakes=n_lakes, hidden_size=32, emb_dim=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(5):
        for xb, yb, sb, tsb, tab, wpb, ib in loader:
            opt.zero_grad()
            yp, d_res = model(xb, sb, tsb, ib)
            loss = pgdl_loss(yp, yb, tab, d_res, wpb)
            loss.backward()
            opt.step()

    # 3. Stage 1 daily inference + physical constraints + Stage 2 kernel assimilation
    pp = cfg["physical_postprocess"]
    s2 = cfg["stage2_reanalysis"]
    obs_all, s1_all, s2_all = [], [], []
    winter_anom = 0
    for li, (df_formal, all_windows, s_vec, ts, hi, obs) in enumerate(lake_records):
        n_days = len(df_formal)
        raw_pred = predict_numpy(
            model, all_windows, np.repeat(s_vec[None, :], n_days, axis=0),
            ts[:, None], np.full(n_days, li), device=device,
        )
        months = df_formal.index.month.to_numpy(int)
        doy = df_formal.index.dayofyear.to_numpy(int)
        day_num = df_formal.index.to_numpy().astype("datetime64[D]").astype(float)

        pgdl = apply_physical_constraints(
            raw_pred, ts, hi, months,
            subfreezing_ts_threshold_c=float(pp["subfreezing_ts_threshold_C"]),
            winter_foehn_months=tuple(pp["winter_foehn_months"]),
            winter_foehn_min_hi_m=float(pp["winter_foehn_min_hi_m"]),
            open_water_floor_c=float(pp["open_water_floor_C"]),
        )
        rean_raw, _ = apply_stage2_assimilation(pgdl, obs, doy, day_num, s2)
        rean = apply_physical_constraints(
            rean_raw, ts, hi, months,
            subfreezing_ts_threshold_c=float(pp["subfreezing_ts_threshold_C"]),
            winter_foehn_months=tuple(pp["winter_foehn_months"]),
            winter_foehn_min_hi_m=float(pp["winter_foehn_min_hi_m"]),
            open_water_floor_c=float(pp["open_water_floor_C"]),
        )
        ok = np.isfinite(obs)
        obs_all.append(obs[ok]); s1_all.append(pgdl[ok]); s2_all.append(rean[ok])
        ice_w = np.isin(months, tuple(pp["winter_foehn_months"])) & (hi >= float(pp["winter_foehn_min_hi_m"]))
        winter_anom += int(np.sum(ice_w & (rean > 0.05)))

    m1 = compute_metrics(np.concatenate(obs_all), np.concatenate(s1_all))
    m2 = compute_metrics(np.concatenate(obs_all), np.concatenate(s2_all))
    print(f"[PASS] Synthetic 3-lake x 2-year pipeline finished in {time.time() - t0:.1f}s")
    print(f"       Stage 1 PGDL (synthetic test)      : RMSE={m1['RMSE']:.2f} C, MAE={m1['MAE']:.2f} C (N={m1['N']})")
    print(f"       Stage 2 Reanalysis (synthetic test): RMSE={m2['RMSE']:.2f} C, MAE={m2['MAE']:.2f} C (N={m2['N']})")
    print(f"       Winter ice anomalies (> 0.05 C)    : {winter_anom}")


if __name__ == "__main__":
    main()
