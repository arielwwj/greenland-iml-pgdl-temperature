# -*- coding: utf-8 -*-
"""Stage 2 melt-season Landsat reanalysis and 5-fold OOF / LOSO evaluation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from simulate_ensemble import apply_physical_constraints
from train_cv import compute_metrics


def _constrain(pred: np.ndarray, ts: np.ndarray, hi: np.ndarray, months: np.ndarray, pp: dict) -> np.ndarray:
    return apply_physical_constraints(
        pred,
        ts,
        hi,
        months,
        subfreezing_ts_threshold_c=float(pp["subfreezing_ts_threshold_C"]),
        winter_foehn_months=tuple(pp["winter_foehn_months"]),
        winter_foehn_min_hi_m=float(pp["winter_foehn_min_hi_m"]),
        open_water_floor_c=float(pp["open_water_floor_C"]),
    )


def time_kernel_delta(
    day_out: np.ndarray,
    day_src: np.ndarray,
    resid: np.ndarray,
    sigma: float = 14.0,
    lam: float = 2.0,
    exclude_self: bool = False,
) -> np.ndarray:
    if len(day_src) == 0:
        return np.zeros(len(day_out), dtype=np.float64)
    d = day_out.astype(np.float64)[:, None] - day_src.astype(np.float64)[None, :]
    w = np.exp(-0.5 * (d / sigma) ** 2)
    if exclude_self:
        w = np.where(np.abs(d) < 0.5, 0.0, w)
    return (w @ resid) / (w.sum(axis=1) + lam)


def apply_stage2_assimilation(
    pgdl: np.ndarray,
    obs: np.ndarray,
    doy: np.ndarray,
    day_num: np.ndarray,
    s2_cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply melt-season (+/-14 d) Landsat temporal kernel assimilation to Stage 1 PGDL."""
    use = (
        np.isfinite(obs)
        & np.isfinite(pgdl)
        & (obs >= float(s2_cfg["obs_min_C"]))
        & (obs <= float(s2_cfg["obs_max_C"]))
    )
    rean = np.asarray(pgdl, dtype=np.float64).copy()
    loso = np.asarray(pgdl, dtype=np.float64).copy()
    if int(use.sum()) < int(s2_cfg["min_obs_time_kernel"]):
        return rean, loso

    gate = (doy >= int(s2_cfg["doy_start"])) & (doy <= int(s2_cfg["doy_end"]))
    resid = obs[use] - pgdl[use]
    sigma, lam = float(s2_cfg["time_sigma_days"]), float(s2_cfg["time_lambda"])

    delta_full = time_kernel_delta(day_num, day_num[use], resid, sigma=sigma, lam=lam, exclude_self=False)
    rean = rean + np.where(gate, delta_full, 0.0)

    delta_loso = time_kernel_delta(day_num[use], day_num[use], resid, sigma=sigma, lam=lam, exclude_self=True)
    loso[use] = pgdl[use] + np.where(gate[use], delta_loso, 0.0)
    return rean, loso


def evaluate_oof_stage1(out_dir: Path, cfg: dict) -> dict:
    folds_dir, eval_dir = out_dir / "folds", out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pp = cfg["physical_postprocess"]

    fold_summaries, oof_frames = [], []
    for k in range(int(cfg["n_folds"])):
        oof_k = pd.read_csv(folds_dir / f"oof_fold{k}.csv", dtype={"Lake_ID": str})
        fold_summaries.append(json.loads((folds_dir / f"fold{k}_summary.json").read_text(encoding="utf-8")))
        oof_k["Predicted_PGDL_C"] = _constrain(
            oof_k["Predicted_bias_C"].to_numpy(float),
            oof_k["Ts_phys_C"].to_numpy(float),
            oof_k["Ice_thickness_m"].to_numpy(float),
            oof_k["Month"].to_numpy(int),
            pp,
        )
        oof_frames.append(oof_k)

    oof = pd.concat(oof_frames, ignore_index=True)
    oof.to_csv(eval_dir / "oof_predictions_all_folds.csv", index=False)

    y = oof["Observed_C"].to_numpy(float)
    m_phys = compute_metrics(y, oof["Ts_phys_C"].to_numpy(float))
    m_raw = compute_metrics(y, oof["Predicted_raw_C"].to_numpy(float))
    m_pgdl = compute_metrics(y, oof["Predicted_PGDL_C"].to_numpy(float))

    by_subset = {
        name: {"pgdl": compute_metrics(y[mask], oof.loc[mask, "Predicted_PGDL_C"].to_numpy(float))}
        for name, mask in (
            ("1980_2015", oof["Year"].to_numpy() < 2016),
            ("2016_2024", oof["Year"].to_numpy() >= 2016),
            ("year_2024_only_fold4", oof["Year"].to_numpy() == 2024),
            ("obs_ge_8C", y >= 8.0),
            ("obs_ge_10C", y >= 10.0),
        )
    }

    per_rows = []
    for lid, grp in oof.groupby("Lake_ID"):
        yt = grp["Observed_C"].to_numpy(float)
        mp = compute_metrics(yt, grp["Ts_phys_C"].to_numpy(float))
        m1 = compute_metrics(yt, grp["Predicted_PGDL_C"].to_numpy(float))
        per_rows.append({
            "Lake_ID": str(lid), "N_obs": int(len(grp)),
            "R2_phys": mp["R2"], "RMSE_phys": mp["RMSE"],
            "R2_PGDL": m1["R2"], "RMSE_PGDL": m1["RMSE"], "MAE_PGDL": m1["MAE"], "Bias_PGDL": m1["Bias"],
        })
    per_df = pd.DataFrame(per_rows).sort_values(by="Lake_ID", key=lambda s: s.astype(int))
    per_df.to_csv(eval_dir / "per_lake_oof_metrics.csv", index=False)

    print(f"[OOF] 0D Physics: {m_phys}\n[OOF] Stage 1 PGDL: {m_pgdl}", flush=True)
    return {
        "folds": fold_summaries,
        "pooled_phys_baseline": m_phys,
        "pooled_stage1_pgdl_raw": m_raw,
        "pooled_stage1_pgdl_final": m_pgdl,
        "by_subset": by_subset,
        "per_lake_summary": {
            "n_lakes": int(len(per_df)),
            "median_R2_PGDL": float(per_df["R2_PGDL"].median()),
            "median_RMSE_PGDL_C": float(per_df["RMSE_PGDL"].median()),
            "median_MAE_PGDL_C": float(per_df["MAE_PGDL"].median()),
            "iqr_RMSE_PGDL_C": [float(per_df["RMSE_PGDL"].quantile(0.25)), float(per_df["RMSE_PGDL"].quantile(0.75))],
        },
    }


def apply_stage2_to_all_daily_files(out_dir: Path, cfg: dict) -> dict:
    t0 = time.time()
    cache_dir, eval_dir = out_dir / "cache", out_dir / "evaluation"
    daily_dir, hobo_dir = out_dir / "daily_timeseries_1980_2024", eval_dir / "hobo_lakes_fold_series"
    meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
    eligible = meta["eligible_ids"]

    pp, s2 = cfg["physical_postprocess"], cfg["stage2_reanalysis"]
    foehn_months, foehn_hi = tuple(pp["winter_foehn_months"]), float(pp["winter_foehn_min_hi_m"])

    pooled_obs, pooled_pgdl, pooled_rean, pooled_loso = [], [], [], []
    eval_frames, per_lake_s2_rows = [], []
    winter_days_total = winter_pos_pgdl = winter_pos_rean = 0

    for i, lid in enumerate(eligible, 1):
        fpath = daily_dir / f"lake_{lid}_simulated_timeseries.csv"
        df = pd.read_csv(fpath, parse_dates=["date"])
        doy = df["date"].dt.dayofyear.to_numpy(dtype=np.int32)
        months = df["date"].dt.month.to_numpy(dtype=np.int32)
        day_num = df["date"].to_numpy().astype("datetime64[D]").astype(np.float64)

        obs = df["Observed_C"].to_numpy(dtype=np.float64)
        ts = df["Ts_phys_C"].to_numpy(dtype=np.float64)
        hi = df["Ice_thickness_m"].to_numpy(dtype=np.float64)

        pgdl = _constrain(df["Predicted_PGDL_C"].to_numpy(dtype=np.float64), ts, hi, months, pp)
        rean_raw, loso_raw = apply_stage2_assimilation(pgdl, obs, doy, day_num, s2)
        rean = _constrain(rean_raw, ts, hi, months, pp)
        loso = _constrain(loso_raw, ts, hi, months, pp)

        ok = np.isfinite(obs) & (obs >= float(s2["obs_min_C"])) & (obs <= float(s2["obs_max_C"]))
        if ok.any():
            o_k, p_k, r_k, l_k = obs[ok], pgdl[ok], rean[ok], loso[ok]
            pooled_obs.append(o_k); pooled_pgdl.append(p_k); pooled_rean.append(r_k); pooled_loso.append(l_k)
            eval_frames.append(pd.DataFrame({
                "Lake_ID": str(lid),
                "date": df.loc[ok, "date"].dt.strftime("%Y-%m-%d").to_numpy(),
                "Observed_C": np.round(o_k, 4),
                "Predicted_PGDL_C": np.round(p_k, 4),
                "LSWT_reanalysis_C": np.round(r_k, 4),
                "LSWT_reanalysis_LOSO_C": np.round(l_k, 4),
            }))
            ms2, mloso = compute_metrics(o_k, r_k), compute_metrics(o_k, l_k)
            per_lake_s2_rows.append({
                "Lake_ID": str(lid), "N_obs": int(ok.sum()),
                "R2_stage2": ms2["R2"], "RMSE_stage2": ms2["RMSE"], "MAE_stage2": ms2["MAE"], "Bias_stage2": ms2["Bias"],
                "R2_loso": mloso["R2"], "RMSE_loso": mloso["RMSE"], "MAE_loso": mloso["MAE"], "Bias_loso": mloso["Bias"],
            })

        ice_w = np.isin(months, foehn_months) & (hi >= foehn_hi)
        winter_days_total += int(ice_w.sum())
        winter_pos_pgdl += int(np.sum(ice_w & (pgdl > 0.05)))
        winter_pos_rean += int(np.sum(ice_w & (rean > 0.05)))

        date_str = df["date"].dt.strftime("%Y-%m-%d")
        pd.DataFrame({
            "date": date_str,
            "LSWT_reanalysis_C": np.round(rean, 4),
            "Predicted_PGDL_C": np.round(pgdl, 4),
            "Predicted_PGDL_std_C": df["Predicted_PGDL_std_C"],
            "Ts_phys_C": df["Ts_phys_C"],
            "Ice_thickness_m": df["Ice_thickness_m"],
            "Ice_cover_flag": df["Ice_cover_flag"],
            "Observed_C": df["Observed_C"],
        }).to_csv(fpath, index=False)

        h_file = hobo_dir / f"lake_{lid}_all_folds_daily.csv"
        if h_file.exists():
            hdf = pd.read_csv(h_file, parse_dates=["date"])
            f4_pgdl = _constrain(hdf["Fold4_PGDL_OOS2024_C"].to_numpy(dtype=np.float64), ts, hi, months, pp)
            pd.DataFrame({
                "date": hdf["date"].dt.strftime("%Y-%m-%d"),
                "LSWT_reanalysis_C": np.round(rean, 4),
                "Predicted_PGDL_C": np.round(pgdl, 4),
                "Predicted_PGDL_std_C": hdf["Predicted_PGDL_std_C"],
                "Fold4_PGDL_OOS2024_C": np.round(f4_pgdl, 4),
                "Ts_phys_C": hdf["Ts_phys_C"],
                "Ice_thickness_m": hdf["Ice_thickness_m"],
                "Ice_cover_flag": hdf["Ice_cover_flag"],
                "Observed_C": hdf["Observed_C"],
            }).to_csv(h_file, index=False)

        if i % 100 == 0 or i == len(eligible):
            print(f"[STAGE2] {i}/{len(eligible)} lakes ({(time.time()-t0):.1f}s)", flush=True)

    pd.concat(eval_frames, ignore_index=True).to_csv(eval_dir / "stage2_reanalysis_eval_points.csv", index=False)
    per_s2_df = pd.DataFrame(per_lake_s2_rows).sort_values(by="Lake_ID", key=lambda s: s.astype(int))
    per_s2_df.to_csv(eval_dir / "per_lake_stage2_metrics.csv", index=False)

    y_all = np.concatenate(pooled_obs)
    m_ens_pgdl = compute_metrics(y_all, np.concatenate(pooled_pgdl))
    m_ens_rean = compute_metrics(y_all, np.concatenate(pooled_rean))
    m_ens_loso = compute_metrics(y_all, np.concatenate(pooled_loso))

    print(f"[STAGE2] Ensemble PGDL: {m_ens_pgdl}\n[STAGE2] LOSO: {m_ens_loso}\n[STAGE2] Full: {m_ens_rean}", flush=True)
    return {
        "n_lakes_simulated": len(eligible),
        "date_start": meta["start_date"],
        "date_end": meta["end_date"],
        "n_days_per_lake": int(meta["n_days"]),
        "ensemble_stage1_pgdl_full": m_ens_pgdl,
        "ensemble_stage2_reanalysis_loso": m_ens_loso,
        "ensemble_stage2_reanalysis_full": m_ens_rean,
        "per_lake_stage2_summary": {
            "n_lakes": int(len(per_s2_df)),
            "mean_R2_stage2": float(per_s2_df["R2_stage2"].mean()),
            "median_R2_stage2": float(per_s2_df["R2_stage2"].median()),
            "mean_RMSE_stage2_C": float(per_s2_df["RMSE_stage2"].mean()),
            "median_RMSE_stage2_C": float(per_s2_df["RMSE_stage2"].median()),
            "mean_MAE_stage2_C": float(per_s2_df["MAE_stage2"].mean()),
            "median_MAE_stage2_C": float(per_s2_df["MAE_stage2"].median()),
        },
        "total_winter_ice_days_nov_apr": winter_days_total,
        "winter_ice_days_gt_0.05C_pgdl": winter_pos_pgdl,
        "winter_ice_days_gt_0.05C_reanalysis": winter_pos_rean,
        "stage2_runtime_sec": time.time() - t0,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Landsat reanalysis and metadata aggregation")
    parser.add_argument("--config", default="config/default_n4_yearfold.json")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    cache_meta = json.loads((out_dir / "cache" / "cache_meta.json").read_text(encoding="utf-8"))

    run_metadata = {
        "model_name": cfg["model_name"],
        "config": cfg,
        "data_scope": {
            "start_date": cache_meta["start_date"],
            "end_date": cache_meta["end_date"],
            "n_days": cache_meta["n_days"],
            "n_lakes_extracted": cache_meta["n_lakes_total_extracted"],
            "n_lakes_modeled": cache_meta["n_lakes_eligible"],
            "static_features": cache_meta["static_cols"],
            "dropped_id_cols": cache_meta["dropped_id_cols"],
            "n_time_features": len(cache_meta["feature_cols"]),
        },
        "oof_evaluation": evaluate_oof_stage1(out_dir, cfg),
        "database_and_reanalysis": apply_stage2_to_all_daily_files(out_dir, cfg),
    }
    meta_out = out_dir / "evaluation" / "run_metadata.json"
    meta_out.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print(f"[DONE] Metadata written to {meta_out}", flush=True)


if __name__ == "__main__":
    main()
