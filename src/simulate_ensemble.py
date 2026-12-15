# -*- coding: utf-8 -*-
"""Sharded 5-fold PGDL ensemble daily simulation (1980-2024) for 468 lakes.

Supports parallel SLURM array execution via --shard-idx and --num-shards.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from model import PGDL_LSTM
from train_cv import apply_month_biases


def apply_physical_constraints(
    pred_c: np.ndarray,
    ts_phys_c: np.ndarray,
    hi_m: np.ndarray,
    months: np.ndarray,
    subfreezing_ts_threshold_c: float = -0.05,
    winter_foehn_months: tuple[int, ...] = (11, 12, 1, 2, 3, 4),
    winter_foehn_min_hi_m: float = 0.15,
    open_water_floor_c: float = 0.0,
) -> np.ndarray:
    """Enforce thermodynamic bounds on daily lake surface temperature."""
    out = np.asarray(pred_c, dtype=np.float64).copy()
    ts = np.asarray(ts_phys_c, dtype=np.float64)
    hi = np.asarray(hi_m, dtype=np.float64)
    mo = np.asarray(months, dtype=np.int32)

    open_m = hi <= 1e-6
    out[open_m] = np.maximum(out[open_m], open_water_floor_c)

    subfreeze_ice_m = (hi > 1e-6) & (ts < subfreezing_ts_threshold_c)
    out[subfreeze_ice_m] = ts[subfreeze_ice_m]

    winter_foehn_m = (
        np.isin(mo, winter_foehn_months)
        & (hi >= winter_foehn_min_hi_m)
        & (ts <= 0.05)
    )
    out[winter_foehn_m] = np.minimum(out[winter_foehn_m], 0.0)
    return out


@torch.no_grad()
def simulate_shard(
    out_dir: Path,
    cfg: dict,
    device: torch.device,
    shard_idx: int = 0,
    num_shards: int = 1,
    batch_size: int = 2048,
):
    t0 = time.time()
    cache_dir = out_dir / "cache"
    folds_dir = out_dir / "folds"
    daily_dir = out_dir / "daily_timeseries_1980_2024"
    daily_dir.mkdir(parents=True, exist_ok=True)
    hobo_out_dir = out_dir / "evaluation" / "hobo_lakes_fold_series"
    hobo_out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
    eligible = meta["eligible_ids"]
    n_lakes = len(eligible)
    n_days = int(meta["n_days"])
    window_size = int(cfg["window_size"])
    n_feat = len(meta["feature_cols"])
    n_folds = int(cfg["n_folds"])
    dates = pd.date_range(meta["start_date"], meta["end_date"], freq="D")

    base_arr = np.load(cache_dir / "base_raw.npy", mmap_mode="r")
    phys_arr = np.load(cache_dir / "phys_raw.npy", mmap_mode="r")
    obs_arr = np.load(cache_dir / "obs_c.npy")
    ts_arr = np.load(cache_dir / "ts_phys.npy")
    hi_arr = np.load(cache_dir / "hi.npy")
    static_df = pd.read_csv(cache_dir / "static_attributes_eligible.csv", index_col=0)
    static_df.index = static_df.index.astype(str)

    static_scaler = joblib.load(folds_dir / "static_scaler.pkl")
    static_scaled = static_scaler.transform(
        static_df.loc[eligible].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    models, b_scalers, p_scalers, biases = [], [], [], []
    for k in range(n_folds):
        b_sc = joblib.load(folds_dir / f"base_scaler_fold{k}.pkl")
        p_sc = joblib.load(folds_dir / f"phys_scaler_fold{k}.pkl")
        bias_k = json.loads((folds_dir / f"lake_month_bias_fold{k}.json").read_text(encoding="utf-8"))
        m = PGDL_LSTM(
            input_size=n_feat,
            static_dim=static_scaled.shape[1],
            n_lakes=n_lakes,
            emb_dim=int(cfg["emb_dim"]),
            hidden_size=int(cfg["hidden_size"]),
            dropout=float(cfg["dropout"]),
            static_branch_scale=float(cfg["static_branch_scale"]),
            use_embedding=bool(cfg["use_embedding"]),
            lstm_static=bool(cfg["lstm_static"]),
        ).to(device)
        m.load_state_dict(
            torch.load(folds_dir / f"pgdl_best_fold{k}.pth", map_location=device, weights_only=True)
        )
        m.eval()
        models.append(m)
        b_scalers.append((
            b_sc.mean_.astype(np.float32),
            np.where(b_sc.scale_ == 0.0, 1.0, b_sc.scale_).astype(np.float32),
        ))
        p_scalers.append((
            p_sc.mean_.astype(np.float32),
            np.where(p_sc.scale_ == 0.0, 1.0, p_sc.scale_).astype(np.float32),
        ))
        biases.append(bias_k)

    min_t = float(cfg["qc"]["min_abs_temp_C"])
    max_t = float(cfg["qc"]["max_abs_temp_C"])
    max_resid = float(cfg["qc"]["max_abs_obs_minus_phys_C"])
    pp = cfg["physical_postprocess"]
    subfreeze_t = float(pp["subfreezing_ts_threshold_C"])
    foehn_months = tuple(pp["winter_foehn_months"])
    foehn_hi = float(pp["winter_foehn_min_hi_m"])
    open_floor = float(pp["open_water_floor_C"])
    months_arr = dates.month.to_numpy(dtype=np.int32)

    hobo_lakes = {"26851", "26843"}
    win_idx = np.arange(window_size)[None, :] + np.arange(n_days)[:, None]
    date_str = dates.strftime("%Y-%m-%d")

    my_indices = [li for li in range(n_lakes) if (li % num_shards) == shard_idx]
    print(f"[SHARD {shard_idx}/{num_shards}] Simulating {len(my_indices)} lakes on {device}", flush=True)

    for done_i, li in enumerate(my_indices, 1):
        lid = eligible[li]
        b_raw_l = np.asarray(base_arr[li], dtype=np.float32)
        p_raw_l = np.asarray(phys_arr[li], dtype=np.float32)
        ts_l = ts_arr[li].astype(np.float64)
        hi_l = hi_arr[li].astype(np.float64)
        obs_l = obs_arr[li].astype(np.float64)

        qc_ok = (
            np.isfinite(obs_l)
            & np.isfinite(ts_l)
            & (obs_l >= min_t)
            & (obs_l <= max_t)
            & (np.abs(obs_l - ts_l) <= max_resid)
        )
        obs_qc = np.where(qc_ok, obs_l, np.nan)

        svec = static_scaled[li]
        lids_rep = np.full(n_days, lid, dtype=object)

        fold_preds_nobias = np.empty((n_folds, n_days), dtype=np.float64)
        fold_preds_bias = np.empty((n_folds, n_days), dtype=np.float64)

        for k in range(n_folds):
            mb, sb = b_scalers[k]
            mp, sp = p_scalers[k]
            feat_l = np.concatenate([(b_raw_l - mb) / sb, (p_raw_l - mp) / sp], axis=1)

            preds_k = np.empty(n_days, dtype=np.float64)
            m = models[k]
            for start in range(0, n_days, batch_size):
                end = min(start + batch_size, n_days)
                w_batch = feat_l[win_idx[start:end]]
                xb = torch.as_tensor(w_batch, dtype=torch.float32, device=device)
                sb_t = torch.as_tensor(
                    np.repeat(svec[None, :], end - start, axis=0),
                    dtype=torch.float32, device=device,
                )
                tsb = torch.as_tensor(ts_l[start:end, None], dtype=torch.float32, device=device)
                ib = torch.full((end - start,), li, dtype=torch.long, device=device)
                yp, _ = m(xb, sb_t, tsb, ib)
                preds_k[start:end] = yp.detach().cpu().numpy().reshape(-1)

            fold_preds_nobias[k] = preds_k
            fold_preds_bias[k] = apply_month_biases(lids_rep, dates, preds_k, biases[k])

        ens_nobias = fold_preds_nobias.mean(axis=0)
        ens_unconstrained = fold_preds_bias.mean(axis=0)
        ens_std = fold_preds_bias.std(axis=0, ddof=1)
        ens_pgdl = apply_physical_constraints(
            ens_unconstrained, ts_l, hi_l, months_arr,
            subfreezing_ts_threshold_c=subfreeze_t,
            winter_foehn_months=foehn_months,
            winter_foehn_min_hi_m=foehn_hi,
            open_water_floor_c=open_floor,
        )

        df_out = pd.DataFrame({
            "date": date_str,
            "Predicted_PGDL_C": np.round(ens_pgdl, 4),
            "Predicted_PGDL_std_C": np.round(ens_std, 4),
            "Ts_phys_C": np.round(ts_l, 4),
            "Ice_thickness_m": np.round(hi_l, 4),
            "Ice_cover_flag": (hi_l > 1e-6).astype(np.int8),
            "Observed_C": np.round(obs_qc, 4),
        })
        df_out.to_csv(daily_dir / f"lake_{lid}_simulated_timeseries.csv", index=False)

        if lid in hobo_lakes:
            f4_pgdl = apply_physical_constraints(
                fold_preds_bias[4], ts_l, hi_l, months_arr,
                subfreezing_ts_threshold_c=subfreeze_t,
                winter_foehn_months=foehn_months,
                winter_foehn_min_hi_m=foehn_hi,
                open_water_floor_c=open_floor,
            )
            hdf = df_out.copy()
            hdf["Fold4_PGDL_OOS2024_C"] = np.round(f4_pgdl, 4)
            for k in range(n_folds):
                hdf[f"Fold{k}_bias_C"] = np.round(fold_preds_bias[k], 4)
            hdf.to_csv(hobo_out_dir / f"lake_{lid}_all_folds_daily.csv", index=False)

        if done_i % 10 == 0 or done_i == len(my_indices):
            print(
                f"[SHARD {shard_idx}/{num_shards}] {done_i}/{len(my_indices)} lakes "
                f"({(time.time()-t0)/60:.1f} min)",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description="Sharded 5-fold PGDL daily simulation")
    parser.add_argument("--config", default="config/default_n4_yearfold.json")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        os.environ["MKL_NUM_THREADS"] = str(args.threads)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    simulate_shard(Path(args.out_dir), cfg, device, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
