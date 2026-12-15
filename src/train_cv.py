# -*- coding: utf-8 -*-
"""Strictly leak-free 5-fold interleaved year-block CV for WP3 PGDL lake model.

Design:
  - Test set for fold k: strictly all observations in years (year % 5 == k).
    Test years NEVER enter scaling, training, early stopping, or bias estimation.
  - Non-test pool (year % 5 != k, 80% of all years): split 85%/15% into fit and
    early-stopping validation (stratified by lake when possible), monitoring
    raw validation RMSE (`val_raw_RMSE`) with `min_epochs` warmup so the LSTM
    converges fully on synoptic and seasonal dynamics rather than stopping at
    epoch 1-3 on a flat monthly-bias baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from data_io import build_qc_windows_from_cache, precompute_and_cache
from model import PGDL_LSTM, TimeSeriesDataset, pgdl_loss, predict_numpy


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() == 0:
        return {"R2": float("nan"), "RMSE": float("nan"), "MAE": float("nan"), "Bias": float("nan"), "N": 0}
    yt, yp = yt[m], yp[m]
    return {
        "R2": float(r2_score(yt, yp)) if len(yt) > 1 else float("nan"),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "Bias": float(np.mean(yp - yt)),
        "N": int(len(yt)),
    }


def transform_windows_inplace(
    x: np.ndarray, base_scaler: StandardScaler, phys_scaler: StandardScaler, n_base: int
) -> np.ndarray:
    mean_b = base_scaler.mean_.astype(np.float32)
    scale_b = np.where(base_scaler.scale_ == 0.0, 1.0, base_scaler.scale_).astype(np.float32)
    mean_p = phys_scaler.mean_.astype(np.float32)
    scale_p = np.where(phys_scaler.scale_ == 0.0, 1.0, phys_scaler.scale_).astype(np.float32)
    x[:, :, :n_base] = (x[:, :, :n_base] - mean_b) / scale_b
    x[:, :, n_base:] = (x[:, :, n_base:] - mean_p) / scale_p
    return x


def fit_month_biases(
    lids, dates, y_true, y_pred, min_month: int = 3, min_annual: int = 5
) -> dict[str, dict]:
    frame = pd.DataFrame({
        "lid": np.asarray(lids).astype(str),
        "month": pd.to_datetime(dates).month.to_numpy(),
        "err": np.asarray(y_true, dtype=np.float64).reshape(-1)
        - np.asarray(y_pred, dtype=np.float64).reshape(-1),
    })
    annual = frame.groupby("lid")["err"].agg(["mean", "count"])
    monthly = frame.groupby(["lid", "month"])["err"].agg(["mean", "count"])
    out: dict[str, dict] = {}
    for lid, row in annual.iterrows():
        out[str(lid)] = {
            "annual": float(row["mean"]) if int(row["count"]) >= min_annual else 0.0,
            "months": {},
        }
    for (lid, month), row in monthly.iterrows():
        if int(row["count"]) >= min_month:
            out.setdefault(str(lid), {"annual": 0.0, "months": {}})
            out[str(lid)]["months"][str(int(month))] = float(row["mean"])
    return out


def apply_month_biases(lids, dates, y_pred, bias: dict[str, dict]) -> np.ndarray:
    months = pd.to_datetime(dates).month.to_numpy()
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    add = np.empty(len(pred), dtype=np.float64)
    for i, (lid, month) in enumerate(zip(np.asarray(lids).astype(str), months)):
        item = bias.get(str(lid))
        if not item:
            add[i] = 0.0
        else:
            m_dict = item["months"]
            add[i] = m_dict.get(str(int(month)), m_dict.get(int(month), item["annual"]))
    return pred + add


class EarlyStopper:
    def __init__(self, patience: int = 15, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.count = 0

    def step(self, metric: float) -> bool:
        if self.best is None or metric < self.best - self.min_delta:
            self.best = metric
            self.count = 0
            return False
        self.count += 1
        return self.count >= self.patience


def train_single_fold(fold: int, data: dict, cfg: dict, out_dir: Path, device: torch.device) -> dict:
    t0 = time.time()
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    meta = data["meta"]
    n_folds = int(cfg["n_folds"])
    n_base = len(meta["base_cols"])
    dates_all = data["dates"]
    years = dates_all.year.to_numpy()

    # Strictly sealed test years for fold k
    test_m = (years % n_folds) == fold
    nontest_idx = np.flatnonzero(~test_m)

    # Split non-test pool into 85% fit / 15% early-stop validation (zero test leakage)
    val_frac = float(cfg.get("nontest_val_fraction", 0.15))
    rng = np.random.RandomState(int(cfg["seed"]) + 100 * fold)
    perm = rng.permutation(nontest_idx)
    n_val = int(round(val_frac * len(perm)))
    val_idx = perm[:n_val]
    fit_idx = perm[n_val:]

    fit_m = np.zeros(len(years), dtype=bool)
    stop_m = np.zeros(len(years), dtype=bool)
    fit_m[fit_idx] = True
    stop_m[val_idx] = True

    # Fit feature scalers strictly on fit_m (zero test/val leakage)
    base_scaler = StandardScaler()
    phys_scaler = StandardScaler()
    x_fit_raw = data["X_raw"][fit_m]
    base_scaler.fit(x_fit_raw[:, :, :n_base].reshape(-1, n_base))
    phys_scaler.fit(x_fit_raw[:, :, n_base:].reshape(-1, x_fit_raw.shape[2] - n_base))

    static_scaler = StandardScaler()
    static_scaler.fit(data["static_df"].to_numpy(dtype=np.float32))
    S_scaled = static_scaler.transform(data["S_raw"]).astype(np.float32)

    X_scaled = transform_windows_inplace(
        np.array(data["X_raw"], copy=True), base_scaler, phys_scaler, n_base
    )

    def take(mask):
        return (
            X_scaled[mask],
            data["y"][mask],
            S_scaled[mask],
            data["Ts_phys"][mask],
            data["TaC"][mask],
            data["W_phys"][mask],
            data["lids"][mask],
            dates_all[mask],
            data["lake_idx"][mask],
            data["hi"][mask],
        )

    X_tr, y_tr, S_tr, Ts_tr, TaC_tr, Wp_tr, lids_tr, dates_tr, idx_tr, _ = take(fit_m)
    X_val, y_val, S_val, Ts_val, TaC_val, Wp_val, lids_val, dates_val, idx_val, _ = take(stop_m)
    X_te, y_te, S_te, Ts_te, TaC_te, Wp_te, lids_te, dates_te, idx_te, hi_te = take(test_m)

    print(
        f"[FOLD {fold}] device={device} fit={len(X_tr)} val={len(X_val)} test={len(X_te)} "
        f"test_years={sorted(set(years[test_m].tolist()))}",
        flush=True,
    )

    seed = int(cfg["seed"]) + fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = PGDL_LSTM(
        input_size=X_tr.shape[2],
        static_dim=S_tr.shape[1],
        n_lakes=meta["n_lakes_eligible"],
        emb_dim=int(cfg["emb_dim"]),
        hidden_size=int(cfg["hidden_size"]),
        dropout=float(cfg["dropout"]),
        static_branch_scale=float(cfg["static_branch_scale"]),
        use_embedding=bool(cfg["use_embedding"]),
        lstm_static=bool(cfg["lstm_static"]),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(cfg["lr_factor"]),
        patience=int(cfg["lr_patience"]),
        min_lr=float(cfg["min_lr"]),
    )

    bs = int(cfg["batch_size"])
    train_loader = DataLoader(
        TimeSeriesDataset(X_tr, y_tr, S_tr, Ts_tr, TaC_tr, Wp_tr, idx_tr),
        batch_size=bs, shuffle=True,
    )

    stopper = EarlyStopper(patience=int(cfg["early_stop_patience"]))
    min_epochs = int(cfg.get("min_epochs", 15))
    best_rmse = float("inf")
    best_epoch = 0
    best_path = folds_dir / f"pgdl_best_fold{fold}.pth"
    y_tr_flat = y_tr.reshape(-1).astype(np.float64)
    min_m_obs = int(cfg["month_bias"]["min_month_obs"])
    min_a_obs = int(cfg["month_bias"]["min_annual_obs"])

    for ep in range(1, int(cfg["num_epochs"]) + 1):
        model.train()
        tot_tr, n_tr = 0.0, 0
        for xb, yb, sb, tsb, tacb, wpb, ib in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            sb = sb.to(device)
            tsb = tsb.to(device)
            tacb = tacb.to(device)
            wpb = wpb.to(device)
            ib = ib.to(device)
            optimizer.zero_grad()
            yp, delta = model(xb, sb, tsb, ib)
            loss = pgdl_loss(
                yp, yb, tacb, delta, wpb,
                delta_huber=float(cfg["delta_huber_C"]),
                lambda_phys=float(cfg["lambda_phys"]),
                summer_alpha=float(cfg["summer_alpha"]),
                summer_t0=float(cfg["summer_t0_C"]),
                summer_scale=float(cfg["summer_scale_C"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_tr += float(loss.item()) * len(xb)
            n_tr += len(xb)

        # Monitor raw validation RMSE so the LSTM converges fully on synoptic dynamics
        pred_val = predict_numpy(model, X_val, S_val, Ts_val, idx_val, device)
        m_val_raw = compute_metrics(y_val, pred_val)
        v_rmse = m_val_raw["RMSE"]
        scheduler.step(v_rmse)

        if v_rmse < best_rmse:
            best_rmse = v_rmse
            best_epoch = ep
            torch.save(model.state_dict(), best_path)

        if ep == 1 or ep % 5 == 0 or v_rmse == best_rmse:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[FOLD {fold}] Ep {ep:03d} lr={lr_now:.1e} tr_loss={tot_tr/max(n_tr,1):.4f} "
                f"val_raw_RMSE={v_rmse:.3f} val_raw_R2={m_val_raw['R2']:.3f} "
                f"(best={best_rmse:.3f}@{best_epoch})",
                flush=True,
            )

        if ep >= min_epochs and stopper.step(v_rmse):
            print(f"[FOLD {fold}] Early stop at ep {ep}, best={best_rmse:.3f}@{best_epoch}", flush=True)
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    pred_tr = predict_numpy(model, X_tr, S_tr, Ts_tr, idx_tr, device)
    pred_val = predict_numpy(model, X_val, S_val, Ts_val, idx_val, device)
    pred_te = predict_numpy(model, X_te, S_te, Ts_te, idx_te, device)

    # Estimate per-lake monthly biases strictly on non-test (fit + val) years
    bias_nontest = fit_month_biases(
        np.concatenate([lids_tr, lids_val]),
        np.concatenate([np.asarray(dates_tr), np.asarray(dates_val)]),
        np.concatenate([y_tr_flat, y_val.reshape(-1).astype(np.float64)]),
        np.concatenate([pred_tr, pred_val]),
        min_month=min_m_obs,
        min_annual=min_a_obs,
    )
    pred_te_b = apply_month_biases(lids_te, dates_te, pred_te, bias_nontest)

    m_tr_raw = compute_metrics(y_tr, pred_tr)
    m_val_raw = compute_metrics(y_val, pred_val)
    m_te_raw = compute_metrics(y_te, pred_te)
    m_te_bias = compute_metrics(y_te, pred_te_b)
    m_te_phys = compute_metrics(y_te, Ts_te)
    print(f"[FOLD {fold}] FIT  RAW : {m_tr_raw}", flush=True)
    print(f"[FOLD {fold}] VAL  RAW : {m_val_raw}", flush=True)
    print(f"[FOLD {fold}] TEST PHYS: {m_te_phys}", flush=True)
    print(f"[FOLD {fold}] TEST RAW : {m_te_raw}", flush=True)
    print(f"[FOLD {fold}] TEST BIAS: {m_te_bias}", flush=True)

    # Save artifacts
    joblib.dump(base_scaler, folds_dir / f"base_scaler_fold{fold}.pkl")
    joblib.dump(phys_scaler, folds_dir / f"phys_scaler_fold{fold}.pkl")
    static_scaler_path = folds_dir / "static_scaler.pkl"
    if not static_scaler_path.exists():
        try:
            joblib.dump(static_scaler, static_scaler_path)
        except Exception:
            pass
    (folds_dir / f"lake_month_bias_fold{fold}.json").write_text(
        json.dumps(bias_nontest, indent=2), encoding="utf-8"
    )

    # Save non-test predictions too so Stage 2a can be fit strictly on non-test years!
    nontest_df = pd.DataFrame({
        "Fold": fold,
        "Lake_ID": np.concatenate([lids_tr, lids_val]).astype(str),
        "Date": pd.to_datetime(np.concatenate([np.asarray(dates_tr), np.asarray(dates_val)])).strftime("%Y-%m-%d"),
        "Year": pd.to_datetime(np.concatenate([np.asarray(dates_tr), np.asarray(dates_val)])).year.to_numpy(),
        "Month": pd.to_datetime(np.concatenate([np.asarray(dates_tr), np.asarray(dates_val)])).month.to_numpy(),
        "DOY": pd.to_datetime(np.concatenate([np.asarray(dates_tr), np.asarray(dates_val)])).dayofyear.to_numpy(),
        "Observed_C": np.concatenate([y_tr_flat, y_val.reshape(-1).astype(np.float64)]),
        "TaC": np.concatenate([TaC_tr.reshape(-1), TaC_val.reshape(-1)]).astype(np.float64),
        "Predicted_raw_C": np.concatenate([pred_tr, pred_val]).astype(np.float64),
        "Predicted_bias_C": apply_month_biases(
            np.concatenate([lids_tr, lids_val]),
            np.concatenate([np.asarray(dates_tr), np.asarray(dates_val)]),
            np.concatenate([pred_tr, pred_val]),
            bias_nontest,
        ),
    })
    nontest_df.to_csv(folds_dir / f"nontest_fold{fold}.csv", index=False)

    oof_df = pd.DataFrame({
        "Fold": fold,
        "Lake_ID": lids_te.astype(str),
        "Date": dates_te.strftime("%Y-%m-%d"),
        "Year": dates_te.year.to_numpy(),
        "Month": dates_te.month.to_numpy(),
        "DOY": dates_te.dayofyear.to_numpy(),
        "Observed_C": y_te.reshape(-1).astype(np.float64),
        "Ts_phys_C": Ts_te.reshape(-1).astype(np.float64),
        "TaC": TaC_te.reshape(-1).astype(np.float64),
        "Ice_thickness_m": hi_te.astype(np.float64),
        "Predicted_raw_C": pred_te.astype(np.float64),
        "Predicted_bias_C": pred_te_b.astype(np.float64),
    })
    oof_df.to_csv(folds_dir / f"oof_fold{fold}.csv", index=False)

    summary = {
        "fold": fold,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_raw_rmse": float(best_rmse),
        "nontest_years": sorted(set(years[~test_m].tolist())),
        "test_years": sorted(set(years[test_m].tolist())),
        "n_fit": int(len(X_tr)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_te)),
        "fit_raw": m_tr_raw,
        "val_raw": m_val_raw,
        "test_phys": m_te_phys,
        "test_raw": m_te_raw,
        "test_with_month_bias": m_te_bias,
        "runtime_min": (time.time() - t0) / 60.0,
    }
    (folds_dir / f"fold{fold}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[FOLD {fold}] Saved in {summary['runtime_min']:.1f} min.", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="WP3 PGDL 5-fold interleaved year-block CV")
    parser.add_argument("--config", default="config/default_n4_yearfold.json")
    parser.add_argument("--input-dir", default="inputs")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--precompute", action="store_true", help="Precompute physics cache and exit")
    parser.add_argument("--workers", type=int, default=8, help="Workers for physics precomputation")
    parser.add_argument("--fold", type=int, default=None, help="Run a single fold (0..4)")
    parser.add_argument("--all-folds", action="store_true", help="Run all 5 folds sequentially")
    parser.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0=default)")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        os.environ["MKL_NUM_THREADS"] = str(args.threads)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"

    t_pre = time.time()
    meta = precompute_and_cache(args.input_dir, cache_dir, cfg, n_workers=args.workers)
    print(
        f"[CACHE] Ready ({meta['n_lakes_eligible']}/{meta['n_lakes_total_extracted']} eligible lakes, "
        f"{meta['n_days']} days {meta['start_date']}..{meta['end_date']}) in {time.time()-t_pre:.1f}s",
        flush=True,
    )
    if args.precompute:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = build_qc_windows_from_cache(cache_dir, cfg)
    print(f"[DATA] Total QC-passed windows: {len(data['y']):,}", flush=True)

    if args.fold is not None:
        train_single_fold(args.fold, data, cfg, out_dir, device)
    elif args.all_folds:
        for k in range(int(cfg["n_folds"])):
            train_single_fold(k, data, cfg, out_dir, device)
    else:
        raise SystemExit("Specify --precompute, --fold K, or --all-folds")


if __name__ == "__main__":
    main()
