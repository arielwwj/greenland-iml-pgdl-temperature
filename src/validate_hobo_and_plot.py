# -*- coding: utf-8 -*-
"""Clean publication-ready 300-DPI validation and summary figures for WP3 PGDL."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

NAMED = {
    "26851": {"name": "Chime", "former": "1616", "hobo": ("A1", "A2", "A3")},
    "26843": {"name": "Caribou", "former": "1615", "hobo": ("B1", "B2", "B3")},
}
PALETTE = {
    "A1": "#4c78a8", "A2": "#f58518", "A3": "#54a24b",
    "B1": "#4c78a8", "B2": "#f58518", "B3": "#54a24b",
}
START = pd.Timestamp("2024-07-06")
END = pd.Timestamp("2024-09-21 23:59:59")

plt.rcParams.update({
    "font.size": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def score(y_true, y_pred) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() == 0:
        return {"R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "Bias": np.nan, "r": np.nan, "N": 0}
    yt, yp = yt[m], yp[m]
    r_val = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yt) > 0 and np.std(yp) > 0 else np.nan
    return {
        "R2": float(r2_score(yt, yp)) if len(yt) > 1 else np.nan,
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "Bias": float(np.mean(yp - yt)),
        "r": r_val,
        "N": int(len(yt)),
    }


def read_hobo_hourly(hobo_base: Path, lake_name: str, allowed: tuple[str, ...]) -> dict[str, pd.Series]:
    lake_dir = hobo_base / lake_name
    result: dict[str, pd.Series] = {}
    if not lake_dir.exists():
        return result
    for subdir in sorted(p for p in lake_dir.iterdir() if p.is_dir() and p.name in allowed):
        files = sorted(subdir.glob("*00m*.xlsx"))
        if not files:
            continue
        df = pd.read_excel(files[0], sheet_name=0)
        df.columns = [str(c).strip() for c in df.columns]
        time_col = next((c for c in df.columns if "Date-Time" in c), None)
        temp_col = next((c for c in df.columns if "Temperature" in c), None)
        if time_col is None or temp_col is None:
            continue
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        df[temp_col] = pd.to_numeric(df[temp_col], errors="coerce")
        df = df.dropna(subset=[time_col, temp_col]).set_index(time_col).sort_index()
        series = df.loc[START:END, temp_col].resample("1h").mean()
        t_min, t_max = series.index.min(), series.index.max()
        early_ref = series.loc[(series.index > t_min + pd.Timedelta(hours=24)) & (series.index <= t_min + pd.Timedelta(hours=96))].dropna()
        if not early_ref.empty:
            med_e = float(early_ref.median())
            bad_e = (series.index <= t_min + pd.Timedelta(hours=36)) & (np.abs(series - med_e) > 2.0)
            series.loc[bad_e] = np.nan
        late_ref = series.loc[(series.index >= t_max - pd.Timedelta(hours=96)) & (series.index < t_max - pd.Timedelta(hours=24))].dropna()
        if not late_ref.empty:
            med_l = float(late_ref.median())
            bad_l = (series.index >= t_max - pd.Timedelta(hours=36)) & (np.abs(series - med_l) > 2.0)
            series.loc[bad_l] = np.nan
        result[subdir.name] = series
    return result


def build_hobo_validation(out_dir: Path, hobo_base: Path, fig_dir: Path) -> pd.DataFrame:
    hobo_fold_dir = out_dir / "evaluation" / "hobo_lakes_fold_series"
    rows = []

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)
    fig.subplots_adjust(hspace=0.20)

    pooled = {
        "hobo_daily": [], "hobo_15h": [],
        "pgdl": [], "rean": [], "f4_pgdl": [], "phys": [],
    }

    for r_idx, lid in enumerate(("26851", "26843")):
        spec = NAMED[lid]
        sim_df = pd.read_csv(
            hobo_fold_dir / f"lake_{lid}_all_folds_daily.csv", parse_dates=["date"]
        ).set_index("date").sort_index()
        win = sim_df.loc[START.normalize() : END.normalize()].copy()

        hourly_dict = read_hobo_hourly(hobo_base, spec["name"], spec["hobo"])
        hourly_df = pd.DataFrame(hourly_dict)
        hobo_daily_mean = hourly_df.resample("1D").mean().mean(axis=1).reindex(win.index)
        hobo_15h = (
            hourly_df.loc[hourly_df.index.hour.isin([14, 15, 16])]
            .resample("1D").mean().mean(axis=1)
            .reindex(win.index)
        )

        model_specs = (
            ("Stage1_PGDL_5fold", "Predicted_PGDL_C"),
            ("Stage2_Reanalysis", "LSWT_reanalysis_C"),
            ("Fold4_PGDL_OOS2024", "Fold4_PGDL_OOS2024_C"),
            ("Physics_baseline", "Ts_phys_C"),
        )
        for ref_name, ref_series in (
            ("HOBO_0m_daily_mean", hobo_daily_mean),
            ("HOBO_0m_14_16h_mean", hobo_15h),
            ("Landsat_2024_QC", win["Observed_C"]),
        ):
            for mod_name, col in model_specs:
                m = score(ref_series.to_numpy(float), win[col].to_numpy(float))
                rows.append({"Lake": spec["name"], "Lake_ID": lid, "Reference": ref_name, "Model": mod_name, **m})

        pooled["hobo_daily"].append(hobo_daily_mean.to_numpy(float))
        pooled["hobo_15h"].append(hobo_15h.to_numpy(float))
        pooled["pgdl"].append(win["Predicted_PGDL_C"].to_numpy(float))
        pooled["rean"].append(win["LSWT_reanalysis_C"].to_numpy(float))
        pooled["f4_pgdl"].append(win["Fold4_PGDL_OOS2024_C"].to_numpy(float))
        pooled["phys"].append(win["Ts_phys_C"].to_numpy(float))

        ax_ts = axes[r_idx]
        t_sim = win.index + pd.Timedelta(hours=15)
        for sensor, ser in hourly_dict.items():
            ax_ts.plot(
                ser.index, ser.values, color=PALETTE[sensor], lw=0.85, alpha=0.75,
                label=f"HOBO {sensor} (0 m)",
            )
        ax_ts.plot(
            t_sim, win["LSWT_reanalysis_C"], color="#103460", lw=2.1, zorder=5,
            label="PGDL simulated LSWT",
        )
        obs = win["Observed_C"].dropna()
        ax_ts.scatter(
            obs.index + pd.Timedelta(hours=15), obs.values,
            s=36, c="#b22222", edgecolor="white", linewidth=0.5, zorder=6, label="Landsat LSWT",
        )

        m_rean_ls = score(win["Observed_C"].to_numpy(float), win["LSWT_reanalysis_C"].to_numpy(float))
        panel_lbl = "a" if r_idx == 0 else "b"
        ax_ts.set_title(
            f"({panel_lbl}) {spec['name']} Lake (ID {lid})   |   "
            f"vs Landsat: R$^2$ = {m_rean_ls['R2']:.2f}, RMSE = {m_rean_ls['RMSE']:.2f} °C, "
            f"MAE = {m_rean_ls['MAE']:.2f} °C (n = {m_rean_ls['N']})",
            fontsize=10.0, loc="left",
        )
        ax_ts.set_ylabel("Temperature (°C)")
        ax_ts.grid(True, alpha=0.22)
        ax_ts.set_axisbelow(True)
        ax_ts.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        if r_idx == 1:
            ax_ts.set_xlabel("Date (2024)")
            ax_ts.tick_params(axis="x", rotation=20)
        ax_ts.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.88, ncol=2)

    for ref_name, arr in (
        ("HOBO_0m_daily_mean", np.concatenate(pooled["hobo_daily"])),
        ("HOBO_0m_14_16h_mean", np.concatenate(pooled["hobo_15h"])),
    ):
        for mod_name, pred_arr in (
            ("Stage1_PGDL_5fold", np.concatenate(pooled["pgdl"])),
            ("Stage2_Reanalysis", np.concatenate(pooled["rean"])),
            ("Fold4_PGDL_OOS2024", np.concatenate(pooled["f4_pgdl"])),
            ("Physics_baseline", np.concatenate(pooled["phys"])),
        ):
            rows.append({
                "Lake": "Pooled_Chime_Caribou",
                "Lake_ID": "26851+26843",
                "Reference": ref_name,
                "Model": mod_name,
                **score(arr, pred_arr),
            })

    fig.savefig(fig_dir / "fig1_hobo_landsat_validation_2024.png", dpi=300)
    plt.close(fig)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "evaluation" / "hobo_validation_metrics.csv", index=False)
    return metrics_df


def _plot_gaussian_hist(
    ax,
    vals: np.ndarray,
    xlim: tuple[float, float],
    xlabel: str,
    panel_label: str,
    bar_color: str,
    edge_color: str,
    curve_color: str,
    unit: str = "",
    n_bins: int = 24,
    box_side: str = "right",
):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    v_clip = np.clip(v, xlim[0], xlim[1])
    mu = float(np.mean(v_clip))
    sd = float(np.std(v_clip, ddof=1)) if len(v_clip) > 1 else 1e-6
    med = float(np.median(v))

    bins = np.linspace(xlim[0], xlim[1], n_bins + 1)
    ax.hist(
        v_clip,
        bins=bins,
        density=True,
        color=bar_color,
        alpha=0.25,
        edgecolor=edge_color,
        linewidth=0.65,
    )
    xg = np.linspace(xlim[0], xlim[1], 300)
    gauss = (1.0 / (sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xg - mu) / sd) ** 2)
    ax.plot(xg, gauss, color=curve_color, lw=2.2)
    ax.axvline(mu, color=curve_color, lw=1.15, ls="--", alpha=0.85)
    ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(panel_label, loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.18)
    ax.set_axisbelow(True)

    is_left = (box_side == "left")
    ax.text(
        0.04 if is_left else 0.96,
        0.95,
        f"Mean = {mu:.2f}{unit}\nSD = {sd:.2f}{unit}\nMedian = {med:.2f}{unit}",
        transform=ax.transAxes,
        va="top",
        ha="left" if is_left else "right",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.90},
    )


def plot_overall_oof(out_dir: Path, fig_dir: Path):
    eval_dir = out_dir / "evaluation"
    pts_path = eval_dir / "stage2_reanalysis_eval_points.csv"
    per_path = eval_dir / "per_lake_stage2_metrics.csv"
    if not pts_path.exists() or not per_path.exists():
        print("[SKIP] fig2 skipped (stage2 evaluation tables not found).", flush=True)
        return

    pts = pd.read_csv(pts_path, dtype={"Lake_ID": str})
    per = pd.read_csv(per_path, dtype={"Lake_ID": str})

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.6))

    # (a) Stage 2 vs Landsat LSWT
    ax = axes[0, 0]
    y = pts["Observed_C"].to_numpy(float)
    p = pts["LSWT_reanalysis_C"].to_numpy(float)
    hb = ax.hexbin(y, p, gridsize=48, cmap="Blues", mincnt=1, bins="log")
    lo, hi = -2.0, 20.0
    ax.plot([lo, hi], [lo, hi], color="#b22222", lw=1.15, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    m = score(y, p)
    ax.text(
        0.04, 0.95,
        f"R$^2$ = {m['R2']:.3f}\n"
        f"RMSE = {m['RMSE']:.2f} °C\n"
        f"MAE = {m['MAE']:.2f} °C\n"
        f"Bias = {m['Bias']:+.2f} °C\n"
        f"N = {m['N']:,}",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.92},
    )
    ax.set_xlabel("Landsat LSWT (°C)")
    ax.set_ylabel("Simulated LSWT (°C)")
    ax.set_title("(a)", loc="left", fontsize=10.5, fontweight="bold")
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03, label="log10(count)")

    # (b) Per-lake R2 Gaussian density histogram
    r2_vals = per["R2_stage2"].to_numpy(float)
    r2_lo = max(0.0, float(np.floor(np.nanpercentile(r2_vals, 1) * 10.0) / 10.0))
    _plot_gaussian_hist(
        axes[0, 1],
        r2_vals,
        xlim=(r2_lo, 1.0),
        xlabel="R$^2$",
        panel_label="(b)",
        bar_color="#7ec8c8",
        edge_color="#4a9999",
        curve_color="#0f5c5c",
        unit="",
        box_side="left",
    )

    # (c) Per-lake RMSE Gaussian density histogram
    rmse_vals = per["RMSE_stage2"].to_numpy(float)
    rmse_hi = float(np.ceil(np.nanpercentile(rmse_vals, 99) * 5.0) / 5.0)
    _plot_gaussian_hist(
        axes[1, 0],
        rmse_vals,
        xlim=(0.0, max(1.4, rmse_hi)),
        xlabel="RMSE (°C)",
        panel_label="(c)",
        bar_color="#89b8e0",
        edge_color="#4e82b0",
        curve_color="#1f4e79",
        unit=" °C",
        box_side="right",
    )

    # (d) Per-lake MAE Gaussian density histogram
    mae_vals = per["MAE_stage2"].to_numpy(float)
    mae_hi = float(np.ceil(np.nanpercentile(mae_vals, 99) * 5.0) / 5.0)
    _plot_gaussian_hist(
        axes[1, 1],
        mae_vals,
        xlim=(0.0, max(1.0, mae_hi)),
        xlabel="MAE (°C)",
        panel_label="(d)",
        bar_color="#f2b880",
        edge_color="#c47b2b",
        curve_color="#9c4a08",
        unit=" °C",
        box_side="right",
    )

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_overall_oof_accuracy.png", dpi=300)
    plt.close(fig)


def plot_spatial_and_seasonal(out_dir: Path, fig_dir: Path):
    eval_dir = out_dir / "evaluation"
    cache_dir = out_dir / "cache"
    daily_dir = out_dir / "daily_timeseries_1980_2024"
    per_path = eval_dir / "per_lake_stage2_metrics.csv"
    if not daily_dir.exists() or not (cache_dir / "static_attributes_eligible.csv").exists() or not per_path.exists():
        print("[SKIP] fig3 skipped (daily_timeseries_1980_2024, cache, or per_lake_stage2_metrics not present).", flush=True)
        return

    per = pd.read_csv(per_path, dtype={"Lake_ID": str})
    info = pd.read_csv(cache_dir / "static_attributes_eligible.csv", index_col=0)
    info.index = info.index.astype(str)
    geo = per.merge(info[["Lat", "Lon"]], left_on="Lake_ID", right_index=True, how="left")

    bands = ("South (<68°N)", "Central (68–74°N)", "North (≥74°N)")
    msum = {b: np.zeros(12) for b in bands}
    mcnt = {b: np.zeros(12) for b in bands}
    for _, row in geo.iterrows():
        lid = row["Lake_ID"]
        lat = float(row["Lat"])
        band = bands[0] if lat < 68.0 else (bands[1] if lat < 74.0 else bands[2])
        df = pd.read_csv(
            daily_dir / f"lake_{lid}_simulated_timeseries.csv",
            usecols=["date", "LSWT_reanalysis_C"],
            parse_dates=["date"],
        )
        water_t = df["LSWT_reanalysis_C"].clip(lower=0.0)
        grp = water_t.groupby(df["date"].dt.month).mean()
        for m_idx, val in grp.items():
            if np.isfinite(val):
                msum[band][int(m_idx) - 1] += float(val)
                mcnt[band][int(m_idx) - 1] += 1

    fig, axes = plt.subplots(
        1, 4, figsize=(16.2, 4.9),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.35]},
    )

    # (a) Spatial R2 (Stage 2)
    ax = axes[0]
    sc1 = ax.scatter(
        geo["Lon"], geo["Lat"], c=geo["R2_stage2"].clip(0.6, 1.0),
        s=15, cmap="viridis", vmin=0.6, vmax=1.0, linewidths=0,
    )
    fig.colorbar(sc1, ax=ax, fraction=0.046, pad=0.03, label="R$^2$")
    for lid in NAMED:
        r = geo.loc[geo["Lake_ID"] == lid].iloc[0]
        ax.scatter([r["Lon"]], [r["Lat"]], s=52, facecolors="none", edgecolors="red", lw=1.2)
    ax.set_xlim(-75, -15); ax.set_ylim(59, 84)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("(a) R$^2$", loc="left", fontsize=10.5, fontweight="bold")

    # (b) Spatial RMSE (Stage 2)
    ax = axes[1]
    sc2 = ax.scatter(
        geo["Lon"], geo["Lat"], c=geo["RMSE_stage2"].clip(0.15, 0.95),
        s=15, cmap="magma_r", vmin=0.15, vmax=0.95, linewidths=0,
    )
    fig.colorbar(sc2, ax=ax, fraction=0.046, pad=0.03, label="RMSE (°C)")
    for lid in NAMED:
        r = geo.loc[geo["Lake_ID"] == lid].iloc[0]
        ax.scatter([r["Lon"]], [r["Lat"]], s=52, facecolors="none", edgecolors="cyan", lw=1.2)
    ax.set_xlim(-75, -15); ax.set_ylim(59, 84)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("(b) RMSE", loc="left", fontsize=10.5, fontweight="bold")

    # (c) Spatial MAE (Stage 2)
    ax = axes[2]
    sc3 = ax.scatter(
        geo["Lon"], geo["Lat"], c=geo["MAE_stage2"].clip(0.10, 0.70),
        s=15, cmap="magma_r", vmin=0.10, vmax=0.70, linewidths=0,
    )
    fig.colorbar(sc3, ax=ax, fraction=0.046, pad=0.03, label="MAE (°C)")
    for lid in NAMED:
        r = geo.loc[geo["Lake_ID"] == lid].iloc[0]
        ax.scatter([r["Lon"]], [r["Lat"]], s=52, facecolors="none", edgecolors="cyan", lw=1.2)
    ax.set_xlim(-75, -15); ax.set_ylim(59, 84)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("(c) MAE", loc="left", fontsize=10.5, fontweight="bold")

    # (d) 1980-2024 liquid water climatology by latitude
    ax = axes[3]
    colors = ["#b22222", "#1f4e79", "#2a6f4e"]
    months = np.arange(1, 13)
    for b, col in zip(bands, colors):
        clim = np.divide(msum[b], mcnt[b], out=np.full(12, np.nan), where=mcnt[b] > 0)
        n_b = int(mcnt[b].min())
        ax.plot(months, clim, marker="o", lw=1.8, ms=4.5, color=col, label=f"{b} (n={n_b})")
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.65)
    ax.set_xticks(months, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean water temperature (°C)")
    ax.set_ylim(bottom=-0.15)
    ax.set_title("(d)", loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_spatial_skill_and_seasonal_cycle.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="HOBO validation and summary figures")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--hobo-dir", default="inputs/hobo")
    parser.add_argument("--skip-hobo", action="store_true", help="Only plot fig2 and fig3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_hobo:
        hobo_df = build_hobo_validation(out_dir, Path(args.hobo_dir), fig_dir)
        print("=== HOBO 2024 VALIDATION SUMMARY ===", flush=True)
        print(hobo_df.to_string(index=False), flush=True)

    plot_overall_oof(out_dir, fig_dir)
    plot_spatial_and_seasonal(out_dir, fig_dir)
    print(f"[DONE] Figures saved in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
