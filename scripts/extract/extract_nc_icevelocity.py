# -*- coding: utf-8 -*-
"""Windowed polygon-mean ice velocity for the 575 lswt lakes.

Usage:
    python extract_nc_icevelocity.py <folder_path> <nc_file>

The slurm file selects ITS_LIVE_velocity_120m_RGI05A_0000_v02.nc.
Lake id is ID_L from the unbuffered 2020 shapefile.
"""
import os
import sys
import traceback

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401
import xarray as xr
from affine import Affine
from rasterio import features

TREAT_ZERO_AS_MISSING = False
INIT_PAD_PIX = 64
MAX_EXPAND_STEPS = 4

BASE = os.environ.get("WP3_BASE_DIR", "inputs")
SHP = os.path.join(BASE, "RGI05_Glacial_lake_2020_lswt575.shp")
OUTDIR = os.path.join(BASE, "output_lswt575", "icevelocity")
LOG_DIR = os.path.join(BASE, "output_lswt575", "logs")

if len(sys.argv) < 3:
    raise SystemExit("用法: python extract_nc_icevelocity.py <folder_path> <nc_file>")

folder_path = sys.argv[1]
nc_file = sys.argv[2]
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
stem = os.path.splitext(os.path.basename(nc_file))[0]
source = os.path.basename(os.path.normpath(folder_path))
log_file = os.path.join(LOG_DIR, f"log_icevelocity_{source}_{stem}.log")


def nearest_idx(coord, v):
    return int(np.nanargmin(np.abs(coord - v)))


def clamp(a, lo, hi):
    return max(lo, min(int(a), hi))


def make_window_slices(x_vals, y_vals, minx, miny, maxx, maxy, pad_pix=0):
    nx = len(x_vals)
    ny = len(y_vals)
    ix0 = nearest_idx(x_vals, minx) - pad_pix
    ix1 = nearest_idx(x_vals, maxx) + pad_pix
    iy0 = nearest_idx(y_vals, miny) - pad_pix
    iy1 = nearest_idx(y_vals, maxy) + pad_pix
    ix0 = clamp(ix0, 0, nx - 1)
    ix1 = clamp(ix1, 0, nx - 1)
    iy0 = clamp(iy0, 0, ny - 1)
    iy1 = clamp(iy1, 0, ny - 1)
    return slice(iy0, iy1 + 1), slice(ix0, ix1 + 1), (iy0, iy1, ix0, ix1)


def sub_transform(base_transform: Affine, iy0, ix0):
    return base_transform * Affine.translation(ix0, iy0)


def window_mean_for_polygon(
    da_v,
    x_vals,
    y_vals,
    geom,
    base_transform,
    treat_zero_as_nan=False,
    init_pad=INIT_PAD_PIX,
    max_expand_steps=MAX_EXPAND_STEPS,
):
    minx, miny, maxx, maxy = geom.bounds
    pad = init_pad
    ny, nx = len(y_vals), len(x_vals)
    transform = base_transform

    for _step in range(max_expand_steps + 1):
        sl_y, sl_x, (iy0, iy1, ix0, ix1) = make_window_slices(
            x_vals, y_vals, minx, miny, maxx, maxy, pad_pix=pad
        )
        sub = da_v.isel(y=sl_y, x=sl_x)
        win_transform = sub_transform(transform, iy0, ix0)

        out_shape = (sub.sizes["y"], sub.sizes["x"])
        mask_np = features.geometry_mask(
            [geom], transform=win_transform, invert=True, out_shape=out_shape
        )
        mask = xr.DataArray(
            mask_np, coords={"y": sub["y"], "x": sub["x"]}, dims=("y", "x")
        )

        sub_masked = sub.where(mask)
        if treat_zero_as_nan:
            sub_masked = sub_masked.where(sub_masked != 0)

        mean_val = sub_masked.mean().compute().item()
        valid_cnt = sub_masked.count().compute().item()

        if np.isfinite(mean_val):
            return float(mean_val), int(valid_cnt), False, np.nan, np.nan, np.nan

        c = geom.centroid
        ix_c = clamp(nearest_idx(x_vals, c.x), 0, nx - 1)
        iy_c = clamp(nearest_idx(y_vals, c.y), 0, ny - 1)
        iy_local = clamp(iy_c - iy0, 0, out_shape[0] - 1)
        ix_local = clamp(ix_c - ix0, 0, out_shape[1] - 1)

        max_r = max(out_shape)
        for r in range(0, max_r):
            y0 = max(iy_local - r, 0)
            y1 = min(iy_local + r, out_shape[0] - 1)
            x0 = max(ix_local - r, 0)
            x1 = min(ix_local + r, out_shape[1] - 1)
            win = sub.isel(y=slice(y0, y1 + 1), x=slice(x0, x1 + 1)).values
            win = win.compute()
            if TREAT_ZERO_AS_MISSING:
                win = np.where(win == 0, np.nan, win)

            if np.isfinite(win).any():
                yy, xx = np.where(np.isfinite(win))
                dist = np.abs(yy - (iy_local - y0)) + np.abs(xx - (ix_local - x0))
                k = int(np.argmin(dist))
                iy_hit = y0 + int(yy[k])
                ix_hit = x0 + int(xx[k])
                v_hit = float(sub.isel(y=iy_hit, x=ix_hit).compute().item())
                return (
                    np.nan,
                    int(valid_cnt),
                    True,
                    v_hit,
                    float(sub["y"].values[iy_hit]),
                    float(sub["x"].values[ix_hit]),
                )

        pad *= 2

    return np.nan, 0, True, np.nan, np.nan, np.nan


with open(log_file, "w", encoding="utf-8") as log:
    try:
        log.write(f"folder_path={folder_path}\n")
        log.write(f"打开数据集: {nc_file}\n")
        print(f"打开数据集: {nc_file}")

        ds = xr.open_dataset(
            nc_file,
            engine="netcdf4",
            decode_coords="all",
            decode_timedelta=True,
            chunks="auto",
        ).rio.write_crs("EPSG:3413", inplace=False)

        if "v" not in ds:
            raise KeyError("变量 v 不存在")
        da_v = ds["v"]
        if "sensor" in da_v.dims:
            da_v = da_v.mean(dim="sensor", skipna=True)

        if TREAT_ZERO_AS_MISSING:
            da_v = da_v.where(da_v != 0)

        x_vals = ds["x"].values
        y_vals = ds["y"].values
        base_transform = ds.rio.transform()

        gdf = gpd.read_file(SHP).to_crs(epsg=3413)
        if "ID_L" not in gdf.columns:
            raise KeyError(f"shp 中没有 ID_L，现有字段: {list(gdf.columns)}")
        gdf["ID_L"] = gdf["ID_L"].astype(int)
        if gdf["ID_L"].duplicated().any():
            raise ValueError("shp 的 ID_L 有重复")
        gdf = gdf.sort_values("ID_L")

        rows = []
        for _, row in gdf.iterrows():
            lake_id = int(row["ID_L"])
            geom = row.geometry
            try:
                v_mean, v_count, used_fb, fb_v, fb_y, fb_x = window_mean_for_polygon(
                    da_v,
                    x_vals,
                    y_vals,
                    geom,
                    base_transform,
                    treat_zero_as_nan=TREAT_ZERO_AS_MISSING,
                )
                rows.append([lake_id, v_mean, v_count, used_fb, fb_v, fb_y, fb_x])
                log.write(
                    f"ID_L {lake_id}: mean={v_mean}, count={v_count}, fallback={used_fb}\n"
                )
            except Exception as e:
                log.write(f"ID_L {lake_id}: 出错 {e}\n")
                rows.append([lake_id, np.nan, 0, True, np.nan, np.nan, np.nan])

        df = pd.DataFrame(
            rows,
            columns=[
                "ID_L",
                "v_mean",
                "valid_count",
                "used_fallback",
                "fallback_v",
                "fallback_y",
                "fallback_x",
            ],
        ).set_index("ID_L").sort_index()

        out_csv = os.path.join(OUTDIR, f"{source}__{stem}_extracted_lswt575.csv")
        df.to_csv(out_csv)
        log.write(f"完成，输出: {out_csv}\n")
        print(f"完成，输出: {out_csv}")
        ds.close()

    except Exception as e:
        log.write(f"处理发生错误: {e}\n")
        log.write(traceback.format_exc() + "\n")
        raise
