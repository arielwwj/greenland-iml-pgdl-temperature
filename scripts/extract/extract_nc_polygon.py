# -*- coding: utf-8 -*-
"""Polygon-mean extraction for runoff and snowmelt.

Usage:
    python extract_nc_polygon.py <folder_path> <nc_file> <data_var> <output_name>

Uses the unbuffered 2020 lake polygons. Lake columns are ID_L.
If a lake polygon has no valid cell, the series falls back to the nearest
valid grid cell, as in the previous runoff and snowmelt scripts.
"""
import os
import sys
import traceback

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers the rio accessor)
import xarray as xr
from rasterio import features

TREAT_ZERO_AS_MISSING = False

BASE = os.environ.get("WP3_BASE_DIR", "inputs")
SHAPEFILE_PATH = os.path.join(BASE, "RGI05_Glacial_lake_2020_lswt575.shp")
OUTPUT_ROOT = os.path.join(BASE, "output_lswt575")
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
START = pd.Timestamp("1980-01-01")

if len(sys.argv) != 5:
    raise SystemExit(
        "用法: python extract_nc_polygon.py <folder_path> <nc_file> <data_var> <output_name>"
    )

folder_path = sys.argv[1]
nc_file = sys.argv[2]
data_var = sys.argv[3]
output_name = sys.argv[4]
source = os.path.basename(os.path.normpath(folder_path))

output_folder = os.path.join(OUTPUT_ROOT, output_name)
os.makedirs(output_folder, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

stem = os.path.splitext(os.path.basename(nc_file))[0]
log_file = os.path.join(LOG_DIR, f"log_{output_name}_{source}_{stem}.log")
print(f"处理中: {nc_file} 变量={data_var}")

with open(log_file, "w", encoding="utf-8") as log:
    try:
        ds = xr.open_dataset(nc_file, decode_coords="all", engine="netcdf4").rio.write_crs(
            "epsg:3413"
        )
        print(f"文件已打开: {nc_file}")
        log.write(f"folder_path={folder_path}\n")
        log.write(f"文件已打开: {nc_file}\n")

        times = pd.to_datetime(np.asarray(ds["time"].values))
        if isinstance(times, pd.DatetimeIndex) and times.tz is not None:
            times = times.tz_convert(None)
        keep = np.asarray(times >= START)
        log.write(
            f"时间范围 {pd.Timestamp(times.min())} -> {pd.Timestamp(times.max())}，"
            f"保留 {int(keep.sum())} 步（自 1980-01-01）\n"
        )
        if not np.any(keep):
            log.write("1980-01-01 之后没有时间步，跳过\n")
            print("跳过: 无 1980 及以后的数据")
            ds.close()
            raise SystemExit(0)
        ds = ds.isel(time=np.flatnonzero(keep))

        lakes_gdf = gpd.read_file(SHAPEFILE_PATH).to_crs(epsg=3413)
        if "ID_L" not in lakes_gdf.columns:
            raise KeyError(f"shp 中没有 ID_L，现有字段: {list(lakes_gdf.columns)}")
        lakes_gdf["ID_L"] = lakes_gdf["ID_L"].astype(int)
        if lakes_gdf["ID_L"].duplicated().any():
            raise ValueError("shp 的 ID_L 有重复")
        lakes_gdf = lakes_gdf.sort_values(by="ID_L")

        x_vals = ds["x"].values
        y_vals = ds["y"].values
        time_vals = pd.to_datetime(ds["time"].values)

        if data_var not in ds:
            raise KeyError(f"数据集中不存在变量: {data_var}")
        da = ds[data_var]

        df = pd.DataFrame(index=time_vals)
        X, Y = np.meshgrid(x_vals, y_vals, indexing="xy")

        if TREAT_ZERO_AS_MISSING:
            valid_mask_static = ((da != 0) & (~np.isnan(da))).any(dim="time").values
        else:
            valid_mask_static = (~np.isnan(da)).any(dim="time").values

        for _, lake in lakes_gdf.iterrows():
            lake_id = int(lake["ID_L"])
            geom = lake.geometry
            log.write(f"正在处理 ID_L: {lake_id}\n")

            mask_np = features.geometry_mask(
                [geom],
                transform=ds.rio.transform(),
                invert=True,
                out_shape=(len(y_vals), len(x_vals)),
            )
            mask_da = xr.DataArray(
                mask_np, coords={"y": y_vals, "x": x_vals}, dims=("y", "x")
            )

            lake_da = da.where(mask_da)
            if TREAT_ZERO_AS_MISSING:
                lake_da = lake_da.where(lake_da != 0)

            lake_values = lake_da.mean(dim=["y", "x"], skipna=True).values

            if np.all(np.isnan(lake_values)):
                log.write(f"ID_L {lake_id} 湖区均值全为 NaN，尝试最近有效格点回退。\n")
                c = geom.centroid
                cx, cy = c.x, c.y
                if np.any(valid_mask_static):
                    distances = np.full_like(X, np.inf, dtype=float)
                    distances[valid_mask_static] = np.hypot(
                        X[valid_mask_static] - cx, Y[valid_mask_static] - cy
                    )
                else:
                    log.write("注意：全域无有效格点，回退到全域最近格点。\n")
                    distances = np.hypot(X - cx, Y - cy)

                iy, ix = np.unravel_index(np.argmin(distances), distances.shape)
                nearest_series = da.isel(y=iy, x=ix)
                if TREAT_ZERO_AS_MISSING:
                    nearest_series = nearest_series.where(nearest_series != 0)
                lake_values = nearest_series.values

            if len(lake_values) != len(df.index):
                log.write(f"警告：ID_L {lake_id} 长度不一致，按时间对齐处理。\n")
                tmp = xr.DataArray(
                    lake_values, coords={"time": ds["time"].values}, dims=("time",)
                )
                tmp = tmp.sel(time=df.index, method="nearest")
                lake_values = tmp.values

            df[lake_id] = lake_values

        output_filename = f"{source}__{stem}_extracted_lswt575.csv"
        output_csv = os.path.join(output_folder, output_filename)
        df.index.name = "time"
        df.to_csv(output_csv, index=True)
        print(f"提取完成，已保存: {output_csv}")
        log.write(f"提取完成，已保存: {output_filename}\n")
        ds.close()

    except SystemExit:
        raise
    except Exception as e:
        print(f"处理 {nc_file} 发生错误: {e}")
        log.write(f"处理 {nc_file} 发生错误: {e}\n")
        traceback.print_exc()
        log.write(traceback.format_exc() + "\n")
        raise
