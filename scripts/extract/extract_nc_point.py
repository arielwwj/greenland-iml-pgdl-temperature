# -*- coding: utf-8 -*-
"""Nearest RACMO grid-cell extraction for the 575 lswt lakes.

Usage:
    python extract_nc_point.py <folder_path> <nc_file> <data_var> <output_name>

Keeps daily steps on and after 1980-01-01. Lake columns are ID_L.
One nc file is one task; a failure here does not affect other tasks.
"""
import os
import sys
import traceback

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Proj, Transformer

BASE = os.environ.get("WP3_BASE_DIR", "inputs")
LAKE_CSV = os.path.join(BASE, "Lake_info_geo_lswt575.csv")
OUTPUT_ROOT = os.path.join(BASE, "output_lswt575")
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
START = pd.Timestamp("1980-01-01")

if len(sys.argv) != 5:
    raise SystemExit(
        "用法: python extract_nc_point.py <folder_path> <nc_file> <data_var> <output_name>"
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

rotated_proj = Proj("+proj=ob_tran +o_proj=latlon +o_lat_p=18.0 +o_lon_p=142.5")
latlon_proj = Proj(proj="latlong", datum="WGS84")
transformer = Transformer.from_proj(latlon_proj, rotated_proj)

lake_data = pd.read_csv(LAKE_CSV, encoding="utf-8")
missing = [c for c in ("ID_L", "Lon", "Lat") if c not in lake_data.columns]
if missing:
    raise SystemExit(f"湖泊表缺少列: {missing}")

lake_data = lake_data.sort_values("ID_L")
if lake_data["ID_L"].duplicated().any():
    raise SystemExit("ID_L 有重复，停止提取")

lake_ids = lake_data["ID_L"].astype(int).to_numpy()
lake_lons = lake_data["Lon"].to_numpy()
lake_lats = lake_data["Lat"].to_numpy()
rotated_coords = [
    transformer.transform(lon, lat) for lon, lat in zip(lake_lons, lake_lats)
]
rlon_targets, rlat_targets = zip(*rotated_coords)

print(f"folder_path={folder_path}")
print(f"处理文件: {nc_file}")
print(f"变量: {data_var}，湖泊数: {len(lake_ids)}")


def write_log(text):
    with open(log_file, "a", encoding="utf-8") as log:
        log.write(text)


try:
    with open(log_file, "w", encoding="utf-8") as log:
        log.write(f"folder_path={folder_path}\n")
        log.write(f"nc_file={nc_file}\n")
        log.write(f"data_var={data_var}\n")

    ds = xr.open_dataset(nc_file, decode_coords="all", engine="netcdf4", chunks=None)
    print(f"文件已打开: {nc_file}")
    if data_var not in ds:
        raise KeyError(f"数据集中不存在变量: {data_var}")

    times = pd.to_datetime(np.asarray(ds["time"].values))
    if isinstance(times, pd.DatetimeIndex) and times.tz is not None:
        times = times.tz_convert(None)
    keep = np.asarray(times >= START)
    write_log(
        f"时间范围 {pd.Timestamp(times.min())} -> {pd.Timestamp(times.max())}，"
        f"保留 {int(keep.sum())} 步（自 1980-01-01）\n"
    )
    if not np.any(keep):
        write_log("1980-01-01 之后没有时间步，跳过\n")
        print("跳过: 无 1980 及以后的数据")
        ds.close()
        raise SystemExit(0)

    ds = ds.isel(time=np.flatnonzero(keep))
    kept_time = times[keep]
    rlon_data = ds["rlon"].values
    rlat_data = ds["rlat"].values
    extracted_data = {"time": np.asarray(kept_time)}

    with open(log_file, "a", encoding="utf-8") as log:
        for lake_id, rlon_target, rlat_target in zip(
            lake_ids, rlon_targets, rlat_targets
        ):
            rlon_idx = int(np.abs(rlon_data - rlon_target).argmin())
            rlat_idx = int(np.abs(rlat_data - rlat_target).argmin())
            log.write(f"ID_L {int(lake_id)}: rlon_idx={rlon_idx}, rlat_idx={rlat_idx}\n")
            extracted_data[int(lake_id)] = ds[data_var][:, 0, rlat_idx, rlon_idx].values

    output_filename = f"{source}__{stem}_extracted_lswt575.csv"
    output_csv = os.path.join(output_folder, output_filename)
    df = pd.DataFrame(extracted_data)
    df.to_csv(output_csv, index=False)
    write_log(f"处理完成: {output_csv}\n")
    print(f"处理完成: {output_csv}")
    ds.close()

except SystemExit:
    raise
except Exception as e:
    print(f"处理失败: {nc_file}: {e}")
    traceback.print_exc()
    write_log(f"处理失败: {e}\n")
    write_log(traceback.format_exc() + "\n")
    raise
