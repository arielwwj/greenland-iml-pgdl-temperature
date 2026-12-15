# -*- coding: utf-8 -*-
"""Build local N4 inputs for the 575 LSWT lakes.

Ice velocity is written back to Lake_info_geo_lswt575.csv as the last
column, V_mean. Glacier contact length is not kept. Daily wind speed is
not stored as its own file; the N4 code builds U10 from 10u and 10v.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(r"E:\add_2026.01.23\3part")
EXTRACT = ROOT / "output_lswt575"
LAKE_CSV = ROOT / "Lake_info_geo_lswt575.csv"
ICE_CSV = (
    EXTRACT
    / "icevelocity"
    / "Ice_velocity__ITS_LIVE_velocity_120m_RGI05A_0000_v02_extracted_lswt575.csv"
)
LANDSAT = ROOT / "Landsat_merged_data_lswt575.csv"
OUT = ROOT / "lswt575_n4" / "inputs"
MERGED = OUT / "merged"

# folder, output filename, True when the RACMO2_ADD time axis is 10 years early
SPECS = [
    ("t2m", "t2m_merged_output.csv", True),
    ("10u", "10u_merged_output.csv", True),
    ("10v", "10v_merged_output.csv", True),
    ("psurf", "psurf_merged_output.csv", True),
    ("q2m", "q2m_merged_output.csv", True),
    ("evap", "evap_merged_output.csv", False),
    ("prec", "prec_merged_output.csv", False),
    ("lwsd", "lr_merged_output.csv", False),
    ("swsd", "sr_merged_output.csv", False),
    ("runoff", "runoff_merged_output.csv", False),
    ("snowmelt", "snowmelt_merged_output.csv", False),
]


def read_extract(path):
    frame = pd.read_csv(path)
    if "time" in frame.columns:
        stamp = pd.to_datetime(frame["time"])
        values = frame.drop(columns=["time"])
    else:
        stamp = pd.to_datetime(frame.iloc[:, 0])
        values = frame.iloc[:, 1:]
    values.columns = [str(int(float(c))) for c in values.columns]
    values.index = pd.to_datetime(stamp).dt.normalize()
    values = values[~values.index.duplicated(keep="first")].sort_index()
    return values.apply(pd.to_numeric, errors="coerce")


def remap_mislabeled(index):
    origin = pd.Timestamp("2011-01-01")
    end = pd.Timestamp("2014-12-31")
    real0 = pd.Timestamp("2021-01-01")
    if index.min() != origin or index.max() != end:
        raise RuntimeError(f"ADD span {index.min().date()} -> {index.max().date()}")
    expected = (end - origin).days + 1
    if len(index) != expected or index.duplicated().any():
        raise RuntimeError(f"ADD is not a continuous 2011-2014 daily series ({len(index)} days)")
    return real0 + (index - origin)


def build_variable(folder, mislabeled, lake_ids):
    hist_parts = []
    add_parts = []
    for path in sorted((EXTRACT / folder).glob("*.csv")):
        frame = read_extract(path)
        if path.name.startswith("RACMO2_ADD"):
            if mislabeled:
                frame.index = remap_mislabeled(frame.index)
            add_parts.append(frame)
        else:
            hist_parts.append(frame)
    if not hist_parts:
        raise RuntimeError(f"{folder}: no historical csv")
    hist = pd.concat(hist_parts)
    hist = hist[~hist.index.duplicated(keep="first")].sort_index()
    if add_parts:
        add = pd.concat(add_parts)
        add = add[~add.index.duplicated(keep="first")].sort_index()
        add = add.loc[~add.index.isin(hist.index)]
        out = pd.concat([hist, add]).sort_index()
    else:
        out = hist
    missing = [i for i in lake_ids if i not in out.columns]
    if missing:
        raise RuntimeError(f"{folder}: missing {len(missing)} lakes, e.g. {missing[:5]}")
    out = out.loc[:, lake_ids]
    full = pd.date_range(out.index.min(), out.index.max(), freq="D")
    gaps = len(full.difference(out.index))
    values = out.to_numpy(dtype=float)
    print(
        f"{folder}: {out.index.min().date()} -> {out.index.max().date()} "
        f"days={len(out)} gaps={gaps} nan={pd.isna(values).mean():.4g} "
        f"min={pd.Series(values.ravel()).min():.6g} max={pd.Series(values.ravel()).max():.6g}",
        flush=True,
    )
    if gaps:
        raise RuntimeError(f"{folder}: {gaps} missing days inside the span")
    return out


def write_attributes(lake_ids):
    info = pd.read_csv(LAKE_CSV)
    drop = [c for c in info.columns if "contact" in c.lower() or c == "V_mean"]
    if drop:
        info = info.drop(columns=drop)
    ice = pd.read_csv(ICE_CSV)
    if ice.columns[0] != "ID_L":
        ice = ice.rename(columns={ice.columns[0]: "ID_L"})
    ice = ice[["ID_L", "v_mean"]].rename(columns={"v_mean": "V_mean"})
    info = info.merge(ice, on="ID_L", how="left")
    missing = info.loc[info["V_mean"].isna(), "ID_L"].tolist()
    if missing:
        raise RuntimeError(f"V_mean missing for ID_L {missing[:10]}")
    columns = [c for c in info.columns if c != "V_mean"] + ["V_mean"]
    info = info[columns]
    info.to_csv(LAKE_CSV, index=False)

    model = info.set_index("ID_L")
    model = model[[c for c in model.columns if "contact" not in c.lower()]]
    if model.columns[-1] != "V_mean":
        raise RuntimeError(f"V_mean is not the last static column: {list(model.columns)}")
    model.to_csv(OUT / "Lake_info_geo_lswt575.csv")
    pd.DataFrame({"Lake_ID": [int(x) for x in lake_ids]}).to_csv(
        OUT / "Train_lakeID.csv", index=False
    )
    print(
        f"attributes: {len(info)} lakes, columns={list(info.columns)}",
        flush=True,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MERGED.mkdir(parents=True, exist_ok=True)
    ids = [str(int(x)) for x in pd.read_csv(LAKE_CSV)["ID_L"].tolist()]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate ID_L")
    write_attributes(ids)
    # write_attributes rewrites the lake csv; read the saved order
    ids = [str(int(x)) for x in pd.read_csv(LAKE_CSV)["ID_L"].tolist()]
    for folder, name, mislabeled in SPECS:
        table = build_variable(folder, mislabeled, ids)
        table.index.name = "time"
        table.to_csv(MERGED / name)
    landsat_out = MERGED / "Landsat_merged_data_test_SW.csv"
    landsat_out.write_bytes(LANDSAT.read_bytes())
    print(f"copied Landsat -> {landsat_out}", flush=True)
    print("no windspeed file; N4 derives U10 from 10u and 10v", flush=True)


if __name__ == "__main__":
    main()
