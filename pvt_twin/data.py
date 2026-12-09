"""Load the updated Griffin dataset, keep the modelling period and build the
month-blocked, date-ordered split (Chapter 3, Section 3.5)."""
import numpy as np
import pandas as pd
from . import config as C

RENAME = {
    "Timestamp": "ts",
    "T1 PVT inlet (°C) [measured, raw]": "T1", "T2 PVT module (°C) [measured, raw]": "T2",
    "T3 PVT outlet (°C) [measured, raw]": "T3", "T4 PV module (°C) [measured, raw]": "T4",
    "T5 tank (°C) [measured, raw]": "T5", "Ambient T (°C) [measured, raw]": "Ta",
    "Relative humidity (%) [measured, raw]": "RH", "Irradiance in-plane, cleaned (W/m²)": "G",
    "Wind speed, cleaned (m/s)": "ws", "QC: valid for analysis": "valid",
    "PV P_mp (W) [SIMULATED]": "pv_P", "PV I_mp (A) [SIMULATED]": "pv_I", "PV V_mp (V) [SIMULATED]": "pv_V",
    "PVT P_mp (W) [SIMULATED]": "pvt_P", "PVT I_mp (A) [SIMULATED]": "pvt_I", "PVT V_mp (V) [SIMULATED]": "pvt_V",
}


def load_raw(path=C.RAW_XLSX) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Data")
    df = df[list(RENAME)].rename(columns=RENAME)
    df["ts"] = pd.to_datetime(df["ts"])
    df["valid"] = df["valid"].astype(bool)
    return df


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """15-min records from March–December, complete days only, with wind gaps filled."""
    d = df[df.ts.dt.month.isin(C.MODEL_MONTHS)].copy()
    d["date"] = d.ts.dt.date
    ok = d.groupby("date")["valid"].transform("all") & (d.groupby("date")["ts"].transform("size") == 96)
    d = d[ok].reset_index(drop=True)
    # wind: interpolate gaps <= 1 h, else hour-of-day median (median from training days, filled later)
    d["ws_filled"] = d["ws"].isna().astype(int)
    d["ws"] = d.groupby("date")["ws"].transform(lambda s: s.interpolate(limit=4, limit_area="inside"))
    for c in ["pv_P", "pv_I", "pv_V", "pvt_P", "pvt_I", "pvt_V"]:
        d[c] = d[c].fillna(0.0)
    return d


def assign_split(d: pd.DataFrame) -> pd.DataFrame:
    days = pd.DataFrame({"date": sorted(d.date.unique())})
    days["month"] = pd.to_datetime(days.date).dt.month
    parts = []
    for _, g in days.groupby("month"):
        n = len(g); ntr = int(round(C.SPLIT[0] * n)); nva = int(round(C.SPLIT[1] * n))
        parts += ["train"] * ntr + ["val"] * nva + ["test"] * (n - ntr - nva)
    days["split"] = parts
    d = d.merge(days[["date", "split"]], on="date", how="left")
    # long wind gaps: hour-of-day median from training days only (no leakage)
    hod = d.ts.dt.hour
    med = d[d.split == "train"].groupby(hod[d.split == "train"])["ws"].median()
    d["ws"] = d["ws"].fillna(hod.map(med))
    # block id: runs of consecutive days within the same split
    dd = pd.to_datetime(d.date)
    newblk = (d.split != d.split.shift()) | ((dd - dd.shift()).dt.days > 1)
    d["block"] = newblk.cumsum()
    return d


def build() -> pd.DataFrame:
    d = assign_split(modelling_frame(load_raw()))
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    d.to_csv(C.PROCESSED / "modelling_frame.csv", index=False)
    return d
