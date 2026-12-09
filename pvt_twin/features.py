"""Feature engineering (Chapter 3, Table 3.8). All features are causal: a record only
uses itself and earlier records of the same day."""
import numpy as np
import pandas as pd
from . import config as C
from .physics import expected_electrical

BASE = ["G", "Ta", "ws", "RH", "ws_filled", "T1", "T2", "T3", "T4", "T5",
        "pv_P", "pv_I", "pv_V", "pvt_P", "pvt_I", "pvt_V"]
DERIVED = ["dT", "dT_per_G", "T2_minus_T3", "T4_minus_Ta", "T2_minus_Ta", "T4_res", "T2_res", "T1_minus_T5"]
RATIOS = ["pv_P_r", "pv_I_r", "pv_V_r", "pvt_P_r", "pvt_I_r", "pvt_V_r", "Q_r"]
TIME = ["hod_s", "hod_c", "doy_s", "doy_c", "pump"]
ROLL_SRC = RATIOS + ["dT"]
ROLL = [f"{c}_{w}_{s}" for c in ROLL_SRC for w in ("1h", "3h") for s in ("mean", "std")]
STUCK = [f"{c}_1h_std" for c in ("T1", "T2", "T3", "T4", "T5", "G")]
ROLL_RES = [f"{c}_3h_mean" for c in ("T4_res", "T2_res")]
PREVDAY = [f"{m}_{k}_r_prevday" for m in ("pv", "pvt") for k in ("V", "P")] + ["Q_r_prevday"]
FEATURES_A = BASE + DERIVED + RATIOS + TIME + ROLL + STUCK + ROLL_RES   # PREVDAY tested, no gain
FEATURES_C = BASE + ["dT", "dT_per_G", "T2_minus_T3", "T4_minus_Ta", "T2_minus_Ta"] + RATIOS + TIME  # autoencoder
B_INPUTS = ["G", "Ta", "ws", "RH", "T1", "T5", "hod_s", "hod_c", "doy_s", "doy_c", "pump"]
B_TARGETS = ["T2", "dT", "T4", "pv_P", "pvt_P"]  # dT = T3 - T1: predicting T3 itself is trivial given T1


def _ratio(obs, exp, floor):
    return np.where(exp > floor, obs / np.where(exp > floor, exp, 1.0), 1.0)


def build_features(d: pd.DataFrame, thermal_ref) -> pd.DataFrame:
    f = d.copy()
    e = expected_electrical(f)
    for m in ("pv", "pvt"):
        Pn = C.MODULES[m]["Pn"]
        f[f"{m}_P_r"] = _ratio(f[f"{m}_P"], e[f"{m}_P_exp"], 0.03 * Pn)
        f[f"{m}_I_r"] = _ratio(f[f"{m}_I"], e[f"{m}_I_exp"], 0.2)
        f[f"{m}_V_r"] = _ratio(f[f"{m}_V"], e[f"{m}_V_exp"], 5.0)
        f[f"{m}_P_exp"] = e[f"{m}_P_exp"]
    f["dT"] = f.T3 - f.T1
    f["dT_per_G"] = np.where(f.G > C.PUMP_G, f.dT / f.G.clip(lower=1) * 1000, 0.0)
    f["T2_minus_T3"] = f.T2 - f.T3; f["T4_minus_Ta"] = f.T4 - f.Ta; f["T2_minus_Ta"] = f.T2 - f.Ta
    noct = f.Ta + (45 - 20) / 800 * f.G                   # NOCT model (Skoplaki and Palyvos, 2009a)
    f["T4_res"] = f.T4 - noct; f["T2_res"] = f.T2 - noct; f["T1_minus_T5"] = f.T1 - f.T5
    q = np.where(f.G > C.PUMP_G, C.M_DOT * C.CP * f.dT, 0.0); qe = thermal_ref.predict(f)
    f["Q_r"] = _ratio(q, qe, 30.0)
    h = f.ts.dt.hour + f.ts.dt.minute / 60; doy = f.ts.dt.dayofyear
    f["hod_s"], f["hod_c"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["doy_s"], f["doy_c"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    f["pump"] = (f.G > C.PUMP_G).astype(int)
    g = f.groupby(f.ts.dt.date)
    for c in ROLL_SRC:
        for w, n in (("1h", 4), ("3h", 12)):
            r = g[c].rolling(n, min_periods=1)
            f[f"{c}_{w}_mean"] = r.mean().reset_index(level=0, drop=True)
            f[f"{c}_{w}_std"] = r.std().reset_index(level=0, drop=True).fillna(0.0)
    for c in ("T1", "T2", "T3", "T4", "T5", "G"):
        f[f"{c}_1h_std"] = g[c].rolling(4, min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
    for c in ("T4_res", "T2_res"):
        f[f"{c}_3h_mean"] = g[c].rolling(12, min_periods=1).mean().reset_index(level=0, drop=True)
    # previous day's daytime mean of key ratios (separates a recurring shading window from a permanent loss)
    date = f.ts.dt.date; daym = f[f.G >= C.DAY_G].groupby(date[f.G >= C.DAY_G])
    for c in ("pv_V_r", "pv_P_r", "pvt_V_r", "pvt_P_r", "Q_r"):
        dm = daym[c].mean(); prev = dm.shift(1)
        gap = pd.Series(pd.to_datetime(dm.index)).diff().dt.days.values   # only if yesterday is in the data
        prev[gap != 1] = np.nan
        f[f"{c}_prevday"] = date.map(prev).astype(float).fillna(1.0).values
    return f
