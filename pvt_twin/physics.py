"""Physics reference of the twin (Chapter 3, Section 3.4): single-diode electrical
model and a lumped thermal model of the PVT collector."""
import numpy as np
import pandas as pd
from pvlib import pvsystem
from . import config as C


def cell_temp(G, T_back):
    return np.asarray(T_back, float) + np.asarray(G, float) / 1000.0 * C.DT_CELL_BACK


def sdm(module: str, G, Tc, rs_mult=1.0):
    """Maximum-power-point output (I, V, P) from the De Soto model. Returns zeros where G <= 1."""
    m = C.MODULES[module]
    G = np.asarray(G, float); Tc = np.asarray(Tc, float)
    out = {k: np.zeros_like(G) for k in ("I", "V", "P", "Voc", "Isc")}
    ok = G > 1.0
    if ok.any():
        IL, I0, Rs, Rsh, nNsVth = pvsystem.calcparams_desoto(
            G[ok], Tc[ok], m["alpha_sc"], m["a_ref"], m["I_L_ref"], m["I_o_ref"], m["R_sh_ref"],
            m["R_s"] * np.broadcast_to(np.asarray(rs_mult, float), G.shape)[ok],
            EgRef=1.121, dEgdT=-0.0002677)
        r = pvsystem.singlediode(IL, I0, Rs, Rsh, nNsVth)
        out["I"][ok], out["V"][ok], out["P"][ok] = r["i_mp"], r["v_mp"], r["p_mp"]
        out["Voc"][ok], out["Isc"][ok] = r["v_oc"], r["i_sc"]
    return out


def expected_electrical(df: pd.DataFrame) -> pd.DataFrame:
    """Expected (healthy) electrical output from observed irradiance and module temperature."""
    res = {}
    for mod, m in C.MODULES.items():
        o = sdm(mod, df["G"].values, cell_temp(df["G"].values, df[m["temp_col"]].values))
        for k in ("I", "V", "P"):
            res[f"{mod}_{k}_exp"] = o[k]
    return pd.DataFrame(res, index=df.index)


class ThermalReference:
    """Expected useful heat gain Q = b0*G + b1*(T1 - Ta) + b2, fitted on healthy pump-on
    training records (a linearised Hottel–Whillier form)."""

    def fit(self, df):
        d = df[(df.G > C.PUMP_G)]
        q = C.M_DOT * C.CP * (d.T3 - d.T1)
        X = np.c_[d.G, d.T1 - d.Ta, np.ones(len(d))]
        self.coef_, *_ = np.linalg.lstsq(X, q.values, rcond=None)
        return self

    def predict(self, df):
        q = self.coef_[0] * df.G + self.coef_[1] * (df.T1 - df.Ta) + self.coef_[2]
        return np.where(df.G > C.PUMP_G, np.maximum(q, 0.0), 0.0)


def heat_gain(df):
    return np.where(df.G > C.PUMP_G, C.M_DOT * C.CP * (df.T3 - df.T1), 0.0)
