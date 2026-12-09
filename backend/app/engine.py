"""Run-time Digital Twin for the hosted service. Uses the same feature code and decision
rules as the offline evaluation, with Models B and C in ONNX form (no PyTorch needed).

Explanations shown live:
- Model A: exact TreeSHAP contributions from XGBoost (pred_contribs).
- Model B: the predicted quantity with the largest standardised residual (exact decomposition).
- Model C: each variable's share of the window reconstruction error (exact decomposition of
  the anomaly score). Gradient-SHAP values for Model C are produced offline
  (scripts/explain_eval.py) because they need PyTorch."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
import xgboost as xgb
from pvt_twin import features, twin, physics, config as C

BUNDLE = Path(__file__).resolve().parents[2] / "artifacts" / "deploy"
READABLE = {
    "T1": "PVT inlet temperature", "T2": "PVT module temperature", "T3": "PVT outlet temperature",
    "T4": "PV module temperature", "T5": "tank temperature", "G": "irradiance", "Ta": "ambient temperature",
    "ws": "wind speed", "RH": "humidity", "dT": "PVT outlet–inlet temperature difference",
    "pv_P": "PV power", "pvt_P": "PVT power", "pv_I": "PV current", "pvt_I": "PVT current",
    "pv_V": "PV voltage", "pvt_V": "PVT voltage", "Q_r": "PVT heat gain vs expected",
    "dT_per_G": "PVT temperature rise per unit irradiance", "T2_minus_T3": "PVT module–outlet temperature gap",
    "T4_res": "PV module temperature vs weather model", "T2_res": "PVT module temperature vs weather model",
    "T4_minus_Ta": "PV module temperature above ambient", "T2_minus_Ta": "PVT module temperature above ambient",
    "T1_minus_T5": "PVT inlet–tank temperature gap",
}
CLASS_NAMES = {1: "soiling", 2: "partial shading", 3: "bypass-diode short", 4: "increased series resistance",
               5: "open circuit", 6: "pump failure", 7: "reduced coolant flow", 8: "contact loss",
               9: "sensor fault"}
for m in ("pv", "pvt"):
    for k, w in (("P", "power"), ("I", "current"), ("V", "voltage")):
        READABLE[f"{m}_{k}_r"] = f"{m.upper()} {w} vs expected"


def readable(f):
    base = f
    for suf in ("_1h_mean", "_3h_mean", "_1h_std", "_3h_std"):
        if f.endswith(suf):
            base = f[: -len(suf)]
            return READABLE.get(base, base) + (" (recent variability)" if "std" in suf else " (recent average)")
    return READABLE.get(base, base)


def _uniq(xs):
    out = []
    for x in xs:
        if x not in out: out.append(x)
    return out


RAW = ["G", "Ta", "ws", "RH", "T1", "T2", "T3", "T4", "T5", "pv_P", "pv_I", "pv_V", "pvt_P", "pvt_I", "pvt_V"]


class DeployedTwin:
    def __init__(self, bundle=BUNDLE):
        self.cfg = json.load(open(bundle / "twin_config.json"))
        self.A = xgb.Booster(); self.A.load_model(str(bundle / "model_a.json"))
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.B = ort.InferenceSession(str(bundle / "model_b.onnx"), so)
        self.Cm = ort.InferenceSession(str(bundle / "model_c.onnx"), so)
        self.tref = physics.ThermalReference(); self.tref.coef_ = np.array(self.cfg["thermal_ref"])
        b, c = self.cfg["B"], self.cfg["C"]
        self.bx = (np.array(b["x_mu"]), np.array(b["x_sd"])); self.by = (np.array(b["y_mu"]), np.array(b["y_sd"]))
        self.cx = (np.array(c["x_mu"]), np.array(c["x_sd"]))
        self.bsd = {int(k): np.array(v) for k, v in b["sd"].items()}
        self.thr = self.cfg["thresholds"]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def prepare(readings: pd.DataFrame) -> pd.DataFrame:
        """Raw 15-min readings -> frame the feature code expects (block = run of consecutive records)."""
        d = readings.sort_values("ts").reset_index(drop=True).copy()
        d["ts"] = pd.to_datetime(d["ts"])
        for c in RAW:
            if c not in d: d[c] = np.nan
        d[RAW] = d[RAW].apply(pd.to_numeric, errors="coerce").astype(float)
        d["ws_filled"] = d["ws"].isna().astype(int)
        d["ws"] = d["ws"].interpolate(limit=4, limit_area="inside").fillna(d["ws"].median() if d["ws"].notna().any() else 0.8)
        for c in ("pv_P", "pv_I", "pv_V", "pvt_P", "pvt_I", "pvt_V"): d[c] = d[c].fillna(0.0)
        gap = d.ts.diff().dt.total_seconds().fillna(0) > 16 * 60
        d["block"] = gap.cumsum()
        return d

    def _window(self, F, cols, L, i):
        if i < L - 1 or F.block.iloc[i] != F.block.iloc[i - L + 1]: return None
        return F[cols].values[i - L + 1:i + 1].astype(np.float32)

    # ------------------------------------------------------------------ scoring
    def score_last(self, readings: pd.DataFrame, n_new=1):
        """Score the last n_new records of a history frame (history gives the windows and rolling features)."""
        F = features.build_features(self.prepare(readings), self.tref)
        out = []
        for i in range(len(F) - n_new, len(F)):
            row = F.iloc[i]; day = row.G >= C.DAY_G
            rec = dict(ts=row.ts, pA=[1.0] + [0.0] * 9, zB=0.0, sC=0.0, z_targets=None, a_contrib=None, c_share=None, pred={})
            for m in ("pv", "pvt"):   # physics (single-diode) expected power, used by the degradation index
                v = row.get(f"{m}_P_exp")
                if v is not None and np.isfinite(v): rec["pred"][f"phys_{m}_P"] = float(v)
            if day:
                x = F[self.cfg["features_A"]].values[i:i + 1].astype(np.float32)
                dm = xgb.DMatrix(x, feature_names=self.cfg["features_A"])
                rec["pA"] = self.A.predict(dm)[0].tolist()
                k = int(np.argmax(rec["pA"][1:]) + 1)
                contrib = self.A.predict(dm, pred_contribs=True)[0]          # [n_class, n_feat+1]
                cvec = contrib[k][:-1]; top = np.argsort(-np.abs(cvec))[:5]
                rec["a_contrib"] = [(self.cfg["features_A"][j], float(cvec[j])) for j in top]
                b = self.cfg["B"]; w = self._window(F, self.cfg["B_inputs"], b["window"], i)
                if w is not None:
                    pred = self.B.run(None, {"x": ((w - self.bx[0]) / self.bx[1])[None].astype(np.float32)})[0][0]
                    pred = pred * self.by[1] + self.by[0]
                    r = F[self.cfg["B_targets"]].values[i].astype(float) - pred
                    gb = int(np.digitize(row.G, b["bins"])); sd = self.bsd.get(gb, self.bsd[max(self.bsd)])
                    z = r / sd; rec["z_targets"] = dict(zip(self.cfg["B_targets"], map(float, z)))
                    rec["pred"].update({f"exp_{k}": float(v) for k, v in zip(self.cfg["B_targets"], pred)})
                    rec["zB"] = float(np.abs(z).max())
                c = self.cfg["C"]; w = self._window(F, self.cfg["features_C"], c["window"], i)
                if w is not None:
                    xs = ((w - self.cx[0]) / self.cx[1])[None].astype(np.float32)
                    err = (self.Cm.run(None, {"x": xs})[0] - xs) ** 2
                    rec["sC"] = float(err.mean())
                    share = err.mean(axis=(0, 1)); share = share / share.sum()
                    top = np.argsort(-share)[:3]
                    rec["c_share"] = [(self.cfg["features_C"][j], float(share[j])) for j in top]
            out.append(rec)
        return out

    def fuse(self, scored_rows: pd.DataFrame):
        """Status of each record from stored model outputs (needs ~a day of history for persistence)."""
        pA = np.array(scored_rows["pA"].tolist()); z = scored_rows["zB"].values; s = scored_rows["sC"].values
        ts = pd.to_datetime(scored_rows["ts"]); blk = (ts.diff().dt.total_seconds().fillna(0) > 16 * 60).cumsum().values
        th = dict(self.thr)
        status, cls = twin.fuse(pA, z, s, th, blk)
        return status, cls

    def explain(self, rec, status, cls):
        """Plain-language explanation for a non-normal record."""
        parts = []
        if cls and cls > 0:
            name = CLASS_NAMES.get(cls, self.cfg["classes"][cls])
            parts.append(f"Likely fault: {name} (probability {rec['pA'][cls]:.2f}).")
        elif status > 0:
            parts.append("Abnormal behaviour that does not match a known fault pattern.")
        if rec.get("z_targets"):
            k, v = max(rec["z_targets"].items(), key=lambda kv: abs(kv[1]))
            if abs(v) >= 2:
                lab = readable(k); lab = lab[0].upper() + lab[1:]
                parts.append(f"{lab} is {abs(v):.1f} standard deviations {'above' if v > 0 else 'below'} the expected value.")
        if cls and cls > 0 and rec.get("a_contrib"):
            parts.append("Main evidence: " + ", ".join(_uniq(readable(f) for f, _ in rec["a_contrib"])[:3]) + ".")
        elif rec.get("c_share") and rec["sC"] >= self.thr["tauC_low"]:
            parts.append("Most unusual signals: " + ", ".join(_uniq(readable(f) for f, _ in rec["c_share"])[:3]) + ".")
        return " ".join(parts)
