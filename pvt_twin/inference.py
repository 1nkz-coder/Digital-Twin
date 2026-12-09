"""Load trained artifacts and score a feature frame record by record (used by the
offline replay and, unchanged, by the backend service)."""
import json, pickle
import numpy as np
import torch
from xgboost import XGBClassifier
from . import config as C, features, seq_models as S


class Twin:
    def __init__(self, art=C.ARTIFACTS):
        self.A = XGBClassifier(); self.A.load_model(str(art / "model_a.json"))
        ra = json.load(open(art / "model_a_results.json")); self.FA = ra["features"]
        b = pickle.load(open(art / "model_b_scalers.pkl", "rb")); self.bp = b["params"]; self.bsx, self.bsy = b["sx"], b["sy"]
        self.B = S.PerfNet(len(features.B_INPUTS), len(features.B_TARGETS), self.bp["units"], self.bp["layers"], self.bp["dropout"], self.bp["bidir"])
        self.B.load_state_dict(torch.load(art / "model_b.pt")); self.B.eval()
        rs = json.load(open(art / "model_b_residual_sd.json")); self.bins = rs["bins"]; self.bsd = {int(k): np.array(v) for k, v in rs["sd"].items()}
        c = pickle.load(open(art / "model_c_meta.pkl", "rb")); self.cp = c["params"]; self.csx = c["sx"]
        self.tauC = dict(low=c["tauC_low"], high=c["tauC_high"])
        self.Cm = S.AE(len(features.FEATURES_C), self.cp["units"], self.cp["latent"], self.cp["dropout"])
        self.Cm.load_state_dict(torch.load(art / "model_c.pt")); self.Cm.eval()

    def score(self, F):
        """Return pA [N,10], residuals r [N,5], zB [N], sC [N] for a frame of consecutive records."""
        n = len(F)
        pA = np.zeros((n, 10)); pA[:, 0] = 1.0
        day = F.G.values >= C.DAY_G
        if day.any():
            pA[day] = self.A.predict_proba(F.loc[day, self.FA].values.astype(np.float32))
        L = self.bp["window"]; X, idx = S.windows(F, features.B_INPUTS, L)
        r = np.zeros((n, len(features.B_TARGETS))); z = np.zeros(n)
        if len(idx):
            pred = self.bsy.inv(S.predict(self.B, self.bsx.t(X)))
            r[idx] = F[features.B_TARGETS].values[idx] - pred
            gb = np.digitize(F.G.values[idx], self.bins)
            sd = np.stack([self.bsd.get(int(b), self.bsd[max(self.bsd)]) for b in gb])
            z[idx] = np.abs(r[idx] / sd).max(1)
        z = np.where(day, z, 0.0)
        L = self.cp["window"]; X, idx = S.windows(F, features.FEATURES_C, L)
        s = np.zeros(n)
        if len(idx):
            Xs = self.csx.t(X); rec = S.predict(self.Cm, Xs)
            s[idx] = ((rec - Xs) ** 2).mean((1, 2))
        s = np.where(day, s, 0.0)
        return pA, r, z, s
