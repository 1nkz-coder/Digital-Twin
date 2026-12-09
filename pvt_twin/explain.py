"""Explanations for the sequence models (Chapter 3, Section 3.9.1).

Model A uses exact TreeSHAP. For Models B and C we use gradient-based SHAP values
(expected gradients, shap.GradientExplainer) with a fixed background of 100 healthy
validation windows, then sum the attributions over the time steps of the window so that
each input variable gets one value.

- Model B alerts are explained in two parts: which predicted quantity is furthest from its
  expected value (the standardised residual, an exact decomposition), and which inputs drove
  the expectation for that quantity (SHAP on the prediction).
- Model C alerts are explained by SHAP on the anomaly score (window reconstruction error)."""
import numpy as np
import torch
import torch.nn as nn
import shap
from . import config as C, features, seq_models as S

READABLE = {
    "T2": "PVT module temperature", "dT": "PVT outlet–inlet temperature difference", "T4": "PV module temperature",
    "pv_P": "PV power", "pvt_P": "PVT power", "G": "irradiance", "Ta": "ambient temperature", "ws": "wind speed",
    "RH": "humidity", "T1": "PVT inlet temperature", "T3": "PVT outlet temperature", "T5": "tank temperature",
}


def _background(F, cols, L, n=100, seed=0):
    X, idx = S.windows(F, cols, L)
    keep = F.G.values[idx] >= C.DAY_G; X = X[keep]
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), min(n, len(X)), replace=False)]


class _Score(nn.Module):
    """Wraps the autoencoder so that the output is the anomaly score of each window."""
    def __init__(self, ae):
        super().__init__(); self.ae = ae

    def forward(self, x):
        return ((self.ae(x) - x) ** 2).mean(dim=(1, 2)).unsqueeze(1)


class _Target(nn.Module):
    def __init__(self, net, k):
        super().__init__(); self.net, self.k = net, k

    def forward(self, x):
        return self.net(x)[:, self.k:self.k + 1]


class SeqExplainer:
    def __init__(self, twin, val_clean, n_background=100, nsamples=100, seed=0):
        self.T, self.ns = twin, nsamples
        torch.manual_seed(seed)
        bgB = twin.bsx.t(_background(val_clean, features.B_INPUTS, twin.bp["window"], n_background, seed)).astype(np.float32)
        bgC = twin.csx.t(_background(val_clean, features.FEATURES_C, twin.cp["window"], n_background, seed)).astype(np.float32)
        self.bgB, self.bgC = torch.tensor(bgB), torch.tensor(bgC)
        twin.B.train(False); twin.Cm.train(False)
        self.expC = shap.GradientExplainer(_Score(twin.Cm), self.bgC)
        self.expB = {k: shap.GradientExplainer(_Target(twin.B, k), self.bgB) for k in range(len(features.B_TARGETS))}

    @staticmethod
    def _per_variable(v):
        v = v[0] if isinstance(v, list) else v
        v = np.asarray(v)
        if v.ndim == 4: v = v[..., 0]
        return v.sum(axis=1)                                  # sum over time steps -> [N, F]

    def explain_C(self, F, idx):
        """SHAP of the anomaly score for windows ending at records idx (positional)."""
        L = self.T.cp["window"]; X, wi = S.windows(F, features.FEATURES_C, L)
        pos = {e: j for j, e in enumerate(wi)}; sel = [pos[i] for i in idx if i in pos]
        if not sel: return np.zeros((0, len(features.FEATURES_C))), []
        Xs = torch.tensor(self.T.csx.t(X[sel]).astype(np.float32))
        torch.backends.cudnn.enabled = False
        with torch.backends.cudnn.flags(enabled=False):
            v = self.expC.shap_values(Xs, nsamples=self.ns)
        return self._per_variable(v), [wi[j] for j in sel]

    def explain_B(self, F, idx, residual_z):
        """For each record: the target with the largest |z|, and SHAP of its prediction over inputs."""
        L = self.T.bp["window"]; X, wi = S.windows(F, features.B_INPUTS, L)
        pos = {e: j for j, e in enumerate(wi)}; out = []
        for i in idx:
            if i not in pos: continue
            k = int(np.argmax(np.abs(residual_z[i])))
            Xs = torch.tensor(self.T.bsx.t(X[pos[i]:pos[i] + 1]).astype(np.float32))
            v = self._per_variable(self.expB[k].shap_values(Xs, nsamples=self.ns))[0]
            out.append(dict(record=int(i), target=features.B_TARGETS[k], z=float(residual_z[i, k]),
                            drivers=[features.B_INPUTS[j] for j in np.argsort(-np.abs(v))[:3]]))
        return out


def standardised_residuals(twin, F, r):
    gb = np.digitize(F.G.values, twin.bins)
    sd = np.stack([twin.bsd.get(int(b), twin.bsd[max(twin.bsd)]) for b in gb])
    return r / sd


def sentence(kind, info):
    """Plain-language explanation for the dashboard."""
    if kind == "B":
        d = "higher" if info["z"] > 0 else "lower"
        return f"{READABLE.get(info['target'], info['target'])} is {abs(info['z']):.1f} standard deviations {d} than expected"
    tops = ", ".join(READABLE.get(f, f) for f in info[:3])
    return f"unusual pattern in {tops}"
