"""Export the seed-0 models for the hosted service: Models B and C to ONNX (no PyTorch
needed at run time), Model A as XGBoost JSON, plus scalers, thresholds and the thermal
reference as plain JSON. Checks that ONNX outputs match PyTorch."""
import sys, json, pickle, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, onnxruntime as ort
from pvt_twin import config as C, features, seq_models as S
from pvt_twin.inference import Twin

A = C.ARTIFACTS; D = A / "deploy"; D.mkdir(exist_ok=True)
T = Twin()
thr = json.load(open(A / "twin_results.json"))["thresholds"]
meta = pickle.load(open(C.PROCESSED / "meta.pkl", "rb"))


class Score(torch.nn.Module):
    def __init__(self, ae): super().__init__(); self.ae = ae
    def forward(self, x):
        rec = self.ae(x); return rec


for name, net, L, nin in (("model_b", T.B, T.bp["window"], len(features.B_INPUTS)),
                          ("model_c", T.Cm, T.cp["window"], len(features.FEATURES_C))):
    net.eval(); x = torch.randn(3, L, nin)
    torch.onnx.export(net, x, D / f"{name}.onnx", input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(D / f"{name}.onnx"))
    xt = torch.randn(64, L, nin)
    with torch.no_grad(): ref = net(xt).numpy()
    out = sess.run(None, {"x": xt.numpy()})[0]
    print(name, "max abs diff", float(np.abs(out - ref).max()))

shutil.copy(A / "model_a.json", D / "model_a.json")
cfg = dict(
    features_A=features.FEATURES_A, features_C=features.FEATURES_C, B_inputs=features.B_INPUTS, B_targets=features.B_TARGETS,
    B=dict(window=T.bp["window"], x_mu=T.bsx.mu.tolist(), x_sd=T.bsx.sd.tolist(), y_mu=T.bsy.mu.tolist(), y_sd=T.bsy.sd.tolist(),
           bins=T.bins, sd={str(k): v.tolist() for k, v in T.bsd.items()}),
    C=dict(window=T.cp["window"], x_mu=T.csx.mu.tolist(), x_sd=T.csx.sd.tolist(), tau_low=T.tauC["low"], tau_high=T.tauC["high"]),
    thresholds=thr, thermal_ref=list(map(float, meta["tref"])), classes=C.CLASSES)
# daily performance index baseline for the live CUSUM (same definition as scripts/evaluate_twin.py)
import pandas as pd
VAc = pd.read_pickle(C.PROCESSED / "val_clean.pkl"); g = VAc[VAc.G >= 300]; dd = g.ts.dt.date
piv = pd.concat([g.groupby(dd)[f"{m}_P"].sum() / g.groupby(dd)[f"{m}_P_exp"].sum() for m in ("pv", "pvt")])
sd = float(piv.std())
cfg["degradation"] = dict(mu=float(piv.mean()), k=0.5 * sd, h=5 * sd, G_min=300,
                          note="daily sum(P)/sum(P_exp), validation clean stream")
json.dump(cfg, open(D / "twin_config.json", "w"), indent=1)
print("deploy bundle:", sorted(p.name for p in D.iterdir()))
