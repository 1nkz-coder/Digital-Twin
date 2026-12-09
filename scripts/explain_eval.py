"""Physical-consistency and stability of the Model B and Model C explanations
(Chapter 3, Section 3.9.2). Writes artifacts/shap_bc_results.json."""
import sys, json, pickle, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy import stats
from pvt_twin import config as C, twin, features, evaluation as E, explain as X
from pvt_twin.inference import Twin

P, A = C.PROCESSED, C.ARTIFACTS
thr = json.load(open(A / "twin_results.json"))["thresholds"]
VAc = pd.read_pickle(P / "val_clean.pkl"); TE = pd.read_pickle(P / "test_streams.pkl")
meta = pickle.load(open(P / "meta.pkl", "rb")); epar = {(r, i): ep for r, L in meta["test_eps"].items() for i, ep in enumerate(L)}
T = Twin(); ex = X.SeqExplainer(T, VAc, nsamples=100)
N_PER_EP = 4

def expected_B(cls, params):
    if cls in (1, 2, 3, 4, 5): return {"pv_P", "pvt_P"}
    if cls in (6, 7, 8): return {"dT", "T2"}
    ch = (params or {}).get("channel", "")
    return {"T1": {"dT"}, "T2": {"T2", "pvt_P"}, "T3": {"dT"}, "T4": {"T4", "pv_P"},
            "T5": set(features.B_TARGETS), "G": {"pv_P", "pvt_P", "T2", "T4", "dT"}}.get(ch, set())

rowsB, rowsC = [], []
for rep, F in TE.groupby("rep"):
    F = F.reset_index(drop=True); pA, r, z, s = T.score(F)
    st, _ = twin.fuse(pA, z, s, thr, F.block.values)
    zz = X.standardised_residuals(T, F, r)
    for epi, g in F[(F.episode >= 0) & (F.G >= C.DAY_G)].groupby("episode"):
        ep = epar[(int(rep), int(epi))]; idx = g.index.values; on = idx[st[idx] > 0]
        b_idx = on[z[on] >= thr["z_warn"]][:N_PER_EP]; c_idx = on[s[on] >= thr["tauC_low"]][:N_PER_EP]
        if len(b_idx):
            eb = ex.explain_B(F, b_idx, zz)
            tg = pd.Series([e["target"] for e in eb]).mode().iloc[0]
            rowsB.append(dict(cls=ep.cls, target=tg, consistent=tg in expected_B(ep.cls, ep.params),
                              drivers=eb[0]["drivers"], text=X.sentence("B", eb[0])))
        if len(c_idx):
            v, _ = ex.explain_C(F, c_idx)
            if len(v):
                top = [features.FEATURES_C[j] for j in np.argsort(-np.abs(v).mean(0))[:3]]
                pref = E.expected_prefixes(ep.cls, ep.params)
                ok = any(any((f.startswith(p) if not p.startswith("_") else p in f) for p in pref) for f in top)
                rowsC.append(dict(cls=ep.cls, top3=top, consistent=ok, text=X.sentence("C", top)))
    print("rep", rep, len(rowsB), len(rowsC), flush=True)

B_, C_ = pd.DataFrame(rowsB), pd.DataFrame(rowsC)
res = dict(
    method="gradient SHAP (expected gradients), 100 healthy validation background windows, summed over time steps",
    B=dict(n_episodes=len(B_), consistent_share=float(B_.consistent.mean()), by_class=B_.groupby("cls").consistent.mean().round(3).to_dict(),
           target_counts_by_class={int(c): g.target.value_counts().to_dict() for c, g in B_.groupby("cls")},
           example={int(c): g.text.iloc[0] for c, g in B_.groupby("cls")}),
    C=dict(n_episodes=len(C_), consistent_share=float(C_.consistent.mean()), by_class=C_.groupby("cls").consistent.mean().round(3).to_dict(),
           example_top3={int(c): g.top3.iloc[0] for c, g in C_.groupby("cls")}))

# stability of Model C global importance across the five training seeds
Fd = TE[(TE.rep == 0)].reset_index(drop=True); day_idx = np.flatnonzero(Fd.G.values >= C.DAY_G)
sample = np.random.default_rng(0).choice(day_idx, 100, replace=False)
imp = []
for s in C.SEEDS_TRAIN:
    Ts = T if s == 0 else Twin(suffix=f"_s{s}")
    exs = ex if s == 0 else X.SeqExplainer(Ts, VAc, nsamples=50)
    v, _ = exs.explain_C(Fd, sample); imp.append(np.abs(v).mean(0))
rho = [float(stats.spearmanr(imp[i], imp[j])[0]) for i, j in itertools.combinations(range(len(imp)), 2)]
res["C_seed_rank_spearman"] = dict(mean=float(np.mean(rho)), min=float(np.min(rho)))
res["C_global_top5_seed0"] = [features.FEATURES_C[j] for j in np.argsort(-imp[0])[:5]]
json.dump(res, open(A / "shap_bc_results.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
