"""Sequential replay of the test streams through the full twin and through each model
alone (Chapter 3, Section 3.8.4). Writes artifacts/twin_results.json."""
import sys, json, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from pvt_twin import config as C, twin, physics
from pvt_twin.inference import Twin

P, A = C.PROCESSED, C.ARTIFACTS
T = Twin()
VA = pd.read_pickle(P / "val_streams.pkl"); VAc = pd.read_pickle(P / "val_clean.pkl")
TE = pd.read_pickle(P / "test_streams.pkl"); TEc = pd.read_pickle(P / "test_clean.pkl")
thr0 = dict(pA_fault=0.5, pA_warn=0.35, z_warn=2.0, z_fault=3.0, k_fault=2, k_unclass=4, k_warn=4,
            tauC_low=T.tauC["low"], tauC_high=T.tauC["high"])


def score_frame(F, key):
    out = []
    for k, g in (F.groupby(key) if key else [(0, F)]):
        g = g.reset_index(drop=True); pA, r, z, s = T.score(g)
        out.append(dict(F=g, pA=pA, z=z, s=s))
    return out


def run(scored, thr):
    allF, st, cl, singles = [], [], [], {"A": [], "B": [], "C": []}
    for o in scored:
        g = o["F"]; grp = g["block"].values
        s_, c_ = twin.fuse(o["pA"], o["z"], o["s"], thr, grp); st.append(s_); cl.append(c_)
        sa = twin.single_alarms(o["pA"], o["z"], o["s"], thr, grp)
        for k in singles: singles[k].append(sa[k])
        allF.append(g)
    F = pd.concat(allF, ignore_index=True)
    return F, np.concatenate(st), np.concatenate(cl), {k: np.concatenate(v) for k, v in singles.items()}


# ---- tune the Warning persistence on clean validation so false alarms stay low ----
sv = score_frame(VAc, None)
best = None
for kw in (4, 6, 8, 12):
    for zw in (2.0, 2.5, 3.0):
        th = dict(thr0, k_warn=kw, z_warn=zw)
        F, st, _, _ = run(sv, th)
        fa = twin.false_alarms_per_day(st > 0, F)
        if fa <= 0.3 and (best is None or (kw, zw) < (best[0], best[1])):
            best = (kw, zw, fa)
thr = dict(thr0, k_warn=best[0], z_warn=best[1]) if best else thr0
print("thresholds", thr, flush=True)

# ---- replay test streams ----
st_scored = score_frame(TE, "rep")
F, status, cls, singles = run(st_scored, thr)
F["rep"] = F["rep"].astype(int)
day = F.G.values >= C.DAY_G
res = {"thresholds": thr}
# diagnosis (record level, daytime)
yA = np.concatenate([np.where((o["pA"][:, 1:].max(1) >= thr["pA_fault"]), o["pA"][:, 1:].argmax(1) + 1, 0) for o in st_scored])
res["record_macro_f1"] = dict(model_A=float(f1_score(F.label[day], yA[day], average="macro")),
                              twin=float(f1_score(F.label[day], np.where(cls[day] > 0, cls[day], 0), average="macro")))
res["twin_unrecognised_share_of_alerts"] = float((cls[day] == -1).sum() / max((status[day] > 0).sum(), 1))
# anomaly detector, record level (binary)
sC = np.concatenate([o["s"] for o in st_scored]); zB = np.concatenate([o["z"] for o in st_scored])
yb = (F.label.values > 0)[day]
res["C_roc_auc"] = float(roc_auc_score(yb, sC[day])); res["C_pr_auc"] = float(average_precision_score(yb, sC[day]))
res["B_roc_auc"] = float(roc_auc_score(yb, zB[day]))
# episodes
alarms = {"twin": status > 0, "twin_fault_only": status == 2, "A": singles["A"], "B": singles["B"], "C": singles["C"]}
eps = {k: twin.episode_table(F, a) for k, a in alarms.items()}
res["episode_recall"] = {k: float(e.detected.mean()) for k, e in eps.items()}
res["episode_recall_by_class"] = {k: e.groupby("cls").detected.mean().round(3).to_dict() for k, e in eps.items()}
res["median_delay_h"] = {k: float(e.delay_h.median()) for k, e in eps.items()}
res["median_delay_by_class_h"] = {k: e.groupby("cls").delay_h.median().round(2).to_dict() for k, e in eps.items()}
# false alarms and flicker on the clean test stream
sc = score_frame(TEc, None); Fc, stc, _, sgc = run(sc, thr)
res["false_alarms_per_day_clean"] = {"twin": float(twin.false_alarms_per_day(stc > 0, Fc)),
                                     **{k: float(twin.false_alarms_per_day(v, Fc)) for k, v in sgc.items()}}
res["fault_false_alarms_per_day_clean"] = float(twin.false_alarms_per_day(stc == 2, Fc))
res["flicker_per_day_faulted"] = float(twin.flicker_per_day(status, F) / len(st_scored))
# McNemar: twin vs each model on paired episode detection
key = ["rep", "episode"]; base = eps["twin"].set_index(key).detected
mc = {}
for k in ("A", "B", "C"):
    other = eps[k].set_index(key).detected.reindex(base.index)
    n10, n01, p = twin.mcnemar(base.values, other.values); mc[k] = dict(twin_only=n10, model_only=n01, p=p)
adj = twin.holm([mc[k]["p"] for k in ("A", "B", "C")])
for k, a in zip(("A", "B", "C"), adj): mc[k]["p_holm"] = float(a)
res["mcnemar"] = mc
# day-block bootstrap CI for episode recall difference twin - best single
rng = np.random.default_rng(0); e = eps["twin"].copy(); e["day"] = [F.ts[(F.rep == r) & (F.episode == q)].iloc[0].date() for r, q in zip(e.rep, e.episode)]
best_single = max(("A", "B", "C"), key=lambda k: res["episode_recall"][k])
e["other"] = eps[best_single].set_index(key).detected.reindex(e.set_index(key).index).values
days = e.day.unique(); diffs = []
for _ in range(2000):
    pick = rng.choice(days, len(days)); s = pd.concat([e[e.day == d_] for d_ in pick])
    diffs.append(s.detected.mean() - s.other.mean())
res["recall_diff_vs_best_single"] = dict(model=best_single, mean=float(np.mean(diffs)), ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))])

# ---- degradation sensitivity (CUSUM on the daily performance index), Section 3.6.4 ----
def daily_pi(Fx, mod):
    g = Fx[Fx.G >= 300]
    return (g.groupby(g.ts.dt.date)[f"{mod}_P"].sum() / g.groupby(g.ts.dt.date)[f"{mod}_P_exp"].sum())
pi_val = pd.concat([daily_pi(VAc, m) for m in ("pv", "pvt")]); mu, sd = 1.0, float(pi_val.std())
k_, h_ = 0.5 * sd, 5.0 * sd
sens = {}
for mod in ("pv", "pvt"):
    pi_te = daily_pi(TEc, mod).values; nday = len(pi_te)
    _, fa_idx = twin.cusum_lower(pi_te, pi_val.mean(), k_, h_)
    for dl in (0.01, 0.02, 0.03, 0.05, 0.10):
        det, delays = [], []
        for s0 in rng.integers(0, nday - 5, 100):
            x = pi_te.copy(); x[s0:] *= (1 - dl)
            cs, i = twin.cusum_lower(x, pi_val.mean(), k_, h_)
            ok = i >= s0; det.append(ok); delays.append(i - s0 if ok else np.nan)
        sens[f"{mod}_{int(dl*100)}pct"] = dict(detected=float(np.mean(det)), median_delay_days=float(np.nanmedian(delays)) if np.any(det) else None)
    sens[f"{mod}_false_signal_clean"] = bool(fa_idx >= 0)
res["degradation"] = dict(pi_sd_val=sd, k=k_, h=h_, **sens)
json.dump(res, open(A / "twin_results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
