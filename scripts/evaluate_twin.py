"""Full evaluation of the twin (Chapter 3, Sections 3.8.4 and 3.9.2):
single setting, matched false-alarm comparison, detection–false-alarm curves, degradation
sensitivity, DeLong test, training-seed consistency, noise sensitivity and SHAP consistency.
Writes artifacts/twin_results.json and artifacts/fig_detection_fa.png."""
import sys, json, pickle, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy import stats
from pvt_twin import config as C, twin, evaluation as E, features
from pvt_twin.inference import Twin

P, A = C.PROCESSED, C.ARTIFACTS
rng = np.random.default_rng(0)
ld = lambda d, k: pd.read_pickle(Path(d) / f"{k}.pkl")
res = {}

# =============================== main run: seed 0, 2 % noise ===============================
T = Twin()
sv = E.score_frames(T, ld(P, "val_clean"), None)
st_ = E.score_frames(T, ld(P, "test_streams"), "rep")
sc = E.score_frames(T, ld(P, "test_clean"), None)
thr = E.tune_twin(T, sv); res["thresholds"] = thr
F, Fc, Fv = E.cat(st_), E.cat(sc), E.cat(sv)
status, cls = E.run_twin(st_, thr); stc, _ = E.run_twin(sc, thr); stv, _ = E.run_twin(sv, thr)
fa_twin_val = twin.false_alarms_per_day(stv > 0, Fv)
yA = np.concatenate([np.where(o["pA"][:, 1:].max(1) >= thr["pA_fault"], o["pA"][:, 1:].argmax(1) + 1, 0) for o in st_])
res["record_macro_f1"] = dict(model_A=E.macro_f1_daytime(F, yA), twin=E.macro_f1_daytime(F, np.where(cls > 0, cls, 0)))

# ---- single setting (as tuned) ----
fixed = {"A": thr["pA_fault"], "B": thr["z_fault"], "C": thr["tauC_high"]}
alarms = {"twin": status > 0, "twin_fault_only": status == 2, **{k: E.single_alarm(st_, k, v) for k, v in fixed.items()}}
clean = {"twin": stc > 0, "twin_fault_only": stc == 2, **{k: E.single_alarm(sc, k, v) for k, v in fixed.items()}}
single = {}; eps = {}
for k in alarms:
    m, e = E.episode_metrics(F, alarms[k]); m["false_alarms_per_day"] = float(twin.false_alarms_per_day(clean[k], Fc))
    single[k] = m; eps[k] = e
single["twin"]["flicker_per_day"] = float(twin.flicker_per_day(status, F) / len(st_))
res["single_setting"] = single

# ---- matched false-alarm comparison ----
grids = {"A": np.round(np.arange(0.30, 0.991, 0.01), 2), "B": np.round(np.arange(1.5, 8.01, 0.1), 2),
         "C": np.quantile(np.concatenate([o["s"] for o in sv])[Fv.G.values >= C.DAY_G], np.linspace(0.90, 0.9999, 80))}
matched = {"twin_val_false_alarms_per_day": fa_twin_val}; key = ["rep", "episode"]
base = eps["twin"].set_index(key).detected; pv = []
for k in ("A", "B", "C"):
    v = E.match_threshold(sv, k, grids[k], fa_twin_val)
    m, e = E.episode_metrics(F, E.single_alarm(st_, k, v)); m["threshold"] = float(v)
    m["false_alarms_per_day_test_clean"] = float(twin.false_alarms_per_day(E.single_alarm(sc, k, v), Fc))
    other = e.set_index(key).detected.reindex(base.index)
    n10, n01, p = twin.mcnemar(base.values, other.values.astype(bool)); m.update(twin_only=n10, model_only=n01, p=p); pv.append(p)
    matched[k] = m
for k, a in zip(("A", "B", "C"), twin.holm(pv)): matched[k]["p_holm"] = float(a)
matched["twin"] = dict(recall=single["twin"]["recall"], false_alarms_per_day_test_clean=single["twin"]["false_alarms_per_day"])
res["matched_false_alarm"] = matched

# ---- detection–false-alarm curves on the test set ----
curves = {}
for k in ("A", "B", "C"):
    pts = []
    for v in grids[k][::4]:
        pts.append((float(twin.false_alarms_per_day(E.single_alarm(sc, k, v), Fc)), float(E.episode_metrics(F, E.single_alarm(st_, k, v))[0]["recall"])))
    curves[k] = sorted(set(pts))
pts = []
for kw, zw, ql in itertools.product((2, 4, 8, 12, 16), (1.5, 2.0, 3.0, 4.0), (0.95, 0.99)):
    th = dict(thr, k_warn=kw, z_warn=zw, tauC_low=thr["tauC_low"] if ql == 0.95 else thr["tauC_high"])
    s1, _ = E.run_twin(st_, th); s2, _ = E.run_twin(sc, th)
    pts.append((float(twin.false_alarms_per_day(s2 > 0, Fc)), float(E.episode_metrics(F, s1 > 0)[0]["recall"])))
curves["twin"] = sorted(set(pts))
res["curves"] = {k: v for k, v in curves.items()}

def recall_at(curve, fa):
    ok = [r for f, r in curve if f <= fa + 1e-9]; return max(ok) if ok else 0.0
res["recall_at_false_alarm_rate"] = {str(fa): {k: recall_at(c, fa) for k, c in curves.items()} for fa in (0.1, 0.2, 0.3, 0.5, 1.0)}

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.7, 3.4))
sty = {"twin": ("#2F4B7C", "o", "Digital Twin"), "A": ("#DD8452", "s", "Model A"), "B": ("#55A868", "^", "Model B"), "C": ("#8172B3", "D", "Model C")}
for k, c in curves.items():
    xs, ys = zip(*c); fr = []
    best = -1
    for x, y in sorted(c):
        if y > best: fr.append((x, y)); best = y
    fx, fy = zip(*fr)
    ax.step(fx, fy, where="post", color=sty[k][0], lw=1.3, label=sty[k][2]); ax.scatter(xs, ys, s=8, color=sty[k][0], alpha=0.4, marker=sty[k][1])
ax.set_xlabel("False alarms per day (fault-free test stream)"); ax.set_ylabel("Episodes detected (fraction)")
ax.set_xlim(0, 1.5); ax.set_ylim(0.5, 1.01); ax.legend(loc="lower right", frameon=False, fontsize=8)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(A / "fig_detection_fa.png", dpi=300); plt.close(fig)

# ---- DeLong: Model B residual vs Model C anomaly score (record level, daytime) ----
d = F.G.values >= C.DAY_G; yb = (F.label.values > 0)[d]
res["delong_B_vs_C"] = E.delong(yb, np.concatenate([o["z"] for o in st_])[d], np.concatenate([o["s"] for o in st_])[d])

# ---- degradation sensitivity (CUSUM on the daily performance index) ----
def daily_pi(Fx, mod):
    g = Fx[Fx.G >= 300]; dd = g.ts.dt.date
    return g.groupby(dd)[f"{mod}_P"].sum() / g.groupby(dd)[f"{mod}_P_exp"].sum()
VAc, TEc = ld(P, "val_clean"), ld(P, "test_clean")
piv = pd.concat([daily_pi(VAc, m) for m in ("pv", "pvt")]); sd = float(piv.std()); k_, h_ = 0.5 * sd, 5 * sd
deg = dict(pi_sd_val=sd, k=k_, h=h_)
for mod in ("pv", "pvt"):
    x0 = daily_pi(TEc, mod).values; n = len(x0)
    deg[f"{mod}_false_signal_clean"] = bool(twin.cusum_lower(x0, piv.mean(), k_, h_)[1] >= 0)
    for dl in (0.01, 0.02, 0.03, 0.05, 0.10):
        det, dly = [], []
        for s0 in rng.integers(0, n - 5, 100):
            x = x0.copy(); x[s0:] *= 1 - dl; _, i = twin.cusum_lower(x, piv.mean(), k_, h_)
            det.append(i >= s0); dly.append(i - s0 if i >= s0 else np.nan)
        deg[f"{mod}_{int(dl*100)}pct"] = dict(detected=float(np.mean(det)), median_delay_days=float(np.nanmedian(dly)) if any(det) else None)
res["degradation"] = deg

# ---- SHAP consistency for Model A (TreeSHAP) ----
import shap
expl = shap.TreeExplainer(T.A); FA = features.FEATURES_A
meta = pickle.load(open(P / "meta.pkl", "rb")); epar = {(r, i): ep for r, L in meta["test_eps"].items() for i, ep in enumerate(L)}
rows = []
for (rep, epi), g in F[(F.episode >= 0) & (F.G >= C.DAY_G)].groupby(["rep", "episode"]):
    idx = g.index.values; on = idx[(status[idx] > 0) & (cls[idx] > 0)]
    if len(on) == 0: continue
    on = on[:8]                                             # first alerted records of the episode
    sv_ = expl.shap_values(F.loc[on, FA].values.astype(np.float32))
    k = int(np.bincount(cls[on]).argmax())
    arr = sv_[:, :, k] if np.ndim(sv_) == 3 else sv_[k]
    top = [FA[j] for j in np.argsort(-np.abs(arr).mean(0))[:3]]
    ep = epar[(int(rep), int(epi))]
    pref = E.expected_prefixes(ep.cls, ep.params)
    ok = any(any((f.startswith(p) if not p.startswith("_") else p in f) for p in pref) for f in top)
    rows.append(dict(cls=ep.cls, top3=top, consistent=ok, correct_class=(k == ep.cls)))
sh = pd.DataFrame(rows)
res["shap_A"] = dict(n_episodes=len(sh), consistent_share=float(sh.consistent.mean()),
                     by_class=sh.groupby("cls").consistent.mean().round(3).to_dict(),
                     correct_class_share=float(sh.correct_class.mean()),
                     example_top3={int(c): g.top3.iloc[0] for c, g in sh.groupby("cls")})

# =============================== training-seed repeats ===============================
seed_rows, stat_by_seed, imp = [], [], []
Xs = F[F.G >= C.DAY_G][FA].sample(2000, random_state=0).values.astype(np.float32)
for s in C.SEEDS_TRAIN:
    Ts = T if s == 0 else Twin(suffix=f"_s{s}")
    svs = sv if s == 0 else E.score_frames(Ts, VAc, None); sts = st_ if s == 0 else E.score_frames(Ts, ld(P, "test_streams"), "rep")
    scs = sc if s == 0 else E.score_frames(Ts, TEc, None)
    th = thr if s == 0 else E.tune_twin(Ts, svs)
    s1, c1 = E.run_twin(sts, th); s2, _ = E.run_twin(scs, th)
    m, _ = E.episode_metrics(F, s1 > 0)
    seed_rows.append(dict(seed=s, recall=m["recall"], fa=float(twin.false_alarms_per_day(s2 > 0, Fc)), macro_f1=E.macro_f1_daytime(F, np.where(c1 > 0, c1, 0))))
    stat_by_seed.append(s1)
    v = shap.TreeExplainer(Ts.A).shap_values(Xs); imp.append(np.abs(v).mean(axis=(0, 2)) if np.ndim(v) == 3 else np.mean([np.abs(a).mean(0) for a in v], 0))
dmask = F.G.values >= C.DAY_G
agree = [float((stat_by_seed[i][dmask] == stat_by_seed[j][dmask]).mean()) for i, j in itertools.combinations(range(len(stat_by_seed)), 2)]
rho = [float(stats.spearmanr(imp[i], imp[j])[0]) for i, j in itertools.combinations(range(len(imp)), 2)]
res["seeds"] = dict(per_seed=seed_rows, status_agreement_mean=float(np.mean(agree)), status_agreement_min=float(np.min(agree)),
                    shap_rank_spearman_mean=float(np.mean(rho)), shap_rank_spearman_min=float(np.min(rho)))

# =============================== noise sensitivity ===============================
noise = {}
for pct in (1, 5):
    pp, aa = P / f"noise_{pct}", A / f"noise_{pct}"
    if not (aa / "model_c_meta.pkl").exists(): continue
    Tn = Twin(aa); svn = E.score_frames(Tn, ld(pp, "val_clean"), None)
    stn = E.score_frames(Tn, ld(pp, "test_streams"), "rep"); scn = E.score_frames(Tn, ld(pp, "test_clean"), None)
    thn = E.tune_twin(Tn, svn); Fn, Fcn = E.cat(stn), E.cat(scn)
    s1, c1 = E.run_twin(stn, thn); s2, _ = E.run_twin(scn, thn)
    row = {"twin": dict(recall=E.episode_metrics(Fn, s1 > 0)[0]["recall"], fa=float(twin.false_alarms_per_day(s2 > 0, Fcn)),
                        macro_f1=E.macro_f1_daytime(Fn, np.where(c1 > 0, c1, 0)))}
    for k, v in {"A": thn["pA_fault"], "B": thn["z_fault"], "C": thn["tauC_high"]}.items():
        row[k] = dict(recall=E.episode_metrics(Fn, E.single_alarm(stn, k, v))[0]["recall"], fa=float(twin.false_alarms_per_day(E.single_alarm(scn, k, v), Fcn)))
    yAn = np.concatenate([np.where(o["pA"][:, 1:].max(1) >= 0.5, o["pA"][:, 1:].argmax(1) + 1, 0) for o in stn])
    row["A"]["macro_f1"] = E.macro_f1_daytime(Fn, yAn)
    noise[f"{pct}pct"] = row
res["noise_sensitivity"] = noise

json.dump(res, open(A / "twin_results.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in res if k != "curves"}, indent=1, default=float))
