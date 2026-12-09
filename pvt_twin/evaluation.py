"""Evaluation of the integrated twin against single models (Chapter 3, Sections 3.8.4 and 3.9.2)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from . import config as C, twin

BASE_THR = dict(pA_fault=0.5, pA_warn=0.35, z_warn=2.0, z_fault=3.0, k_fault=2, k_unclass=4, k_warn=4)


# ---------------------------------------------------------------- scoring
def score_frames(T, F, key="rep"):
    out = []
    for _, g in (F.groupby(key) if key and key in F else [(0, F)]):
        g = g.reset_index(drop=True); pA, r, z, s = T.score(g)
        out.append(dict(F=g, pA=pA, z=z, s=s))
    return out


def run_twin(scored, thr):
    st, cl = [], []
    for o in scored:
        s_, c_ = twin.fuse(o["pA"], o["z"], o["s"], thr, o["F"]["block"].values); st.append(s_); cl.append(c_)
    return np.concatenate(st), np.concatenate(cl)


def single_alarm(scored, which, value, k=2):
    out = []
    for o in scored:
        g = o["F"]["block"].values
        if which == "A": m = o["pA"][:, 1:].max(1) >= value
        elif which == "B": m = o["z"] >= value
        else: m = o["s"] >= value
        out.append(twin.run_length(m, g) >= k)
    return np.concatenate(out)


def cat(scored):
    return pd.concat([o["F"] for o in scored], ignore_index=True)


def tune_twin(T, scored_val_clean, fa_budget=0.3):
    thr = dict(BASE_THR, tauC_low=T.tauC["low"], tauC_high=T.tauC["high"])
    Fv = cat(scored_val_clean); best = None
    for kw in (4, 6, 8, 12):
        for zw in (2.0, 2.5, 3.0):
            th = dict(thr, k_warn=kw, z_warn=zw); st, _ = run_twin(scored_val_clean, th)
            fa = twin.false_alarms_per_day(st > 0, Fv)
            if fa <= fa_budget and (best is None or (kw, zw) < best[:2]): best = (kw, zw, fa)
    return dict(thr, k_warn=best[0], z_warn=best[1]) if best else thr


# ---------------------------------------------------------------- episode metrics
def episode_metrics(F, alarm):
    e = twin.episode_table(F, alarm)
    # range-based recall with front-end bias (Tatbul et al., 2018): 0.5 existence + 0.5 weighted overlap
    rr = []
    for (rep, ep), g in F[F.episode >= 0].groupby(["rep", "episode"]):
        a = alarm[g.index.values].astype(float); L = len(a); w = (L - np.arange(L)) / L
        rr.append(0.5 * float(a.any()) + 0.5 * float((w * a).sum() / w.sum()))
    # precision over alarm events (runs of consecutive alarmed records)
    starts = np.flatnonzero(alarm & ~np.r_[False, alarm[:-1]])
    ends = np.flatnonzero(alarm & ~np.r_[alarm[1:], False])
    inep = (F.episode.values >= 0)
    true_ev = sum(inep[s:e + 1].any() for s, e in zip(starts, ends))
    return dict(recall=float(e.detected.mean()), range_recall=float(np.mean(rr)),
                precision=float(true_ev / max(len(starts), 1)), median_delay_h=float(e.delay_h.median()),
                recall_by_class=e.groupby("cls").detected.mean().round(3).to_dict(),
                delay_by_class=e.groupby("cls").delay_h.median().round(2).to_dict()), e


def match_threshold(scored_val_clean, which, grid, fa_target):
    """Most sensitive threshold whose clean-validation false alarms per day <= fa_target."""
    Fv = cat(scored_val_clean); ok = []
    for v in grid:
        fa = twin.false_alarms_per_day(single_alarm(scored_val_clean, which, v), Fv)
        if fa <= fa_target + 1e-9: ok.append(v)
    return min(ok) if ok else max(grid)


# ---------------------------------------------------------------- DeLong test
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T; return out


def delong(y, s1, s2):
    """Two-sided DeLong test for two correlated ROC AUCs (DeLong et al., 1988)."""
    y = np.asarray(y).astype(bool); pos, neg = y.sum(), (~y).sum()
    aucs, V10, V01 = [], [], []
    for s in (s1, s2):
        s = np.asarray(s, float); tx, ty = _midrank(s[y]), _midrank(s[~y]); tz = _midrank(np.r_[s[y], s[~y]])
        auc = (tz[:pos].sum() - pos * (pos + 1) / 2) / (pos * neg); aucs.append(auc)
        V10.append((tz[:pos] - tx) / neg); V01.append(1 - (tz[pos:] - ty) / pos)
    S10, S01 = np.cov(np.vstack(V10)), np.cov(np.vstack(V01))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / pos + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / neg
    if not var > 0:
        return dict(auc1=float(aucs[0]), auc2=float(aucs[1]), z=0.0, p=1.0)
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return dict(auc1=float(aucs[0]), auc2=float(aucs[1]), z=float(z), p=float(2 * stats.norm.sf(abs(z))))


# ---------------------------------------------------------------- explanation consistency
def expected_prefixes(cls, params=None):
    ELEC = {1: ["pv_I_r", "pv_P_r", "pvt_I_r", "pvt_P_r", "pv_I", "pvt_I", "pv_P", "pvt_P"],
            2: ["pv_V_r", "pvt_V_r", "hod_", "pv_P_r", "pvt_P_r", "pv_V", "pvt_V"],
            3: ["pv_V_r", "pvt_V_r", "pv_V", "pvt_V"],
            4: ["pv_V_r", "pvt_V_r", "pv_P_r", "pvt_P_r", "pv_V", "pvt_V"],
            5: ["pv_I_r", "pv_P_r", "pvt_I_r", "pvt_P_r", "pv_I", "pvt_I", "pv_P", "pvt_P", "pv_V", "pvt_V", "T4_res", "T2_res"],
            6: ["dT", "T2_minus_Ta", "Q_r", "T2_res", "T2_minus_T3", "T1_minus_T5", "T2", "T3", "T1"],
            7: ["dT", "dT_per_G", "T2_minus_T3", "Q_r", "T2_res", "T3"],
            8: ["T2_minus_T3", "dT_per_G", "dT", "Q_r", "T2_res", "T2", "T3"]}
    if cls != 9: return ELEC[cls]
    ch = (params or {}).get("channel", "")
    dep = {"T1": ["T1", "dT", "Q_r", "T1_minus_T5"], "T2": ["T2", "T2_res", "T2_minus", "pvt_"],
           "T3": ["T3", "dT", "Q_r", "T2_minus_T3"], "T4": ["T4", "pv_"], "T5": ["T5", "T1_minus_T5"],
           "G": ["G", "_r", "dT_per_G"]}
    return dep.get(ch, [ch])


def consistent(top_features, prefixes):
    return any(any(f == p or f.startswith(p) for p in prefixes) for f in top_features)


def macro_f1_daytime(F, pred):
    d = F.G.values >= C.DAY_G
    return float(f1_score(F.label.values[d], pred[d], average="macro"))
