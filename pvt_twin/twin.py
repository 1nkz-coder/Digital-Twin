"""Digital Twin decision layer and evaluation (Chapter 3, Section 3.8)."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from . import config as C

NORMAL, WARNING, FAULT = 0, 1, 2


def run_length(mask, groups):
    """Number of consecutive True records ending at each record, reset at group changes."""
    out = np.zeros(len(mask), int); c = 0; prev = None
    for i, (m, g) in enumerate(zip(mask, groups)):
        c = (c + 1 if (m and g == prev) else (1 if m else 0)); prev = g; out[i] = c
    return out


def fuse(pA, zB, sC, thr, groups):
    """pA: class probabilities [N, 10]; zB: max |standardised residual| [N]; sC: anomaly score [N].
    thr: dict with tauC_low, tauC_high, pA_fault, pA_warn, z_warn, z_fault, k_fault, k_unclass, k_warn.
    Returns status [N] (0/1/2) and reported class [N] (0 = none, -1 = unrecognised)."""
    top = pA[:, 1:].argmax(1) + 1; ptop = pA[:, 1:].max(1)
    corro = (sC >= thr["tauC_high"]) | (zB >= thr["z_fault"])
    f_cls = run_length((ptop >= thr["pA_fault"]) & corro, groups) >= thr["k_fault"]
    f_unc = run_length((sC >= thr["tauC_high"]) & (zB >= thr["z_fault"]) & (ptop < thr["pA_warn"]), groups) >= thr["k_unclass"]
    warn_raw = (sC >= thr["tauC_low"]) | (zB >= thr["z_warn"]) | ((ptop >= thr["pA_warn"]) & (ptop < thr["pA_fault"])) \
        | (ptop >= thr["pA_fault"]) | (sC >= thr["tauC_high"]) | (zB >= thr["z_fault"])
    w = run_length(warn_raw, groups) >= thr["k_warn"]
    status = np.where(f_cls | f_unc, FAULT, np.where(w, WARNING, NORMAL))
    # diagnosis shown with any active alert: Model A's class when it is confident, else "unrecognised" (-1)
    cls = np.where(status > NORMAL, np.where(ptop >= thr["pA_fault"], top, -1), 0)
    return status, cls


def single_alarms(pA, zB, sC, thr, groups, k=2):
    ptop = pA[:, 1:].max(1)
    return {"A": run_length(ptop >= thr["pA_fault"], groups) >= k,
            "B": run_length(zB >= thr["z_fault"], groups) >= k,
            "C": run_length(sC >= thr["tauC_high"], groups) >= k}


def episode_table(F, alarm, step_h=0.25):
    """Per injected episode: detected (any alarm while labelled) and delay in hours from the
    first labelled record to the first alarm."""
    rows = []
    for (rep, ep), g in F[F.episode >= 0].groupby(["rep", "episode"]):
        a = alarm[g.index.values]
        hit = a.any(); first = g.ts.iloc[0]
        delay = (g.ts.iloc[int(np.argmax(a))] - first).total_seconds() / 3600 if hit else np.nan
        rows.append(dict(rep=rep, episode=ep, cls=int(g.label.max()), detected=bool(hit), delay_h=delay))
    return pd.DataFrame(rows)


def false_alarms_per_day(alarm, F):
    days = F.ts.dt.date.nunique()
    starts = alarm & ~np.r_[False, alarm[:-1]]
    return starts.sum() / days


def flicker_per_day(status, F):
    return (np.diff(status) != 0).sum() / F.ts.dt.date.nunique()


def mcnemar(a, b):
    """Exact McNemar test on paired booleans (a better than b if n10 > n01)."""
    n10 = int((a & ~b).sum()); n01 = int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
    return n10, n01, p


def holm(pvals):
    p = np.asarray(pvals); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cusum_lower(x, mu, k, h):
    s = 0.0; out = []
    for v in x:
        s = max(0.0, s + (mu - v) - k); out.append(s)
    out = np.array(out)
    return out, (np.argmax(out > h) if (out > h).any() else -1)
