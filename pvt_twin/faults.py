"""Synthetic fault and degradation injection (Chapter 3, Section 3.6, Table 3.9).

Faults act on the physical drivers (effective irradiance, series resistance, substring
loss, flow, plate–fluid conductance) and the electrical output is recomputed with the
single-diode model, so every signature follows from the physics. Sensor faults act on the
observed channel only. Measurement/model noise is added to all observed electrical values."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from . import config as C
from .physics import sdm, cell_temp

H = 4  # records per hour


@dataclass
class Episode:
    cls: int
    block: int
    start: int          # positional index into the split frame
    stop: int           # exclusive
    module: str         # 'pv' or 'pvt'
    params: dict = field(default_factory=dict)


# duration ranges in hours, by class
DUR = {1: (12, 36), 2: (24, 48), 3: (6, 24), 4: (6, 24), 5: (2, 8), 6: (2, 6),
       7: (6, 24), 8: (12, 36), 9: (4, 24)}


def _params(cls, rng):
    if cls == 1: return dict(level=rng.uniform(0.05, 0.15), ramp_per_day=0.003)
    if cls == 2: return dict(start_hour=float(rng.choice([rng.uniform(7, 9), rng.uniform(14, 16)])), length_h=rng.uniform(2, 3))
    if cls == 4: return dict(k=rng.uniform(2, 5))
    if cls == 7: return dict(f=rng.uniform(0.3, 0.7))
    if cls == 8: return dict(c=rng.uniform(0.2, 0.6))
    if cls == 9:
        kind = rng.choice(["bias", "drift", "stuck", "spikes", "gain"])
        ch = "G" if kind == "gain" else str(rng.choice(["T1", "T2", "T3", "T4", "T5"]))
        p = dict(kind=str(kind), channel=ch)
        if kind == "bias": p["delta"] = float(rng.uniform(1, 5) * rng.choice([-1, 1]))
        if kind == "drift": p["delta"] = float(rng.uniform(0.5, 5) * rng.choice([-1, 1]))
        if kind == "spikes": p["delta"] = float(rng.uniform(5, 15))
        if kind == "gain": p["gain"] = float(rng.uniform(0.85, 0.95))
        return p
    return {}


def sample_episodes(df, n_per_class, rng):
    """Place non-overlapping episodes inside the blocks of one split."""
    n = len(df); busy = np.zeros(n, bool); eps = []
    blocks = df.groupby("block").indices
    bids = np.array(list(blocks)); blen = np.array([len(blocks[b]) for b in bids], float)
    hour = df.ts.dt.hour.values; day = df.G.values >= C.DAY_G
    for cls in range(1, 10):
        made, tries = 0, 0
        while made < n_per_class and tries < 500:
            tries += 1
            b = rng.choice(bids, p=blen / blen.sum()); idx = blocks[b]
            cand = idx[(hour[idx] >= 7) & (hour[idx] <= 14)]
            if len(cand) == 0: continue
            s = int(rng.choice(cand)); dur = int(rng.uniform(*DUR[cls]) * H)
            e = int(min(s + dur, idx[-1] + 1))
            if busy[max(s - 8, 0):min(e + 8, n)].any() or day[s:e].sum() < 8: continue
            mod = "pvt" if cls in (6, 7, 8) else str(rng.choice(["pv", "pvt"]))
            eps.append(Episode(cls, int(b), s, e, mod, _params(cls, rng)))
            busy[s:e] = True; made += 1
    return eps


def _lag(n, tau_rec):
    t = np.arange(n)
    return 1 - np.exp(-t / tau_rec)


def inject(df, episodes, rng, noise=C.NOISE):
    """Return the observed frame (faulted + noise) and per-record labels."""
    d = df.copy().reset_index(drop=True); n = len(d)
    G_true = d.G.values.copy()
    T = {k: d[k].values.copy() for k in ("T1", "T2", "T3", "T4", "T5")}
    soil = {m: np.ones(n) for m in C.MODULES}; vfac = {m: np.ones(n) for m in C.MODULES}
    rsm = {m: np.ones(n) for m in C.MODULES}; opn = {m: np.zeros(n, bool) for m in C.MODULES}
    label = np.zeros(n, int); epi = np.full(n, -1)
    sensor_eps = []
    T0 = {k: v.copy() for k, v in T.items()}
    for k, ep in enumerate(episodes):
        sl = slice(ep.start, ep.stop); L = ep.stop - ep.start; m = ep.module
        label[sl] = ep.cls; epi[sl] = k
        if ep.cls == 1:
            days = np.arange(L) / (96.0)
            soil[m][sl] = 1 - np.clip(ep.params["level"] + ep.params["ramp_per_day"] * days, 0, 0.5)
        elif ep.cls == 2:
            hrs = d.ts.dt.hour.values[sl] + d.ts.dt.minute.values[sl] / 60
            win = (hrs >= ep.params["start_hour"]) & (hrs < ep.params["start_hour"] + ep.params["length_h"])
            v = vfac[m][sl]; v[win] = 2 / 3; vfac[m][sl] = v
            lab = label[sl]; lab[~win] = 0; label[sl] = lab          # fault only present in the window
            e_ = epi[sl]; e_[~win] = -1; epi[sl] = e_
        elif ep.cls == 3:
            vfac[m][sl] = 2 / 3
        elif ep.cls == 4:
            rsm[m][sl] = ep.params["k"]
        elif ep.cls == 5:
            opn[m][sl] = True
        elif ep.cls in (6, 7, 8):
            q0 = np.where(G_true[sl] > C.PUMP_G, C.M_DOT * C.CP * (T["T3"][sl] - T["T1"][sl]), 0.0).clip(0)
            lag = _lag(L, 2.0)                                  # ~30 min time constant
            if ep.cls == 6:
                qf = np.zeros(L); f = 1.0
            elif ep.cls == 7:
                f = ep.params["f"]; qf = q0 * (1 - 0.3 * (1 - f))
            else:
                f = 1.0; c = ep.params["c"] * np.clip(np.arange(L) / 48.0, 0, 1)   # 12 h ramp
                qf = q0 * (1 - c)
            dT2 = (q0 - qf) / C.UA_PVT
            T["T2"][sl] = T["T2"][sl] + dT2 * lag
            if ep.cls == 6:
                T["T3"][sl] = T["T3"][sl] + ((T["T2"][sl] - 2.0) - T["T3"][sl]).clip(0) * lag
                T["T1"][sl] = T["T1"][sl] + ((d.Ta.values[sl] + 1.0) - T["T1"][sl]) * _lag(L, 4.0)
            else:
                T["T3"][sl] = T["T1"][sl] + np.where(G_true[sl] > C.PUMP_G, qf / (f * C.M_DOT * C.CP), T["T3"][sl] - T["T1"][sl])
        elif ep.cls == 9:
            sensor_eps.append(ep)
    # electrical output from the (faulted) physical state
    for m, mm in C.MODULES.items():
        Tb = T[mm["temp_col"]]
        o = sdm(m, G_true * soil[m], cell_temp(G_true * soil[m], Tb), rsm[m])
        I, V, P = o["I"], o["V"] * vfac[m], o["P"] * vfac[m]
        # open circuit: no current, terminal at Voc, module warms by the energy no longer extracted
        oc = opn[m]
        if oc.any():
            I = np.where(oc, 0.0, I); V = np.where(oc, o["Voc"], V)
            dTm = np.where(oc, P / (25.0 * mm["area"]), 0.0)
            P = np.where(oc, 0.0, P); T[mm["temp_col"]] = T[mm["temp_col"]] + dTm
        on = G_true > 1.0
        d[f"{m}_I"] = I * (1 + rng.normal(0, noise["I"], n) * on)
        d[f"{m}_V"] = V * (1 + rng.normal(0, noise["V"], n) * on)
        d[f"{m}_P"] = P * (1 + rng.normal(0, noise["P"], n) * on)
    for k in T: d[k] = T[k]
    d["G"] = G_true
    # sensor faults on observed channels
    for ep in sensor_eps:
        sl = slice(ep.start, ep.stop); L = ep.stop - ep.start; p = ep.params; ch = p["channel"]
        x = d[ch].values.copy()
        if p["kind"] == "bias": x[sl] += p["delta"]
        elif p["kind"] == "drift": x[sl] += p["delta"] * np.arange(L) / max(L - 1, 1)
        elif p["kind"] == "stuck": x[sl] = x[ep.start]
        elif p["kind"] == "spikes":
            mask = rng.random(L) < 0.1; seg = x[sl]; seg[mask] += p["delta"]; x[sl] = seg
        elif p["kind"] == "gain": x[sl] *= p["gain"]
        d[ch] = x
    # effective labels: a record is labelled faulty only where the fault has a physical effect
    # (thermal faults: pump running and a measurable change; sensor faults: deviation >= 0.3 K or a gain error)
    eff = np.ones(n, bool)
    for ep in episodes:
        sl = slice(ep.start, ep.stop)
        if ep.cls in (6, 7, 8):
            chg = (np.abs(T["T2"][sl] - T0["T2"][sl]) > 0.2) | (np.abs((T["T3"][sl] - T["T1"][sl]) - (T0["T3"][sl] - T0["T1"][sl])) > 0.1)
            eff[sl] = chg
        elif ep.cls == 9:
            ch = ep.params["channel"]
            eff[sl] = True if ch == "G" else np.abs(d[ch].values[sl] - T0[ch][sl]) >= 0.3
    night = G_true < C.DAY_G
    d["label_true"] = np.where(night, 0, label)
    d["label"] = np.where(night | ~eff, 0, label)
    d["episode"] = np.where(night, -1, epi)          # episode membership (for timeliness) from the true onset
    return d


def make_stream(df_split, n_per_class, seed, noise=C.NOISE):
    rng = np.random.default_rng(seed)
    eps = sample_episodes(df_split.reset_index(drop=True), n_per_class, rng)
    return inject(df_split, eps, rng, noise), eps


def clean_stream(df_split, seed, noise=C.NOISE):
    rng = np.random.default_rng(10_000 + seed)
    return inject(df_split, [], rng, noise)
