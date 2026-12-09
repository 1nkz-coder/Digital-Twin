"""Build every labelled stream used for training and evaluation, at a given noise level."""
import pickle
from pathlib import Path
import pandas as pd
from . import config as C, data, faults, features, physics


def noise_level(pct):
    """Noise dict scaled so that current/power noise equals pct (%); voltage keeps the 1:4 ratio."""
    return dict(I=pct / 100, P=pct / 100, V=pct / 400)


def build_all(noise=C.NOISE, out=C.PROCESSED):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    p = C.PROCESSED / "modelling_frame.csv"
    d = pd.read_csv(p, parse_dates=["ts"]) if p.exists() else data.build()
    d["date"] = pd.to_datetime(d["date"]).dt.date
    sp = {k: d[d.split == k].reset_index(drop=True) for k in ("train", "val", "test")}
    tref = physics.ThermalReference().fit(faults.clean_stream(sp["train"], 0, noise))
    fb = lambda s: features.build_features(s, tref)
    TR = pd.concat([fb(faults.make_stream(sp["train"], 8, 100 + k, noise)[0]).assign(copy=k) for k in range(C.TRAIN_COPIES)], ignore_index=True)
    VA = pd.concat([fb(faults.make_stream(sp["val"], 2, 200 + k, noise)[0]).assign(rep=k) for k in range(3)], ignore_index=True)
    TE, eps = [], {}
    for r in C.SEEDS_FAULT:
        s, e = faults.make_stream(sp["test"], 2, 300 + r, noise); TE.append(fb(s).assign(rep=r)); eps[r] = e
    TE = pd.concat(TE, ignore_index=True)
    frames = dict(train_streams=TR, val_streams=VA, test_streams=TE,
                  train_clean=fb(faults.clean_stream(sp["train"], 0, noise)),
                  val_clean=fb(faults.clean_stream(sp["val"], 0, noise)),
                  test_clean=fb(faults.clean_stream(sp["test"], 1, noise)))
    for k, F in frames.items():
        F.to_pickle(out / f"{k}.pkl")
    pickle.dump({"tref": tref.coef_, "test_eps": eps, "noise": noise}, open(out / "meta.pkl", "wb"))
    return frames
