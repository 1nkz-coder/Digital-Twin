"""Fit Models A, B and C with fixed (already tuned) hyperparameters and save them with a
suffix, e.g. '_s3' for training seed 3. Used for seed repeats and noise sensitivity runs."""
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import config as C, features, model_a, seq_models as S

torch.set_num_threads(1)


def fit_A(proc, art, params, seed=0, suffix="", thr=0.5):
    TR = pd.read_pickle(Path(proc) / "train_streams.pkl"); TR = TR[TR.G >= C.DAY_G]
    m = model_a._fit("xgb", params, TR[features.FEATURES_A].values.astype(np.float32), TR.label.values, "weights", seed)
    m.save_model(str(Path(art) / f"model_a{suffix}.json"))
    json.dump(dict(features=features.FEATURES_A, params=params, threshold=thr, seed=seed),
              open(Path(art) / f"model_a{suffix}_meta.json", "w"), indent=1)
    return m


def fit_B(proc, art, prm, seed=0, suffix=""):
    TRc = pd.read_pickle(Path(proc) / "train_clean.pkl"); VAc = pd.read_pickle(Path(proc) / "val_clean.pkl")
    BI, BT, L = features.B_INPUTS, features.B_TARGETS, prm["window"]
    def bd(F):
        X, idx = S.windows(F, BI, L); return X, F[BT].values.astype(np.float32)[idx], idx
    Xtr, Ytr, _ = bd(TRc); Xva, Yva, iva = bd(VAc)
    sx, sy = S.Scaler().fit(Xtr), S.Scaler().fit(Ytr)
    net = S.PerfNet(len(BI), len(BT), prm["units"], prm["layers"], prm["dropout"], prm["bidir"])
    net, best, ep = S.train(net, sx.t(Xtr), sy.t(Ytr), sx.t(Xva), sy.t(Yva), prm["lr"], prm["batch"], 200, 10, seed)
    torch.save(net.state_dict(), Path(art) / f"model_b{suffix}.pt")
    pickle.dump(dict(sx=sx, sy=sy, params=prm), open(Path(art) / f"model_b{suffix}_scalers.pkl", "wb"))
    rv = Yva - sy.inv(S.predict(net, sx.t(Xva))); bins = [50, 200, 400, 600, 800]
    gb = np.digitize(VAc.G.values[iva], bins)
    json.dump(dict(bins=bins, sd={int(b): rv[gb == b].std(0).tolist() for b in np.unique(gb)}),
              open(Path(art) / f"model_b{suffix}_residual_sd.json", "w"))
    return net


def fit_C(proc, art, prm, seed=0, suffix=""):
    TRc = pd.read_pickle(Path(proc) / "train_clean.pkl"); VAc = pd.read_pickle(Path(proc) / "val_clean.pkl")
    FC, L = features.FEATURES_C, prm["window"]
    def cd(F):
        X, idx = S.windows(F, FC, L); return X[F.G.values[idx] >= C.DAY_G]
    Xtr, Xva = cd(TRc), cd(VAc); sx = S.Scaler().fit(Xtr)
    net = S.AE(len(FC), prm["units"], prm["latent"], prm["dropout"])
    net, best, ep = S.train(net, sx.t(Xtr), sx.t(Xtr), sx.t(Xva), sx.t(Xva), prm["lr"], 128, 200, 10, seed)
    torch.save(net.state_dict(), Path(art) / f"model_c{suffix}.pt")
    err = ((S.predict(net, sx.t(Xva)) - sx.t(Xva)) ** 2).mean((1, 2))
    pickle.dump(dict(sx=sx, params=prm, tauC_low=float(np.percentile(err, 95)), tauC_high=float(np.percentile(err, 99))),
                open(Path(art) / f"model_c{suffix}_meta.pkl", "wb"))
    return net
