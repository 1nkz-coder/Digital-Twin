"""Tune and train Models B and C on healthy data; save weights, scalers and results.
Usage: python scripts/train_seq.py N_TRIALS_B N_TRIALS_C"""
import sys, json, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, optuna
from pvt_twin import config as C, data, faults, features, physics, seq_models as S

torch.set_num_threads(1); optuna.logging.set_verbosity(optuna.logging.WARNING)
NB, NC = int(sys.argv[1]), int(sys.argv[2])
P, A = C.PROCESSED, C.ARTIFACTS
d = pd.read_csv(P / "modelling_frame.csv", parse_dates=["ts"]); d["date"] = pd.to_datetime(d["date"]).dt.date
meta = pickle.load(open(P / "meta.pkl", "rb")); tref = physics.ThermalReference(); tref.coef_ = meta["tref"]
sp = {k: d[d.split == k].reset_index(drop=True) for k in ("train", "val", "test")}
TRc = features.build_features(faults.clean_stream(sp["train"], 0), tref)
VAc = pd.read_pickle(P / "val_clean.pkl"); TEc = pd.read_pickle(P / "test_clean.pkl")
BI, BT, FC = features.B_INPUTS, features.B_TARGETS, features.FEATURES_C
r2 = lambda y, p: 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
out = {}

# ---------------- Model B ----------------
def bdata(F, L):
    X, idx = S.windows(F, BI, L); return X, F[BT].values.astype(np.float32)[idx], idx

def fitB(prm, seed=0, data_=None):
    L = prm["window"]; Xtr, Ytr, _ = data_["tr"][L]; Xva, Yva, _ = data_["va"][L]
    sx, sy = S.Scaler().fit(Xtr), S.Scaler().fit(Ytr)
    net = S.PerfNet(len(BI), len(BT), prm["units"], prm["layers"], prm["dropout"], prm["bidir"])
    net, best, ep = S.train(net, sx.t(Xtr), sy.t(Ytr), sx.t(Xva), sy.t(Yva), prm["lr"], prm["batch"], 200, 10, seed)
    return net, sx, sy, best, ep

cache = {"tr": {}, "va": {}}
for L in (8, 16, 24, 32):
    cache["tr"][L] = bdata(TRc, L); cache["va"][L] = bdata(VAc, L)

def objB(t):
    prm = dict(window=t.suggest_categorical("window", [8, 16, 24, 32]), layers=t.suggest_int("layers", 1, 2),
               units=t.suggest_categorical("units", [32, 64, 128]), dropout=t.suggest_float("dropout", 0, 0.3),
               lr=t.suggest_float("lr", 1e-4, 1e-2, log=True), batch=t.suggest_categorical("batch", [64, 128, 256]),
               bidir=t.suggest_categorical("bidir", [False, True]))
    return fitB(prm, 0, cache)[3]

t0 = time.time(); stB = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)); stB.optimize(objB, n_trials=NB)
pB = stB.best_params; out["B_tuning"] = dict(best_val_mse=stB.best_value, params=pB, trials=NB, minutes=(time.time() - t0) / 60)
print("B tuned", out["B_tuning"], flush=True)
L = pB["window"]; Xte, Yte, ite = bdata(TEc, L); day = TEc.G.values[ite] >= C.DAY_G
seedsB = []
for s in C.SEEDS_TRAIN:
    net, sx, sy, best, ep = fitB(pB, s, cache)
    pr = sy.inv(S.predict(net, sx.t(Xte)))
    seedsB.append(dict(seed=s, r2=dict(zip(BT, map(float, r2(Yte[day], pr[day])))),
                       rmse=dict(zip(BT, map(float, np.sqrt(((Yte[day] - pr[day]) ** 2).mean(0))))), epochs=ep))
    if s == 0:
        torch.save(net.state_dict(), A / "model_b.pt"); pickle.dump(dict(sx=sx, sy=sy, params=pB), open(A / "model_b_scalers.pkl", "wb"))
        # residual spread on clean validation, by irradiance bin, for the standardised residual z_B
        Xva, Yva, iva = cache["va"][L]; rv = Yva - sy.inv(S.predict(net, sx.t(Xva)))
        gb = np.digitize(VAc.G.values[iva], [50, 200, 400, 600, 800])
        sd = {int(b): rv[gb == b].std(0).tolist() for b in np.unique(gb)}
        json.dump(dict(bins=[50, 200, 400, 600, 800], sd=sd), open(A / "model_b_residual_sd.json", "w"))
out["B_test_seeds"] = seedsB
# naive baseline: persistence of the previous record
naive = r2(Yte[day][1:], Yte[day][:-1]); out["B_naive_persistence_r2"] = dict(zip(BT, map(float, naive)))
print("B test", seedsB[0], flush=True)

# ---------------- Model C ----------------
def cdata(F, L):
    X, idx = S.windows(F, FC, L); keep = F.G.values[idx] >= C.DAY_G; return X[keep], idx[keep]

cacheC = {L: (cdata(TRc, L), cdata(VAc, L)) for L in (8, 16, 24, 32)}

def fitC(prm, seed=0):
    (Xtr, _), (Xva, _) = cacheC[prm["window"]]; sx = S.Scaler().fit(Xtr)
    net = S.AE(len(FC), prm["units"], prm["latent"], prm["dropout"])
    net, best, ep = S.train(net, sx.t(Xtr), sx.t(Xtr), sx.t(Xva), sx.t(Xva), prm["lr"], 128, 200, 10, seed)
    return net, sx, best, ep

def objC(t):
    prm = dict(window=t.suggest_categorical("window", [8, 16, 24, 32]), units=t.suggest_categorical("units", [32, 64, 128]),
               latent=t.suggest_categorical("latent", [8, 16, 32]), dropout=t.suggest_float("dropout", 0, 0.3),
               lr=t.suggest_float("lr", 1e-4, 1e-2, log=True))
    return fitC(prm)[2]

t0 = time.time(); stC = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)); stC.optimize(objC, n_trials=NC)
pC = stC.best_params; out["C_tuning"] = dict(best_val_mse=stC.best_value, params=pC, trials=NC, minutes=(time.time() - t0) / 60)
print("C tuned", out["C_tuning"], flush=True)
net, sx, best, ep = fitC(pC, 0)
torch.save(net.state_dict(), A / "model_c.pt")
(Xva, _) = cacheC[pC["window"]][1]
err = ((S.predict(net, sx.t(Xva)) - sx.t(Xva)) ** 2).mean((1, 2))
thr = dict(tauC_low=float(np.percentile(err, 95)), tauC_high=float(np.percentile(err, 99)))
pickle.dump(dict(sx=sx, params=pC, **thr), open(A / "model_c_meta.pkl", "wb"))
out["C_thresholds"] = thr
json.dump(out, open(A / "seq_models_results.json", "w"), indent=1, default=float)
print("done", flush=True)
