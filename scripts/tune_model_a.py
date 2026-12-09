"""Tune Model A on the validation streams and save the study results."""
import sys, json, time, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from pvt_twin import config as C, features, model_a

N_XGB, N_OTHER = int(sys.argv[1]), int(sys.argv[2])
P = C.PROCESSED
TR = pd.read_pickle(P / 'train_streams.pkl'); VA = pd.read_pickle(P / 'val_streams.pkl')
FA = features.FEATURES_A
def XY(F): F = F[F.G >= C.DAY_G]; return F[FA].values.astype(np.float32), F.label.values
Xtr, ytr = XY(TR); Xva, yva = XY(VA)
res = {}
def run(kind, bal, n):
    t0 = time.time(); st = model_a.tune(kind, bal, Xtr, ytr, Xva, yva, n)
    res[f'{kind}_{bal}'] = dict(best=st.best_value, params=st.best_params, trials=n, minutes=(time.time() - t0) / 60)
    print(kind, bal, res[f'{kind}_{bal}'], flush=True)
    json.dump(res, open(C.ARTIFACTS / 'model_a_tuning.json', 'w'), indent=1, default=str)
run('xgb', 'weights', N_XGB)
run('rf', 'weights', N_OTHER)
run('xgb', 'smote', N_OTHER)
