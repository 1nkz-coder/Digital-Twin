"""Model A: supervised fault classifier (Chapter 3, Section 3.7.1)."""
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from . import config as C

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _fit(kind, params, X, y, balance, seed):
    if balance == "smote":
        X, y = SMOTE(k_neighbors=5, random_state=seed).fit_resample(X, y); sw = None
    else:
        sw = compute_sample_weight("balanced", y)
    if kind == "xgb":
        m = XGBClassifier(objective="multi:softprob", tree_method="hist", n_jobs=1, random_state=seed,
                          eval_metric="mlogloss", **params)
        m.fit(X, y, sample_weight=sw)
    else:
        m = RandomForestClassifier(n_jobs=1, random_state=seed, **params)
        m.fit(X, y, sample_weight=sw)
    return m


def space(kind, t):
    if kind == "xgb":
        return dict(n_estimators=t.suggest_int("n_estimators", 200, 800, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    max_depth=t.suggest_int("max_depth", 3, 10),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 10))
    return dict(n_estimators=t.suggest_int("n_estimators", 200, 600, step=100),
                max_depth=t.suggest_categorical("max_depth", [5, 10, 15, 20, 30, None]),
                min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 20),
                max_features=t.suggest_categorical("max_features", ["sqrt", 0.3, 0.5, 0.8]))


def tune(kind, balance, Xtr, ytr, Xva, yva, n_trials, seed=0):
    def obj(t):
        m = _fit(kind, space(kind, t), Xtr, ytr, balance, seed)
        return f1_score(yva, m.predict(Xva), average="macro")
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=n_trials)
    return st


def predict_with_threshold(m, X, thr=0.70):
    """Fault only if the top fault class probability >= thr; otherwise Normal (class 0)."""
    p = m.predict_proba(X); top = p.argmax(1)
    out = np.where((top > 0) & (p.max(1) >= thr), top, 0)
    return out, p
