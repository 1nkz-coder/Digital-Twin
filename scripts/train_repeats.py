"""Seed repeats (seeds 1-4, fixed tuned hyperparameters) and noise-sensitivity models (1% and 5%).
Usage: python scripts/train_repeats.py seeds|noise"""
import sys, json, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvt_twin import config as C, streams, train

what = sys.argv[1]
pA = json.load(open(C.ARTIFACTS / "model_a_tuning.json"))["xgb_weights"]["params"]
sq = json.load(open(C.ARTIFACTS / "seq_models_results.json"))
pB, pC = sq["B_tuning"]["params"], sq["C_tuning"]["params"]
if what == "seeds":
    for s in C.SEEDS_TRAIN[1:]:
        train.fit_A(C.PROCESSED, C.ARTIFACTS, pA, s, f"_s{s}"); train.fit_B(C.PROCESSED, C.ARTIFACTS, pB, s, f"_s{s}")
        train.fit_C(C.PROCESSED, C.ARTIFACTS, pC, s, f"_s{s}"); print("seed", s, "done", flush=True)
else:
    for pct in (1, 5):
        proc = C.PROCESSED / f"noise_{pct}"; art = C.ARTIFACTS / f"noise_{pct}"; art.mkdir(parents=True, exist_ok=True)
        streams.build_all(streams.noise_level(pct), proc)
        train.fit_A(proc, art, pA, 0); train.fit_B(proc, art, pB, 0); train.fit_C(proc, art, pC, 0)
        print("noise", pct, "done", flush=True)
