# PVT Digital Twin (KNUST)

Data-driven digital twin for performance monitoring and early fault and degradation
detection of a photovoltaic-thermal (PVT) collector and a reference PV module at KNUST,
Kumasi. The methods follow Chapter 3 of the MPhil thesis of Brakohiapa Amoako Kofi.

## Layout

| Folder | Contents |
|---|---|
| `pvt_twin/` | Python package: data split, physics reference, fault injection, features, models, decision layer |
| `scripts/` | Training and tuning entry points |
| `tests/` | Physics, leakage and fault-signature tests (`pytest`) |
| `data/raw/` | Original Griffin dataset and the updated dataset with simulated/derived columns |
| `artifacts/` | Trained models, scalers, thresholds and results |
| `backend/`, `frontend/`, `edge/` | API service, web dashboard, Raspberry Pi acquisition (to follow) |

## Honest limits

The electrical channels of the 2019 data are simulated with a single-diode model, and all
fault labels are synthetic (Chapter 3, Sections 3.4 and 3.6). Accuracy on electrical targets
is therefore accuracy against the physics model, not against measurements, until the
monitoring rig supplies measured electrical and flow data.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q
python scripts/tune_model_a.py 40 12
python scripts/train_seq.py 20 20
```

## Current results (offline, synthetic faults, 10 test replicates)

See `artifacts/model_a_results.json`, `artifacts/seq_models_results.json` and
`artifacts/twin_results.json`. Produced by:

```bash
python scripts/tune_model_a.py 40 12   # Model A tuning (XGBoost run used; RF/SMOTE compared)
python scripts/train_seq.py 20 20      # Models B and C
python scripts/train_repeats.py seeds   # training seeds 1-4 (fixed tuned settings)
python scripts/train_repeats.py noise   # 1 % and 5 % noise variants
python scripts/evaluate_twin.py         # replay, matched false-alarm test, curves, DeLong,
                                        # CUSUM sensitivity, seed and noise checks, SHAP consistency
python scripts/explain_eval.py          # Model B and C explanations (gradient SHAP): consistency, stability
```

Main outputs: `artifacts/twin_results.json`, `artifacts/shap_bc_results.json` and `artifacts/fig_detection_fa.png`.
