"""Copy the offline evaluation results the dashboard shows into frontend/results.json.
Every number on the dashboard's Model Performance view comes from this file, which is built
only from artifacts/*.json (written by the training and evaluation scripts)."""
import json
from pathlib import Path
import numpy as np

A = Path(__file__).resolve().parents[1] / "artifacts"
OUT = Path(__file__).resolve().parents[1] / "frontend" / "results.json"
ld = lambda n: json.load(open(A / f"{n}.json"))
ma, seq, tw, shp = ld("model_a_results"), ld("seq_models_results"), ld("twin_results"), ld("shap_bc_results")
ms = lambda xs: dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, n=len(xs))

S = ma["seeds"]
classes = list(S[0]["recall"])
res = dict(
    source="artifacts/model_a_results.json, seq_models_results.json, twin_results.json, shap_bc_results.json",
    model_a=dict(macro_f1=ms([s["macro_f1"] for s in S]), mcc=ms([s["mcc"] for s in S]),
                 pr_auc=ms([s["pr_auc_macro"] for s in S]),
                 recall={c: float(np.mean([s["recall"][c] for s in S])) for c in classes},
                 n_features=len(ma["features"]), threshold=ma["threshold"],
                 alternatives=dict(rf_weights=ma["rf_weights_val_macro_f1"], xgb_smote=ma["xgb_smote_val_macro_f1"],
                                   xgb_weights=ma["xgb_weights_val_macro_f1"]),
                 shap_consistent=tw["shap_A"]["consistent_share"], shap_correct_class=tw["shap_A"]["correct_class_share"]),
    model_b=dict(r2={t: ms([s["r2"][t] for s in seq["B_test_seeds"]]) for t in seq["B_test_seeds"][0]["r2"]},
                 rmse={t: ms([s["rmse"][t] for s in seq["B_test_seeds"]]) for t in seq["B_test_seeds"][0]["rmse"]},
                 persistence_r2=seq["B_naive_persistence_r2"], params=seq["B_tuning"]["params"],
                 shap_consistent=shp["B"]["consistent_share"]),
    model_c=dict(params=seq["C_tuning"]["params"], thresholds=seq["C_thresholds"],
                 auc=tw["delong_B_vs_C"]["auc2"], shap_consistent=shp["C"]["consistent_share"]),
    model_b_auc=tw["delong_B_vs_C"]["auc1"], delong_p=tw["delong_B_vs_C"]["p"],
    twin=dict(single=tw["single_setting"], matched=tw["matched_false_alarm"], curves=tw["curves"],
              recall_at_fa=tw["recall_at_false_alarm_rate"], thresholds=tw["thresholds"],
              seeds=dict(status_agreement=tw["seeds"]["status_agreement_mean"],
                         recall=ms([s["recall"] for s in tw["seeds"]["per_seed"]])),
              noise=tw["noise_sensitivity"]),
    degradation=tw["degradation"],
    test_episodes=179,
)
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT, "| Model A macro-F1", round(res["model_a"]["macro_f1"]["mean"], 3),
      "| twin recall", round(tw["single_setting"]["twin"]["recall"], 3))
