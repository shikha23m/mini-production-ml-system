import json
import logging

import joblib
import matplotlib
matplotlib.use("Agg")                      # no display needed in Codespaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    confusion_matrix, f1_score, precision_score, recall_score,
)

from src.data_pipeline import RAW_FEATURES, TARGET, load_data, temporal_split
from src.train import (
    PRECISION_FLOOR, FP_COST, recall_at_precision, expected_cost, pick_cost_threshold,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("evaluate")
ART, FIG = "artifacts", "reports/figures"


def operating_metrics(y, scores, pred, amount):
    """Threshold-dependent metrics at a fixed decision."""
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_fraud": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "flagged": int(pred.sum()),
        "expected_cost": expected_cost(y, pred, amount),
    }


def main():
    df = load_data()
    train, val, test = temporal_split(df)
    meta = json.load(open(f"{ART}/metadata.json"))
    preproc = joblib.load(f"{ART}/preprocessor.joblib")
    model = joblib.load(f"{ART}/model.joblib")
    base = joblib.load(f"{ART}/baselines.joblib")

    # Transform only (preprocessor was fitted on train in train.py)
    X_va, y_va, amt_va = preproc.transform(val[RAW_FEATURES]), val[TARGET].values, val["Amount"].values
    X_te, y_te, amt_te = preproc.transform(test[RAW_FEATURES]), test[TARGET].values, test["Amount"].values

    # Scores per model
    scores_te = {
        "dummy_prior": base["dummy"].predict_proba(X_te)[:, 1],
        "heuristic_amount_p95": test["Amount"].values,
        "logistic_regression": base["logreg"].predict_proba(X_te)[:, 1],
        "lightgbm": model.predict_proba(X_te)[:, 1],
    }
    # Decisions: thresholds chosen on VALIDATION only
    lr_thr, _ = pick_cost_threshold(
        y_va, base["logreg"].predict_proba(X_va)[:, 1], amt_va)
    thr = {"logistic_regression": lr_thr, "lightgbm": meta["threshold"]}
    pred_te = {
        "dummy_prior": np.zeros_like(y_te),                       # never flags
        "heuristic_amount_p95": (test["Amount"].values > base["amount_cutoff"]).astype(int),
        "logistic_regression": (scores_te["logistic_regression"] >= lr_thr).astype(int),
        "lightgbm": (scores_te["lightgbm"] >= meta["threshold"]).astype(int),
    }

    rows = {}
    for name, s in scores_te.items():
        row = {
            "pr_auc": float(average_precision_score(y_te, s)),
            "roc_auc": float(roc_auc_score(y_te, s)),
            "recall_at_p80_curve": recall_at_precision(y_te, s, PRECISION_FLOOR),
        }
        row.update(operating_metrics(y_te, s, pred_te[name], amt_te))
        rows[name] = row

    # Extra: LightGBM at the precision>=0.80 threshold (also chosen on validation)
    p80_pred = (scores_te["lightgbm"] >= meta["threshold_precision80"]).astype(int)
    rows["lightgbm_p80_threshold"] = {
        "pr_auc": rows["lightgbm"]["pr_auc"], "roc_auc": rows["lightgbm"]["roc_auc"],
        "recall_at_p80_curve": rows["lightgbm"]["recall_at_p80_curve"],
        **operating_metrics(y_te, scores_te["lightgbm"], p80_pred, amt_te),
    }

    table = pd.DataFrame(rows).T
    table["no_model_cost"] = float(amt_te[y_te == 1].sum())   # every fraud missed
    table.round(4).to_csv("reports/test_metrics.csv")
    json.dump(rows, open("reports/test_metrics.json", "w"), indent=2)
    print(f"\nTest set: {len(y_te)} rows, {int(y_te.sum())} frauds")
    print(table.round(4).to_string())

    # ---- Figures ----
    # 1) PR curves
    plt.figure(figsize=(7, 5))
    for name in ["logistic_regression", "lightgbm", "heuristic_amount_p95", "dummy_prior"]:
        p, r, _ = precision_recall_curve(y_te, scores_te[name])
        plt.plot(r, p, label=f"{name} (AP={rows[name]['pr_auc']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (test)")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{FIG}/pr_curve.png", dpi=150); plt.close()

    # 2) Confusion matrix (LightGBM at chosen threshold)
    cm = confusion_matrix(y_te, pred_te["lightgbm"])
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, f"{v}", ha="center", va="center",
                 color="white" if v > cm.max() / 2 else "black", fontsize=12)
    plt.xticks([0, 1], ["Not fraud", "Fraud"]); plt.yticks([0, 1], ["Not fraud", "Fraud"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"LightGBM @ threshold {meta['threshold']:.3f}")
    plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix.png", dpi=150); plt.close()

    # 3) Feature importance (gain), top 15
    gain = model.booster_.feature_importance(importance_type="gain")
    imp = pd.Series(gain, index=meta["processed_feature_names"]).sort_values().tail(15)
    plt.figure(figsize=(6, 5)); imp.plot.barh()
    plt.xlabel("Total gain"); plt.title("LightGBM top-15 features")
    plt.tight_layout(); plt.savefig(f"{FIG}/feature_importance.png", dpi=150); plt.close()

    # 4) Score distribution
    plt.figure(figsize=(7, 4))
    s = scores_te["lightgbm"]
    plt.hist(s[y_te == 0], bins=50, alpha=.6, label="not fraud", log=True)
    plt.hist(s[y_te == 1], bins=50, alpha=.6, label="fraud", log=True)
    plt.axvline(meta["threshold"], color="k", ls="--", label="threshold")
    plt.xlabel("Model score"); plt.ylabel("Count (log)"); plt.legend()
    plt.title("Score distribution (test)")
    plt.tight_layout(); plt.savefig(f"{FIG}/score_distribution.png", dpi=150); plt.close()

    log.info("Saved reports/test_metrics.csv|json and figures in %s/", FIG)

    # Bootstrap 95% CI for PR-AUC (uncertainty from only 52 frauds)
    rng = np.random.default_rng(42)
    boot = {"logistic_regression": [], "lightgbm": []}
    n = len(y_te)
    for _ in range(300):
        idx = rng.integers(0, n, n)
        if y_te[idx].sum() == 0:
            continue
        for k in boot:
            boot[k].append(average_precision_score(y_te[idx], scores_te[k][idx]))
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, v in boot.items()}
    json.dump(ci, open("reports/pr_auc_ci.json", "w"), indent=2)
    print("PR-AUC 95% bootstrap CI:", ci)

    # Cost sensitivity for the false-alarm cost
    sens = []
    for fp_cost in (1, 5, 20):
        for name in ("logistic_regression", "lightgbm"):
            sens.append({"fp_cost": fp_cost, "model": name,
                         "cost": expected_cost(y_te, pred_te[name], amt_te, fp_cost)})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv("reports/cost_sensitivity.csv", index=False)
    print(sens_df.pivot(index="fp_cost", columns="model", values="cost").round(0))

if __name__ == "__main__":
    main()

