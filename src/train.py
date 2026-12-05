import json
import logging
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import ParameterSampler

from src.data_pipeline import (
    RAW_FEATURES, V_COLS, TARGET,
    load_data, temporal_split, build_preprocessor, hour_of_day,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

SEED = 42
FP_COST = 5.0            # assumed cost of one false alarm (review / customer friction)
PRECISION_FLOOR = 0.80   # for the "recall at precision" operating point
N_SEARCH = 15            # number of random-search configurations
ART = "artifacts"
FEATURE_NAMES = ["Amount", "hour"] + V_COLS   # order produced by the ColumnTransformer


# ---------- helpers ----------
def recall_at_precision(y, scores, min_precision):
    prec, rec, _ = precision_recall_curve(y, scores)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def expected_cost(y, pred, amount, fp_cost=FP_COST):
    """FN cost = amount of each missed fraud. FP cost = fixed review cost."""
    fn = (y == 1) & (pred == 0)
    fp = (y == 0) & (pred == 1)
    return float(amount[fn].sum() + fp_cost * fp.sum())


def pick_cost_threshold(y, scores, amount):
    grid = np.linspace(0.001, 0.999, 999)
    costs = [expected_cost(y, (scores >= t).astype(int), amount) for t in grid]
    return float(grid[int(np.argmin(costs))]), float(min(costs))


def pick_precision_threshold(y, scores, min_precision):
    """Lowest threshold whose precision >= floor (i.e. highest recall)."""
    prec, rec, thr = precision_recall_curve(y, scores)
    ok = np.where(prec[:-1] >= min_precision)[0]
    return float(thr[ok].min()) if len(ok) else 0.5


def build_reference_stats(train_df):
    """Decile bins + proportions per feature on TRAIN data, used later for PSI."""
    feats = {"Amount": train_df["Amount"].values,
             "hour": hour_of_day(train_df["Time"].values)}
    for c in V_COLS:
        feats[c] = train_df[c].values
    stats = {}
    for name, x in feats.items():
        inner = np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9)))
        counts = np.bincount(np.digitize(x, inner), minlength=len(inner) + 1)
        stats[name] = {"inner_edges": inner.tolist(),
                       "proportions": (counts / counts.sum()).tolist()}
    return stats


# ---------- main ----------
def main():
    np.random.seed(SEED)
    df = load_data()
    train, val, test = temporal_split(df)       # test is NOT used in this script
    del test

    X_tr_raw, y_tr = train[RAW_FEATURES], train[TARGET].values
    X_va_raw, y_va = val[RAW_FEATURES], val[TARGET].values
    amount_va = val["Amount"].values

    # 1) Preprocessor: FIT ON TRAIN ONLY, transform validation
    preproc = build_preprocessor()
    X_tr = preproc.fit_transform(X_tr_raw)
    X_va = preproc.transform(X_va_raw)
    log.info("Preprocessed shapes: train %s, val %s", X_tr.shape, X_va.shape)

    results = {}

    # 2) Baselines
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    results["dummy_prior"] = {
        "val_pr_auc": float(average_precision_score(y_va, dummy.predict_proba(X_va)[:, 1]))}

    amount_cut = float(np.quantile(train["Amount"].values, 0.95))   # heuristic rule
    heur_scores = X_va_raw["Amount"].values
    results["heuristic_amount_p95"] = {
        "val_pr_auc": float(average_precision_score(y_va, heur_scores)),
        "amount_cutoff": amount_cut}

    logreg = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    logreg.fit(X_tr, y_tr)
    lr_scores = logreg.predict_proba(X_va)[:, 1]
    results["logistic_regression"] = {
        "val_pr_auc": float(average_precision_score(y_va, lr_scores)),
        "val_recall_at_p80": recall_at_precision(y_va, lr_scores, PRECISION_FLOOR)}
    joblib.dump({"dummy": dummy, "logreg": logreg, "amount_cutoff": amount_cut},
                f"{ART}/baselines.joblib")

    # 3) LightGBM: class-weighted loss + small random search on validation PR-AUC
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    log.info("scale_pos_weight = %.1f", spw)
    space = {
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.02, 0.05, 0.1],
        "min_child_samples": [10, 20, 50, 100],
        "reg_lambda": [0, 1, 5, 10],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "subsample": [0.7, 0.8, 1.0],
    }
    best_model, best_ap, best_params, search_rows = None, -1.0, None, []
    for i, params in enumerate(ParameterSampler(space, n_iter=N_SEARCH, random_state=SEED)):
        m = lgb.LGBMClassifier(
            n_estimators=1000, scale_pos_weight=spw, subsample_freq=1,
            metric="average_precision", random_state=SEED, n_jobs=-1, verbose=-1, **params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        ap = float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))
        search_rows.append({**params, "best_iteration": m.best_iteration_, "val_pr_auc": ap})
        log.info("config %2d/%d  val PR-AUC=%.4f  %s", i + 1, N_SEARCH, ap, params)
        if ap > best_ap:
            best_model, best_ap, best_params = m, ap, params
    pd.DataFrame(search_rows).sort_values("val_pr_auc", ascending=False)\
        .to_csv("reports/tuning_results.csv", index=False)

    # 4) Threshold selection on VALIDATION only
    va_scores = best_model.predict_proba(X_va)[:, 1]
    thr_cost, min_cost = pick_cost_threshold(y_va, va_scores, amount_va)
    thr_p80 = pick_precision_threshold(y_va, va_scores, PRECISION_FLOOR)
    pred_va = (va_scores >= thr_cost).astype(int)
    results["lightgbm"] = {
        "val_pr_auc": best_ap,
        "val_recall_at_p80": recall_at_precision(y_va, va_scores, PRECISION_FLOOR),
        "threshold_cost_min": thr_cost,
        "threshold_precision80": thr_p80,
        "val_expected_cost": min_cost,
        "val_flagged": int(pred_va.sum()),
        "best_params": best_params,
        "best_iteration": int(best_model.best_iteration_)}
    log.info("LightGBM val PR-AUC=%.4f | cost-min threshold=%.3f | p80 threshold=%.3f",
             best_ap, thr_cost, thr_p80)

    # 5) Serialize artifacts
    joblib.dump(preproc, f"{ART}/preprocessor.joblib")
    joblib.dump(best_model, f"{ART}/model.joblib")
    metadata = {
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold": thr_cost,
        "threshold_precision80": thr_p80,
        "fp_cost_assumption": FP_COST,
        "feature_order": RAW_FEATURES,
        "processed_feature_names": FEATURE_NAMES,
        "heuristic_amount_cutoff": amount_cut,
        "prior_fraud_rate": float(y_tr.mean()),
        "scale_pos_weight": spw,
        "split_sizes": {"train": len(train), "val": len(val)},
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    with open(f"{ART}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    with open(f"{ART}/reference_stats.json", "w") as f:
        json.dump(build_reference_stats(train), f)
    np.save(f"{ART}/reference_val_scores.npy", va_scores)   # for score-drift PSI later
    with open("reports/val_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Validation summary ===")
    print(pd.DataFrame(results).T[["val_pr_auc"]].round(4).to_string())
    log.info("Artifacts saved to %s/", ART)


if __name__ == "__main__":
    main()