import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import RAW_FEATURES, V_COLS, load_data, temporal_split, hour_of_day

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("drift")

ART, REPORTS = Path("artifacts"), Path("reports")
EPS = 1e-4
PSI_WARN, PSI_CRIT = 0.10, 0.25          # standard PSI rule-of-thumb thresholds
KS_P, KS_D = 0.01, 0.10                  # flag only if p small AND effect size not tiny
RETRAIN_MIN_CRITICAL = 3                 # example rule: >=3 critical features


# ---------- metrics ----------
def proportions(x, inner_edges):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    counts = np.bincount(np.digitize(x, inner_edges), minlength=len(inner_edges) + 1)
    return counts / counts.sum()


def psi(expected, actual):
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(v):
    return "critical" if v >= PSI_CRIT else "warning" if v >= PSI_WARN else "stable"


def feature_dict(df):
    feats = {"Amount": df["Amount"].values, "hour": hour_of_day(df["Time"].values)}
    for c in V_COLS:
        feats[c] = df[c].values
    return feats


def feature_drift(ref_feats, cur_df, ref_stats):
    cur = feature_dict(cur_df)
    rows = []
    for name, ref_x in ref_feats.items():
        edges = np.array(ref_stats[name]["inner_edges"])
        p = psi(ref_stats[name]["proportions"], proportions(cur[name], edges))
        ks = ks_2samp(ref_x, cur[name])
        rows.append({
            "feature": name, "psi": p, "psi_status": psi_status(p),
            "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
            "ks_flag": bool(ks.pvalue < KS_P and ks.statistic > KS_D),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def score_drift(ref_scores, cur_scores):
    """PSI of model scores. Quantile edges from the reference scores (skewed, so extra tail cuts)."""
    q = [.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99]
    edges = np.unique(np.quantile(ref_scores, q))
    return psi(proportions(ref_scores, edges), proportions(cur_scores, edges))


def inject_drift(df, train_df):
    out = df.copy()
    out["Amount"] = out["Amount"] * 3.0                                   # spending shift
    out["V14"] = out["V14"] + 1.0 * train_df["V14"].std()                 # feature shift
    return out


# ---------- main ----------
def main():
    train, val, test = temporal_split(load_data())
    with open(ART / "reference_stats.json") as f:
        ref_stats = json.load(f)
    ref_scores = np.load(ART / "reference_val_scores.npy")
    pre = joblib.load(ART / "preprocessor.joblib")
    model = joblib.load(ART / "model.joblib")
    ref_feats = feature_dict(train)

    half = train.sample(frac=0.5, random_state=0)
    scenarios = {
        "control_train_half": half,
        "val_vs_train": val,
        "test_vs_train": test,
        "injected": inject_drift(half, train),
    }

    all_rows, summary = [], {}
    for name, cur_df in scenarios.items():
        fd = feature_drift(ref_feats, cur_df, ref_stats)
        fd.insert(0, "scenario", name)
        all_rows.append(fd)

        scores = model.predict_proba(pre.transform(cur_df[RAW_FEATURES]))[:, 1]
        s_psi = score_drift(ref_scores, scores)
        n_crit = int(((fd["psi_status"] == "critical") & (fd["feature"] != "hour")).sum())
        n_warn = int((fd["psi_status"] == "warning").sum())
        summary[name] = {
            "n_rows": len(cur_df), "n_critical": n_crit, "n_warning": n_warn,
            "n_ks_flagged": int(fd["ks_flag"].sum()),
            "score_psi": s_psi, "score_psi_status": psi_status(s_psi),
            "pct_flagged_by_model": float((scores >= json.load(open(ART / "metadata.json"))["threshold"]).mean() * 100),
            "retrain_recommended": bool(n_crit >= RETRAIN_MIN_CRITICAL or s_psi >= PSI_CRIT),
            "top_features": fd.head(5)[["feature", "psi", "psi_status"]].round(3).to_dict("records"),
        }
        print(f"\n=== {name} ({len(cur_df)} rows) ===")
        print(fd.head(8).round(4).to_string(index=False))
        print(f"critical={n_crit} warning={n_warn} | score PSI={s_psi:.3f} "
              f"({psi_status(s_psi)}) | retrain_recommended={summary[name]['retrain_recommended']}")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    pd.concat(all_rows).round(5).to_csv(REPORTS / "drift_report.csv", index=False)
    with open(REPORTS / "drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Figure: top-10 PSI for the injected scenario
    fd = all_rows[-1].head(10).iloc[::-1]
    plt.figure(figsize=(7, 4.5))
    plt.barh(fd["feature"], fd["psi"])
    plt.axvline(PSI_WARN, color="orange", ls="--", label=f"warning {PSI_WARN}")
    plt.axvline(PSI_CRIT, color="r", ls="--", label=f"critical {PSI_CRIT}")
    plt.xlabel("PSI vs. training reference"); plt.title("Injected drift: top-10 features by PSI")
    plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "drift_psi_injected.png", dpi=150); plt.close()
    log.info("Saved reports/drift_report.csv, drift_summary.json and drift_psi_injected.png")


if __name__ == "__main__":
    main()