"""Batch scoring CLI.

Example:
    python -m src.serving.predict_batch --input data/batch_input_sample.csv \
        --output reports/batch_predictions.csv
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import RAW_FEATURES   # also makes pickled preprocessor functions importable

log = logging.getLogger("predict_batch")
REQUIRED = ["Time", "Amount"]
MAX_AMOUNT = 1_000_000


def load_artifacts(art_dir: Path):
    with open(art_dir / "metadata.json") as f:
        meta = json.load(f)
    pre = joblib.load(art_dir / "preprocessor.joblib")
    model = joblib.load(art_dir / "model.joblib")
    return pre, model, meta


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce model inputs to float; non-numeric and +/-inf become NaN."""
    X = df.reindex(columns=RAW_FEATURES)            # missing V columns -> NaN (imputed later)
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    return X.replace([np.inf, -np.inf], np.nan)


def score_chunk(df, offset, pre, model, meta):
    n = len(df)
    ids = df["txn_id"].astype(str) if "txn_id" in df.columns else pd.Series(
        np.arange(offset, offset + n).astype(str), index=df.index)
    X = clean_numeric(df)

    # Same rules as the API: Time and Amount required, in range
    valid = (X["Time"].notna() & (X["Time"] >= 0) &
             X["Amount"].notna() & (X["Amount"] >= 0) & (X["Amount"] <= MAX_AMOUNT))

    out = pd.DataFrame({"txn_id": ids.values, "fraud_score": np.nan,
                        "is_fraud": pd.array([pd.NA] * n, dtype="boolean"),
                        "mode": "rejected", "model_version": meta["model_version"]})
    if valid.any():
        Xv = X[valid.values]
        try:                                           # Tier 1: model, vectorized
            scores = model.predict_proba(pre.transform(Xv))[:, 1]
            out.loc[valid.values, "fraud_score"] = scores
            out.loc[valid.values, "is_fraud"] = scores >= meta["threshold"]
            out.loc[valid.values, "mode"] = "model"
        except Exception:                              # Tier 2: Amount rule
            log.exception("Model scoring failed for a chunk; using heuristic fallback")
            flagged = Xv["Amount"].values > meta["heuristic_amount_cutoff"]
            out.loc[valid.values, "fraud_score"] = np.where(
                flagged, 1.0, meta["prior_fraud_rate"])
            out.loc[valid.values, "is_fraud"] = flagged
            out.loc[valid.values, "mode"] = "fallback_heuristic"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score a CSV of transactions in batch.")
    ap.add_argument("--input", required=True, help="CSV with Time, Amount, V1..V28 (txn_id optional)")
    ap.add_argument("--output", required=True, help="CSV to write predictions to")
    ap.add_argument("--artifacts", default="artifacts", help="artifact directory")
    ap.add_argument("--chunksize", type=int, default=100_000, help="rows per chunk")
    ap.add_argument("--summary", default=None, help="optional JSON file for run statistics")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    inp, outp = Path(args.input), Path(args.output)
    if not inp.exists():
        log.error("Input file not found: %s", inp)
        return 1

    t0 = time.perf_counter()
    try:
        pre, model, meta = load_artifacts(Path(args.artifacts))
    except Exception:
        log.exception("Could not load artifacts from %s", args.artifacts)
        return 1
    log.info("Artifacts loaded (model_version=%s). Scoring %s", meta["model_version"], inp)

    header = pd.read_csv(inp, nrows=0).columns
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        log.error("Input is missing required columns: %s", missing)
        return 1

    outp.parent.mkdir(parents=True, exist_ok=True)
    total, rejected, flagged, modes, first = 0, 0, 0, {}, True
    t_score = time.perf_counter()
    for i, chunk in enumerate(pd.read_csv(inp, chunksize=args.chunksize)):
        res = score_chunk(chunk, total, pre, model, meta)
        res.to_csv(outp, mode="w" if first else "a", header=first, index=False)
        first = False
        total += len(res)
        rejected += int((res["mode"] == "rejected").sum())
        flagged += int(res["is_fraud"].fillna(False).astype(bool).sum())
        for m, c in res["mode"].value_counts().items():
            modes[m] = modes.get(m, 0) + int(c)
        log.info("chunk %d: %d rows scored (running total %d)", i + 1, len(res), total)

    elapsed = time.perf_counter() - t0
    stats = {
        "input": str(inp), "output": str(outp), "model_version": meta["model_version"],
        "records": total, "rejected": rejected, "flagged_fraud": flagged, "modes": modes,
        "seconds_total": round(elapsed, 3),
        "seconds_scoring_loop": round(time.perf_counter() - t_score, 3),
        "records_per_sec_end_to_end": round(total / elapsed, 1) if elapsed else None,
    }
    log.info("Done: %s", json.dumps(stats))
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(stats, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())