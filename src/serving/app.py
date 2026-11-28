import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
# from fastapi import FastAPI

from src.data_pipeline import RAW_FEATURES   # also makes pickled preprocessor functions importable
from src.serving.schemas import PredictionResponse, Transaction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

ART = Path(__file__).resolve().parents[2] / "artifacts"
DEFAULTS = {"model_version": "unknown", "threshold": 0.5,
            "prior_fraud_rate": 0.0017, "heuristic_amount_cutoff": 365.0}
state = {"pre": None, "model": None, "meta": dict(DEFAULTS)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artifacts ONCE at startup. A load failure leaves the API alive in fallback mode."""
    try:
        state["meta"] = {**DEFAULTS, **json.load(open(ART / "metadata.json"))}
    except Exception:
        log.exception("Could not load metadata.json; using defaults")
    try:
        state["pre"] = joblib.load(ART / "preprocessor.joblib")
        state["model"] = joblib.load(ART / "model.joblib")
        state["model"].set_params(n_jobs=1)     # single-row inference: threads only add overhead
        log.info("Artifacts loaded, model_version=%s", state["meta"]["model_version"])
    except Exception:
        log.exception("Could not load model artifacts; serving fallback only")
    yield


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Return a clean 422 without echoing the raw input back (it can contain NaN/inf)."""
    errors = [
        {"loc": [str(p) for p in e.get("loc", [])],
         "msg": e.get("msg"),
         "type": e.get("type")}
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


# ---------- scoring tiers ----------
def score_model(txn) -> float:
    if os.getenv("FORCE_MODEL_FAILURE") == "1":          # demo/test switch
        raise RuntimeError("FORCE_MODEL_FAILURE is set")
    if state["model"] is None or state["pre"] is None:
        raise RuntimeError("model artifacts not loaded")
    row = txn.model_dump(exclude={"txn_id"})
    X = pd.DataFrame([row])[RAW_FEATURES].astype(float)  # None -> NaN, column order fixed
    p = float(state["model"].predict_proba(state["pre"].transform(X))[0, 1])
    if not math.isfinite(p):
        raise ValueError("non-finite model score")
    return p


def score_heuristic(txn):
    if os.getenv("FORCE_HEURISTIC_FAILURE") == "1":      # demo/test switch
        raise RuntimeError("FORCE_HEURISTIC_FAILURE is set")
    flagged = txn.Amount > state["meta"]["heuristic_amount_cutoff"]
    score = 1.0 if flagged else float(state["meta"]["prior_fraud_rate"])
    return score, flagged


# ---------- endpoints ----------
@app.get("/health")
def health():
    loaded = state["model"] is not None and state["pre"] is not None
    return {"status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "model_version": state["meta"]["model_version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    t0 = time.perf_counter()
    meta = state["meta"]
    threshold = None
    try:                                                  # Tier 1: LightGBM
        score = score_model(txn)
        is_fraud, mode, threshold = score >= meta["threshold"], "model", meta["threshold"]
    except Exception:
        log.exception("txn=%s model scoring failed, using heuristic fallback", txn.txn_id)
        try:                                              # Tier 2: Amount rule
            score, is_fraud = score_heuristic(txn)
            mode = "fallback_heuristic"
        except Exception:
            log.exception("txn=%s heuristic failed, using prior fallback", txn.txn_id)
            score, is_fraud = float(meta["prior_fraud_rate"]), False   # Tier 3: prior
            mode = "fallback_prior"
    latency_ms = (time.perf_counter() - t0) * 1000
    log.info("txn=%s mode=%s score=%.5f flagged=%s latency_ms=%.2f",
             txn.txn_id, mode, score, bool(is_fraud), latency_ms)
    return PredictionResponse(
        txn_id=txn.txn_id, fraud_score=score, is_fraud=bool(is_fraud),
        threshold=threshold, model_version=meta["model_version"],
        mode=mode, latency_ms=round(latency_ms, 3))