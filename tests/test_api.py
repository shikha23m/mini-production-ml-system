import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data_pipeline import RAW_FEATURES, V_COLS
from src.serving.app import app

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


@pytest.fixture(scope="module")
def client():
    # `with` runs the lifespan handler, so artifacts are loaded
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def payload():
    """A fully populated, valid transaction (V1..V28 present)."""
    p = {"txn_id": "t-1", "Time": 40000.0, "Amount": 25.5}
    p.update({c: 0.1 * (i % 5 - 2) for i, c in enumerate(V_COLS)})
    return p


def post(client, body):
    return client.post("/predict", json=body)


# ---------- health ----------
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


# ---------- valid predictions ----------
def test_valid_prediction(client, payload):
    r = post(client, payload)
    assert r.status_code == 200
    b = r.json()
    assert b["txn_id"] == "t-1"
    assert b["mode"] == "model"
    assert 0.0 <= b["fraud_score"] <= 1.0
    assert isinstance(b["is_fraud"], bool)
    assert b["threshold"] is not None
    assert b["latency_ms"] >= 0


def test_deterministic(client, payload):
    a = post(client, payload).json()
    b = post(client, payload).json()
    assert a["fraud_score"] == b["fraud_score"]
    assert a["is_fraud"] == b["is_fraud"]


def test_missing_v_features_are_imputed(client):
    r = post(client, {"txn_id": "t-2", "Time": 100, "Amount": 50})
    assert r.status_code == 200
    assert r.json()["mode"] == "model"


def test_null_v_feature_is_imputed(client, payload):
    body = {**payload, "V1": None, "V14": None}
    r = post(client, body)
    assert r.status_code == 200
    assert r.json()["mode"] == "model"


def test_zero_amount_ok(client):
    assert post(client, {"txn_id": "t-3", "Time": 0, "Amount": 0}).status_code == 200


# ---------- malformed inputs -> 422 ----------
@pytest.mark.parametrize("body", [
    {"txn_id": "a", "Time": 100},                              # missing Amount
    {"txn_id": "a", "Amount": 10},                             # missing Time
    {"Time": 100, "Amount": 10},                               # missing txn_id
    {"txn_id": "a", "Time": 100, "Amount": -5},                # negative Amount
    {"txn_id": "a", "Time": -1, "Amount": 5},                  # negative Time
    {"txn_id": "a", "Time": 100, "Amount": "abc"},             # string instead of number
    {"txn_id": "a", "Time": 100, "Amount": 1e9},               # extreme outlier
    {"txn_id": "a", "Time": 100, "Amount": 50, "foo": 1},      # unknown field
    {"txn_id": "a", "Time": 100, "Amount": 50, "V1": "x"},     # non-numeric V feature
    {"txn_id": "", "Time": 100, "Amount": 50},                 # empty id
    {},                                                        # empty object
])
def test_bad_payloads_rejected(client, body):
    assert post(client, body).status_code == 422


@pytest.mark.parametrize("raw", [
    '{"txn_id":"a","Time":100,"Amount":NaN}',
    '{"txn_id":"a","Time":100,"Amount":Infinity}',
    '{"txn_id":"a","Time":100,"Amount":50,"V3":NaN}',
])
def test_nan_and_inf_rejected(client, raw):
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_invalid_json_rejected(client):
    r = client.post("/predict", content="{bad json",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_empty_body_rejected(client):
    assert client.post("/predict").status_code == 422


# ---------- fallback tiers ----------
def test_fallback_heuristic(client, payload, monkeypatch):
    monkeypatch.setenv("FORCE_MODEL_FAILURE", "1")
    r = post(client, payload)
    assert r.status_code == 200
    b = r.json()
    assert b["mode"] == "fallback_heuristic"
    assert b["threshold"] is None


def test_fallback_heuristic_flags_large_amount(client, payload, monkeypatch):
    monkeypatch.setenv("FORCE_MODEL_FAILURE", "1")
    b = post(client, {**payload, "Amount": 999_999}).json()
    assert b["mode"] == "fallback_heuristic"
    assert b["is_fraud"] is True


def test_fallback_prior(client, payload, monkeypatch):
    monkeypatch.setenv("FORCE_MODEL_FAILURE", "1")
    monkeypatch.setenv("FORCE_HEURISTIC_FAILURE", "1")
    r = post(client, payload)
    assert r.status_code == 200
    b = r.json()
    assert b["mode"] == "fallback_prior"
    assert b["is_fraud"] is False
    assert 0 < b["fraud_score"] < 0.01


def test_model_mode_restored_after_fallback(client, payload):
    # monkeypatch undoes the env vars after each test
    assert post(client, payload).json()["mode"] == "model"


# ---------- artifact / inference integrity ----------
def test_preprocessor_output_matches_model_features():
    pre = joblib.load(ART / "preprocessor.joblib")
    model = joblib.load(ART / "model.joblib")
    X = pd.DataFrame([{c: 0.0 for c in RAW_FEATURES}])
    out = pre.transform(X)
    assert out.shape == (1, model.n_features_in_)


def test_preprocessor_handles_nan():
    pre = joblib.load(ART / "preprocessor.joblib")
    X = pd.DataFrame([{c: float("nan") for c in RAW_FEATURES}])
    out = pre.transform(X)
    assert not pd.isna(out).any()


def test_metadata_has_required_keys():
    meta = json.load(open(ART / "metadata.json"))
    for k in ("model_version", "threshold", "feature_order", "sklearn_version",
              "lightgbm_version", "prior_fraud_rate", "heuristic_amount_cutoff"):
        assert k in meta
    assert 0 < meta["threshold"] < 1
    assert meta["feature_order"] == RAW_FEATURES