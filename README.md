# mini-production-ml-system
ML Ops Assignment 
# Mini Production ML System: Credit Card Fraud Detection

End-to-end fraud detection system (BITS Pilani WILP, ML Model Engineering, Option B):
leak-free temporal split, class-weighted LightGBM, validation-tuned threshold, FastAPI
service with schema validation and tiered fallback, latency profiling, and drift monitoring.

**Author:** Shikha Mathur (2025em1200347)
**Repository:** https://github.com/shikha23m/mini-production-ml-system

## 1. Overview

| Item | Choice |
|---|---|
| Problem | Flag fraudulent card transactions in near real time |
| Dataset | [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 rows, 492 frauds (0.173%) |
| Serving paradigm | Online REST API (FastAPI) |
| Split | Chronological 70/15/15 by `Time` (no shuffling) |
| Imbalance handling | `scale_pos_weight` (class-weighted loss) plus threshold tuning. No oversampling |
| Primary metric | PR-AUC (ROC-AUC is reported but not used as the headline, because it is misleading at 0.17% prevalence) |
| Threshold | Chosen on **validation only**, minimising cost (missed fraud = its Amount, false alarm = $5, an assumption) |

### Architecture

```
creditcard.csv
   |  temporal split (train | val | test)
   v
Preprocessor (fit on TRAIN only) --> LightGBM --> threshold (from VALIDATION)
   |                                   |
   +-------- artifacts/*.joblib -------+
                     |
                     v
Client --> POST /predict --> Pydantic validation (422 on bad input)
                                  |
              Tier 1: LightGBM  --> Tier 2: Amount rule --> Tier 3: prior rate
```

## 2. Setup

Developed on GitHub Codespaces, Python 3.14. Other recent Python 3 versions should also work, but retrain if you see joblib/version warnings.

```bash
git clone https://github.com/shikha23m/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p data artifacts reports/figures
```

### Data

The raw CSV (~150 MB) is not committed. Download `creditcard.csv` from Kaggle
(dataset `mlg-ulb/creditcardfraud`) and place it at `data/creditcard.csv`.
With the Kaggle CLI configured:

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
```

## 3. Reproduce the pipeline

Always run from the repo root, using `python -m`:

```bash
python -m src.data_pipeline      # split summary -> reports/split_summary.csv
python -m src.train              # baselines, LightGBM, threshold, artifacts/
python -m src.evaluate           # test metrics, figures, bootstrap CI, cost sensitivity
python -m pytest -q              # 29 tests
python -m src.drift              # PSI/KS drift report with injected drift
```

Pre-trained artifacts are committed in `artifacts/`, so the API runs without retraining.

## 4. Run the API

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

Interactive docs: `http://localhost:8000/docs`

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/predict \
  -H "Content-Type: application/json" -d @sample_payload.json
```

Example response:

```json
{
    "txn_id": "242085",
    "fraud_score": 6.047089269157087e-05,
    "is_fraud": false,
    "threshold": 0.991,
    "model_version": "1.0.0",
    "mode": "model",
    "latency_ms": 66.203
}
```

(`fraud_score` is a model score, **not** a calibrated probability, because class weighting inflates scores.)

### Input validation

| Input | Behaviour |
|---|---|
| Missing or non-numeric `txn_id`, `Time`, `Amount` | 422 |
| Negative `Amount`/`Time`, `Amount` > 1,000,000 | 422 |
| NaN / Infinity, invalid JSON, empty body | 422 |
| Unknown extra field | 422 |
| `V1`..`V28` null or omitted | Accepted, median-imputed by the saved preprocessor |

### Fallback behaviour

| Mode | When | Decision |
|---|---|---|
| `model` | Normal | LightGBM score >= validated threshold |
| `fallback_heuristic` | Model or preprocessor fails | Flag if Amount > train 95th percentile |
| `fallback_prior` | Heuristic also fails | Score = training fraud rate, `is_fraud=false` |

Failures can be simulated:

```bash
FORCE_MODEL_FAILURE=1 uvicorn src.serving.app:app --port 8000
FORCE_MODEL_FAILURE=1 FORCE_HEURISTIC_FAILURE=1 uvicorn src.serving.app:app --port 8000
```

The fallbacks are degraded modes: on the test set the Amount rule was worse than no model, so fallback
decisions should be routed to manual review.

### Batch scoring

```bash
python -m src.serving.predict_batch --input <file.csv> --output <predictions.csv>
```
Input needs `Time` and `Amount` (and optionally `txn_id`, `V1`..`V28`). Output columns: `txn_id`,
`fraud_score`, `is_fraud`, `mode`, `model_version`. Invalid rows are marked `rejected`.

## 5. Benchmark

Start the server, then in a second terminal:

```bash
python -m src.serving.benchmark          # writes reports/benchmark.json, latency_hist.png
```

## 6. Results

### Test set (42,722 rows, 52 frauds, evaluated once)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 (fraud) | Flagged | Cost ($) |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.0012 | 0.500 | 0 | 0 | 0 | 0 | 6,169 |
| Heuristic (Amount > p95) | 0.0017 | 0.424 | 0.002 | 0.077 | 0.005 | 1,647 | 10,758 |
| Logistic regression | 0.698 | 0.978 | 0.629 | 0.750 | 0.684 | 62 | 2,487 |
| **LightGBM** | **0.746** | 0.954 | **0.923** | 0.692 | **0.791** | 39 | 2,641 |

Only 52 test frauds, so differences between LightGBM and logistic regression are within noise (see `reports/pr_auc_ci.json`).

### Latency and throughput (GitHub Codespaces, single uvicorn worker)

| Setup | Concurrency | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|---|
| Model-only (in-process) | 1 | 5.4 ms | 8.6 ms | 10.2 ms | n/a |
| HTTP `/predict` | 1 | 11.8 ms | 18.6 ms | 27.7 ms | 78 rps |
| HTTP `/predict` | 4 | 44.6 ms | 74.1 ms | 93.6 ms | 83 rps |
| HTTP `/predict` | 16 | 196.4 ms | 306.5 ms | 489.8 ms | 77 rps |
| Batch scoring (in-process) | n/a | n/a | n/a | n/a | 90,505 rec/s |

SLO p99 < 100 ms: met at 1 and 4 clients, missed at 16. The single process saturates near 80 rps.

## 7. Monitoring plan (summary)

| Category | Metric | Alert threshold |
|---|---|---|
| Feature drift | PSI per feature (training deciles) | 0.10 warning, 0.25 critical |
| Feature drift | KS statistic and p-value | p < 0.01 and D > 0.10 |
| Score drift | PSI of model scores, % flagged | PSI >= 0.25, or flag rate > 2x baseline |
| Data quality | Null rate, 422 rate | Null rate > 2x baseline, 422 > 1% |
| Performance | PR-AUC / recall on confirmed labels (1 to 4 week delay) | Relative PR-AUC drop > 10% |
| System | p50/p95/p99, 5xx rate, fallback rate | p99 > 100 ms, 5xx > 1%, fallback > 5% |

Retraining triggers: sustained critical feature/score drift, PR-AUC degradation on labelled data, or a
monthly schedule. Flow: retrain on rolling window, compare with the champion, shadow deploy, promote or roll back.
`python -m src.drift` demonstrates detection with injected drift (Amount x3, V14 +1 std).

## 8. Repository structure

```
README.md
requirements.txt
pytest.ini
sample_payload.json, sample_fraud_payload.json
data/                   # dataset (not committed)
artifacts/              # model.joblib, preprocessor.joblib, baselines.joblib,
                        # metadata.json, reference_stats.json, reference_val_scores.npy
reports/                # metrics, drift report, benchmark.json, figures/
src/
  data_pipeline.py      # ingestion, temporal split, preprocessing pipeline
  train.py              # baselines, LightGBM, threshold tuning, artifact export
  evaluate.py           # test metrics, figures, bootstrap CI, cost sensitivity
  drift.py              # PSI / KS drift monitoring
  predict_batch.py      # batch scoring
  serving/
    app.py              # FastAPI service with tiered fallback
    schemas.py          # Pydantic request/response schemas
    benchmark.py        # latency and throughput profiling
tests/
  test_api.py           # 29 tests: validation, fallback, determinism, artifact integrity
  test_batch.py         # 32 tests: validation, fallback, determinism, artifact integrity
```

## 9. Limitations

- Features V1 to V28 are anonymised PCA components, so no business interpretation is possible.
- The data spans two days, with only 52 frauds in the test split, so estimates are noisy.
  The `hour` feature shows large PSI between periods because of this short span.
- Scores are not calibrated probabilities; the $5 false-alarm cost is an assumption.
- Client and server share one VM during benchmarking, and results vary between runs.
- Labels in production arrive with delay, so performance monitoring lags drift monitoring.

