from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.data_pipeline import V_COLS


class _TransactionBase(BaseModel):
    """Required fields. Unknown fields are rejected (422)."""
    model_config = ConfigDict(extra="forbid")

    txn_id: str = Field(..., min_length=1, max_length=64, description="Record ID")
    Time: float = Field(..., ge=0, allow_inf_nan=False, description="Seconds since start")
    Amount: float = Field(..., ge=0, le=1_000_000, allow_inf_nan=False)


# V1..V28: optional floats. null/omitted -> imputed by the saved preprocessor.
_v_fields = {c: (Optional[float], Field(default=None, allow_inf_nan=False)) for c in V_COLS}
Transaction = create_model("Transaction", __base__=_TransactionBase, **_v_fields)


class PredictionResponse(BaseModel):
    txn_id: str
    fraud_score: float = Field(..., description="Model score (NOT a calibrated probability)")
    is_fraud: bool
    threshold: Optional[float] = Field(None, description="Decision threshold (model mode only)")
    model_version: str
    mode: str = Field(..., description="model | fallback_heuristic | fallback_prior")
    latency_ms: float