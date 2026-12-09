"""Inference: load the trained pipeline once, score transactions and turn scores into decisions.

One decision policy is used everywhere (single transaction, batch, API, dashboard):

* DECLINE  when probability >= the tuned threshold (chosen out-of-fold at training time)
* STEP_UP  when probability >= half the threshold (ask for 2FA)
* APPROVE  otherwise
"""

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from . import config
from .preprocessor import HIGH_DISTANCE_KM, HIGH_RISK_CATEGORIES, HIGH_VELOCITY_COUNT, is_night_hour
from .schemas import FEATURE_COLUMNS, Transaction

DECISIONS = {
    "DECLINE": ("DECLINE (High Fraud Risk)", "BLOCK TRANSACTION & NOTIFY CARDHOLDER", "#EF4444"),
    "STEP_UP": ("STEP-UP AUTH (Moderate Risk)", "REQUIRE SMS/BIOMETRIC 2FA CHALLENGE", "#F59E0B"),
    "APPROVE": ("APPROVED (Low Risk)", "INSTANT CLEARANCE", "#10B981"),
}
DEFAULT_THRESHOLD = 0.5


class InvalidTransactionError(ValueError):
    """Raised when a transaction does not match the input contract."""


def _read_json(path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_fraud_model_assets():
    """Loads (pipeline, metrics, feature importances) once per process."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {config.MODEL_PATH}. Run `python -m fraud_screener.train` first.")
    model = joblib.load(config.MODEL_PATH)
    return model, _read_json(config.METRICS_PATH), _read_json(config.FEATURE_IMPORTANCE_PATH)


@lru_cache(maxsize=1)
def model_metadata() -> dict[str, Any]:
    """Version information written by training (empty if the artifact predates it)."""
    return _read_json(config.MODEL_METADATA_PATH) or {}


def tuned_threshold() -> float:
    _, metrics, _ = load_fraud_model_assets()
    return float((metrics or {}).get("test_metrics", {}).get("optimal_threshold", DEFAULT_THRESHOLD))


def decide(probability: float, threshold: float) -> str:
    """Maps a fraud probability to DECLINE / STEP_UP / APPROVE."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    if probability >= threshold:
        return "DECLINE"
    if probability >= threshold / 2:
        return "STEP_UP"
    return "APPROVE"


def validate_transaction(tx: dict[str, Any]) -> dict[str, Any]:
    try:
        return Transaction.model_validate(tx).model_dump()
    except ValidationError as e:
        raise InvalidTransactionError(str(e)) from e


def analyze_transaction_risk_drivers(tx: dict[str, Any]) -> list[str]:
    """Human-readable reasons, using the same cut-offs as the engineered features."""
    reasons = []
    amount, hour = float(tx["Amount"]), float(tx["Hour_of_Day"])
    dist, velocity = float(tx["Distance_from_Home_KM"]), int(tx["Recent_24h_Transactions"])
    cat, method = tx["Merchant_Category"], tx["Transaction_Method"]

    if is_night_hour(hour):
        reasons.append(f"⚠️ Late-night transaction timestamp ({int(hour):02d}:00 hours)")
    else:
        reasons.append(f"✅ Normal daytime transaction hours ({int(hour):02d}:00 hours)")
    if dist >= HIGH_DISTANCE_KM:
        reasons.append(f"⚠️ Geo-location mismatch ({dist:,.1f} KM from billing address)")
    else:
        reasons.append(f"✅ Proximity to home location ({dist:.1f} KM)")
    if amount > 1000:
        reasons.append(f"⚠️ Unusually high transaction value (${amount:,.2f})")
    elif amount < 5.0 and method == "Online POS":
        reasons.append(f"⚠️ Potential micro-authorization card test (${amount:.2f})")
    if velocity >= HIGH_VELOCITY_COUNT:
        reasons.append(f"⚠️ Elevated card velocity ({velocity} transactions in 24 hours)")
    if cat in HIGH_RISK_CATEGORIES:
        reasons.append(f"⚠️ High-risk merchant category ({cat})")
    if method == "Online POS" and dist >= HIGH_DISTANCE_KM:
        reasons.append("⚠️ Remote unverified online gateway channel")
    return reasons


def _result(prob: float, threshold: float) -> dict[str, Any]:
    decision = decide(prob, threshold)
    verdict, action, color = DECISIONS[decision]
    return {
        "fraud_probability": prob,
        "fraud_probability_pct": f"{prob * 100:.1f}%",
        "decision": decision,
        "verdict": verdict,
        "recommended_action": action,
        "badge_color": color,
        "is_flagged": int(decision == "DECLINE"),
        "threshold_used": threshold,
    }


def screen_transaction(tx: dict[str, Any], threshold: float | None = None) -> dict[str, Any]:
    """Validates and scores one transaction."""
    clean = validate_transaction(tx)
    model, _, _ = load_fraud_model_assets()
    active = threshold if threshold is not None else tuned_threshold()
    prob = float(model.predict_proba(pd.DataFrame([clean], columns=FEATURE_COLUMNS))[0, 1])
    res = _result(prob, active)
    res["risk_drivers"] = analyze_transaction_risk_drivers(clean)
    return res


def screen_batch(df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Scores every row. Raises InvalidTransactionError naming the first invalid row."""
    if len(df) > config.MAX_BATCH_ROWS:
        raise InvalidTransactionError(f"batch has {len(df)} rows; the limit is {config.MAX_BATCH_ROWS}")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidTransactionError(f"missing columns: {', '.join(missing)}")
    rows = []
    for i, rec in enumerate(df[FEATURE_COLUMNS].to_dict(orient="records")):
        try:
            rows.append(validate_transaction(rec))
        except InvalidTransactionError as e:
            raise InvalidTransactionError(f"row {i}: {e}") from e
    model, _, _ = load_fraud_model_assets()
    active = threshold if threshold is not None else tuned_threshold()
    probs = model.predict_proba(pd.DataFrame(rows, columns=FEATURE_COLUMNS))[:, 1]
    out = df.copy()
    out["Fraud_Probability"] = np.round(probs, 4)
    out["Decision"] = [decide(float(p), active) for p in probs]
    return out


if __name__ == "__main__":
    sample = {
        "Amount": 2450.00,
        "Hour_of_Day": 3.5,
        "Distance_from_Home_KM": 850.0,
        "Merchant_Category": "Online Retail",
        "Transaction_Method": "Online POS",
        "Card_Type": "Visa",
        "Recent_24h_Transactions": 7,
        "Risk_Score_V1": -3.2,
        "Risk_Score_V2": 3.8,
    }
    print(json.dumps(screen_transaction(sample), indent=2))
