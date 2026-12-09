"""Filesystem locations, overridable through environment variables for container deployments."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = Path(os.environ.get("FRAUD_MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("FRAUD_DATA_DIR", PROJECT_ROOT / "data"))

MODEL_PATH = MODELS_DIR / "fraud_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importances.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RAW_DATA_PATH = DATA_DIR / "raw" / "credit_card_transactions.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "cleaned_fraud_data.csv"

# Hard cap on rows per batch request, so one call cannot exhaust memory.
MAX_BATCH_ROWS = int(os.environ.get("FRAUD_MAX_BATCH_ROWS", "1000"))
