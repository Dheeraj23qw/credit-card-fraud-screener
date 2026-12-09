"""Guards the shipped artifact: integrity, and quality on the held-out split it was evaluated on."""

import hashlib
import json

from sklearn.metrics import average_precision_score, recall_score
from sklearn.model_selection import train_test_split

from fraud_screener import config
from fraud_screener.data_loader import clean_data, get_feature_target_split, load_raw_data
from fraud_screener.predict import load_fraud_model_assets, tuned_threshold


def test_artifact_matches_its_metadata():
    meta = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    digest = hashlib.sha256(config.MODEL_PATH.read_bytes()).hexdigest()
    assert digest == meta["artifact_sha256"], "model file changed without retraining metadata"
    assert meta["decision_threshold"] == tuned_threshold()


def test_held_out_quality_floor():
    X, y = get_feature_target_split(clean_data(load_raw_data()))
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    model, _, _ = load_fraud_model_assets()
    probs = model.predict_proba(X_test)[:, 1]
    assert average_precision_score(y_test, probs) >= 0.85
    assert recall_score(y_test, (probs >= tuned_threshold()).astype(int)) >= 0.70
