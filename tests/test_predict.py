import os
import subprocess
import sys

import pandas as pd
import pytest

from fraud_screener import config
from fraud_screener.predict import InvalidTransactionError, decide, screen_batch, screen_transaction, tuned_threshold


def test_risky_is_declined_and_normal_approved(risky_tx, normal_tx):
    risky, normal = screen_transaction(risky_tx), screen_transaction(normal_tx)
    assert risky["decision"] == "DECLINE" and risky["is_flagged"] == 1
    assert normal["decision"] == "APPROVE" and normal["is_flagged"] == 0
    assert risky["fraud_probability"] > normal["fraud_probability"]


def test_result_is_internally_consistent(risky_tx, normal_tx):
    for tx in (risky_tx, normal_tx):
        res = screen_transaction(tx)
        assert res["decision"] == decide(res["fraud_probability"], res["threshold_used"])
        assert res["is_flagged"] == int(res["fraud_probability"] >= res["threshold_used"])
        assert res["threshold_used"] == tuned_threshold()


def test_threshold_override(normal_tx):
    assert screen_transaction(normal_tx, threshold=1e-9)["decision"] == "DECLINE"


def test_batch_scores_every_row(risky_tx, normal_tx):
    # Regression: batch screening used to return only the first row's probability.
    out = screen_batch(pd.DataFrame([normal_tx, risky_tx, normal_tx]))
    assert out["Decision"].tolist() == ["APPROVE", "DECLINE", "APPROVE"]
    single = screen_transaction(risky_tx)["fraud_probability"]
    assert out["Fraud_Probability"].iloc[1] == pytest.approx(single, abs=1e-4)


def test_batch_missing_column_rejected(normal_tx):
    df = pd.DataFrame([normal_tx]).drop(columns=["Risk_Score_V2"])
    with pytest.raises(InvalidTransactionError, match="Risk_Score_V2"):
        screen_batch(df)


def test_batch_names_the_bad_row(normal_tx):
    bad = dict(normal_tx, Amount=-5)
    with pytest.raises(InvalidTransactionError, match="row 1"):
        screen_batch(pd.DataFrame([normal_tx, bad]))


def test_batch_size_limit(normal_tx, monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_ROWS", 2)
    with pytest.raises(InvalidTransactionError, match="limit"):
        screen_batch(pd.DataFrame([normal_tx] * 3))


def test_artifact_loads_without_path_hacks(tmp_path):
    # Regression: the old pickle referenced a top-level `preprocessor` module and only loaded
    # when src/ was on sys.path.
    code = f"import joblib; joblib.load(r'{config.MODEL_PATH}'); print('ok')"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
