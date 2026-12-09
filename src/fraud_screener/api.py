"""HTTP API for transaction screening.

Run: uvicorn fraud_screener.api:app --host 0.0.0.0 --port 8000
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import config
from .predict import InvalidTransactionError, load_fraud_model_assets, model_metadata, screen_batch, screen_transaction, tuned_threshold
from .schemas import Transaction

log = logging.getLogger("fraud_screener.api")
logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}')


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_fraud_model_assets()  # fail at startup, not on the first request
    yield


app = FastAPI(title="Credit Card Fraud Screener", version="1.0.0", lifespan=lifespan)


class ScreenRequest(BaseModel):
    transaction: Transaction
    threshold: float | None = Field(default=None, gt=0, le=1, description="Override the tuned decision threshold")


class ScreenResponse(BaseModel):
    fraud_probability: float
    decision: str
    recommended_action: str
    threshold_used: float
    risk_drivers: list[str]
    model_version: str


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=config.MAX_BATCH_ROWS)
    threshold: float | None = Field(default=None, gt=0, le=1)


class BatchItem(BaseModel):
    fraud_probability: float
    decision: str


class BatchResponse(BaseModel):
    results: list[BatchItem]
    threshold_used: float
    model_version: str


@app.middleware("http")
async def access_log(request: Request, call_next):
    # Logs method, path, status and latency only: never transaction contents.
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = rid
    log.info('"%s %s %d %.1fms rid=%s"', request.method, request.url.path, response.status_code, ms, rid)
    return response


def _version() -> str:
    return model_metadata().get("model_version", "unversioned")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/model")
def model_info():
    _, metrics, _ = load_fraud_model_assets()
    return {
        "model_version": _version(),
        "threshold": tuned_threshold(),
        "test_metrics": {k: v for k, v in (metrics or {}).get("test_metrics", {}).items() if k != "confusion_matrix"},
        "metadata": model_metadata(),
    }


@app.post("/v1/screen", response_model=ScreenResponse)
def screen(req: ScreenRequest):
    try:
        res = screen_transaction(req.transaction.model_dump(), req.threshold)
    except InvalidTransactionError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return ScreenResponse(**res, model_version=_version())


@app.post("/v1/screen/batch", response_model=BatchResponse)
def screen_many(req: BatchRequest):
    df = pd.DataFrame([t.model_dump() for t in req.transactions])
    try:
        out = screen_batch(df, req.threshold)
    except InvalidTransactionError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return BatchResponse(
        results=[BatchItem(fraud_probability=float(p), decision=d) for p, d in zip(out["Fraud_Probability"], out["Decision"], strict=True)],
        threshold_used=req.threshold if req.threshold is not None else tuned_threshold(),
        model_version=_version(),
    )
