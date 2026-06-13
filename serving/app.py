"""
serving/app.py
--------------
FastAPI inference service for the MLOps pipeline.

Exposes three endpoints required by the project spec:
  POST /predict  — accepts JSON features, returns prediction + confidence
  GET  /metrics  — Prometheus-format metrics (scraped by Prometheus server)
  GET  /health   — returns {"status": "ok"} for health checks / CI/CD

Also exposes:
  GET  /schema   — lists the feature columns the model expects (debug aid)

Real API data format (feature_0, feature_1, ... label):
  /predict input:  {"features": {"feature_0": 1.4, "feature_1": 2.1}}
  /predict output: {"prediction": 1, "confidence": 0.87, "model_version": 1}

All 8 required Prometheus metrics are defined in exporter/metrics.py and
imported here so a single /metrics endpoint serves everything.

Environment variables:
  MODEL_PATH  — path to the .pkl artifact (default: model/model_v1.pkl)
"""

import os
import glob
import time
import logging

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from prometheus_client import Histogram, generate_latest, CONTENT_TYPE_LATEST
from dotenv import load_dotenv

# Import the shared metrics registry (all 8 required metrics defined here)
from exporter.metrics import (
    MODEL_ACCURACY,
    RECORDS_PROCESSED_TOTAL,
    RETRAIN_COUNT_TOTAL,
    DISTRIBUTION_DRIFT_DETECTED,
    FEATURE_ADDED,
    FEATURE_REMOVED,
    DATALAKE_UNAVAILABLE,
    RESPONSE_DELAY_SECONDS,
)

# ── Setup ──────────────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(
    title="MLOps Inference API",
    description="Binary classifier trained on live API data",
    version="1.0.0",
)


# ── Load model artifact ────────────────────────────────────────────────────────

def _find_latest_model() -> str | None:
    """Return path to the highest-versioned model pkl file, or None if missing."""
    files = glob.glob("model/model_v*.pkl")
    if not files:
        return None
    return max(files, key=lambda f: int(os.path.basename(f).split("_v")[1].split(".")[0]))


def _load_model(path: str):
    """Load a model artifact and return (model, feature_cols, target_col, accuracy, version)."""
    artifact = joblib.load(path)
    return (
        artifact["model"],
        artifact["feature_cols"],
        artifact.get("target_col", "label"),
        artifact.get("accuracy", 0.0),
        artifact.get("version", 1),
    )


# Mutable model state — starts as None if no .pkl exists yet (e.g. fresh EC2 deploy)
MODEL_PATH    = os.getenv("MODEL_PATH", None) or _find_latest_model()
_model        = None
_feature_cols = []
_target_col   = "label"
_accuracy     = 0.0
_version      = 0

if MODEL_PATH:
    try:
        _model, _feature_cols, _target_col, _accuracy, _version = _load_model(MODEL_PATH)
        MODEL_ACCURACY.set(_accuracy)
        log.info("Loaded model: %s | version=%d | accuracy=%.4f | features=%s",
                 MODEL_PATH, _version, _accuracy, _feature_cols)
    except Exception as exc:
        log.warning("Failed to load model from %s: %s (will wait for retrain)", MODEL_PATH, exc)
else:
    log.warning("No model file found yet — /predict will return 503 until ingestion trains one.")


# ── Request / Response schemas ─────────────────────────────────────────────────

class PredictRequest(BaseModel):
    features: dict   # {"feature_0": 1.4, "feature_1": 2.1}

    class Config:
        json_schema_extra = {
            "example": {"features": {"feature_0": 1.4, "feature_1": 2.1}}
        }


class PredictResponse(BaseModel):
    prediction:    int
    confidence:    float
    model_version: int


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    """
    Accepts a JSON dict of feature values and returns:
      - prediction:    0 or 1
      - confidence:    probability of the predicted class
      - model_version: version of the currently loaded model
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded yet — ingestion is still collecting data. Try again shortly."
        )

    start = time.time()

    try:
        # Build single-row DataFrame — features are already numeric floats
        df = pd.DataFrame([body.features])

        # Align to training columns: fills missing features with 0,
        # drops any extra columns the caller sent
        df = df.reindex(columns=_feature_cols, fill_value=0).astype(float)

    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Feature preprocessing failed: {exc}")

    prediction = int(_model.predict(df)[0])
    proba      = _model.predict_proba(df)[0]
    confidence = float(max(proba))

    # Record latency in Prometheus histogram
    RESPONSE_DELAY_SECONDS.observe(time.time() - start)

    return PredictResponse(
        prediction=prediction,
        confidence=confidence,
        model_version=_version,
    )


@app.get("/health")
def health():
    """
    Health check endpoint — dynamically reloads if a new model version exists on disk.
    Also discovers the first model when ingestion trains one on a fresh deploy.
    Allows zero-downtime model updates!
    """
    global _model, _feature_cols, _target_col, _accuracy, _version, MODEL_PATH
    try:
        latest_path = _find_latest_model()
        if latest_path and latest_path != MODEL_PATH:
            log.info("Detected new model version at %s. Hot-swapping on-the-fly!", latest_path)
            _model, _feature_cols, _target_col, _accuracy, _version = _load_model(latest_path)
            MODEL_PATH = latest_path
            MODEL_ACCURACY.set(_accuracy)
    except Exception as exc:
        log.warning("Dynamic hot-swap check failed: %s", exc)

    return {
        "status":        "ok" if _model is not None else "waiting_for_model",
        "model_loaded":  _model is not None,
        "model_version": _version,
        "accuracy":      _accuracy,
    }


@app.get("/metrics")
def metrics():
    """
    Prometheus-format metrics endpoint.
    Scraped by the Prometheus server every 15 seconds.
    Exposes all 8 required metrics.
    """
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/schema")
def schema():
    """Returns the feature columns the model expects — useful for debugging."""
    return {
        "target_column":   _target_col,
        "feature_columns": _feature_cols,
        "model_version":   _version,
    }
