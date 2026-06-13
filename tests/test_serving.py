"""
tests/test_serving.py
---------------------
Unit tests for the FastAPI serving layer (Phase 3).
Uses FastAPI TestClient — no running server needed.
"""

import os
import sys
import json
import joblib
import tempfile
import pytest
import pandas as pd
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def fake_model_path(tmp_path_factory):
    """
    Create a minimal fake model artifact .pkl so serving/app.py can load
    without needing a real trained model present.
    """
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np

    tmp = tmp_path_factory.mktemp("model")

    # Train a tiny RF on 2 features
    X = pd.DataFrame({"feature_0": [1.0, 2.0, 3.0, 4.0],
                      "feature_1": [0.5, 1.5, 2.5, 3.5]})
    y = [0, 1, 0, 1]
    clf = RandomForestClassifier(n_estimators=5, random_state=0)
    clf.fit(X, y)

    artifact = {
        "model":        clf,
        "feature_cols": ["feature_0", "feature_1"],
        "target_col":   "label",
        "accuracy":     0.9,
        "version":      1,
        "row_count":    4,
    }
    path = str(tmp / "model_v1.pkl")
    joblib.dump(artifact, path)
    return path


@pytest.fixture(scope="module")
def client(fake_model_path):
    """Create a FastAPI TestClient with the fake model loaded."""
    os.environ["MODEL_PATH"] = fake_model_path
    os.makedirs("logs", exist_ok=True)

    # Must import AFTER setting MODEL_PATH
    from fastapi.testclient import TestClient
    import importlib
    import serving.app as app_module
    importlib.reload(app_module)

    return TestClient(app_module.app)


# ── /health endpoint tests ─────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_contains_status_ok(self, client):
        response = client.get("/health")
        assert response.json()["status"] == "ok"

    def test_health_contains_model_version(self, client):
        response = client.get("/health")
        assert "model_version" in response.json()

    def test_health_contains_accuracy(self, client):
        response = client.get("/health")
        body = response.json()
        assert "accuracy" in body
        assert 0.0 <= body["accuracy"] <= 1.0


# ── /predict endpoint tests ────────────────────────────────────────────────────

class TestPredictEndpoint:

    def test_predict_returns_200(self, client):
        payload = {"features": {"feature_0": 1.4, "feature_1": 2.1}}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_predict_returns_binary_label(self, client):
        payload = {"features": {"feature_0": 1.4, "feature_1": 2.1}}
        response = client.post("/predict", json=payload)
        assert response.json()["prediction"] in [0, 1]

    def test_predict_returns_confidence_between_0_and_1(self, client):
        payload = {"features": {"feature_0": 1.4, "feature_1": 2.1}}
        response = client.post("/predict", json=payload)
        conf = response.json()["confidence"]
        assert 0.0 <= conf <= 1.0

    def test_predict_returns_model_version(self, client):
        payload = {"features": {"feature_0": 1.4, "feature_1": 2.1}}
        response = client.post("/predict", json=payload)
        assert "model_version" in response.json()

    def test_predict_handles_missing_features_with_zeros(self, client):
        """Missing features should be filled with 0, not raise an error."""
        payload = {"features": {"feature_0": 1.4}}   # feature_1 missing
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_predict_handles_extra_features_gracefully(self, client):
        """Extra features not seen during training should be dropped silently."""
        payload = {"features": {"feature_0": 1.4, "feature_1": 2.1, "feature_99": 9.9}}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200


# ── /metrics endpoint tests ────────────────────────────────────────────────────

class TestMetricsEndpoint:

    def test_metrics_returns_200(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_metrics_contains_model_accuracy(self, client):
        response = client.get("/metrics")
        assert "model_accuracy" in response.text

    def test_metrics_contains_response_delay(self, client):
        response = client.get("/metrics")
        assert "response_delay_seconds" in response.text

    def test_metrics_content_type_is_prometheus(self, client):
        response = client.get("/metrics")
        assert "text/plain" in response.headers["content-type"]


# ── /schema endpoint tests ─────────────────────────────────────────────────────

class TestSchemaEndpoint:

    def test_schema_returns_feature_columns(self, client):
        response = client.get("/schema")
        assert response.status_code == 200
        body = response.json()
        assert "feature_columns" in body
        assert "feature_0" in body["feature_columns"]

    def test_schema_returns_target_column(self, client):
        response = client.get("/schema")
        assert response.json()["target_column"] == "label"
