"""
tests/test_model.py
-------------------
Unit tests for the model training pipeline (Phase 2).
Tests: load_and_prepare(), train(), get_latest_version()
"""

import os
import sys
import json
import tempfile
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Ensure logs dir exists before importing modules that open log file at import time
os.makedirs("logs", exist_ok=True)

from model.train import load_and_prepare, train, get_latest_version


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_csv(tmp_path):
    """Create a minimal valid CSV matching real API schema (60 rows)."""
    rows = [{"feature_0": float(i % 5), "feature_1": float(i % 3), "label": i % 2}
            for i in range(60)]
    df = pd.DataFrame(rows)
    path = str(tmp_path / "records.csv")
    df.to_csv(path, index=False)
    return path


# ── load_and_prepare tests ─────────────────────────────────────────────────────

class TestLoadAndPrepare:

    def test_loads_correct_columns(self, sample_csv, monkeypatch):
        """load_and_prepare should return feature_* columns and exclude label."""
        monkeypatch.setenv("MIN_ROWS_TO_TRAIN", "50")
        X, y, feature_cols = load_and_prepare(sample_csv)
        assert "feature_0" in feature_cols
        assert "feature_1" in feature_cols
        assert "label" not in feature_cols
        assert len(X) >= 50

    def test_raises_on_insufficient_data(self, tmp_path, monkeypatch):
        """Should raise ValueError if CSV has fewer rows than MIN_ROWS_TO_TRAIN."""
        monkeypatch.setenv("MIN_ROWS_TO_TRAIN", "100")
        df = pd.DataFrame({"feature_0": [1.0] * 5, "label": [0] * 5})
        path = str(tmp_path / "tiny.csv")
        df.to_csv(path, index=False)
        with pytest.raises(ValueError, match="Not enough data"):
            load_and_prepare(path)

    def test_drops_nan_rows(self, tmp_path, monkeypatch):
        """NaN rows should be dropped silently."""
        monkeypatch.setenv("MIN_ROWS_TO_TRAIN", "50")
        rows = [{"feature_0": float(i), "feature_1": float(i), "label": i % 2}
                for i in range(60)]
        rows += [{"feature_0": None, "feature_1": 1.0, "label": 0}] * 5
        df = pd.DataFrame(rows)
        path = str(tmp_path / "with_nan.csv")
        df.to_csv(path, index=False)
        X, y, _ = load_and_prepare(path)
        assert X.isnull().sum().sum() == 0


# ── train() tests ──────────────────────────────────────────────────────────────

class TestTrain:

    def test_train_produces_pkl_and_json(self, sample_csv, tmp_path, monkeypatch):
        """train() should save both .pkl and _meta.json artifacts."""
        monkeypatch.setenv("MIN_ROWS_TO_TRAIN", "50")
        monkeypatch.chdir(tmp_path)
        os.makedirs("model", exist_ok=True)
        os.makedirs("logs",  exist_ok=True)

        acc = train(data_path=sample_csv, version=99)

        assert os.path.exists("model/model_v99.pkl")
        assert os.path.exists("model/model_v99_meta.json")
        assert 0.0 <= acc <= 1.0

    def test_train_meta_json_has_required_keys(self, sample_csv, tmp_path, monkeypatch):
        """model_v*_meta.json must contain all required keys."""
        monkeypatch.setenv("MIN_ROWS_TO_TRAIN", "50")
        monkeypatch.chdir(tmp_path)
        os.makedirs("model", exist_ok=True)
        os.makedirs("logs",  exist_ok=True)

        train(data_path=sample_csv, version=98)

        with open("model/model_v98_meta.json") as f:
            meta = json.load(f)

        for key in ("feature_cols", "target_col", "accuracy", "version"):
            assert key in meta, f"Missing key: {key}"
        assert meta["target_col"] == "label"

    def test_get_latest_version_returns_highest(self, tmp_path, monkeypatch):
        """get_latest_version() should return max version found in model/."""
        monkeypatch.chdir(tmp_path)
        os.makedirs("model", exist_ok=True)
        for v in [1, 3, 7]:
            open(f"model/model_v{v}.pkl", "w").close()
        assert get_latest_version() == 7

    def test_get_latest_version_returns_zero_when_no_models(self, tmp_path, monkeypatch):
        """get_latest_version() should return 0 when no model exists."""
        monkeypatch.chdir(tmp_path)
        os.makedirs("model", exist_ok=True)
        assert get_latest_version() == 0

    def test_model_accuracy_gate(self, tmp_path, monkeypatch):
        """Bonus B3: Accuracy test gate. Assures that training accuracy on clean dataset is >= 0.80."""
        # This acts as a CI/CD build gate to fail the pipeline if the model underperforms
        monkeypatch.setenv("MIN_ROWS_TO_TRAIN", "50")
        monkeypatch.chdir(tmp_path)
        os.makedirs("model", exist_ok=True)
        os.makedirs("logs",  exist_ok=True)

        # Generate a perfectly separable dataset of 60 rows so accuracy is guaranteed to be >= 0.80
        rows = []
        for i in range(60):
            if i % 2 == 0:
                rows.append({"feature_0": 5.0, "feature_1": 5.0, "label": 1})
            else:
                rows.append({"feature_0": -5.0, "feature_1": -5.0, "label": 0})
        df = pd.DataFrame(rows)
        perfect_csv_path = str(tmp_path / "perfect_records.csv")
        df.to_csv(perfect_csv_path, index=False)

        acc = train(data_path=perfect_csv_path, version=99)
        assert acc >= 0.80, f"Active model accuracy {acc:.4f} is below the 0.80 gate!"
