"""
tests/test_ingestion.py
-----------------------
Unit tests for the ingestion pipeline (Phase 1).
Tests: parse_batch(), save_data(), DriftDetector
"""

import os
import sys
import tempfile
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ingestion.drift_detector import DriftDetector
from ingestion.ingestion import parse_batch, save_data, detect_schema_change


# ── DriftDetector tests ────────────────────────────────────────────────────────

class TestDriftDetector:

    def test_first_call_sets_baseline_and_returns_false(self):
        """First batch always sets baseline — never flags drift."""
        detector = DriftDetector(threshold=0.2)
        df = pd.DataFrame({"feature_0": [1.0, 1.1, 0.9], "feature_1": [2.0, 2.1, 1.9]})
        result = detector.detect(df)
        assert result is False
        assert "feature_0" in detector.baseline
        assert "feature_1" in detector.baseline

    def test_no_drift_when_distribution_unchanged(self):
        """Same distribution as baseline should not trigger drift."""
        detector = DriftDetector(threshold=0.2)
        df1 = pd.DataFrame({"feature_0": [1.0, 1.0, 1.0], "feature_1": [2.0, 2.0, 2.0]})
        df2 = pd.DataFrame({"feature_0": [1.0, 1.0, 1.0], "feature_1": [2.0, 2.0, 2.0]})
        detector.detect(df1)   # set baseline
        assert detector.detect(df2) is False

    def test_drift_detected_when_mean_shifts_significantly(self):
        """Large mean shift should trigger drift."""
        detector = DriftDetector(threshold=0.2)
        df_base = pd.DataFrame({"feature_0": [1.0, 1.0, 1.0]})
        df_drift = pd.DataFrame({"feature_0": [10.0, 10.0, 10.0]})
        detector.detect(df_base)    # set baseline
        assert detector.detect(df_drift) is True

    def test_threshold_controls_sensitivity(self):
        """Higher threshold means less sensitive to drift."""
        strict = DriftDetector(threshold=0.01)   # very tight
        lenient = DriftDetector(threshold=100.0)  # extremely lenient

        # Use data with real variance so Z-score is meaningful
        df_base  = pd.DataFrame({"feature_0": [1.0, 1.2, 0.8, 1.1, 0.9]})
        df_shift = pd.DataFrame({"feature_0": [1.5, 1.7, 1.3, 1.6, 1.4]})

        strict.detect(df_base)
        lenient.detect(df_base)

        # Strict detector should flag the shift (Z > 0.01)
        assert strict.detect(df_shift) is True
        # Lenient detector should NOT flag it (Z < 100.0)
        assert lenient.detect(df_shift) is False


    def test_missing_column_in_new_batch_is_handled(self):
        """If a column disappears in new batch, it should be skipped gracefully."""
        detector = DriftDetector(threshold=0.2)
        df1 = pd.DataFrame({"feature_0": [1.0], "feature_1": [2.0]})
        df2 = pd.DataFrame({"feature_0": [1.0]})   # feature_1 missing
        detector.detect(df1)
        # Should not raise, feature_1 skipped
        result = detector.detect(df2)
        assert isinstance(result, bool)

    def test_update_baseline_refreshes_stats(self):
        """update_baseline() should reset drift detection anchor point."""
        detector = DriftDetector(threshold=0.2)
        df_old  = pd.DataFrame({"feature_0": [1.0, 1.0]})
        df_new  = pd.DataFrame({"feature_0": [10.0, 10.0]})

        detector.detect(df_old)              # set baseline at 1.0
        assert detector.detect(df_new) is True   # drift from 1→10

        detector.update_baseline(df_new)     # reset baseline to 10.0
        assert detector.detect(df_new) is False  # no drift from 10→10


# ── parse_batch tests ──────────────────────────────────────────────────────────

class TestParseBatch:

    def test_parse_batch_produces_correct_columns(self):
        """parse_batch should create feature_0, feature_1, label columns."""
        raw = [
            {"features": [1.4, 2.3], "label": 1},
            {"features": [0.5, 1.1], "label": 0},
        ]
        df = parse_batch(raw)
        assert list(df.columns) == ["feature_0", "feature_1", "label"]

    def test_parse_batch_correct_row_count(self):
        """parse_batch should produce one row per record."""
        raw = [{"features": [i, i + 1], "label": i % 2} for i in range(10)]
        df = parse_batch(raw)
        assert len(df) == 10

    def test_parse_batch_correct_values(self):
        """Values should be preserved exactly after parsing."""
        raw = [{"features": [1.234, 5.678], "label": 1}]
        df = parse_batch(raw)
        assert pytest.approx(df["feature_0"][0]) == 1.234
        assert pytest.approx(df["feature_1"][0]) == 5.678
        assert df["label"][0] == 1

    def test_parse_batch_handles_variable_feature_count(self):
        """parse_batch should work with any number of features."""
        raw = [{"features": [1.0, 2.0, 3.0, 4.0], "label": 0}]
        df = parse_batch(raw)
        assert "feature_3" in df.columns
        assert len(df.columns) == 5   # 4 features + label

    def test_parse_batch_label_is_integer(self):
        """label column should be integer dtype."""
        raw = [{"features": [1.0], "label": 1}, {"features": [2.0], "label": 0}]
        df = parse_batch(raw)
        assert df["label"].dtype in [int, "int64"]


# ── save_data tests ────────────────────────────────────────────────────────────

class TestSaveData:

    def test_save_data_creates_csv(self, tmp_path, monkeypatch):
        """save_data should create a CSV file at DATA_PATH."""
        import ingestion.ingestion as ing
        csv_path = str(tmp_path / "records.csv")
        monkeypatch.setattr(ing, "DATA_PATH", csv_path)

        df = pd.DataFrame({"feature_0": [1.0], "feature_1": [2.0], "label": [1]})
        ing.save_data(df)

        assert os.path.exists(csv_path)
        loaded = pd.read_csv(csv_path)
        assert list(loaded.columns) == ["feature_0", "feature_1", "label"]
        assert len(loaded) == 1

    def test_save_data_appends_on_second_call(self, tmp_path, monkeypatch):
        """save_data called twice should append rows, not overwrite."""
        import ingestion.ingestion as ing
        csv_path = str(tmp_path / "records.csv")
        monkeypatch.setattr(ing, "DATA_PATH", csv_path)

        df = pd.DataFrame({"feature_0": [1.0], "label": [1]})
        ing.save_data(df)
        ing.save_data(df)

        loaded = pd.read_csv(csv_path)
        assert len(loaded) == 2


# ── schema change detection tests ─────────────────────────────────────────────

class TestSchemaChange:

    def test_schema_change_detected_when_feature_added(self):
        changed, diff = detect_schema_change(2, 3)
        assert changed is True
        assert diff == 1

    def test_schema_change_detected_when_feature_removed(self):
        changed, diff = detect_schema_change(3, 1)
        assert changed is True
        assert diff == -2

    def test_schema_change_not_detected_on_first_batch(self):
        changed, diff = detect_schema_change(None, 2)
        assert changed is False
        assert diff == 0

