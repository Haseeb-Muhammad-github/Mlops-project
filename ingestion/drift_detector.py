"""
drift_detector.py
-----------------
Detects distribution drift on the numeric feature columns coming from the
live API (http://149.40.228.124:6500/records).

Each API record has the form:
    {"features": [float, float, ...], "label": 0|1}

After ingestion converts them to a flat DataFrame the columns are:
    feature_0, feature_1, ..., label

This module operates on the feature_* columns only.
"""

import numpy as np
import pandas as pd


class DriftDetector:
    """
    Detects distribution drift using a Z-score approach.

    The first batch seen becomes the baseline.  For every subsequent
    batch, the per-feature mean is compared to the baseline mean.
    If |z| > threshold for ANY feature, drift is flagged.

    threshold (float): how many baseline std-devs a shift must exceed
                       to count as drift (default 0.2 — sensitive).
    """

    def __init__(self, threshold: float = 0.2):
        self.threshold = threshold
        self.baseline: dict = {}   # {col: {"mean": float, "std": float}}

    # ------------------------------------------------------------------
    def set_baseline(self, df: pd.DataFrame) -> None:
        """
        Establish baseline statistics from the first batch.
        Call this once before calling detect().
        """
        for col in df.select_dtypes(include=[np.number]).columns:
            self.baseline[col] = {
                "mean": float(df[col].mean()),
                "std":  float(max(df[col].std(), 1e-6)),   # avoid division by 0
            }

    # ------------------------------------------------------------------
    def detect(self, df: pd.DataFrame) -> bool:
        """
        Returns True if any feature's batch mean has shifted more than
        threshold * baseline_std compared to the baseline mean.

        On the very first call the batch IS the baseline — returns False.
        """
        if not self.baseline:
            self.set_baseline(df)
            return False

        for col, stats in self.baseline.items():
            if col not in df.columns:
                continue   # column may be absent during schema drift; handled separately
            z = abs(df[col].mean() - stats["mean"]) / stats["std"]
            if z > self.threshold:
                return True

        return False

    # ------------------------------------------------------------------
    def update_baseline(self, df: pd.DataFrame) -> None:
        """
        Optionally refresh the baseline after a retrain cycle so drift
        detection stays meaningful over the long run.
        """
        self.set_baseline(df)
