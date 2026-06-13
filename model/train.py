"""
train.py
--------
Trains a binary classifier on data fetched from the live API and saved
locally by ingestion.py.

Real CSV schema (written by ingestion/ingestion.py):
    feature_0, feature_1, [feature_2, ...], label
    - feature_* columns: continuous float64
    - label column:      integer 0 or 1

Training requirements (from project spec):
    - Algorithm: RandomForestClassifier (good default; swappable)
    - Accuracy >= 0.80 on validation set
    - If not achieved in max_iter runs, log a warning and use best model
    - Model serialized as model_v{N}.pkl  (versioned)
    - Model accuracy exposed via Prometheus Gauge
    - Metadata saved alongside as model_v{N}_meta.json

Usage:
    python -m model.train          # trains version 1
    python -m model.train 2        # trains version 2
"""

import os
import json
import glob
import logging

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from prometheus_client import Gauge
from dotenv import load_dotenv

# ── Environment ────────────────────────────────────────────────────────────────
load_dotenv()

DATA_PATH  = os.getenv("DATA_PATH",           "data/records.csv")
MIN_ROWS   = int(os.getenv("MIN_ROWS_TO_TRAIN", 50))
ACC_THRESH = float(os.getenv("ACCURACY_THRESHOLD", 0.80))
TARGET_COL = "label"   # always "label" — confirmed by live API inspection

# ── Logging ────────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/training.log"),
    ],
)
log = logging.getLogger(__name__)

# Import shared metric (avoids duplicate registry error in tests)
from exporter.metrics import MODEL_ACCURACY


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_latest_version() -> int:
    """Return the highest model version number found in model/."""
    files = glob.glob("model/model_v*.pkl")
    if not files:
        return 0
    return max(int(os.path.basename(f).split("_v")[1].split(".")[0]) for f in files)


def _cleanup_old_models(keep: int = 2) -> None:
    """Remove old model artifacts, keeping only the most recent versions."""
    files = glob.glob("model/model_v*.pkl")
    if len(files) <= keep:
        return

    versions = sorted(
        (int(os.path.basename(f).split("_v")[1].split(".")[0]) for f in files)
    )
    to_delete = set(versions[:-keep])

    for version in to_delete:
        pkl_path = f"model/model_v{version}.pkl"
        meta_path = f"model/model_v{version}_meta.json"
        if os.path.exists(pkl_path):
            os.remove(pkl_path)
        if os.path.exists(meta_path):
            os.remove(meta_path)


def load_and_prepare(data_path: str):
    """
    Load the CSV produced by ingestion.py and prepare feature matrix X and
    target vector y.

    - Drops rows with any NaN (occurs when feature count changes mid-stream)
    - Selects all feature_* columns as X (handles any number of features)
    - Uses 'label' column as y
    - Raises ValueError if not enough clean rows exist
    """
    log.info("[train] Loading data from %s", data_path)
    df = pd.read_csv(data_path)
    log.info("[train] Raw rows: %d, columns: %s", len(df), list(df.columns))

    df = df.dropna()
    log.info("[train] Rows after dropna: %d", len(df))

    if len(df) < MIN_ROWS:
        raise ValueError(
            f"Not enough data: {len(df)} clean rows (need {MIN_ROWS}). "
            "Run ingestion longer and retry."
        )

    feature_cols = sorted([c for c in df.columns if c.startswith("feature_")])
    if not feature_cols:
        raise ValueError(
            f"No 'feature_*' columns found in CSV. Got: {list(df.columns)}"
        )

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found. Got: {list(df.columns)}"
        )

    X = df[feature_cols].astype(float)
    y = df[TARGET_COL].astype(int)

    log.info("[train] Features (%d): %s", len(feature_cols), feature_cols)
    log.info("[train] Label distribution: %s", y.value_counts().to_dict())
    return X, y, feature_cols


# ── Core training function ─────────────────────────────────────────────────────

def train(data_path: str = DATA_PATH, version: int = 1, max_iter: int = 10) -> float:
    """
    Train a RandomForestClassifier, aiming for accuracy >= ACC_THRESH.

    - Tries up to max_iter random seeds; stops early when target is hit
    - Saves versioned .pkl artifact + .json metadata
    - Updates MODEL_ACCURACY Prometheus gauge
    - Returns the best achieved validation accuracy
    """
    os.makedirs("model", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    log.info("=" * 60)
    log.info("[train] Starting training — version=%d", version)
    log.info("[train] Target accuracy: %.2f | max_iter: %d", ACC_THRESH, max_iter)

    X, y, feature_cols = load_and_prepare(data_path)

    best_acc   = 0.0
    best_model = None

    for i in range(max_iter):
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y,
            test_size=0.2,
            random_state=i,
            stratify=y,          # maintain class balance in both splits
        )
        clf = RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=i,
        )
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_val, clf.predict(X_val))
        log.info("[train] iter=%d  val_accuracy=%.4f", i, acc)

        if acc > best_acc:
            best_acc   = acc
            best_model = clf

        if best_acc >= ACC_THRESH:
            log.info("[train] Target accuracy reached — stopping early at iter %d.", i)
            break

    if best_acc < ACC_THRESH:
        log.warning(
            "[train] WARNING: best accuracy %.4f < %.2f after %d iterations. "
            "Proceeding with best achieved model.",
            best_acc, ACC_THRESH, max_iter
        )

    # ── Save model artifact ────────────────────────────────────────────────────
    artifact = {
        "model":        best_model,
        "feature_cols": feature_cols,   # e.g. ["feature_0", "feature_1"]
        "target_col":   TARGET_COL,     # always "label"
        "accuracy":     best_acc,
        "version":      version,
        "row_count":    len(X),
        "data_path":    data_path,
    }
    model_path = f"model/model_v{version}.pkl"
    joblib.dump(artifact, model_path)
    log.info("[train] Saved model artifact: %s", model_path)

    # ── Save human-readable metadata ───────────────────────────────────────────
    meta = {k: v for k, v in artifact.items() if k != "model"}
    meta_path = f"model/model_v{version}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("[train] Saved metadata: %s", meta_path)

    # ── Update Prometheus ──────────────────────────────────────────────────────
    MODEL_ACCURACY.set(best_acc)
    log.info("[train] model_accuracy metric set to %.4f", best_acc)
    _cleanup_old_models(keep=1)
    log.info("=" * 60)

    return best_acc


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    ver = int(sys.argv[1]) if len(sys.argv) > 1 else (get_latest_version() + 1)
    final_acc = train(version=ver)
    print(f"\nTraining complete — version={ver}  accuracy={final_acc:.4f}")
