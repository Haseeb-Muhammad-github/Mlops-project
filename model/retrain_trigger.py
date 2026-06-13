"""
retrain_trigger.py
------------------
Auto-retraining orchestration for the MLOps pipeline.

Triggers retraining when ANY of these conditions are detected:
  1. model_accuracy drops below ACCURACY_THRESHOLD (0.80)
  2. Distribution drift detected in incoming data
  3. Schema change (feature added or removed)

When retraining occurs:
  - Increments retrain_count_total Prometheus counter
  - Logs the reason clearly
  - Calls train() on the latest accumulated CSV data
  - Sends a Slack notification with the result
  - Returns the new model version number

This module is called by ingestion.py after each poll cycle.

Usage (standalone test):
    python -m model.retrain_trigger
"""

import os
import glob
import logging
import requests

import joblib
from dotenv import load_dotenv

from model.train import train, get_latest_version

# ── Environment ────────────────────────────────────────────────────────────────
load_dotenv()

DATA_PATH  = os.getenv("DATA_PATH",           "data/records.csv")
ACC_THRESH = float(os.getenv("ACCURACY_THRESHOLD", 0.80))
SLACK_URL  = os.getenv("SLACK_WEBHOOK_URL", "")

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
from exporter.metrics import RETRAIN_COUNT_TOTAL as RETRAIN_TOTAL


# ── Helpers ────────────────────────────────────────────────────────────────────

def _send_slack(msg: str) -> None:
    """Post message to Slack. Silently skips if webhook not configured."""
    if not SLACK_URL:
        return
    try:
        resp = requests.post(SLACK_URL, json={"text": msg}, timeout=5)
        if resp.status_code != 200:
            log.warning("[retrain] Slack responded %s: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.warning("[retrain] Slack notification failed: %s", exc)


def get_current_accuracy() -> float:
    """
    Load the latest model artifact and return its stored validation accuracy.
    Returns 1.0 (safe default) if no model exists yet.
    """
    files = glob.glob("model/model_v*.pkl")
    if not files:
        log.info("[retrain] No existing model found — will train fresh.")
        return 1.0   # no model yet, don't trigger retrain on accuracy

    # Pick the highest version
    latest = max(files, key=lambda f: int(os.path.basename(f).split("_v")[1].split(".")[0]))
    try:
        artifact = joblib.load(latest)
        acc = artifact.get("accuracy", 1.0)
        log.info("[retrain] Current model: %s  accuracy=%.4f", latest, acc)
        return acc
    except Exception as exc:
        log.warning("[retrain] Could not load model %s: %s", latest, exc)
        return 1.0


# ── Core function ──────────────────────────────────────────────────────────────

def retrain_if_needed(
    current_acc: float,
    drift_detected: bool,
    schema_changed: bool,
) -> int:
    """
    Evaluate conditions and retrain if any trigger is met.

    Args:
        current_acc:    Latest validation accuracy of the deployed model.
        drift_detected: True if distribution drift was flagged this cycle.
        schema_changed: True if feature count changed this cycle.

    Returns:
        The model version number (new if retrained, current if not).
    """
    reasons = []

    if current_acc < ACC_THRESH:
        reasons.append(f"accuracy={current_acc:.4f} < {ACC_THRESH}")

    if drift_detected:
        reasons.append("distribution_drift_detected")

    if schema_changed:
        reasons.append("schema_changed")

    current_version = get_latest_version()

    if not reasons:
        log.info("[retrain] No retrain needed (acc=%.4f, drift=%s, schema_changed=%s)",
                 current_acc, drift_detected, schema_changed)
        return current_version

    # ── Trigger retraining ─────────────────────────────────────────────────────
    log.warning("[retrain] Retraining triggered! Reasons: %s", ", ".join(reasons))
    RETRAIN_TOTAL.inc()

    new_version = current_version + 1
    log.info("[retrain] Training model version %d on %s ...", new_version, DATA_PATH)

    try:
        new_acc = train(data_path=DATA_PATH, version=new_version)

        msg = (
            f":arrows_counterclockwise: *Model Retrained Successfully*\n"
            f">*Version:* v{new_version}\n"
            f">*New Accuracy:* {new_acc:.4f}\n"
            f">*Reasons:* {', '.join(reasons)}\n"
            f">*Data:* {DATA_PATH}"
        )
        _send_slack(msg)
        log.info("[retrain] Retrain complete — v%d  accuracy=%.4f", new_version, new_acc)
        return new_version

    except Exception as exc:
        err_msg = (
            f":x: *Retraining Failed*\n"
            f">*Version attempted:* v{new_version}\n"
            f">*Error:* {exc}\n"
            f">*Reasons were:* {', '.join(reasons)}"
        )
        _send_slack(err_msg)
        log.error("[retrain] Retraining failed: %s", exc, exc_info=True)
        return current_version   # fall back to previous version


# ── Entry point (standalone test) ─────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Running retrain_trigger standalone test ...")
    acc = get_current_accuracy()
    # Simulate: force retrain by pretending accuracy is low
    result_version = retrain_if_needed(
        current_acc=0.70,        # below threshold → triggers retrain
        drift_detected=False,
        schema_changed=False,
    )
    print(f"\nRetrain trigger test complete — model version now: {result_version}")
