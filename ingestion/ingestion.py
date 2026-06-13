"""
ingestion.py
------------
Polls the live API endpoint every POLL_INTERVAL seconds and:

  1. Parses each batch of records into a flat DataFrame.
  2. Appends records to a local CSV file (DATA_PATH).
  3. Monitors schema changes (feature count added / removed).
  4. Detects distribution drift via DriftDetector.
  5. Handles HTTP 503 responses gracefully.
  6. Fires Prometheus metrics for all events.
  7. Sends Slack notifications on key events.

Real API format (confirmed by live inspection):
    GET http://149.40.228.124:6500/records
    Response: [{"features": [float, float], "label": 0|1}, ...]
    - 10 records per batch
    - Schema drift = len(features) changes between batches
    - 503 errors occur randomly to simulate downtime

Environment variables (loaded from .env):
    API_ENDPOINT       - URL to poll
    POLL_INTERVAL      - seconds between polls (default 30)
    DRIFT_THRESHOLD    - Z-score threshold (default 0.2)
    DATA_PATH          - CSV output path (default data/records.csv)
    SLACK_WEBHOOK_URL  - Slack incoming webhook
"""

import os
import time
import logging

import requests
import pandas as pd
from dotenv import load_dotenv
from prometheus_client import start_http_server

from ingestion.drift_detector import DriftDetector
from model.retrain_trigger import retrain_if_needed, get_current_accuracy
from model.train import get_latest_version
from exporter.metrics import (
    RECORDS_PROCESSED_TOTAL as RECORDS_TOTAL,
    DATALAKE_UNAVAILABLE as DATALAKE_UNAVAIL,
    FEATURE_ADDED,
    FEATURE_REMOVED,
    DISTRIBUTION_DRIFT_DETECTED as DRIFT_DETECTED,
)

# ── Load environment ───────────────────────────────────────────────────────────
load_dotenv()

API_ENDPOINT    = os.getenv("API_ENDPOINT",   "http://149.40.228.124:6500/records")
POLL_INTERVAL   = int(os.getenv("POLL_INTERVAL",   30))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", 0.2))
DATA_PATH       = os.getenv("DATA_PATH",      "data/records.csv")
SLACK_URL       = os.getenv("SLACK_WEBHOOK_URL", "")

# ── Logging setup ──────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/ingestion.log"),
    ],
)
log = logging.getLogger(__name__)

# ── State ──────────────────────────────────────────────────────────────────────
detector         = DriftDetector(threshold=DRIFT_THRESHOLD)
prev_n_features: int | None = None   # tracks feature count for schema monitoring

# Flags reset each poll cycle and passed to retrain_trigger
_drift_flag: bool = False
_schema_flag: bool = False


# ── Helpers ────────────────────────────────────────────────────────────────────

def parse_batch(raw: list) -> pd.DataFrame:
    """
    Convert the raw API JSON list into a flat DataFrame.

    Input  : [{"features": [f0, f1, ...], "label": 0|1}, ...]
    Output : DataFrame with columns [feature_0, feature_1, ..., label]
    """
    rows = []
    for record in raw:
        feats = record["features"]                              # list of floats
        row   = {f"feature_{i}": v for i, v in enumerate(feats)}
        row["label"] = int(record["label"])                    # always 0 or 1
        rows.append(row)
    return pd.DataFrame(rows)


def normalize_api_payload(payload: object) -> list:
    """
    Normalize the API response into a list of record dicts.

    Supports both formats:
      1) List[{"features": [...], "label": 0|1}, ...]
      2) {"schema": [...], "records": [[...], ...]}
    """
    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict) and "records" in payload:
        records = payload.get("records") or []
        normalized = []
        for row in records:
            if not isinstance(row, (list, tuple)):
                continue
            features = row[:-1]
            label = row[-1]
            normalized.append({"features": list(features), "label": int(label)})
        return normalized

    raise ValueError("Unexpected API payload format")


def detect_schema_change(prev_n: int | None, current_n: int) -> tuple[bool, int]:
    """Return (schema_changed, diff) based on feature count."""
    if prev_n is None:
        return False, 0
    return (current_n != prev_n), (current_n - prev_n)


def save_data(df: pd.DataFrame) -> None:
    """Append the batch DataFrame to the local CSV file."""
    os.makedirs(os.path.dirname(DATA_PATH) if os.path.dirname(DATA_PATH) else ".", exist_ok=True)
    write_header = not os.path.exists(DATA_PATH)
    df.to_csv(DATA_PATH, mode="a", header=write_header, index=False)
    log.info("Saved %d rows to %s (header=%s)", len(df), DATA_PATH, write_header)


def send_slack(msg: str) -> None:
    """Post a message to the configured Slack webhook. Silently skips if not set."""
    if not SLACK_URL:
        log.debug("SLACK_WEBHOOK_URL not set — skipping notification.")
        return
    try:
        resp = requests.post(SLACK_URL, json={"text": msg}, timeout=5)
        if resp.status_code != 200:
            log.warning("Slack responded with %s: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.warning("Failed to send Slack message: %s", exc)


# ── Core poll function ─────────────────────────────────────────────────────────

def poll() -> None:
    """
    Single poll cycle:
      - Fetch one batch from the API
      - Handle 503 errors
      - Monitor schema changes
      - Detect drift
      - Persist data
      - Trigger retraining if needed
    """
    global prev_n_features, _drift_flag, _schema_flag

    # Reset per-cycle flags
    _drift_flag  = False
    _schema_flag = False

    try:
        log.info("Polling %s ...", API_ENDPOINT)
        resp = requests.get(API_ENDPOINT, timeout=10)

        # ── 503 handling ───────────────────────────────────────────────────────
        if resp.status_code == 503:
            DATALAKE_UNAVAIL.inc()
            msg = (":warning: *DataLakeUnavailable*\n"
                   "Data source returned HTTP 503. Check API availability.")
            log.warning("HTTP 503 from API — data source unavailable.")
            send_slack(msg)
            return

        resp.raise_for_status()

        # ── Parse batch ────────────────────────────────────────────────────────
        payload = resp.json()
        raw = normalize_api_payload(payload)
        if not raw:
            log.warning("Empty batch received — skipping.")
            return

        df = parse_batch(raw)

        # ── Schema monitoring (feature count change = schema drift) ────────────
        n_features = len(raw[0]["features"])

        schema_changed, diff = detect_schema_change(prev_n_features, n_features)

        if schema_changed:
            _schema_flag = True

            if diff > 0:
                FEATURE_ADDED.inc(diff)
                msg = (f":new: *FeatureAdded*\n"
                       f"+{diff} feature(s) detected in schema "
                       f"(was {prev_n_features}, now {n_features}). "
                       f"Retraining triggered.")
                log.warning("Schema change: +%d feature(s) (total now %d)", diff, n_features)
                send_slack(msg)
            else:
                removed = abs(diff)
                FEATURE_REMOVED.inc(removed)
                msg = (f":x: *FeatureRemoved*\n"
                       f"{removed} feature(s) dropped from schema "
                       f"(was {prev_n_features}, now {n_features}). "
                       f"Retraining triggered.")
                log.warning("Schema change: -%d feature(s) (total now %d)", removed, n_features)
                send_slack(msg)

        prev_n_features = n_features

        # ── Distribution drift detection ───────────────────────────────────────
        feature_cols = [c for c in df.columns if c.startswith("feature_")]
        if detector.detect(df[feature_cols]):
            DRIFT_DETECTED.set(1)
            _drift_flag = True
            msg = (":chart_with_downwards_trend: *DistributionDrift Detected*\n"
                   "Data distribution has shifted beyond threshold. "
                   "Auto-retraining check in progress.")
            log.warning("Distribution drift detected in batch.")
            send_slack(msg)
        else:
            DRIFT_DETECTED.set(0)
            log.info("No drift detected.")

        # ── Persist & count ────────────────────────────────────────────────────
        RECORDS_TOTAL.inc(len(df))
        save_data(df)
        log.info("Batch processed: %d records | features=%d | label counts: %s",
                 len(df), n_features, df["label"].value_counts().to_dict())

        # ── Auto-retraining check ──────────────────────────────────────────────
        current_acc = get_current_accuracy()
        old_version = get_latest_version()
        new_version = retrain_if_needed(
            current_acc=current_acc,
            drift_detected=_drift_flag,
            schema_changed=_schema_flag,
        )
        if new_version > old_version:
            try:
                if os.path.exists(DATA_PATH):
                    clean_df = pd.read_csv(DATA_PATH).dropna()
                    feature_cols = [c for c in clean_df.columns if c.startswith("feature_")]
                    if len(clean_df) > 0 and feature_cols:
                        detector.update_baseline(clean_df[feature_cols])
                        log.info("Drift detector baseline updated to the retrained dataset of %d rows.", len(clean_df))
            except Exception as e:
                log.warning("Could not update drift detector baseline: %s", e)

    except requests.exceptions.Timeout:
        log.error("Request timed out — will retry next cycle.")
    except requests.exceptions.ConnectionError:
        log.error("Connection error — API may be unreachable.")
    except Exception as exc:
        log.error("Unexpected error during poll: %s", exc, exc_info=True)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 60)
    log.info("Ingestion service starting")
    log.info("  API_ENDPOINT  : %s", API_ENDPOINT)
    log.info("  POLL_INTERVAL : %ds", POLL_INTERVAL)
    log.info("  DRIFT_THRESH  : %s", DRIFT_THRESHOLD)
    log.info("  DATA_PATH     : %s", DATA_PATH)
    log.info("  Prometheus    : http://localhost:8001/metrics")
    log.info("=" * 60)

    # Expose Prometheus metrics on a separate port (8001) so it doesn't
    # conflict with the model-serving API (port 8000)
    start_http_server(8001)

    while True:
        poll()
        log.info("Sleeping %ds before next poll ...", POLL_INTERVAL)
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
