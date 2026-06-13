"""
exporter/metrics.py
-------------------
Defines ALL 8 required Prometheus metrics for the MLOps project.

Imported by both:
  - serving/app.py      (exposes them at /metrics on EC2)
  - ingestion/ingestion.py  (increments counters during polling)
  - model/retrain_trigger.py (increments retrain counter)

Metric types and descriptions match the project spec exactly:

  Metric Name                  Type       Description
  ---------------------------  ---------  ----------------------------------
  model_accuracy               Gauge      Current validation accuracy (0–1)
  records_processed_total      Counter    Total records ingested from API
  retrain_count_total          Counter    Total model retrains
  distribution_drift_detected  Gauge      1 if drift in latest batch, else 0
  feature_added                Counter    Features added to schema
  feature_removed              Counter    Features removed from schema
  datalake_unavailable         Counter    API 503 response count
  response_delay_seconds       Histogram  /predict call latency in seconds
"""

from prometheus_client import Counter, Gauge, Histogram

# 1. Current model validation accuracy
MODEL_ACCURACY = Gauge(
    "model_accuracy",
    "Current validation accuracy of the deployed model (0.0 to 1.0)"
)

# 2. Total records ingested from the API since startup
RECORDS_PROCESSED_TOTAL = Counter(
    "records_processed_total",
    "Total number of records ingested from the API since startup"
)

# 3. Total number of model retrains
RETRAIN_COUNT_TOTAL = Counter(
    "retrain_count_total",
    "Total number of times the model has been retrained"
)

# 4. Distribution drift flag (1 = drift detected, 0 = no drift)
DISTRIBUTION_DRIFT_DETECTED = Gauge(
    "distribution_drift_detected",
    "Set to 1 when drift is detected in the current batch, 0 otherwise"
)

# 5. Number of features added to the schema since startup
FEATURE_ADDED = Counter(
    "feature_added",
    "Number of features added to the schema since startup"
)

# 6. Number of features removed from the schema since startup
FEATURE_REMOVED = Counter(
    "feature_removed",
    "Number of features removed from the schema since startup"
)

# 7. Number of times the /records endpoint returned 503
DATALAKE_UNAVAILABLE = Counter(
    "datalake_unavailable",
    "Number of times the data source API returned HTTP 503"
)

# 8. Latency of each /predict API call in seconds
RESPONSE_DELAY_SECONDS = Histogram(
    "response_delay_seconds",
    "Latency of each /predict API call in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)
