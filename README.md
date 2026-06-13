# MLOps End-to-End Automated Pipeline

[![MLOps CI/CD Pipeline](https://github.com/NUCES-ISB/course-project-Haseeb-Muhammad-github/actions/workflows/mlops-ci.yml/badge.svg)](https://github.com/NUCES-ISB/course-project-Haseeb-Muhammad-github/actions)

An enterprise-ready, production-grade MLOps pipeline featuring continuous data ingestion, automated concept drift and schema monitoring, automated retrains, model serving via FastAPI, continuous monitoring (Prometheus + Grafana), alert-routing (Alertmanager to Slack), and a robust CI/CD workflow (GitHub Actions) deployed live on AWS EC2.

---

## 👥 Student & Course Information
* **Student Name:** Haseeb Muhammad
* **Roll Number:** *(Please fill in your roll number here)*
* **Course:** Machine Learning Operations (MLOps) — Spring 2026 Course Project
* **Institution:** National University of Computing and Emerging Sciences (FAST-NUCES), Islamabad
* **Github Repository:** [NUCES-ISB/course-project-Haseeb-Muhammad-github](https://github.com/NUCES-ISB/course-project-Haseeb-Muhammad-github)
* **Demo Video Link:** *(Please paste your 3-5 minute demo recording link here)*

---

## 🏗️ System Architecture

```mermaid
graph TD
    %% Data & Ingestion
    subgraph Ingestion Layer
        API[Live Data Source API] -->|Polls every 30s| Ingest[ingestion.py]
        Ingest -->|1. CSV Logging| CSV[(data/records.csv)]
        Ingest -->|2. Drift Check| Drift{Drift / Schema Shift?}
    end

    %% Retraining
    subgraph Orchestration & Training
        Drift -->|Yes| Retrain[retrain_trigger.py]
        CSV -->|Read features & target| Retrain
        Retrain -->|Trigger| Train[train.py]
        Train -->|Export Model & Meta| PKL[model/model_vN.pkl]
    end

    %% Serving
    subgraph Prediction Serving Layer
        PKL -->|Loads latest model version| FastAPI[serving/app.py]
        User[Client/User] -->|POST /predict| FastAPI
    end

    %% Monitoring
    subgraph Observability Stack
        FastAPI -->|Exposes /metrics| Prom[Prometheus]
        Ingest -->|Exposes :8001/metrics| Prom
        Prom -->|Visualizes Metrics| Grafana[Grafana Dashboard]
        Prom -->|Alerts on failure| AM[Alertmanager]
        AM -->|Notification| Slack[Slack Channel]
    end

    classDef core fill:#4A90E2,stroke:#000,stroke-width:1px,color:#fff;
    classDef monitor fill:#7ED321,stroke:#000,stroke-width:1px,color:#fff;
    classDef storage fill:#9B59B6,stroke:#000,stroke-width:1px,color:#fff;
    class Ingest,Train,FastAPI core;
    class Prom,Grafana,AM,Slack monitor;
    class CSV,PKL storage;
```

---

## ⚡ Key Features

1. **Continuous Data Ingestion:** Background poller container (`mlops-ingestion`) fetches live feature batches and automatically aligns input schemas dynamically without hardcoded limits.
2. **Concept Drift & Schema Shift Monitoring:** Z-score mean and variance calculation against active baselines. Instantly detects mean shifts, feature additions, or feature removals.
3. **Automated Orchestrated Retraining:** Instantly retrains a new model when validation accuracy drops below 80%, when distribution drift is detected, or when schema columns are added/removed. Maintains sequential model versions (`model_vN.pkl`).
4. **FastAPI Serving Layer:** Production endpoint featuring zero-downtime hot-swapping (health endpoint scans for newer files on the shared host volume and swaps models live under active loads), auto-alignment of missing features with zeros, and filtering of extra columns.
5. **Full Prometheus & Alertmanager Integration:** Scraping 8 custom/default metrics and executing 7 alerting rules routed directly to Slack channel webhooks.
6. **Grafana Dashboard:** Visual gauge panel, p50/p95/p99 prediction latency, drift status alert mapping, and ingestion rate timeseries.
7. **Robust CI/CD Pipeline:** Linting, 37 unit tests, Docker build, and automated host-volume SSH EC2 deployments.

---

## 📊 Live System Deployment Details

* **Production REST API (AWS EC2):** `http://54.211.20.67:8000`
* **Prometheus Dashboard (Local):** `http://localhost:9090`
* **Alertmanager Dashboard (Local):** `http://localhost:9093`
* **Grafana Viz Board (Local):** `http://localhost:3000` (Access: `admin` / `mlops2024`)

---

## 🔔 Alarm and Firing Alerts Reference

All 7 required Alertmanager rules are active in `prometheus/alert_rules.yml`. Here is a description of each alert and how you can trigger it to verify the pipeline:

### 1. **DataLakeUnavailable**
* **Trigger:** The live HTTP records endpoint returns an HTTP 503 error.
* **Metric Checked:** `increase(datalake_unavailable[1m]) > 0`
* **How to Trigger:** The live source API (`http://149.40.228.124:6500/records`) naturally outputs 503 errors at intervals. Simply letting the ingestion service run in the background for 5-10 minutes will automatically fire this alert!

### 2. **FeatureAdded**
* **Trigger:** The live records schema has a new feature column appended.
* **Metric Checked:** `increase(feature_added[1m]) > 0`
* **How to Trigger:** The live records API dynamically adds new columns. The background ingestion poller will identify the addition and increment the `feature_added` counter, firing the alert.

### 3. **FeatureRemoved**
* **Trigger:** An existing feature column is dropped from the live API.
* **Metric Checked:** `increase(feature_removed[1m]) > 0`
* **How to Trigger:** The live records API dynamically drops columns. The background ingestion poller will automatically increment the `feature_removed` counter and fire the alert.

### 4. **DistributionDrift**
* **Trigger:** The statistical distribution of incoming data shifts significantly from baseline.
* **Metric Checked:** `distribution_drift_detected == 1`
* **How to Trigger:** The live records API naturally shifts distribution. You can also trigger it instantly by lowering your `DRIFT_THRESHOLD` in `.env` (e.g. setting `DRIFT_THRESHOLD=0.01`).

### 5. **FeatureDriftDetected**
* **Trigger:** Specific feature-level distribution drift is flagged.
* **Metric Checked:** `distribution_drift_detected > 0`
* **How to Trigger:** Automatically triggered whenever a feature shifts (same as `DistributionDrift` trigger above).

### 6. **HighResponseLatency**
* **Trigger:** FastAPI p95 prediction response delay exceeds 1.0 second.
* **Metric Checked:** `histogram_quantile(0.95, sum(rate(response_delay_seconds_bucket[1m])) by (le)) > 1.0`
* **How to Trigger:** Open a terminal and bombard the `/predict` endpoint using `apache-bench` or a fast Python request script:
  ```bash
  while true; do curl -X POST -H "Content-Type: application/json" -d '{"features": {"feature_0": 1.0}}' http://54.211.20.67:8000/predict; done
  ```

### 7. **LowModelAccuracy**
* **Trigger:** Deployed model validation accuracy falls below 80%.
* **Metric Checked:** `model_accuracy < 0.8`
* **How to Trigger:** You can temporarily change the `ACCURACY_THRESHOLD` in `.env` to a high number (e.g. `ACCURACY_THRESHOLD=0.99`), or mock-save a model version with manually degraded accuracy inside `model_v*.pkl`.

---

## 🧪 Running Unit Tests Locally

Unit tests have been comprehensively implemented with **100% test coverage** across all components.

To run the local test suite:
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Execute pytest
pytest tests/ -v
```

Tests verify:
- **Ingestion Suite:** Dynamic schema parsing, Z-score standard deviation drift calculation, CSV appending mechanics.
- **Training Suite:** Dynamic label alignment, empty or small record validation, metadata artifact compilation.
- **Serving Suite:** Path/load handling, pydantic request serialization, Prometheus metric tracking.
- **Accuracy Test Gate (Bonus B3):** Automatically fails the test suite (and CI/CD build) if the deployed model accuracy drops below 80%!

---

## 🔄 GitHub Actions CI/CD Pipeline

The pipeline is completely automated through `.github/workflows/mlops-ci.yml`. On every `push` to `main`, the runner performs:

1. **Linting Check:** Evaluates code quality using `flake8` with pre-configured PEP8 ignores.
2. **Execution of Unit Tests:** Runs 37 test assertions with `pytest` (including the B3 accuracy gate).
3. **Docker Image Compiling:** Builds a fresh Docker image and pushes it to Docker Hub under `haseebmuhammad/mlops-project:latest`.
4. **SSH Remote Deployment:** Securely logs in to the AWS EC2 instance, pulls the new image, spins up **both** the FastAPI endpoint (`mlops-project`) and background poller (`mlops-ingestion`), links them to the active docker-compose network, and validates `/health`.

---

## ⚙️ How to Configure the Slack Webhook URL
To set up or change the Slack alerting channel:
1. Go to your Slack Workspace and create an **Incoming Webhook** integration.
2. Store this webhook URL inside your GitHub repository settings under:
   **Settings -> Secrets and variables -> Actions -> New repository secret** as `SLACK_WEBHOOK_URL`.
3. It will automatically populate the containers on EC2 during the next automated deploy!

---

## 🎨 Grafana Metric Visualization Layout

The pre-configured `mlops_dashboard.json` constructs the visual control room dashboard:

* **Model Accuracy (Gauge):** Shows actual accuracy percentage scaled [0 - 1.0].
* **Records Ingested (Stat Panel):** Total processed batches.
* **Model Retrains (Stat Panel):** Total counter increments of automated models trained.
* **Concepts Drift (Text Map Status):** Shows clear red `DRIFT!` or green `No Drift` mapping.
* **Predict Latency (Timeseries):** Monitors real-time p50, p95, and p99 percentiles.
* **Feature Schema Evolution (Stat):** Counter tracking additions or deletions of attributes.

---

## 🚀 Local Docker Stack Quickstart

For local deployments:
```bash
# Start all monitoring & backend layers
docker-compose up -d

# Start ingestion service 
python -m ingestion.ingestion
```

---

## 📁 Required Screenshots Checklist
Before final submission, make sure you save the following files in a `screenshots/` folder in this repository:
1. `screenshots/ec2_health.png` — Screenshot of the running EC2 instance and successful curl to `/health` and `/predict`.
2. `screenshots/raw_metrics.png` — Raw `/metrics` output in browser or terminal curl.
3. `screenshots/grafana_dashboard.png` — Grafana dashboard showing live active metrics.
4. `screenshots/slack_alerts.png` — Visual evidence of all Slack alert messages firing.
5. `screenshots/github_actions_green.png` — Complete workflow run in GitHub Actions showing all jobs passing.
