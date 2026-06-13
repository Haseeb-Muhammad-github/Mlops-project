#!/bin/bash
# deploy/deploy.sh
# ─────────────────────────────────────────────────────────────────────────────
# Automated deployment script for the MLOps inference API + ingestion service.
#
# Deploys ONLY mlops-project and mlops-ingestion to EC2.
# Monitoring stack (Prometheus, Grafana, AlertManager) runs locally.
#
# Usage (local):
#   export DOCKER_USERNAME=yourdockerhubuser
#   export EC2_HOST=1.2.3.4
#   export EC2_USER=ubuntu
#   export EC2_KEY_PATH=~/.ssh/your-key.pem
#   export SLACK_WEBHOOK_URL=https://hooks.slack.com/...
#   ./deploy/deploy.sh
#
# Called automatically by GitHub Actions CI/CD pipeline.
# ─────────────────────────────────────────────────────────────────────────────

set -e   # exit immediately on any error

# ── Required variables ────────────────────────────────────────────────────────
: "${DOCKER_USERNAME:?ERROR: DOCKER_USERNAME is not set}"
: "${EC2_HOST:?ERROR: EC2_HOST is not set}"
: "${EC2_USER:?ERROR: EC2_USER is not set}"

IMAGE="${DOCKER_USERNAME}/mlops-project"
TAG="latest"
FULL_IMAGE="${IMAGE}:${TAG}"

echo "========================================"
echo "  MLOps Deployment Script (EC2-only)"
echo "  Image : ${FULL_IMAGE}"
echo "  Target: ${EC2_USER}@${EC2_HOST}"
echo "========================================"

# ── Step 1: Build Docker image ────────────────────────────────────────────────
echo ""
echo "[1/5] Building Docker image..."
docker build -t "${FULL_IMAGE}" .
echo "      Build complete."

# ── Step 2: Push to Docker Hub ────────────────────────────────────────────────
echo ""
echo "[2/5] Pushing image to Docker Hub..."
docker push "${FULL_IMAGE}"
echo "      Push complete."

# ── Step 3: Copy docker-compose.ec2.yml to EC2 ───────────────────────────────
echo ""
echo "[3/5] Copying compose file to EC2..."

SSH_OPTS="-o StrictHostKeyChecking=no"
if [ -n "${EC2_KEY_PATH}" ]; then
    SSH_OPTS="${SSH_OPTS} -i ${EC2_KEY_PATH}"
fi

scp ${SSH_OPTS} docker-compose.ec2.yml "${EC2_USER}@${EC2_HOST}:~/docker-compose.yml"
echo "      Compose file copied."

# ── Step 4: SSH into EC2 and deploy ──────────────────────────────────────────
echo ""
echo "[4/5] Deploying to EC2 (${EC2_HOST})..."

ssh ${SSH_OPTS} "${EC2_USER}@${EC2_HOST}" << REMOTE
    set -e
    echo "  [EC2] Pulling latest image..."
    docker pull ${FULL_IMAGE}

    echo "  [EC2] Creating data/model directories..."
    mkdir -p ~/mlops_data ~/mlops_model

    echo "  [EC2] Stopping old containers (if running)..."
    docker compose -f ~/docker-compose.yml down 2>/dev/null || true

    echo "  [EC2] Starting mlops-project + mlops-ingestion..."
    export SLACK_WEBHOOK_URL="${SLACK_WEBHOOK_URL}"
    docker compose -f ~/docker-compose.yml up -d

    echo "  [EC2] Waiting for containers to start..."
    sleep 5

    echo "  [EC2] Verifying health endpoint..."
    curl -f http://localhost:8000/health
    echo ""

    echo "  [EC2] Container status:"
    docker ps
    echo "  [EC2] Deployment successful!"
REMOTE

# ── Step 5: Verify from outside ───────────────────────────────────────────────
echo ""
echo "[5/5] Verifying public endpoint..."
sleep 3
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://${EC2_HOST}:8000/health")
if [ "$HTTP_CODE" = "200" ]; then
    echo "      /health returned 200 OK ✅"
else
    echo "      WARNING: /health returned ${HTTP_CODE} (container may still be starting)"
fi

echo ""
echo "========================================"
echo "  Deployment complete!"
echo "  API:        http://${EC2_HOST}:8000"
echo "  Health:     http://${EC2_HOST}:8000/health"
echo "  Metrics:    http://${EC2_HOST}:8000/metrics"
echo "  Ingestion:  http://${EC2_HOST}:8001/metrics"
echo "  Predict:    POST http://${EC2_HOST}:8000/predict"
echo ""
echo "  Local monitoring (run separately):"
echo "  docker compose -f docker-compose.local.yml up -d"
echo "========================================"
