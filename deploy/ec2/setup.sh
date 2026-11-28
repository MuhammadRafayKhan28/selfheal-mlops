#!/usr/bin/env bash
# One-time setup of an Ubuntu 22.04/24.04 EC2 instance (t3.medium or larger, 20 GB disk).
# Security group inbound: 22 (your IP), 8501 (UI), 8000 (API), 3000 (Grafana), 9090 (Prometheus), 5000 (MLflow).
#
#   ssh ubuntu@<ip>
#   curl -fsSL https://raw.githubusercontent.com/<you>/<repo>/main/deploy/ec2/setup.sh -o setup.sh
#   REPO_URL=https://github.com/<you>/<repo>.git DAGSHUB_USER=<user> DAGSHUB_TOKEN=<token> bash setup.sh
set -euo pipefail
: "${REPO_URL:?set REPO_URL}" "${DAGSHUB_USER:?set DAGSHUB_USER}" "${DAGSHUB_TOKEN:?set DAGSHUB_TOKEN}"

sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git python3-pip python3-venv
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi
python3 -m venv ~/dvc-venv && ~/dvc-venv/bin/pip install -q "dvc[s3]==3.67.1"
sudo ln -sf ~/dvc-venv/bin/dvc /usr/local/bin/dvc

[ -d ~/selfheal-mlops ] || git clone "$REPO_URL" ~/selfheal-mlops
cd ~/selfheal-mlops
dvc remote modify origin --local auth basic
dvc remote modify origin --local user "$DAGSHUB_USER"
dvc remote modify origin --local password "$DAGSHUB_TOKEN"

PUBLIC_HOST=$(curl -fs http://checkip.amazonaws.com || hostname -I | awk '{print $1}')
[ -f deploy/.env ] || sed "s/^PUBLIC_HOST=.*/PUBLIC_HOST=${PUBLIC_HOST}/" deploy/.env.example > deploy/.env
echo "setup done. Log out and back in (docker group), then run: bash ~/selfheal-mlops/deploy/ec2/deploy.sh"
