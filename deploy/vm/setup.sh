#!/usr/bin/env bash
# One-time setup of the production VM (Ubuntu 24.04, run as root, e.g. via `az vm run-command`).
#   bash setup.sh <github_repo_url> <dagshub_user> <dagshub_token> <public_host>
set -euo pipefail
export HOME=${HOME:-/root}   # az vm run-command runs without HOME (git needs it)
REPO_URL=$1; DH_USER=$2; DH_TOKEN=$3; PUBLIC_HOST=$4
R=/opt/selfheal-mlops
export DEBIAN_FRONTEND=noninteractive
# 4 GB VMs: add swap so a retraining job cannot freeze the whole stack
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  grep -q /swapfile /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
apt-get update -y -q && apt-get install -y -q git jq curl python3-venv
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sh
[ -x /opt/dvc/bin/dvc ] || { python3 -m venv /opt/dvc && /opt/dvc/bin/pip install -q "dvc[s3]==3.67.1"; }
ln -sf /opt/dvc/bin/dvc /usr/local/bin/dvc
git config --global --add safe.directory '*'
[ -d $R/.git ] || git clone -q "$REPO_URL" $R
cd $R
dvc remote modify origin --local auth basic
dvc remote modify origin --local user "$DH_USER"
dvc remote modify origin --local password "$DH_TOKEN"
[ -f deploy/.env ] || sed "s/^PUBLIC_HOST=.*/PUBLIC_HOST=${PUBLIC_HOST}/" deploy/.env.example > deploy/.env
# pull-based continuous deployment: every 2 minutes, deploy master only if its CI gates passed
echo "*/2 * * * * root REPO_DIR=$R bash $R/deploy/vm/autodeploy.sh >> /var/log/selfheal-autodeploy.log 2>&1" > /etc/cron.d/selfheal-autodeploy
chmod 644 /etc/cron.d/selfheal-autodeploy
REPO_DIR=$R bash $R/deploy/vm/deploy.sh
