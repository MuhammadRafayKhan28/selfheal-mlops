#!/usr/bin/env bash
# Called by GitHub Actions after all gates pass (or manually):  bash deploy/ec2/deploy.sh [git-sha]
set -euo pipefail
cd ~/selfheal-mlops
BRANCH=$(git rev-parse --abbrev-ref HEAD)
git fetch --all --quiet
git reset --hard "${1:-origin/$BRANCH}"
# DVC-versioned artefacts: D1 champion (bootstraps the registry), stream months for the simulator,
# splits for the fixed test set
dvc pull models/champion.pkl data/processed data/splits
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build --remove-orphans
for i in $(seq 1 40); do
  curl -fs http://localhost:8000/health && { echo; echo "deployed $(git rev-parse --short HEAD)"; exit 0; }
  sleep 5
done
echo "API did not become healthy"; docker compose -f deploy/docker-compose.yml logs --tail 50 api worker; exit 1
