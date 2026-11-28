#!/usr/bin/env bash
# Deploy one commit:  deploy.sh [git-sha]   (default: origin/master)
set -euo pipefail
R=${REPO_DIR:-/opt/selfheal-mlops}
cd "$R"
git fetch -q origin
git reset -q --hard "${1:-origin/master}"
# DVC-versioned artefacts: D1 champion (bootstraps the registry), stream months (simulator), splits
dvc pull -q models/champion.pkl data/processed data/splits
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build --remove-orphans
for i in $(seq 1 60); do
  if curl -fs http://localhost:8000/health >/dev/null; then
    echo "$(date -Is) deployed $(git rev-parse --short HEAD)"; exit 0
  fi
  sleep 5
done
echo "$(date -Is) API not healthy after deploy"; docker compose -f deploy/docker-compose.yml logs --tail 40 api worker; exit 1
