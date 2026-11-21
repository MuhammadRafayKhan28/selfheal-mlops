#!/usr/bin/env bash
# One command to reproduce Deliverable 1 (data validation -> splits -> baselines -> LightGBM -> registry).
#
#   ./reproduce.sh              real Sparkov data (dvc pull, or Kaggle download as fallback)
#   ./reproduce.sh --synthetic  quick smoke test on generated Sparkov-schema data (no DVC/Kaggle)
#
# Results: reports/metrics.json, reports/mlflow_*.{csv,json,md}, MLflow store in ./mlflow.db
# Browse:  mlflow ui --backend-store-uri sqlite:///mlflow.db   ->  http://localhost:5000
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${1:-}" == "--synthetic" ]]; then
  echo "==> SYNTHETIC smoke test (not the submitted metrics)"
  python -m selfheal.data.synthetic --rows-per-month 20000 --out data/raw/synthetic.csv
  python -m selfheal.validation raw --raw data/raw/synthetic.csv
  python -m selfheal.data.prepare --raw data/raw/synthetic.csv --rows-per-month 20000
  python -m selfheal.validation processed
  python -m selfheal.splits
  python -m selfheal.train_pipeline
  python scripts/export_mlflow.py
  exit 0
fi

echo "==> 1/4 fetching versioned raw data"
if [[ ! -f data/raw/fraudTrain.csv || ! -f data/raw/fraudTest.csv ]]; then
  if [[ -f data/raw/fraudTrain.csv.dvc ]] && dvc pull data/raw/fraudTrain.csv.dvc data/raw/fraudTest.csv.dvc; then
    echo "pulled raw data from the DVC remote"
  else
    echo "DVC remote not reachable - downloading from Kaggle (needs KAGGLE_USERNAME/KAGGLE_KEY)"
    python -m selfheal.data.download
  fi
fi

echo "==> 2/4 running the DVC pipeline (validate_raw -> prepare -> validate_processed -> split -> train)"
dvc repro --force

echo "==> 3/4 metrics (full table: dvc metrics show)"
python - <<'PY'
import json
m = json.load(open("reports/metrics.json"))
rows = [(n, b["val_pr_auc"], b["test_pr_auc"]) for n, b in m["baselines"].items()]
rows.append((f"lightgbm (registered v{m['primary']['registered_version']})", m["primary"]["val_pr_auc"], m["primary"]["test_pr_auc"]))
print(f"{'model':<34}{'val PR-AUC':>12}{'test PR-AUC':>13}")
for n, v, t in rows:
    print(f"{n:<34}{v:>12.4f}{t:>13.4f}")
PY

echo "==> 4/4 exporting MLflow runs + registered model"
python scripts/export_mlflow.py
echo "done. MLflow UI: mlflow ui --backend-store-uri sqlite:///mlflow.db"
