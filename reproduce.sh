#!/usr/bin/env bash
# One command to reproduce Deliverable 1 (data validation -> splits -> baselines -> LightGBM -> registry).
#
#   ./reproduce.sh              real Sparkov data (dvc pull, or Kaggle download as fallback)
#   ./reproduce.sh --synthetic  quick smoke test on generated Sparkov-schema data (no DVC/Kaggle)
#   ./reproduce.sh --check-env  only show which Python/DVC would be used and verify dependencies
#
# Interpreter: the project's .venv is used when it exists (.venv/bin on Linux/macOS,
# .venv/Scripts on Windows); otherwise python3/python from PATH (CI, Docker).
# Set SELFHEAL_PYTHON=/path/to/python to force a specific interpreter.
#
# Results: reports/metrics.json, reports/mlflow_*.{csv,json,md}, MLflow store in ./mlflow.db
# Browse:  mlflow ui --backend-store-uri sqlite:///mlflow.db   ->  http://localhost:5000
set -euo pipefail
cd "${SELFHEAL_ROOT:-$(dirname "$0")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# ---------------------------------------------------------------- pick the interpreter
runs() { [[ -f "$1" ]] && "$1" -c "import sys" >/dev/null 2>&1; }

PY=""
if [[ -n "${SELFHEAL_PYTHON:-}" ]]; then
  PY="$(command -v "$SELFHEAL_PYTHON" 2>/dev/null || true)"
  if [[ -z "$PY" ]] || ! "$PY" -c "import sys" >/dev/null 2>&1; then
    echo "error: SELFHEAL_PYTHON=$SELFHEAL_PYTHON is not a runnable Python interpreter" >&2
    exit 1
  fi
elif [[ -d .venv ]]; then
  # a .venv mounted from another OS (e.g. a Windows venv inside Docker) will not run: skip it
  for c in "$PWD/.venv/bin/python" "$PWD/.venv/Scripts/python.exe"; do
    if runs "$c"; then PY="$c"; break; fi
  done
  [[ -n "$PY" ]] || echo "note: .venv exists but has no runnable interpreter for this OS - using PATH"
fi
if [[ -z "$PY" ]]; then
  for c in python3 python; do
    if p="$(command -v "$c" 2>/dev/null)" && "$p" -c "import sys" >/dev/null 2>&1; then PY="$p"; break; fi
  done
fi
[[ -n "$PY" ]] || { echo "error: no Python interpreter found (create .venv or set SELFHEAL_PYTHON)" >&2; exit 1; }

# DVC stage commands call plain `python`: put the chosen interpreter's directory first on PATH
# so every stage runs with the same environment.
PY_DIR="$(cd "$(dirname "$PY")" && pwd)"
export PATH="$PY_DIR:$PATH"
case "$PY" in "$PWD/.venv/"*) export VIRTUAL_ENV="$PWD/.venv" ;; esac
dvc() { "$PY" -m dvc "$@"; }

need() {  # need <module...>: fail early with a clear message instead of deep inside a stage
  if ! "$PY" -c "import $(IFS=,; echo "$*")" >/dev/null 2>&1; then
    echo "error: $PY is missing required packages ($*)." >&2
    echo "       install them with:  \"$PY\" -m pip install -r requirements-train.txt" >&2
    exit 1
  fi
}
need pandas numpy pyarrow sklearn lightgbm mlflow yaml
echo "using Python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"

if [[ "${1:-}" == "--check-env" ]]; then
  need dvc
  echo "using DVC:    $("$PY" -m dvc --version) (via $PY -m dvc)"
  echo "stage 'python' resolves to: $(command -v python)"
  exit 0
fi

if [[ "${1:-}" == "--synthetic" ]]; then
  echo "==> SYNTHETIC smoke test (not the submitted metrics)"
  "$PY" -m selfheal.data.synthetic --rows-per-month 20000 --out data/raw/synthetic.csv
  "$PY" -m selfheal.validation raw --raw data/raw/synthetic.csv
  "$PY" -m selfheal.data.prepare --raw data/raw/synthetic.csv --rows-per-month 20000
  "$PY" -m selfheal.validation processed
  "$PY" -m selfheal.splits
  "$PY" -m selfheal.train_pipeline
  "$PY" scripts/export_mlflow.py
  exit 0
fi

need dvc

echo "==> 1/4 fetching versioned raw data"
if [[ ! -f data/raw/fraudTrain.csv || ! -f data/raw/fraudTest.csv ]]; then
  if [[ -f data/raw/fraudTrain.csv.dvc ]] && dvc pull data/raw/fraudTrain.csv.dvc data/raw/fraudTest.csv.dvc; then
    echo "pulled raw data from the DVC remote"
  else
    echo "DVC remote not reachable - downloading from Kaggle (needs KAGGLE_USERNAME/KAGGLE_KEY)"
    "$PY" -m selfheal.data.download
  fi
fi

echo "==> 2/4 running the DVC pipeline (validate_raw -> prepare -> validate_processed -> split -> train)"
dvc repro --force

echo "==> 3/4 metrics (full table: dvc metrics show)"
"$PY" - <<'PY'
import json
m = json.load(open("reports/metrics.json"))
rows = [(n, b["val_pr_auc"], b["test_pr_auc"]) for n, b in m["baselines"].items()]
rows.append((f"lightgbm (registered v{m['primary']['registered_version']})", m["primary"]["val_pr_auc"], m["primary"]["test_pr_auc"]))
print(f"{'model':<34}{'val PR-AUC':>12}{'test PR-AUC':>13}")
for n, v, t in rows:
    print(f"{n:<34}{v:>12.4f}{t:>13.4f}")
PY

echo "==> 4/4 exporting MLflow runs + registered model"
"$PY" scripts/export_mlflow.py
echo "done. MLflow UI: mlflow ui --backend-store-uri sqlite:///mlflow.db"
