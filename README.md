# Self-Healing MLOps: Learning-Based Recovery Controller for Production ML

MLOps course project, Fall 2026, Section B. Team: Munhib Kashif, Rafay Khan, Abdullah Joiya (23L-2503, 23F-0752, 23L-0550).

The goal of the project is a pipeline that monitors a production model and decides, with a
contextual-bandit controller, whether to **retain, retrain, quarantine data or roll back**.
The monitored workload is a LightGBM fraud scorer on the Sparkov credit-card dataset
(1.85M transactions, Jan 2019 – Dec 2020).

This repository currently delivers **Deliverable 1: a reproducible, leak-free training and
experimentation pipeline** for that workload. A preliminary version of the recovery controller
and its simulator is included (`src/selfheal/controller`, `env.py`, `benchmark.py`) for
later deliverables.

---

## Reproduce in one command

```bash
git clone <this repo> && cd selfheal-mlops
pip install -r requirements-train.txt
./reproduce.sh
```

or fully containerised:

```bash
docker build -f docker/Dockerfile.train -t selfheal-train .
docker run --rm -v "$PWD":/app -e KAGGLE_USERNAME -e KAGGLE_KEY selfheal-train
```

`reproduce.sh` fetches the versioned raw data (`dvc pull`, or the Kaggle API if the DVC remote
is not reachable), runs the DVC pipeline, prints the metrics and exports the MLflow runs.
Training is deterministic (fixed seeds, `deterministic=True` in LightGBM, pinned package
versions), so a rerun gives the same metrics as the registered model.

To look at the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://localhost:5000

To check the code without the dataset, `./reproduce.sh --synthetic` runs the same pipeline on
generated data with the Sparkov schema. CI runs this on every push.

---

## How Deliverable 1 requirements map to the repo

| Requirement | Where |
|---|---|
| **Versioned data** (raw + processed) | `data/raw/*.dvc` (raw CSVs), `dvc.yaml` + `dvc.lock` (processed months, splits, model) |
| **Automated schema & quality checks** before training | `src/selfheal/validation.py`; DVC stages `validate_raw` and `validate_processed` must pass before `prepare`/`split`; `train_pipeline.py` re-checks every split (`assert_valid`) before fitting |
| **Leakage-free splits** | `src/selfheal/splits.py`: time-ordered train (Jan–Mar 2019) → val (Apr 2019) → test (May–Jun 2019), 7-day embargo gaps, disjoint transaction ids, Jul 2019 onward reserved for the self-healing stream. Proof written to `reports/splits.json` |
| **Baseline before the primary model** | `src/selfheal/baselines.py`: rule-based scorer and logistic regression, logged as MLflow runs *before* the LightGBM search |
| **Experiment tracking** | `src/selfheal/train_pipeline.py`: one parent run, a nested run per model. Each run logs hyper-parameters, dataset versions (split MD5s, DVC raw hashes, MLflow dataset inputs), git commit and metrics |
| **Model registry** | Best LightGBM config (by validation PR-AUC) is evaluated once on test and registered as `fraud-scorer` with alias `champion`, tagged with its metrics and data hashes |
| **Reproducible execution** | `reproduce.sh`, `docker/Dockerfile.train`, `Makefile` (`make reproduce`), pinned `requirements-train.txt` |
| **Exported logs** | `reports/mlflow_runs.csv`, `reports/registered_model.json`, `reports/mlflow_summary.md` (via `scripts/export_mlflow.py`) |
| **Tests / CI** | `tests/` (bad inputs are caught, splits stay leak-free, training is deterministic). `.github/workflows/ci.yml` runs the tests, the synthetic end-to-end run and the Docker build |

### Pipeline (`dvc dag`)

```
validate_raw ─▶ prepare ─▶ validate_processed ─▶ split ─▶ train
 (schema,        (features,   (ranges, nulls,       (time-     (baselines → LightGBM search
  types,          one file     fraud-rate bounds,    ordered,   → select on val → test once
  ranges,         per month)   contiguity)           embargo)   → register champion)
  duplicates)
```

### Data checks

**Raw** (37 checks): all 22 Sparkov columns present; no nulls in required fields; timestamps
and dates of birth parse; numeric types; `0 < amt < 100k`; `is_fraud ∈ {0,1}`; valid
lat/long; `city_pop > 0`; category and gender values in known sets; date of birth before the
transaction; unique `trans_num`.

**Processed**: every feature is non-null and within its valid range; labels are binary; months
are contiguous; each month has at least 1000 rows; fraud rate stays within bounds; timestamps
are sorted.

Any violation fails the stage (zero tolerance by default, configurable in `configs/config.yaml`),
so DVC stops before training. Reports are written to `reports/validation_*.json`.

### Why these splits

Fraud data is time-dependent and arrives in bursts per card, so random splits would leak the
future into training. Each split boundary therefore has a 7-day embargo. The months after the
test period are kept untouched because the self-healing system replays them later as live
traffic. Customers do appear in more than one split, which is realistic for card fraud: the model
scores future transactions of existing cardholders. The share is reported in `reports/splits.json`.

### Features

`amt_log, hour, dow, is_night, age, city_pop_log, gender, dist_km (customer↔merchant), category`.
Each is computed from its own transaction only, with no aggregates over future rows.
Identifiers (`trans_num`, `cc_num`) are kept for leakage checks but are never used as features.

---

## First-time data setup (once per team)

```bash
pip install -r requirements-train.txt
# 1. get the Sparkov dataset (Kaggle API token in ~/.kaggle/kaggle.json)
python -m selfheal.data.download              # -> data/raw/fraudTrain.csv, fraudTest.csv
# 2. version it with DVC and push to remote storage (S3, as in the proposal)
dvc add data/raw/fraudTrain.csv data/raw/fraudTest.csv
dvc remote add -d storage s3://<your-bucket>/dvc
dvc push
git add data/raw/*.dvc .dvc/config dvc.yaml dvc.lock && git commit -m "Track Sparkov raw data with DVC"
```

After this setup, `./reproduce.sh` pulls the data from the remote. If the TA cannot access the
bucket, the script falls back to the Kaggle download. The DVC hashes in `data/raw/*.dvc` prove the
file is identical in both cases.

## Repository layout

```
configs/config.yaml          every parameter (DVC tracks the relevant sections as params)
dvc.yaml / dvc.lock          pipeline definition + exact data/model hashes
reproduce.sh                 the one command
docker/Dockerfile.train      containerised version of the same command
src/selfheal/
  data/                      Kaggle download, Sparkov-schema synthetic generator, monthly prep
  validation.py              schema + quality checks
  splits.py                  time-ordered, embargoed splits + leakage proof
  baselines.py               rule-based + logistic regression baselines
  model.py                   LightGBM training/evaluation (ModelBundle)
  train_pipeline.py          MLflow tracking + registry
  registry.py                MLflow registry wrapper (champion/challenger, rollback)
  monitoring/                drift (PSI + Evidently), data quality, health context
  faults.py                  fault injection (drift, corrupted batches, bad deploys)
  controller/policies.py     LinUCB / Thompson bandits, safety fallback, baselines
  env.py, benchmark.py       month-by-month simulator and controller benchmark
scripts/export_mlflow.py     export runs + registered model for submission
tests/                       pytest suite
```

## Roadmap (later deliverables)

FastAPI scoring service with canary routing, Prometheus/Grafana, Evidently monitoring jobs,
Prefect recovery flow, LLM incident reports (Ollama) with Streamlit approval, deployment on AWS
ECS Fargate, and the full controller benchmark (`make benchmark`).

## Deliverable 1 submission checklist

1. Push this repo to GitHub (after the data setup above, so `data/raw/*.dvc` and `dvc.lock` are committed).
2. Run `./reproduce.sh` on the real data, then commit the `reports/` folder (exported MLflow logs + validation/split reports).
3. Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` and take screenshots of:
   - **Model training → Training runs**: the parent run with its nested baseline and LightGBM runs (add the `val_pr_auc` / `test_pr_auc` columns)
   - one LightGBM run's **Parameters / Metrics / Datasets** tabs
   - **Models → fraud-scorer**: version 1 with the `champion` alias and tags
4. Submit the repo link, `dvc.yaml`, `dvc.lock`, `.dvc/config`, `data/raw/*.dvc` and the screenshots/exports.
