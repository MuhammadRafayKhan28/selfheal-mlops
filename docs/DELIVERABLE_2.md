# Deliverable 2: End-to-End Production & Monitoring System

The registered D1 champion (`fraud-scorer`) is served behind a FastAPI service with a Streamlit UI.
Monitoring runs on Prometheus and Grafana, the release gates run in GitHub Actions, and a closed-loop
worker turns drift alerts into retraining, champion-vs-challenger comparison and safe promotion or
rollback.

```
                    ┌─────────────── EC2 (docker compose) ───────────────────────────────┐
 browser ──► UI :8501 (Streamlit) ──► API :8000 (FastAPI) ──► prediction store (SQLite)
                │                       │  /predict  SHAP + confidence      ▲   /feedback (delayed labels)
                │                       │  /metrics  latency, errors, drift │
                │                       ▼                                   │
                │                Prometheus :9090 ── alert rules ──► Alertmanager ──webhook──┐
                │                       │                                                     ▼
                │                 Grafana :3000                                 worker :8100 (closed loop)
                └──────────────── actions / status ────────────────────────────►  controller → retrain →
                                                                                 champion vs challenger →
                                              MLflow :5000 (registry) ◄──────── promote / post-check / rollback
                    └────────────────────────────────────────────────────────────────────┘
 GitHub Actions: unit tests → data validation → eval gate (fixed test set vs production benchmark) → build → deploy
```

## How each requirement is met

| Requirement | Implementation |
|---|---|
| **Serving API** (containerized, cloud) | `src/selfheal/serving/api.py`. FastAPI in `deploy/Dockerfile`, run with `deploy/docker-compose.yml` on AWS EC2. It loads the champion from the MLflow registry (alias `champion`) and hot-swaps when the alias moves. |
| **UI with live inputs + explanations** | `ui/app.py` (Streamlit). Users enter a transaction and get the fraud probability, the decision, a confidence level (log-odds distance from the threshold) and exact **TreeSHAP** values per feature (LightGBM `pred_contrib`), shown as a chart and a plain-English summary. |
| **Eval-gated CI/CD** | `.github/workflows/cicd.yml` runs on every PR: unit tests → data validation (`selfheal.validate_splits`) → **model evaluation gate** (`selfheal.gate`). The gate retrains the candidate from the PR's code and config and evaluates it on the **fixed test set** (pinned by MD5). It fails if test PR-AUC is worse than the production benchmark (`benchmarks/production.json`, 0.8626) by more than 0.005, or recall by more than 0.03. `deploy` needs every gate, so a worse model is never deployed. |
| **Live observability** | API `/metrics`: request rate, latency histograms, 4xx/5xx errors, predictions by decision, score distribution, **per-feature input PSI**, prediction PSI, drift share. Worker: live PR-AUC on labelled traffic, champion version, closed-loop outcomes. Grafana dashboard `deploy/grafana/dashboards/selfheal.json`. Prometheus alert rules `deploy/prometheus/alerts.yml`. Evidently HTML drift report at `/monitoring/report`. |
| **Closed-loop retraining & rollback** | `src/selfheal/closedloop/`. The `FeatureDrift` alert goes to Alertmanager, then the worker webhook. The recovery controller (contextual-bandit policy with rule-based safety fallback) picks retain, retrain, quarantine or rollback. On retrain, the challenger trains on the older 70% of recent labelled traffic, and champion vs challenger are compared on the newest 30% (the "arena"). The challenger is registered in MLflow (alias `challenger`) and promoted only if it wins. A post-deployment check through the live API then confirms the right version is served, there are no errors, scores match the registry, and live PR-AUC is not worse. If any check fails, the system **automatically rolls back**. Every decision goes to the audit log (UI) and to MLflow (`selfheal-fraud-closedloop`). |

## Data shift used in the demo

Traffic is replayed from **reserved future months** (Jul 2019 onward), which were never used in
training. *Drifted* traffic adds two shifts from `selfheal/faults.py`:
- **Covariate shift:** older customers, bigger cities, more weekend traffic.
- **Concept drift:** fraudsters switch to daytime, mid-size purchases in different categories, at more distant merchants.

True labels are sent to `/feedback` after scoring, as delayed chargeback labels would be in production.

Without labels, drift alone is not enough to retrain. The controller retrains when the champion's live
PR-AUC collapses. With harmless covariate-only drift it keeps the champion, which is the core idea of
the project.

## Deploy (AWS EC2)

1. **GitHub repo.** GitHub Actions needs the code on GitHub. Create an empty GitHub repo, then:
   `git remote add github https://github.com/<you>/selfheal-mlops.git && git push github master`.
   DagsHub stays the DVC remote. Also make sure the D1 outputs are on DagsHub: `dvc push`.
2. **EC2 instance.** Launch Ubuntu 24.04, **t3.medium** (4 GB RAM), 20 GB disk. In the security group, open
   22 (your IP only), 8501, 8000, 3000, 9090 and 5000.
3. **One-time setup on the instance.**
   ```bash
   ssh -i key.pem ubuntu@<EC2_IP>
   git clone https://github.com/<you>/selfheal-mlops.git && cd selfheal-mlops
   REPO_URL=https://github.com/<you>/selfheal-mlops.git DAGSHUB_USER=<user> DAGSHUB_TOKEN=<token> bash deploy/ec2/setup.sh
   exit   # log in again so the docker group applies
   ssh -i key.pem ubuntu@<EC2_IP> 'bash ~/selfheal-mlops/deploy/ec2/deploy.sh'
   ```
   The live URLs are then: UI `http://<EC2_IP>:8501` · API `http://<EC2_IP>:8000/docs` ·
   Grafana `http://<EC2_IP>:3000` · Prometheus `http://<EC2_IP>:9090/alerts` · MLflow `http://<EC2_IP>:5000`.
4. **GitHub secrets** (Settings → Secrets and variables → Actions): `DAGSHUB_USER`, `DAGSHUB_TOKEN`,
   `EC2_HOST` (the IP), `EC2_USER` (`ubuntu`), `EC2_SSH_KEY` (contents of the `.pem` file).
5. **Branch protection** (Settings → Branches): on `master`, require the status checks `unit-tests`,
   `data-validation` and `eval-gate`. A PR with a worse model then cannot be merged, and nothing is deployed.

**Local run** (same stack): `dvc pull models/champion.pkl data/processed data/splits`, then
`docker compose -f deploy/docker-compose.yml up -d --build`, and open http://localhost:8501.

## Demo checklist (5-minute video)

| time | show |
|---|---|
| 0:00 | Architecture (diagram above) and the live URL |
| 0:30 | **Live prediction**: UI → "Suspicious late-night online purchase" → probability, decision, confidence, SHAP chart. Then edit the amount and hour and score again |
| 1:15 | API `/docs` and the Grafana dashboard (request rate, p95 latency, error rate) |
| 1:45 | Closed loop tab → **Send normal traffic** → Monitoring tab: no drift |
| 2:15 | **Send DRIFTED traffic** → Monitoring tab: red drift alert (age, city population, weekday). Prometheus `/alerts`: `FeatureDrift` goes from pending to **firing** |
| 2:45 | **Retraining trigger**: the alert reaches the worker by itself. Closed-loop tab: trigger `drift_alert:FeatureDrift`, controller chose `retrain`, champion vs challenger chart, outcome **promoted v1 → v2**. MLflow: `fraud-scorer` v2 now has alias `@champion` |
| 3:30 | Score the same transaction again: served by v2. Grafana: drift share drops and live PR-AUC recovers |
| 3:50 | **Safe rollback**: "Bad model demo" (training labels shuffled, promotion forced). The post-deployment check fails and the system rolls back automatically to v2 |
| 4:20 | **CI/CD**: a PR that weakens the model (e.g. `num_leaves: 2, n_estimators: 5` in `configs/config.yaml`) has a red `eval-gate` and the deploy is skipped. A normal PR is green and deploys |
| 4:50 | Wrap up |

Tip: run the cloud stack and the GitHub PRs once before recording. The gate job takes about 2–3 minutes.
