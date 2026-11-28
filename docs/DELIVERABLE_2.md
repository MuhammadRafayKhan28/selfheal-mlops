# Deliverable 2: End-to-End Production & Monitoring System

The registered D1 champion (`fraud-scorer`) is served behind a FastAPI service with a Streamlit UI.
Monitoring runs on Prometheus and Grafana, the release gates run in GitHub Actions, and a closed-loop
worker turns drift alerts into retraining, champion-vs-challenger comparison and safe promotion or
rollback.

```
                    ┌──────────── Azure VM (docker compose) ─────────────────────────────┐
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
 GitHub Actions: unit tests → data validation → eval gate (fixed test set vs production benchmark) → build → release approval
 Azure VM: pull-based deployer (cron, 2 min) deploys a master commit only if its release approval succeeded
```

## How each requirement is met

| Requirement | Implementation |
|---|---|
| **Serving API** (containerized, cloud) | `src/selfheal/serving/api.py`. FastAPI in `deploy/Dockerfile`, run with `deploy/docker-compose.yml` on an Azure VM (Azure for Students; AWS Academy Cloud Foundations labs cannot host long-running servers). It loads the champion from the MLflow registry (alias `champion`) and hot-swaps when the alias moves. |
| **UI with live inputs + explanations** | `ui/app.py` (Streamlit). Users enter a transaction and get the fraud probability, the decision, a confidence level (log-odds distance from the threshold) and exact **TreeSHAP** values per feature (LightGBM `pred_contrib`), shown as a chart and a plain-English summary. |
| **Eval-gated CI/CD** | `.github/workflows/cicd.yml` runs on every PR: unit tests → data validation (`selfheal.validate_splits`) → **model evaluation gate** (`selfheal.gate`). The gate retrains the candidate from the PR's code and config and evaluates it on the **fixed test set** (pinned by MD5). It fails if test PR-AUC is worse than the production benchmark (`benchmarks/production.json`, 0.8626) by more than 0.005, or recall by more than 0.03. The `deploy` (release approval) job needs every gate, and the VM's pull-based deployer (`deploy/vm/autodeploy.sh`) only rolls out commits whose `deploy` check succeeded, so a worse model is never deployed. No server credentials are stored in CI. |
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

## Deploy (Azure)

1. **GitHub:** `git remote add github https://github.com/<you>/selfheal-mlops.git && git push github master`. DagsHub stays the DVC remote (`dvc push`). Add the repository secrets `DAGSHUB_USER` and `DAGSHUB_TOKEN`; CI pulls the splits with them.
2. **VM** (Azure Cloud Shell, allowed student regions only):
   ```bash
   az group create -n selfheal-rg -l <region>
   az vm create -g selfheal-rg -n selfheal-vm --image Ubuntu2404 --size <4 GB size> --admin-username azureuser \
     --generate-ssh-keys --public-ip-sku Standard --public-ip-address-allocation static --os-disk-size-gb 30
   az vm open-port -g selfheal-rg -n selfheal-vm --port 8000,8501,3000,9090,5000 --priority 900
   ```
3. **One-time setup** (installs Docker + DVC, clones the repo, pulls the model/data, starts the stack, installs the
   pull-based deployer). Run in Cloud Shell; the token is typed at a hidden prompt:
   ```bash
   read -s -p "DagsHub token: " T; IP=$(az vm show -d -g selfheal-rg -n selfheal-vm --query publicIps -o tsv)
   az vm run-command invoke -g selfheal-rg -n selfheal-vm --command-id RunShellScript \
     --scripts "curl -fsSL https://raw.githubusercontent.com/<you>/selfheal-mlops/master/deploy/vm/setup.sh -o /tmp/s.sh && bash /tmp/s.sh https://github.com/<you>/selfheal-mlops.git <dagshub-user> $T $IP"
   ```
4. **Branch protection** (GitHub → Settings → Branches): require `unit-tests`, `data-validation`, `eval-gate`.

Live URLs: UI `http://<IP>:8501` · API `http://<IP>:8000/docs` · Grafana `http://<IP>:3000` ·
Prometheus `http://<IP>:9090/alerts` · MLflow `http://<IP>:5000`. Deployment log on the VM: `/var/log/selfheal-autodeploy.log`.
Stop the VM when not needed: `az vm deallocate -g selfheal-rg -n selfheal-vm` (static IP is kept); start with `az vm start`.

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
| 4:20 | **CI/CD**: a PR that weakens the model (e.g. `num_leaves: 2, n_estimators: 5` in `configs/config.yaml`) has a red `eval-gate`, `deploy` is skipped and the VM log shows "not deploying". A normal change is green and the VM rolls it out within 2 minutes |
| 4:50 | Wrap up |

Tip: run the cloud stack and the GitHub PRs once before recording. The gate job takes about 2–3 minutes.
