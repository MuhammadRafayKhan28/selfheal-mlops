"""Export MLflow runs and the registered model to reports/ (for submission).

    python scripts/export_mlflow.py

Writes:
  reports/mlflow_runs.csv        every run: stage, params, metrics, dataset hashes
  reports/registered_model.json  versions, aliases, tags of the registered model
  reports/mlflow_summary.md      human-readable summary table
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

from selfheal.config import get_config, resolve  # noqa: E402


def main() -> None:
    cfg = get_config()["mlflow"]
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg["experiment"])
    if exp is None:
        sys.exit(f"experiment {cfg['experiment']} not found - run the pipeline first")
    runs = mlflow.search_runs([exp.experiment_id], order_by=["start_time ASC"])
    out = resolve("reports")
    out.mkdir(exist_ok=True)
    runs.to_csv(out / "mlflow_runs.csv", index=False)

    name = cfg["model_name"]
    rm = client.get_registered_model(name)
    versions = [{"version": v.version, "run_id": v.run_id, "status": v.status, "source": v.source,
                 "created": pd.to_datetime(v.creation_timestamp, unit="ms").isoformat(),
                 "description": v.description, "tags": v.tags}
                for v in client.search_model_versions(f"name='{name}'")]
    reg = {"name": name, "aliases": rm.aliases, "versions": versions}
    (out / "registered_model.json").write_text(json.dumps(reg, indent=2, default=str))

    cols = {"tags.mlflow.runName": "run", "tags.stage": "stage", "metrics.val_pr_auc": "val PR-AUC",
            "metrics.test_pr_auc": "test PR-AUC", "metrics.val_recall": "val recall",
            "metrics.test_recall": "test recall", "params.n_estimators": "n_estimators",
            "params.learning_rate": "learning_rate", "params.num_leaves": "num_leaves",
            "tags.data_train_md5": "train data md5"}
    table = runs[[c for c in cols if c in runs]].rename(columns=cols)
    table = table[table["stage"] != "pipeline"] if "stage" in table else table
    lines = [f"# MLflow export - experiment `{cfg['experiment']}`", "",
             f"Tracking URI: `{cfg['tracking_uri']}`  |  runs: {len(runs)}", "",
             table.round(4).to_markdown(index=False), "",
             f"## Registered model `{name}`", "", f"Aliases: {rm.aliases}", ""]
    for v in versions:
        lines.append(f"- v{v['version']} (run `{v['run_id']}`): " +
                     ", ".join(f"{k}={v['tags'][k]}" for k in ("status", "val_pr_auc", "test_pr_auc")
                               if k in v["tags"]))
    (out / "mlflow_summary.md").write_text("\n".join(lines) + "\n")
    print(f"exported {len(runs)} runs and {len(versions)} model version(s) to {out}")


if __name__ == "__main__":
    main()
