"""Deliverable 1 training pipeline: baselines -> LightGBM search -> select on val -> test -> register.

    python -m selfheal.train_pipeline

Everything is logged to MLflow under one parent run:
  * baseline runs (rule-based, logistic regression)       - logged first
  * one run per LightGBM hyper-parameter configuration
  * the best configuration (highest validation PR-AUC) is evaluated once on test and
    registered as `fraud-scorer` with the alias `champion`
Each run records hyper-parameters, dataset versions (file MD5s + MLflow dataset digests +
DVC hashes) and metrics. reports/metrics.json is the DVC metrics file.
"""
from __future__ import annotations

import json
import pickle
import warnings
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.lightgbm
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature

from selfheal.baselines import LogisticBaseline, RuleBaseline, best_f1_threshold, metrics
from selfheal.config import get_config, resolve
from selfheal.features import FEATURES, TARGET, to_matrix
from selfheal.model import train
from selfheal.splits import SPLITS_DIR, file_md5, load_splits
from selfheal.validation import assert_valid

warnings.filterwarnings("ignore", module="mlflow.data")
warnings.filterwarnings("ignore", message=".*source.*")


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=resolve("."),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def dataset_versions() -> dict:
    """MD5 of each split file plus the DVC hashes of the raw data (if tracked)."""
    v = {f"data_{k}_md5": file_md5(resolve(SPLITS_DIR) / f"{k}.parquet") for k in ("train", "val", "test")}
    for dvc_file in sorted(resolve("data/raw").glob("*.dvc")):
        outs = yaml.safe_load(dvc_file.read_text()).get("outs", [{}])[0]
        v[f"raw_{dvc_file.stem.replace('.', '_')}_md5"] = outs.get("md5", "")
    lock = resolve("dvc.lock")
    if lock.exists():
        v["dvc_lock_md5"] = file_md5(lock)
    return v


def _log_datasets(splits: dict[str, pd.DataFrame]) -> None:
    for k, df in splits.items():
        ds = mlflow.data.from_pandas(df[FEATURES + [TARGET]], source=f"{SPLITS_DIR}/{k}.parquet",
                                     name=f"sparkov-{k}", targets=TARGET)
        mlflow.log_input(ds, context={"train": "training", "val": "validation", "test": "testing"}[k])


def _common(cfg: dict, versions: dict, splits: dict) -> None:
    s = cfg["splits"]
    mlflow.log_params({"train_months": s["train_months"], "val_months": s["val_months"],
                       "test_months": s["test_months"], "embargo_days": s["embargo_days"],
                       "seed": cfg["data"]["seed"]})
    mlflow.set_tags({"git_commit": _git_commit(), **versions})
    _log_datasets(splits)


def run_baseline(model, splits, cfg, versions) -> dict:
    with mlflow.start_run(run_name=f"baseline-{model.name}", nested=True):
        mlflow.set_tag("stage", "baseline")
        _common(cfg, versions, splits)
        model.fit(splits["train"])
        mlflow.log_params({"model": model.name, **model.params()})
        sv = model.predict_proba(splits["val"])
        thr = best_f1_threshold(splits["val"][TARGET].values, sv)
        m = {**metrics(splits["val"][TARGET].values, sv, thr, "val"),
             **metrics(splits["test"][TARGET].values, model.predict_proba(splits["test"]), thr, "test"),
             "threshold": thr}
        mlflow.log_metrics(m)
        print(f"  baseline {model.name:<20} val PR-AUC={m['val_pr_auc']:.4f}  test PR-AUC={m['test_pr_auc']:.4f}")
        return m


def run_lightgbm(params: dict, splits, cfg, versions) -> tuple[str, object, dict]:
    with mlflow.start_run(run_name="lightgbm-" + "-".join(f"{k}{v}" for k, v in params.items()),
                          nested=True) as run:
        mlflow.set_tag("stage", "primary-search")
        _common(cfg, versions, splits)
        bundle = train({0: splits["train"]}, cfg, val=splits["val"], params=params)
        bundle.trained_on = cfg["splits"]["train_months"]
        full = {**{k: v for k, v in bundle.model.get_params().items()
                   if k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                            "scale_pos_weight", "subsample", "colsample_bytree", "random_state")},
                "model": "lightgbm"}
        mlflow.log_params(full)
        sv = bundle.ref_scores
        yv = splits["val"][TARGET].values
        thr = best_f1_threshold(yv, sv)
        m = {**metrics(yv, sv, thr, "val"), "threshold": thr, "train_seconds": bundle.train_seconds}
        mlflow.log_metrics(m)
        mlflow.log_dict(bundle.importance, "feature_importance.json")
        print(f"  lightgbm {params}  val PR-AUC={m['val_pr_auc']:.4f}")
        return run.info.run_id, bundle, m


def main() -> None:
    cfg = get_config()
    mcfg = cfg["mlflow"]
    splits = load_splits()
    for k, df in splits.items():                     # guard: never fit on corrupted inputs
        assert_valid(df, k, cfg["validation"]["processed_tolerance"])
    versions = dataset_versions()

    mlflow.set_tracking_uri(mcfg["tracking_uri"])
    mlflow.set_experiment(mcfg["experiment"])
    results: dict = {"baselines": {}, "search": []}
    with mlflow.start_run(run_name=f"d1-pipeline-{_git_commit()}") as parent:
        mlflow.set_tag("stage", "pipeline")
        mlflow.set_tags(versions)
        print("[1/3] baselines")
        for b in (RuleBaseline(), LogisticBaseline()):
            results["baselines"][b.name] = run_baseline(b, splits, cfg, versions)

        print("[2/3] LightGBM search (selected on validation PR-AUC)")
        runs = [run_lightgbm(p, splits, cfg, versions) for p in cfg["model"]["search"]]
        for rid, _, m in runs:
            results["search"].append({"run_id": rid, **m})
        best_id, best, best_m = max(runs, key=lambda r: r[2]["val_pr_auc"])

        print("[3/3] evaluate best on test + register")
        thr = best_m["threshold"]
        test_scores = best.predict_proba(splits["test"])
        test_m = metrics(splits["test"][TARGET].values, test_scores, thr, "test")
        best.meta.update({"threshold": thr, "selected_run": best_id})
        with mlflow.start_run(run_id=best_id, nested=True):
            mlflow.set_tag("stage", "primary-best")
            mlflow.log_metrics(test_m)
            X = to_matrix(splits["val"].head(200))
            info = mlflow.lightgbm.log_model(best.model, name="model",
                                            signature=infer_signature(X, best.model.predict_proba(X)[:, 1]))
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "bundle.pkl"
                p.write_bytes(pickle.dumps(best))
                mlflow.log_artifact(str(p), artifact_path="bundle")
        mv = mlflow.register_model(info.model_uri, mcfg["model_name"])
        client = MlflowClient()
        client.set_registered_model_alias(mcfg["model_name"], "champion", mv.version)
        for k, v in {"status": "champion", "val_pr_auc": round(best_m["val_pr_auc"], 4),
                     "test_pr_auc": round(test_m["test_pr_auc"], 4), "threshold": round(thr, 6),
                     "trained_on_months": cfg["splits"]["train_months"], **versions}.items():
            client.set_model_version_tag(mcfg["model_name"], mv.version, k, str(v))
        client.update_model_version(mcfg["model_name"], mv.version,
                                    description=f"LightGBM fraud scorer, best of {len(runs)} configs on "
                                                f"validation PR-AUC. Run {best_id}.")
        best_baseline_val = max(b["val_pr_auc"] for b in results["baselines"].values())
        mlflow.set_tag("primary_beats_baselines_on_val", str(best_m["val_pr_auc"] > best_baseline_val))
        lift = test_m["test_pr_auc"] - max(b["test_pr_auc"] for b in results["baselines"].values())
        mlflow.log_metrics({"best_val_pr_auc": best_m["val_pr_auc"], **test_m, "lift_over_best_baseline": lift})

    results["primary"] = {"run_id": best_id, "registered_version": mv.version, **best_m, **test_m}
    results["lift_over_best_baseline_test_pr_auc"] = lift
    out = resolve("reports/metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    flat = {"primary": {k: round(v, 5) if isinstance(v, float) else v for k, v in results["primary"].items()},
            "baselines": {n: {k: round(v, 5) for k, v in m.items()} for n, m in results["baselines"].items()},
            "lift_over_best_baseline_test_pr_auc": round(lift, 5)}
    out.write_text(json.dumps(flat, indent=2))
    pd.DataFrame(results["search"]).to_csv(resolve("reports/lightgbm_search.csv"), index=False)
    models = resolve("models")
    models.mkdir(exist_ok=True)
    (models / "champion.pkl").write_bytes(pickle.dumps(best))
    print(f"registered {mcfg['model_name']} v{mv.version} (alias: champion)  "
          f"test PR-AUC={test_m['test_pr_auc']:.4f}  lift over best baseline={lift:+.4f}")


if __name__ == "__main__":
    main()
