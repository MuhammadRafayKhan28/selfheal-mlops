"""Model evaluation gate (runs in CI on every pull request and before every deployment).

    python -m selfheal.gate                       # retrain candidate from current code + config, compare
    python -m selfheal.gate --candidate models/champion.pkl   # evaluate an existing model file

The candidate is trained exactly like the D1 pipeline (train split, configs searched on the
validation split, threshold chosen on validation) and evaluated ONCE on the fixed test set.
It must not be worse than the production benchmark (benchmarks/production.json):

    candidate test PR-AUC >= production test PR-AUC - pr_auc_tolerance
    candidate test recall >= production test recall - recall_tolerance

The fixed test set is pinned by its MD5: if the file changes, the gate fails (comparisons on a
different test set are meaningless). Exit code 1 blocks the merge / deployment.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

from selfheal.baselines import best_f1_threshold, metrics
from selfheal.config import get_config, resolve
from selfheal.features import TARGET
from selfheal.model import train
from selfheal.splits import file_md5, load_splits
from selfheal.validation import assert_valid


def train_candidate(cfg: dict, splits: dict):
    best = None
    for params in cfg["model"]["search"]:
        b = train({0: splits["train"]}, cfg, val=splits["val"], params=params)
        thr = best_f1_threshold(splits["val"][TARGET].values, b.ref_scores)
        cand = (b.ref_prauc, params, b, thr)
        print(f"  candidate config {params}: val PR-AUC={b.ref_prauc:.4f}")
        if best is None or cand[0] > best[0]:
            best = cand
    _, params, bundle, thr = best
    bundle.meta.update(threshold=thr, params=params)
    return bundle, thr, params


def main() -> int:
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252 (no emoji)
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    cfg = get_config()
    g = cfg["gate"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", help="evaluate this model file instead of retraining")
    ap.add_argument("--benchmark", default=g["benchmark"])
    ap.add_argument("--out", default="reports/gate_report.json")
    ap.add_argument("--write-benchmark", action="store_true",
                    help="(bootstrap only) store the candidate's results as the new production benchmark")
    a = ap.parse_args()

    bench = json.loads(resolve(a.benchmark).read_text()) if resolve(a.benchmark).exists() else None
    test_path = resolve("data/splits/test.parquet")
    test_md5 = file_md5(test_path)
    splits = load_splits()
    for k, df in splits.items():
        assert_valid(df, k, cfg["validation"]["processed_tolerance"])

    if a.candidate:
        bundle = pickle.loads(resolve(a.candidate).read_bytes())
        thr = float(bundle.meta.get("threshold", 0.5))
        params = {"source": a.candidate}
    else:
        print("training candidate from the current code and configs/config.yaml ...")
        bundle, thr, params = train_candidate(cfg, splits)
    y = splits["test"][TARGET].values
    m = metrics(y, bundle.predict_proba(splits["test"]), thr, "test")

    report = {"candidate": {"params": params, "threshold": thr, **{k: round(v, 5) for k, v in m.items()}},
              "fixed_test_set": {"path": "data/splits/test.parquet", "md5": test_md5, "rows": int(len(y)),
                                 "frauds": int(y.sum())}}
    if a.write_benchmark:
        new = {"model": cfg["mlflow"]["model_name"], "version": "1", "test_set_md5": test_md5,
               "test_pr_auc": round(m["test_pr_auc"], 5), "test_recall": round(m["test_recall"], 5),
               "test_precision": round(m["test_precision"], 5), "threshold": thr}
        resolve(a.benchmark).parent.mkdir(parents=True, exist_ok=True)
        resolve(a.benchmark).write_text(json.dumps(new, indent=2))
        print("wrote benchmark", new)
        return 0
    if bench is None:
        print(f"no production benchmark at {a.benchmark}")
        return 1

    checks = {
        "fixed_test_set_unchanged": test_md5 == bench["test_set_md5"],
        "pr_auc_not_worse": m["test_pr_auc"] >= bench["test_pr_auc"] - g["pr_auc_tolerance"],
        "recall_not_worse": m["test_recall"] >= bench["test_recall"] - g["recall_tolerance"],
    }
    passed = all(checks.values())
    report.update(benchmark=bench, tolerances={k: g[k] for k in ("pr_auc_tolerance", "recall_tolerance")},
                  checks=checks, passed=passed,
                  delta={"test_pr_auc": round(m["test_pr_auc"] - bench["test_pr_auc"], 5),
                         "test_recall": round(m["test_recall"] - bench["test_recall"], 5)})
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))

    md = [f"## Model evaluation gate: {'✅ PASSED' if passed else '❌ FAILED - deployment blocked'}", "",
          f"Fixed test set `data/splits/test.parquet` ({len(y):,} rows, {int(y.sum())} frauds, md5 `{test_md5}`)", "",
          "| metric | production v" + str(bench.get("version")) + " | candidate | delta | allowed drop |",
          "|---|---|---|---|---|",
          f"| test PR-AUC | {bench['test_pr_auc']:.4f} | {m['test_pr_auc']:.4f} | {report['delta']['test_pr_auc']:+.4f} "
          f"| {g['pr_auc_tolerance']} |",
          f"| test recall | {bench['test_recall']:.4f} | {m['test_recall']:.4f} | {report['delta']['test_recall']:+.4f} "
          f"| {g['recall_tolerance']} |", "",
          "| check | result |", "|---|---|"] + [f"| {k} | {'✅' if v else '❌'} |" for k, v in checks.items()]
    md_text = "\n".join(md) + "\n"
    print(md_text)
    (out.with_suffix(".md")).write_text(md_text, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md_text)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

_ = Path
