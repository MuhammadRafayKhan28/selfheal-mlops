"""Train the bandit controllers in simulation and benchmark them against the baselines.

    python -m selfheal.benchmark                          # defaults from config
    python -m selfheal.benchmark --train-episodes 10 --eval-episodes 4 --quick
    python -m selfheal.benchmark --mlflow                 # also log runs + policy artifacts

Outputs (results/):
    steps.csv           every decision of every evaluation episode
    summary.csv/.md     one row per policy
    *.png               comparison charts and an example timeline
models/controller_<algo>.json   trained policy (used by the production flow)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from selfheal.config import get_config, resolve
from selfheal.controller.policies import SafeController, make_policy, save_policy
from selfheal.data.prepare import load_months
from selfheal.env import RecoveryEnv, recovery_times
from selfheal.faults import random_schedule

BASELINES = ["fixed_threshold", "periodic", "rule_based"]
BANDITS = ["linucb", "thompson"]


def train_bandit(name: str, months, cfg, episodes: int, log=print):
    policy = make_policy(name, cfg, seed=1)
    curve = []
    for ep in range(episodes):
        sched = random_schedule(np.random.default_rng(ep))
        logs = RecoveryEnv(months, cfg, sched, seed=ep).run(policy, learn=True, explore=True)
        curve.append(sum(l.reward for l in logs))
        if (ep + 1) % max(1, episodes // 10) == 0:
            log(f"  [{name}] episode {ep + 1}/{episodes}  reward(last 5)={np.mean(curve[-5:]):.3f}  "
                f"arm counts={policy.n.tolist()}")
    return policy, curve


def evaluate_policies(policies: dict, months, cfg, episodes: int, offset: int = 10_000):
    rows, steps = [], []
    for ep in range(episodes):
        seed = offset + ep
        sched = random_schedule(np.random.default_rng(seed))
        for name, pol in policies.items():
            t0 = time.perf_counter()
            logs = RecoveryEnv(months, cfg, sched, seed=seed).run(pol, learn=False, explore=False)
            rec = recovery_times(logs, sched)
            rows.append({
                "policy": name, "episode": ep, "reward": sum(l.reward for l in logs),
                "pr_auc": np.mean([l.pr_auc for l in logs]), "recall": np.mean([l.recall for l in logs]),
                "retrains": sum(l.action == "retrain" for l in logs),
                "rollbacks": sum(l.action == "rollback" for l in logs),
                "quarantines": sum(l.action == "quarantine" for l in logs),
                "unnecessary": sum(l.unnecessary for l in logs),
                "poisoned_batches": sum(l.poisoned for l in logs),
                "recovery_months": np.mean(rec) if rec else np.nan,
                "compute_s": sum(l.compute_s for l in logs),
                "wall_s": time.perf_counter() - t0,
                "fallback_rate": np.mean([l.info.get("fallback", False) for l in logs]),
            })
            for l in logs:
                d = asdict(l)
                d.update(policy=name, episode=ep, schedule=json.dumps(sched))
                steps.append(d)
    return pd.DataFrame(rows), pd.DataFrame(steps)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("policy").agg(
        reward=("reward", "mean"), pr_auc=("pr_auc", "mean"), recall=("recall", "mean"),
        retrains=("retrains", "mean"), rollbacks=("rollbacks", "mean"), quarantines=("quarantines", "mean"),
        unnecessary=("unnecessary", "mean"), poisoned_batches=("poisoned_batches", "mean"),
        recovery_months=("recovery_months", "mean"), compute_s=("compute_s", "mean"),
        fallback_rate=("fallback_rate", "mean"),
    )
    return agg.sort_values("reward", ascending=False).round(3)


def plots(summary: pd.DataFrame, steps: pd.DataFrame, curves: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("reward", "Total reward / episode"), ("pr_auc", "Mean PR-AUC"),
               ("retrains", "Retraining runs / episode"), ("unnecessary", "Unnecessary interventions"),
               ("recovery_months", "Months to recover"), ("compute_s", "Training compute (s)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (m, title) in zip(axes.flat, metrics):
        s = summary[m].sort_values()
        colors = ["#2563eb" if p.startswith(("linucb", "thompson", "safe")) else "#9ca3af" for p in s.index]
        ax.barh(s.index, s.values, color=colors)
        ax.set_title(title, fontsize=11)
        ax.tick_params(labelsize=9)
    fig.suptitle("Learned recovery controllers (blue) vs baselines (grey)")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=130)
    plt.close(fig)

    ep = steps[steps.episode == 0]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for name, g in ep.groupby("policy"):
        ax.plot(g.month, g.pr_auc, marker="o", ms=3, label=name, lw=2 if "safe" in name else 1)
    sched = json.loads(ep.schedule.iloc[0])
    for m, faults in sched.items():
        ax.axvline(int(m), color="red", alpha=0.25)
        ax.text(int(m), ax.get_ylim()[1], ",".join(faults), rotation=90, va="top", fontsize=8, color="red")
    ax.set_xlabel("month"), ax.set_ylabel("PR-AUC of served model"), ax.legend(fontsize=8)
    ax.set_title("Example evaluation episode")
    fig.tight_layout()
    fig.savefig(out / "timeline_example.png", dpi=130)
    plt.close(fig)

    if curves:
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, c in curves.items():
            ax.plot(pd.Series(c).rolling(5, min_periods=1).mean(), label=name)
        ax.set_xlabel("training episode"), ax.set_ylabel("episode reward (rolling 5)"), ax.legend()
        ax.set_title("Bandit learning curves")
        fig.tight_layout()
        fig.savefig(out / "learning_curves.png", dpi=130)
        plt.close(fig)


def main() -> None:
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-episodes", type=int, default=cfg["controller"]["train_episodes"])
    ap.add_argument("--eval-episodes", type=int, default=cfg["controller"]["eval_episodes"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--mlflow", action="store_true", help="log runs and policy artifacts to MLflow")
    a = ap.parse_args()

    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = cfg["controller"]
    months = load_months()
    n = c.get("sim_rows_per_month")
    if n:   # keep the simulator fast: time-ordered subsample of each month (all frauds kept)
        months = {k: pd.concat([v[v.is_fraud == 1], v[v.is_fraud == 0].sample(min(n, len(v)), random_state=k)])
                  .sort_values("ts").reset_index(drop=True) if len(v) > n else v for k, v in months.items()}

    curves, policies = {}, {n: make_policy(n, cfg) for n in BASELINES}
    for name in BANDITS:
        print(f"training {name} for {a.train_episodes} episodes")
        pol, curve = train_bandit(name, months, cfg, a.train_episodes)
        curves[name] = curve
        save_policy(pol, resolve(f"models/controller_{name}.json"),
                    {"train_episodes": a.train_episodes, "final_reward": float(np.mean(curve[-5:]))})
        policies[name] = pol
        policies[f"safe_{name}"] = SafeController(pol, c["fallback_min_updates"], c["fallback_max_width"])

    print(f"evaluating {len(policies)} policies on {a.eval_episodes} unseen incident timelines")
    df, steps = evaluate_policies(policies, months, cfg, a.eval_episodes)
    summary = summarize(df)
    df.to_csv(out / "episodes.csv", index=False)
    steps.to_csv(out / "steps.csv", index=False)
    summary.to_csv(out / "summary.csv")
    (out / "summary.md").write_text(summary.to_markdown())
    plots(summary, steps, curves, out)
    print(summary.to_string())

    if a.mlflow:
        import mlflow
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment"] + "-controller")
        for name, row in summary.iterrows():
            with mlflow.start_run(run_name=f"benchmark-{name}"):
                mlflow.log_params({"policy": name, "train_episodes": a.train_episodes,
                                   "eval_episodes": a.eval_episodes})
                mlflow.log_metrics({k: float(v) for k, v in row.items() if pd.notna(v)})
                if name in BANDITS:
                    mlflow.log_artifact(str(resolve(f"models/controller_{name}.json")))
                    mlflow.log_artifacts(str(out), artifact_path="benchmark")


if __name__ == "__main__":
    main()
