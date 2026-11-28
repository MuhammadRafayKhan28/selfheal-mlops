"""Model registry abstraction.

* InMemoryRegistry - used by the simulator/benchmark (thousands of fast decisions).
* MLflowRegistry   - used in production: MLflow Model Registry with `champion` /
                     `challenger` aliases; the full ModelBundle is stored as an artifact.
"""
from __future__ import annotations

import pickle
import tempfile
from pathlib import Path
from typing import Protocol

from selfheal.model import ModelBundle


class Registry(Protocol):
    def register(self, bundle: ModelBundle, tags: dict | None = None) -> str: ...
    def champion(self) -> ModelBundle: ...
    def champion_version(self) -> str: ...
    def promote(self, version: str) -> None: ...
    def rollback(self) -> str | None: ...
    def get(self, version: str) -> ModelBundle: ...
    def versions(self) -> list[dict]: ...


class InMemoryRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelBundle] = {}
        self._history: list[str] = []          # champion history, newest last
        self._bad: set[str] = set()

    def register(self, bundle: ModelBundle, tags: dict | None = None) -> str:
        v = str(len(self._models) + 1)
        bundle.version = v
        bundle.meta.update(tags or {})
        self._models[v] = bundle
        return v

    def champion(self) -> ModelBundle:
        return self._models[self._history[-1]]

    def champion_version(self) -> str:
        return self._history[-1]

    def promote(self, version: str) -> None:
        self._history.append(version)

    def rollback(self) -> str | None:
        """Revert to the most recent earlier champion that was not rolled back."""
        current = self._history[-1]
        self._bad.add(current)
        for v in reversed(self._history[:-1]):
            if v not in self._bad and v != current:
                self._history.append(v)
                return v
        self._bad.discard(current)
        return None

    def get(self, version: str) -> ModelBundle:
        return self._models[version]

    def versions(self) -> list[dict]:
        champ = self._history[-1] if self._history else None
        return [{"version": v, "trained_on": b.trained_on, "ref_pr_auc": round(b.ref_prauc, 4),
                 "champion": v == champ, "rolled_back": v in self._bad, **b.meta}
                for v, b in self._models.items()]


class MLflowRegistry:
    """MLflow Model Registry backed implementation (aliases: champion, challenger)."""

    def __init__(self, tracking_uri: str, model_name: str, experiment: str) -> None:
        import mlflow
        from mlflow import MlflowClient

        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self.client = MlflowClient()
        self.name = model_name
        self._cache: dict[str, ModelBundle] = {}

    # -- writes -----------------------------------------------------------------
    def register(self, bundle: ModelBundle, tags: dict | None = None, metrics: dict | None = None,
                 run_name: str | None = None, artifacts: dict[str, str] | None = None) -> str:
        import mlflow.lightgbm

        run_name = run_name or f"train-months-{bundle.trained_on[0]}-{bundle.trained_on[-1]}"
        with self.mlflow.start_run(run_name=run_name) as run:
            for local_path, artifact_path in (artifacts or {}).items():
                self.mlflow.log_artifact(local_path, artifact_path=artifact_path)
            self.mlflow.log_params({"trained_on": ",".join(map(str, bundle.trained_on)),
                                    **{f"tag_{k}": v for k, v in (tags or {}).items()}})
            self.mlflow.log_metrics({"ref_pr_auc": bundle.ref_prauc, "train_seconds": bundle.train_seconds,
                                     **(metrics or {})})
            self.mlflow.log_dict(bundle.importance, "importance.json")
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "bundle.pkl"
                p.write_bytes(pickle.dumps(bundle))
                self.mlflow.log_artifact(str(p), artifact_path="bundle")
            mlflow.lightgbm.log_model(bundle.model, name="model")
            mv = self.mlflow.register_model(f"runs:/{run.info.run_id}/model", self.name)
        for k, v in (tags or {}).items():
            self.client.set_model_version_tag(self.name, mv.version, k, str(v))
        bundle.version = str(mv.version)
        return bundle.version

    def promote(self, version: str) -> None:
        try:
            prev = self.champion_version()
            if prev == str(version):
                return
            self.client.set_model_version_tag(self.name, prev, "status", "retired")
        except Exception:
            prev = None
        self.client.set_registered_model_alias(self.name, "champion", version)
        self.client.set_model_version_tag(self.name, version, "status", "champion")
        if prev:
            self.client.set_model_version_tag(self.name, version, "previous_champion", prev)
        self.clear_challenger()

    def set_challenger(self, version: str) -> None:
        self.client.set_registered_model_alias(self.name, "challenger", version)
        self.client.set_model_version_tag(self.name, version, "status", "canary")

    def clear_challenger(self) -> None:
        try:
            self.client.delete_registered_model_alias(self.name, "challenger")
        except Exception:
            pass

    def rollback(self) -> str | None:
        current = self.champion_version()
        prev = self.client.get_model_version(self.name, current).tags.get("previous_champion")
        while prev:
            tags = self.client.get_model_version(self.name, prev).tags
            if tags.get("status") != "rolled_back":
                break
            prev = tags.get("previous_champion")
        if not prev:
            return None
        self.client.set_model_version_tag(self.name, current, "status", "rolled_back")
        self.client.set_registered_model_alias(self.name, "champion", prev)
        self.client.set_model_version_tag(self.name, prev, "status", "champion")
        return prev

    # -- reads ------------------------------------------------------------------
    def champion_version(self) -> str:
        return str(self.client.get_model_version_by_alias(self.name, "champion").version)

    def challenger_version(self) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(self.name, "challenger").version)
        except Exception:
            return None

    def get(self, version: str) -> ModelBundle:
        if version not in self._cache:
            mv = self.client.get_model_version(self.name, version)
            with tempfile.TemporaryDirectory() as d:
                p = self.mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="bundle/bundle.pkl",
                                                             dst_path=d)
                bundle = pickle.loads(Path(p).read_bytes())
            bundle.version = version
            self._cache[version] = bundle
        return self._cache[version]

    def champion(self) -> ModelBundle:
        return self.get(self.champion_version())

    def versions(self) -> list[dict]:
        out = []
        champ = chal = None
        try:
            champ = self.champion_version()
        except Exception:
            pass
        chal = self.challenger_version()
        for mv in self.client.search_model_versions(f"name='{self.name}'"):
            out.append({"version": str(mv.version), "champion": str(mv.version) == champ,
                        "challenger": str(mv.version) == chal, "run_id": mv.run_id,
                        "created": mv.creation_timestamp, **mv.tags})
        return sorted(out, key=lambda r: int(r["version"]))


def has_champion(reg: MLflowRegistry) -> bool:
    try:
        reg.champion_version()
        return True
    except Exception:
        return False


def mlflow_registry(cfg: dict) -> MLflowRegistry:
    m = cfg["mlflow"]
    return MLflowRegistry(m["tracking_uri"], m["model_name"], m["experiment"])
