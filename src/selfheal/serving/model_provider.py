"""Loads the champion model for serving and keeps it in sync with the registry."""
from __future__ import annotations

import logging
import pickle
import threading
import time

from selfheal.config import resolve
from selfheal.model import ModelBundle

log = logging.getLogger("selfheal.api")


class ModelProvider:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.source = cfg["api"]["model_source"]
        self.bundle: ModelBundle | None = None
        self.loaded_at: float | None = None
        self._lock = threading.Lock()
        self._registry = None
        self.listeners: list = []      # called with the new bundle after every swap

    # ------------------------------------------------------------------ helpers
    def registry(self):
        if self._registry is None:
            from selfheal.registry import mlflow_registry
            self._registry = mlflow_registry(self.cfg)
        return self._registry

    @property
    def threshold(self) -> float:
        return float(self.bundle.meta.get("threshold", self.cfg["model"]["decision_threshold"]))

    def _swap(self, bundle: ModelBundle) -> None:
        with self._lock:
            self.bundle = bundle
            self.loaded_at = time.time()
        for fn in self.listeners:
            fn(bundle)
        log.info("serving model version %s", bundle.version)

    def _from_file(self) -> ModelBundle:
        b = pickle.loads(resolve(self.cfg["api"]["model_path"]).read_bytes())
        b.version = b.version or "file"
        return b

    # ------------------------------------------------------------------ public
    def load(self) -> ModelBundle:
        if self.source == "mlflow":
            try:
                reg = self.registry()
                v = reg.champion_version()
                b = reg.get(v)
                b.version = v
                self._swap(b)
                return b
            except Exception as e:  # registry not reachable / empty -> serve the DVC-versioned file
                log.warning("registry unavailable (%s); falling back to %s", e, self.cfg["api"]["model_path"])
        b = self._from_file()
        self._swap(b)
        return b

    def refresh(self) -> bool:
        """Reload if the registry's champion alias moved. Returns True if the model changed."""
        if self.source != "mlflow":
            return False
        try:
            reg = self.registry()
            v = reg.champion_version()
        except Exception as e:
            log.debug("refresh skipped: %s", e)
            return False
        if self.bundle is not None and str(self.bundle.version) == str(v):
            return False
        b = reg.get(v)
        b.version = v
        self._swap(b)
        return True

    def start_polling(self, every_s: float) -> None:
        def loop():
            while True:
                time.sleep(every_s)
                try:
                    self.refresh()
                except Exception as e:  # keep serving the current model
                    log.warning("champion refresh failed: %s", e)
        threading.Thread(target=loop, daemon=True, name="champion-poller").start()
