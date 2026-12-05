"""File-based model registry: serving pointer, versioned artifacts, promotion history, fallback."""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import model as M

log = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Registry:
    def __init__(self, state_path: Path):
        self.root = Path(state_path)
        self.models_dir = self.root / "models"
        self.file = self.root / "registry.json"
        self._lock = threading.RLock()
        self._loaded: tuple[str, M.TrainedModel] | None = None
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.file.exists():
            self._write({"serving": None, "previous": [], "models": {}, "history": []})

    # ---- persistence --------------------------------------------------------
    def _read(self) -> dict:
        return json.loads(self.file.read_text())

    def _write(self, data: dict) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
        tmp.replace(self.file)

    def snapshot(self) -> dict:
        with self._lock:
            return self._read()

    # ---- versions -----------------------------------------------------------
    def next_version(self) -> str:
        with self._lock:
            return f"nvda-v{len(self._read()['models']) + 1}"

    def register(self, m: M.TrainedModel, *, run_id: str | None, metrics: dict,
                 status: str) -> dict:
        """Persist a candidate artifact (promoted or not) so rejected candidates stay auditable."""
        with self._lock:
            data = self._read()
            version = f"nvda-v{len(data['models']) + 1}"
            path = self.models_dir / f"{version}.joblib"
            sha = M.save(m, path)
            entry = {"version": version, "path": str(path), "sha256": sha, "family": m.family,
                     "params": m.params, "trained_through": m.trained_through,
                     "data_sha256": m.data_sha256, "n_train": m.n_train,
                     "mlflow_run_id": run_id, "metrics": metrics, "status": status,
                     "created_utc": utcnow()}
            data["models"][version] = entry
            self._write(data)
            return entry

    def promote(self, version: str, reason: str) -> dict:
        with self._lock:
            data = self._read()
            if version not in data["models"]:
                raise KeyError(version)
            old = data["serving"]
            if old:
                data["previous"].append(old)
            data["serving"] = version
            data["models"][version]["status"] = "serving"
            if old and old in data["models"]:
                data["models"][old]["status"] = "retired"
            rec = {"ts": utcnow(), "action": "PROMOTE", "from": old, "to": version, "reason": reason}
            data["history"].append(rec)
            self._write(data)
            self._loaded = None
            return rec

    def reject(self, version: str, reason: str) -> dict:
        with self._lock:
            data = self._read()
            data["models"][version]["status"] = "rejected"
            rec = {"ts": utcnow(), "action": "REJECT", "version": version,
                   "serving": data["serving"], "reason": reason}
            data["history"].append(rec)
            self._write(data)
            return rec

    # ---- serving ------------------------------------------------------------
    def serving_entry(self) -> dict | None:
        with self._lock:
            data = self._read()
            v = data["serving"]
            return data["models"].get(v) if v else None

    def load_serving(self) -> tuple[dict, M.TrainedModel] | None:
        """Load the serving model, verifying its hash. If it is missing or corrupt, fall back to
        the most recent previous model that still verifies, and record the rollback."""
        with self._lock:
            data = self._read()
            if self._loaded and self._loaded[0] == data["serving"]:
                return data["models"][data["serving"]], self._loaded[1]
            candidates = ([data["serving"]] if data["serving"] else []) + list(reversed(data["previous"]))
            for i, v in enumerate(candidates):
                e = data["models"].get(v)
                if not e:
                    continue
                try:
                    m = M.load(Path(e["path"]), e["sha256"])
                except Exception as exc:  # corrupt / missing artifact
                    log.error("model %s failed to load: %s", v, exc)
                    continue
                if i > 0:  # fallback happened
                    bad = data["serving"]
                    data["serving"] = v
                    data["previous"] = [p for p in data["previous"] if p != v]
                    if bad in data["models"]:
                        data["models"][bad]["status"] = "failed_load"
                    data["models"][v]["status"] = "serving"
                    data["history"].append({"ts": utcnow(), "action": "ROLLBACK", "from": bad,
                                            "to": v, "reason": "serving artifact failed hash/load"})
                    self._write(data)
                self._loaded = (v, m)
                return e, m
            return None
