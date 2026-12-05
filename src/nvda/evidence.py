"""Append-only JSON Lines evidence + durable outbox for central agent-event delivery."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AGENT_ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
                 "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
# actions forwarded to the central evidence endpoint (spec: drift checks, validation failures,
# alerts, retraining, quality checks, promotion/rejection)
CENTRAL_ACTIONS = {"DRIFT_CHECK", "VALIDATE", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
                   "PROMOTE", "REJECT", "ABSTAIN", "ERROR"}
_lock = threading.RLock()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(o: Any) -> Any:
    """Make details JSON-safe (no NaN/inf, no numpy types)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False)
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn last line after a crash must not break restart
    return out


class Evidence:
    def __init__(self, root: Path, roll_no: str, session_id: str | None, central: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "snapshots").mkdir(exist_ok=True)
        self.roll_no, self.session_id, self.central = roll_no, session_id, central
        self.predictions = self.root / "predictions.jsonl"
        self.agent_events = self.root / "agent_events.jsonl"
        self.agent_receipts = self.root / "agent_receipts.jsonl"
        self.outbox = self.root / "evidence_outbox.jsonl"
        self._seq = len(read_jsonl(self.agent_events))
        self.last_action: str | None = None

    def agent_event(self, event_id: str | None, action: str, outcome: str, details: dict,
                    model_version: str | None) -> dict:
        assert action in AGENT_ACTIONS, action
        with _lock:
            self._seq += 1
            rec = {"timestamp_utc": utcnow(), "roll_no": self.roll_no, "session_id": self.session_id,
                   "event_id": event_id, "action": action, "outcome": outcome,
                   "model_version": model_version, "details": _clean(details)}
            append_jsonl(self.agent_events, rec)
            self.last_action = action
            if self.central and action in CENTRAL_ACTIONS:
                env = {"schema_version": "1.0", "roll_no": self.roll_no, "session_id": self.session_id,
                       "event_id": event_id,
                       "evidence_id": f"{(event_id or 'session')[:40]}-{action.lower()}-{self._seq}-{uuid.uuid4().hex[:8]}",
                       "timestamp_utc": rec["timestamp_utc"], "action": action, "outcome": outcome,
                       "model_version": model_version, "details": _shrink(rec["details"])}
                append_jsonl(self.outbox, env)
            return rec

    def save_snapshot(self, event_id: str, body: Any) -> Path:
        p = self.root / "snapshots" / f"{event_id}.json"
        if not p.exists():  # preserve the ORIGINAL received snapshot
            p.write_text(json.dumps(body, ensure_ascii=False))
        return p


def _shrink(details: dict, limit: int = 48_000) -> dict:
    """Keep the central payload well under the 64 KiB limit."""
    s = json.dumps(details, default=str)
    if len(s) <= limit:
        return details
    keep = {k: v for k, v in details.items() if len(json.dumps(v, default=str)) < 4000}
    keep["truncated"] = True
    return keep
