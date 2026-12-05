"""Operational agent: observes the market session, chooses tools, executes and traces decisions.

Policy (deterministic, documented in DECISIONS.md D7):
  observe session phase
    WAITING   -> warm up history once (FETCH), make sure a model is loaded
    OPEN      -> if event already accepted: nothing
                 elif a payload is pending for it (restart): SUBMIT the identical payload again
                 else: FETCH -> verify identity -> VALIDATE -> DRIFT_CHECK
                       -> [RETRAIN_REQUESTED -> background TRAIN/QUALITY_CHECK/PROMOTE|REJECT]
                       -> PREDICT or ABSTAIN -> SUBMIT
    CLOSED    -> identical retry only, to recover a lost receipt
    FINISHED  -> FETCH final bars, settle matured labels, stop forecasting, keep delivering evidence
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import data as D
from . import metrics as MX
from . import model as M
from . import policy
from .client import MarketClient, Response, retry_post
from .config import Settings
from .drift import data_drift, performance_drift
from .evidence import Evidence, read_jsonl, append_jsonl, utcnow
from .features import build_features, latest_row
from .lifecycle import train_and_gate
from .registry import Registry

log = logging.getLogger(__name__)


def _key(session_id: str | None, event_id: str | None) -> str:
    """Decisions are unique per (session_id, event_id): event ids like evt-0001 repeat across
    sessions (e.g. a mock rehearsal followed by the real replay on the same volume)."""
    return f"{session_id}|{event_id}"


def _parse_utc(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None,
                 sleep=time.sleep):
        self.s = settings
        self.sleep = sleep
        self.registry = Registry(settings.state_path)
        self.ev = Evidence(settings.evidence_path, settings.roll_no,
                           settings.session_id or None, central=settings.replay)
        if settings.replay and client is None:
            client = MarketClient(settings.market_api_url, settings.market_api_token)
        self.client = client
        self.state_file = settings.state_path / "agent_state.json"
        self.history_file = settings.state_path / "history.json"
        self.lock = threading.RLock()
        self.st = self._load_state()
        self.history: list[dict] = json.loads(self.history_file.read_text()) \
            if self.history_file.exists() else []
        self.status = {"roll_no": settings.roll_no, "last_event_id": self.st.get("last_event_id"),
                       "state": "STARTING", "last_action": None, "model_version": None,
                       "drift_detected": bool(self.st.get("drift_active")),
                       "last_receipt_id": self.st.get("last_receipt_id")}
        self.latest_payload: dict | None = self.st.get("latest_payload")
        self._retrain_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.finished = False
        self.last_drift: dict | None = None      # latest drift check, shown on the dashboard

    # ------------------------------------------------------------------ state
    def _load_state(self) -> dict:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text())
            except json.JSONDecodeError:
                log.error("agent_state.json corrupt; rebuilding from evidence")
        st = {"accepted": {}, "pending": {}, "forecasts": {}, "events_seen": 0,
              "drift_active": False, "last_retrain_event": -999, "retrain_blocked": None,
              "warmed_up": False}
        # rebuild accepted receipts from the evidence log so a lost state file cannot cause
        # a second (conflicting) decision for an already accepted event
        for rec in read_jsonl(self.s.evidence_path / "predictions.jsonl"):
            if rec.get("http_status") in (200, 201) and rec.get("receipt"):
                st["accepted"][_key(rec.get("session_id"), rec["event_id"])] = {"payload": rec["payload"], "receipt": rec["receipt"]}
        return st

    def _save_state(self) -> None:
        with self.lock:
            self.s.state_path.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.st, indent=1, default=str))
            tmp.replace(self.state_file)

    def _save_history(self) -> None:
        tmp = self.history_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.history))
        tmp.replace(self.history_file)

    def _event(self, event_id, action, outcome, details, mv=None):
        self.status["last_action"] = action
        return self.ev.agent_event(event_id, action, outcome, details, mv)

    # ------------------------------------------------------------------ model
    def ensure_model(self) -> tuple[dict, M.TrainedModel] | None:
        loaded = self.registry.load_serving()
        if loaded is None and self.s.dataset_path.exists():
            log.info("no serving model; bootstrap training from %s", self.s.dataset_path)
            rep = D.validate_bars(D.load_csv(self.s.dataset_path))
            sha = D.canonical_sha256(rep.valid)
            self._event(None, "TRAIN", "BOOTSTRAP_START", {"dataset": str(self.s.dataset_path),
                                                          "rows": len(rep.valid), "data_sha256": sha})
            res = train_and_gate(D.to_frame(rep.valid), sha, self.registry,
                                 tracking_uri=self.s.mlflow_tracking_uri,
                                 trigger={"reason": "bootstrap_no_model"},
                                 emit=lambda a, o, d, mv: self._event(None, a, o, d, mv))
            MX.RETRAINS.labels(outcome="promoted" if res.outcome == "promoted" else
                               ("rejected" if res.outcome == "rejected" else "failed")).inc()
            loaded = self.registry.load_serving()
        if loaded:
            e = loaded[0]
            MX.MODEL_READY.set(1)
            MX.MODEL_INFO.info({"version": e["version"], "sha256": e["sha256"],
                                "trained_through": e["trained_through"]})
            self.status["model_version"] = e["version"]
        else:
            MX.MODEL_READY.set(0)
            self.status["model_version"] = None
        return loaded

    def ready(self) -> bool:
        return self.registry.serving_entry() is not None and MX.MODEL_READY._value.get() == 1

    # ---------------------------------------------------------------- offline
    def run_offline(self) -> dict | None:
        """Offline mode: never contacts the instructor API. Validate the local CSV, check drift,
        produce a local forecast for the last row (not submitted)."""
        self.status["state"] = "OFFLINE_PROCESSING"
        raw = D.load_csv(self.s.dataset_path)
        rep = D.validate_bars(raw)
        if rep.rejected:
            MX.VALIDATION_FAILURES.inc(len(rep.rejected))
        self._event(None, "VALIDATE", "OK" if not rep.rejected else "PARTIAL", rep.summary())
        self.history = D.merge_history(self.history, rep.valid)
        self._save_history()
        loaded = self.ensure_model()
        df = D.to_frame(self.history)
        dd = data_drift(df)
        self.last_drift = {"data": dd, "performance": None, "detected": dd["detected"]}
        MX.DRIFT.set(int(dd["detected"]))
        MX.DRIFT_STAT.set(dd.get("statistic", 0.0))
        self.status["drift_detected"] = dd["detected"]
        self._event(None, "DRIFT_CHECK", "DETECTED" if dd["detected"] else "OK", dd,
                    loaded and loaded[0]["version"])
        last = self.history[-1]
        payload = self._decide(event_id="offline", session_id="offline", as_of=last["date"],
                               target_date=None, received=raw, df=df, rep=rep,
                               drift_detected=dd["detected"])
        payload["note"] = "offline mode: local forecast only, never submitted"
        self.latest_payload = payload
        (self.s.evidence_path / "offline_forecast.json").write_text(json.dumps(payload, indent=2))
        self.status["state"] = "IDLE_OFFLINE"
        return payload

    # ----------------------------------------------------------------- decide
    def _decide(self, *, event_id, session_id, as_of, target_date, received, df, rep,
                drift_detected) -> dict:
        """Build the prediction envelope (PREDICTED or ABSTAINED)."""
        data_sha = D.canonical_sha256(received)
        base = {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": session_id,
                "event_id": event_id, "symbol": "NVDA", "as_of": as_of, "target_date": target_date,
                "drift_detected": bool(drift_detected)}
        loaded = self.registry.load_serving()

        def abstain(reason, details):
            p = {**base, "status": "ABSTAINED", "direction": None, "probability_up": None,
                 "model_version": loaded[0]["version"] if loaded else None,
                 "model_sha256": loaded[0]["sha256"] if loaded else None,
                 "trained_through": loaded[0]["trained_through"] if loaded else None,
                 "data_sha256": data_sha, "reason_code": reason}
            self._event(event_id, "ABSTAIN", reason, details, p["model_version"])
            return p

        if data_sha is None:
            return abstain("INVALID_DATA", {"reason": "snapshot not serialisable"})
        valid_dates = {r["date"] for r in rep.valid}
        if as_of not in valid_dates:
            return abstain("INVALID_DATA", {"reason": "as_of bar missing or invalid",
                                            "as_of": as_of, "validation": rep.summary()})
        total = len(rep.valid) + len(rep.rejected)
        if total and len(rep.rejected) / total > policy.MAX_REJECTED_FRACTION:
            return abstain("INVALID_DATA", {"reason": "too many invalid rows",
                                            "rejected_fraction": len(rep.rejected) / total,
                                            "limit": policy.MAX_REJECTED_FRACTION})
        if not loaded:
            return abstain("MODEL_UNAVAILABLE", {"reason": "no verified model artifact"})
        entry, mdl = loaded
        if entry["trained_through"] > as_of:
            return abstain("MODEL_UNAVAILABLE", {"reason": "model trained past as_of (leakage guard)",
                                                 "trained_through": entry["trained_through"]})
        upto = df[df["date"] <= as_of].reset_index(drop=True)
        if len(upto) < policy.MIN_HISTORY_FOR_FEATURES:
            return abstain("INSUFFICIENT_DATA", {"rows": len(upto),
                                                 "required": policy.MIN_HISTORY_FOR_FEATURES})
        feat = build_features(upto)
        row = latest_row(feat)
        if row is None or row["date"].iloc[0] != as_of:
            return abstain("INSUFFICIENT_DATA", {"reason": "features unavailable for as_of"})
        p = float(mdl.predict_proba(row)[0])
        if not M.valid_probability(p):
            return abstain("MODEL_UNAVAILABLE", {"reason": "non-finite probability"})
        p = round(p, 6)
        MX.PROB_UP.set(p)
        payload = {**base, "status": "PREDICTED", "direction": "UP" if p > 0.5 else "DOWN",
                   "probability_up": p, "model_version": entry["version"],
                   "model_sha256": entry["sha256"], "trained_through": entry["trained_through"],
                   "data_sha256": data_sha, "reason_code": "OK"}
        self._event(event_id, "PREDICT", payload["direction"],
                    {"probability_up": p, "as_of": as_of, "target_date": target_date,
                     "features": {k: float(v) for k, v in row.iloc[0].items()
                                  if k not in ("date", "label", "close") and v == v}},
                    entry["version"])
        return payload

    # ----------------------------------------------------------------- replay
    def run_replay(self) -> None:
        self.ensure_model()
        sender = threading.Thread(target=self._evidence_loop, daemon=True, name="evidence")
        sender.start()
        self.status["state"] = "LISTENING"
        while not self._stop.is_set():
            interval = self.step()
            if self.finished:
                break
            self.sleep(interval)
        self.status["state"] = "FINISHED" if self.finished else "STOPPED"

    def stop(self) -> None:
        self._stop.set()

    def step(self) -> float:
        """One poll + reaction. Returns seconds to wait before the next poll."""
        r = self.client.session()
        if r.status != 200 or not isinstance(r.body, dict):
            MX.POLL_ERRORS.inc()
            if r.status in (401, 403):
                self.status["state"] = "AUTH_ERROR"
                self._event(None, "ERROR", f"HTTP_{r.status}", {"stage": "session", "error": r.error})
                return max(self.s.poll_seconds, 30)
            return r.retry_after or self.s.poll_seconds
        sess = r.body
        interval = float(sess.get("poll_seconds") or self.s.poll_seconds)
        if self.s.session_id and sess.get("session_id") != self.s.session_id:
            self.status["state"] = "SESSION_MISMATCH"
            return interval
        self.st["evidence_deadline_utc"] = sess.get("evidence_deadline_utc")
        phase = sess.get("phase")
        if phase == "WAITING":
            self.status["state"] = "WAITING"
            if not self.st.get("warmed_up"):
                self._warm_up()
        elif phase == "OPEN":
            self._on_open(sess)
        elif phase == "CLOSED":
            self.status["state"] = "CLOSED"
            self._recover_receipt(sess.get("session_id"), sess.get("event_id"))
        elif phase == "FINISHED":
            self._on_finished(sess)
        return interval

    def _warm_up(self) -> None:
        r = self.client.bars(self.s.bars_limit)
        if r.status == 200 and isinstance(r.body, dict):
            rep = D.validate_bars(r.body.get("bars") or [])
            self.history = D.merge_history(self.history, rep.valid)
            self._save_history()
            self.st["warmed_up"] = True
            self._save_state()
            self._event(None, "FETCH", "WARMUP", {"bars": len(r.body.get("bars") or []),
                                                  "valid": len(rep.valid)})
            self._align_model_with_visible_data()

    def _align_model_with_visible_data(self, upto: str | None = None, event_id: str | None = None) -> None:
        """If the serving model was fitted on data later than what the server says is visible
        (possible when the dev CSV overlaps the replay window), it would leak future labels and
        every forecast would be refused by the leakage guard. WAITING has no deadline, so retrain
        synchronously on visible history only."""
        rows = [h for h in self.history if upto is None or h["date"] <= upto]
        e = self.registry.serving_entry()
        if not e or not rows or e["trained_through"] <= rows[-1]["date"]:
            return
        req = {"reason": "model_ahead_of_visible_data", "trained_through": e["trained_through"],
               "visible_through": rows[-1]["date"]}
        self._event(event_id, "RETRAIN_REQUESTED", "QUEUED", req, e["version"])
        self._retrain(event_id, req, rows)

    def _on_open(self, sess: dict) -> None:
        eid = sess.get("event_id")
        if not eid:
            return
        k = _key(sess.get("session_id"), eid)
        if k in self.st["accepted"]:
            self.status["state"] = "SUBMITTED"
            return  # a repeated poll is not a new trading day
        if k in self.st["pending"]:
            self._submit(eid, self.st["pending"][k], sess)   # restart: same payload
            return
        self.process_event(sess)

    def process_event(self, sess: dict) -> dict | None:
        eid, as_of, target = sess["event_id"], sess.get("as_of"), sess.get("next_session")
        t0 = time.perf_counter()
        self.status["state"] = "PROCESSING"
        r = self.client.bars(self.s.bars_limit)
        if r.status != 200 or not isinstance(r.body, dict):
            MX.POLL_ERRORS.inc()
            self._event(eid, "FETCH", "FAILED", {"http_status": r.status, "error": r.error})
            return None
        body = r.body
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != \
                (sess.get("session_id"), eid, as_of):
            self._event(eid, "FETCH", "IDENTITY_MISMATCH",
                        {"session": [sess.get("session_id"), eid, as_of],
                         "bars": [body.get("session_id"), body.get("event_id"), body.get("as_of")]})
            return None   # discard; re-poll
        snap = self.ev.save_snapshot(eid, body)
        received = body.get("bars") or []
        self._event(eid, "FETCH", "OK", {"bars": len(received), "as_of": as_of,
                                         "snapshot": str(snap.name)})
        rep = D.validate_bars(received)
        if rep.rejected:
            MX.VALIDATION_FAILURES.inc(len(rep.rejected))
        self._event(eid, "VALIDATE", "OK" if not rep.rejected else "FAILED",
                    {**rep.summary(), "rejected_rows": rep.rejected[:20]}, self.status["model_version"])
        with self.lock:
            self.history = D.merge_history(self.history, rep.valid)
            self._save_history()
            self.st["events_seen"] += 1
        self._settle_labels()
        df = D.to_frame([h for h in self.history if h["date"] <= as_of]) if self.history else None
        e = self.registry.serving_entry()
        if e and as_of and e["trained_through"] > as_of and \
                not (self._retrain_thread and self._retrain_thread.is_alive()):
            # warm-up was missed (e.g. service started after WAITING): realign now. A fit takes
            # about a second, far inside the event window, and prevents a MODEL_UNAVAILABLE abstention.
            self._align_model_with_visible_data(upto=as_of, event_id=eid)
        drift = self._drift_check(eid, df)
        payload = self._decide(event_id=eid, session_id=sess.get("session_id"), as_of=as_of,
                               target_date=target, received=received,
                               df=df if df is not None else D.to_frame([]), rep=rep,
                               drift_detected=drift)
        if payload["status"] == "PREDICTED" and target:
            self.st["forecasts"][as_of] = {"p": payload["probability_up"], "target": target,
                                           "baseline_p": self._baseline_now(df)}
        with self.lock:
            self.st["pending"][_key(sess.get("session_id"), eid)] = payload   # persist BEFORE sending
            self.st["last_event_id"] = eid
            self._save_state()
        self.latest_payload = payload
        self.status["last_event_id"] = eid
        self._submit(eid, payload, sess)
        MX.LATENCY.observe(time.perf_counter() - t0)
        MX.LAST_EVENT_TS.set(time.time())
        MX.EVENTS.labels(outcome=payload["status"]).inc()
        self._maybe_retrain(eid)
        return payload

    def _baseline_now(self, df) -> float:
        if df is None or len(df) < 2:
            return 0.5
        c = df["close"].values
        y = (c[1:] > c[:-1]).astype(float)
        return M.baseline_prob(y)

    def _submit(self, eid: str, payload: dict, sess: dict) -> Response:
        deadline = _parse_utc(sess.get("deadline_utc"))

        def on_attempt(n, resp: Response):
            append_jsonl(self.ev.predictions, {
                "timestamp_utc": utcnow(), "roll_no": self.s.roll_no,
                "session_id": payload.get("session_id"), "event_id": eid, "attempt_no": n,
                "payload": payload, "http_status": resp.status,
                "receipt": resp.body if resp.status in (200, 201) else None, "error": resp.error})
            if resp.status not in (200, 201):
                MX.SUBMISSION_FAILURES.inc()

        resp = retry_post(self.client.post_prediction, payload, deadline, on_attempt, sleep=self.sleep)
        if resp.status in (200, 201) and isinstance(resp.body, dict) and resp.body.get("receipt_id"):
            with self.lock:
                self.st["accepted"][_key(payload.get("session_id"), eid)] = {"payload": payload,
                                                                              "receipt": resp.body}
                self.st["pending"].pop(_key(payload.get("session_id"), eid), None)
                self.st["last_receipt_id"] = resp.body["receipt_id"]
                self._save_state()
            self.status.update(state="SUBMITTED", last_receipt_id=resp.body["receipt_id"])
            if resp.status == 201:
                MX.PREDICTIONS.labels(status=payload["status"]).inc()
            self._event(eid, "SUBMIT", "ACCEPTED", {"http_status": resp.status,
                                                    "receipt_id": resp.body["receipt_id"]},
                        payload.get("model_version"))
        else:
            if resp.status == 409:
                self.st["pending"].pop(_key(payload.get("session_id"), eid), None)   # never send a revision
                self._save_state()
            self.status["state"] = "SUBMIT_FAILED"
            self._event(eid, "SUBMIT", f"FAILED_{resp.status}", {"error": resp.error},
                        payload.get("model_version"))
        return resp

    def _recover_receipt(self, sid: str | None, eid: str | None) -> None:
        k = _key(sid, eid)
        if eid and k in self.st["pending"] and k not in self.st["accepted"]:
            p = self.st["pending"][k]
            resp = self.client.post_prediction(p)   # identical retry may return original receipt
            append_jsonl(self.ev.predictions, {
                "timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": p["session_id"],
                "event_id": eid, "attempt_no": -1, "payload": p, "http_status": resp.status,
                "receipt": resp.body if resp.status in (200, 201) else None, "error": resp.error})
            if resp.status in (200, 201):
                self.st["accepted"][k] = {"payload": p, "receipt": resp.body}
            self.st["pending"].pop(k, None)
            self._save_state()

    def _on_finished(self, sess: dict) -> None:
        if self.finished:
            return
        r = self.client.bars(self.s.bars_limit)
        if r.status == 200 and isinstance(r.body, dict):
            rep = D.validate_bars(r.body.get("bars") or [])
            self.history = D.merge_history(self.history, rep.valid)
            self._save_history()
            self._settle_labels()
            self._event(None, "FETCH", "FINAL", {"as_of": sess.get("as_of"), "bars": len(rep.valid)})
        self.status["state"] = "FINISHED"
        self.finished = True

    # ------------------------------------------------------- drift & retrain
    def _settle_labels(self) -> None:
        """Update performance statistics only for forecasts whose target close is now known."""
        closes = {h["date"]: h["close"] for h in self.history}
        matured = self.st.setdefault("matured", [])
        done = {m["as_of"] for m in matured}
        for as_of, f in list(self.st["forecasts"].items()):
            if as_of in done or f["target"] not in closes or as_of not in closes:
                continue
            truth = int(closes[f["target"]] > closes[as_of])
            matured.append({"as_of": as_of, "probability_up": f["p"], "truth": truth,
                            "baseline_p": f["baseline_p"]})
        pd_ = performance_drift(matured)
        if "model_brier" in pd_:
            MX.ROLLING_BRIER.labels(who="model").set(pd_["model_brier"])
            MX.ROLLING_BRIER.labels(who="baseline").set(pd_["baseline_brier"])

    def _drift_check(self, eid: str, df) -> bool:
        if df is None or len(df) == 0:
            self._event(eid, "DRIFT_CHECK", "SKIPPED", {"reason": "no valid history"})
            return False
        dd = data_drift(df)
        pf = performance_drift(self.st.get("matured", []))
        detected = bool(dd["detected"] or pf["detected"])
        self.last_drift = {"data": dd, "performance": pf, "detected": detected, "event_id": eid}
        MX.DRIFT.set(int(detected))
        MX.DRIFT_STAT.set(dd.get("statistic", 0.0))
        self.status["drift_detected"] = detected
        new_alert = detected and not self.st.get("drift_active")
        cooldown_ok = self.st["events_seen"] - self.st.get("last_retrain_event", -999) >= \
            policy.RETRAIN_COOLDOWN_EVENTS
        self._event(eid, "DRIFT_CHECK", "DETECTED" if detected else "OK",
                    {"statistic": dd.get("statistic"), "threshold": policy.DRIFT_KS_THRESHOLD,
                     "window": dd["window"], "data": dd, "performance": pf,
                     "new_alert": new_alert, "cooldown_ok": cooldown_ok},
                    self.status["model_version"])
        self.st["drift_active"] = detected
        if new_alert and cooldown_ok:
            self.st["retrain_request"] = {"trigger_event": eid, "reason": "drift_alert",
                                          "statistic": dd.get("statistic"),
                                          "performance_drift": pf["detected"]}
            self._event(eid, "RETRAIN_REQUESTED", "QUEUED", self.st["retrain_request"],
                        self.status["model_version"])
        self._save_state()
        return detected

    def _maybe_retrain(self, eid: str) -> None:
        """Start queued (or previously BLOCKED) retraining in the background so polling never stops."""
        req = self.st.get("retrain_request") or self.st.get("retrain_blocked")
        if not req or (self._retrain_thread and self._retrain_thread.is_alive()):
            return
        self.st["retrain_request"] = None
        self.st["last_retrain_event"] = self.st["events_seen"]
        self._save_state()
        rows = list(self.history)
        self._retrain_thread = threading.Thread(target=self._retrain, args=(eid, req, rows),
                                                daemon=True, name="retrain")
        self._retrain_thread.start()

    def _retrain(self, eid: str, req: dict, rows: list[dict]) -> None:
        prev_state = self.status["state"]
        self.status["state"] = "RETRAINING"
        try:
            sha = D.canonical_sha256(rows)
            res = train_and_gate(D.to_frame(rows), sha, self.registry,
                                 tracking_uri=self.s.mlflow_tracking_uri,
                                 trigger={**req, "trigger_event": eid},
                                 emit=lambda a, o, d, mv: self._event(eid, a, o, d, mv),
                                 data_version=f"replay-{rows[-1]['date']}")
            if res.outcome == "blocked":
                self.st["retrain_blocked"] = req     # resume automatically when data suffices
            else:
                self.st["retrain_blocked"] = None
                MX.RETRAINS.labels(outcome=res.outcome if res.outcome in ("promoted", "rejected")
                                   else "failed").inc()
            self.ensure_model()
        except Exception as exc:  # never kill the agent
            MX.RETRAINS.labels(outcome="failed").inc()
            self._event(eid, "ERROR", "RETRAIN_CRASH", {"error": str(exc)})
        finally:
            self._save_state()
            if self.status["state"] == "RETRAINING":
                self.status["state"] = prev_state

    # --------------------------------------------------------------- evidence
    def _evidence_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.flush_evidence()
            except Exception as exc:
                log.error("evidence delivery error: %s", exc)
            dl = _parse_utc(self.st.get("evidence_deadline_utc"))
            if self.finished and (dl is None or time.time() > dl) and \
                    MX.EVIDENCE_PENDING._value.get() == 0:
                return
            self.sleep(2)

    def flush_evidence(self) -> int:
        delivered = {r["payload"]["evidence_id"] for r in read_jsonl(self.ev.agent_receipts)
                     if r.get("http_status") in (200, 201, 409, 422) and r.get("payload")}
        pending = [e for e in read_jsonl(self.ev.outbox) if e["evidence_id"] not in delivered]
        MX.EVIDENCE_PENDING.set(len(pending))
        sent = 0
        for env in pending:
            resp = self.client.post_agent_event(env)
            append_jsonl(self.ev.agent_receipts, {"timestamp_utc": utcnow(), "payload": env,
                                                  "http_status": resp.status,
                                                  "receipt": resp.body if resp.status in (200, 201) else None,
                                                  "error": resp.error})
            if resp.status in (200, 201):
                sent += 1
            elif resp.status is None or resp.status in (429, 503):
                break   # transient: try again on the next loop
        MX.EVIDENCE_PENDING.set(max(0, len(pending) - sent))
        return sent

    # ------------------------------------------------------------- dashboard
    def dashboard(self, n_recent: int = 15) -> dict:
        """Read-only summary for the web page. Contains no secrets (no token, no webhook)."""
        reg = self.registry.snapshot()
        serving = reg["models"].get(reg["serving"]) if reg["serving"] else None
        model = None
        if serving:
            gate = (serving.get("metrics") or {}).get("gate") or {}
            cv = (serving.get("metrics") or {}).get("cv") or {}
            model = {"version": serving["version"], "sha256": serving["sha256"],
                     "family": serving["family"], "params": serving["params"],
                     "trained_through": serving["trained_through"], "n_train": serving["n_train"],
                     "mlflow_run_id": serving["mlflow_run_id"],
                     "holdout": gate.get("candidate"), "baseline": gate.get("baseline"),
                     "walk_forward": cv}
        recent = []
        for r in read_jsonl(self.ev.predictions)[-200:]:
            if r.get("attempt_no") in (1, -1) or r.get("http_status") in (200, 201):
                p = r.get("payload") or {}
                recent.append({"event_id": r.get("event_id"), "as_of": p.get("as_of"),
                               "target_date": p.get("target_date"), "status": p.get("status"),
                               "direction": p.get("direction"), "probability_up": p.get("probability_up"),
                               "reason_code": p.get("reason_code"), "model_version": p.get("model_version"),
                               "http_status": r.get("http_status")})
        dedup = {}
        for x in recent:
            dedup[x["event_id"]] = x
        matured = self.st.get("matured", [])
        perf = performance_drift(matured) if matured else None
        history = [h for h in reg["history"]][-10:]
        prices = [{"date": h["date"], "close": h["close"]} for h in self.history[-180:]]
        return {"roll_no": self.s.roll_no, "mode": self.s.data_mode, "status": dict(self.status),
                "prices": prices,
                "latest": self.latest_payload, "model": model, "drift": self.last_drift,
                "recent": list(dedup.values())[-n_recent:][::-1],
                "matured": {"n": len(matured), "performance": perf,
                            "last": matured[-n_recent:][::-1]},
                "lifecycle": history[::-1],
                "models": [{"version": v, "status": e["status"], "trained_through": e["trained_through"],
                            "holdout_brier": ((e.get("metrics") or {}).get("gate") or {}).get("candidate", {}).get("brier")}
                           for v, e in reg["models"].items()][::-1]}
