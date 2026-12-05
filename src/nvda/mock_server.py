"""Local mock of the instructor market API (contract v1 + v2) for development and tests.

It replays a CSV: the first `warmup` rows are history, then each `advance()` releases one
completed session as an OPEN event. Faults can be injected per event to exercise
validation (null close, duplicate date, negative volume, bad OHLC) and drift (volatility shift).
Run standalone:  python -m nvda.mock_server --csv data/nvda.csv --warmup 1000
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import threading
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from . import data as D


class MockMarket:
    def __init__(self, rows: list[dict], warmup: int, token: str = "test-token",
                 session_id: str = "mock-01", roll_no: str = "22I-1157", window_s: int = 90,
                 poll_seconds: int = 1):
        self.rows = [dict(r) for r in rows]
        self.token, self.session_id, self.roll_no = token, session_id, roll_no
        self.window_s, self.poll_seconds = window_s, poll_seconds
        self.visible = warmup           # rows visible
        self.warmup = warmup
        self.event_no = 0
        self.phase = "WAITING"
        self.deadline: datetime | None = None
        self.faults: dict[int, str] = {}  # event_no -> fault kind
        self.predictions: dict[str, dict] = {}
        self.evidence: dict[str, dict] = {}
        self.lock = threading.Lock()

    # ---- control -----------------------------------------------------------
    def advance(self) -> None:
        with self.lock:
            if self.visible >= len(self.rows) - 1:
                self.phase, self.visible = "FINISHED", len(self.rows)
                return
            self.visible += 1
            self.event_no += 1
            self.phase = "OPEN"
            self.deadline = datetime.now(timezone.utc) + timedelta(seconds=self.window_s)

    def close(self) -> None:
        self.phase = "CLOSED"

    @property
    def event_id(self):
        return f"evt-{self.event_no:04d}" if self.event_no and self.phase != "FINISHED" else None

    def session(self) -> dict:
        as_of = self.rows[self.visible - 1]["date"] if self.phase != "WAITING" else None
        nxt = self.rows[self.visible]["date"] if self.phase in ("OPEN", "CLOSED") and \
            self.visible < len(self.rows) else None
        return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY",
                "phase": self.phase, "as_of": as_of, "next_session": nxt,
                "event_id": self.event_id if self.phase in ("OPEN", "CLOSED") else None,
                "deadline_utc": self.deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
                if self.deadline and self.phase in ("OPEN", "CLOSED") else None,
                "poll_seconds": self.poll_seconds, "evidence_deadline_utc": None}

    def bars(self, limit: int) -> dict:
        vis = copy.deepcopy(self.rows[: self.visible])[-limit:]
        for b in vis:
            for k in ("open", "high", "low", "close"):
                b[k] = float(b[k])
            b["volume"] = int(float(b["volume"]))
        fault = self.faults.get(self.event_no)
        if fault and self.phase == "OPEN" and vis:
            last = vis[-1]
            if fault == "null_close":
                last["close"] = None
            elif fault == "negative_volume":
                last["volume"] = -5
            elif fault == "bad_ohlc":
                last["high"] = last["low"] / 2
            elif fault == "duplicate":
                vis.append(dict(vis[-1]))
            elif fault == "old_row_bad":
                vis[-5]["close"] = None
        s = self.session()
        return {"session_id": self.session_id, "event_id": s["event_id"], "as_of": s["as_of"],
                "bars": vis}


def create_mock_app(market: MockMarket) -> FastAPI:
    app = FastAPI(title="mock instructor API")

    def auth(h: str | None):
        if h != f"Bearer {market.token}":
            return JSONResponse({"error_code": "UNAUTHORIZED", "message": "bad token"}, 401)
        return None

    @app.get("/v1/session")
    def session(authorization: str | None = Header(None)):
        return auth(authorization) or market.session()

    @app.get("/v1/bars")
    def bars(limit: int = 750, authorization: str | None = Header(None)):
        if not 1 <= limit <= 1500:
            return JSONResponse({"error_code": "INVALID", "message": "limit"}, 422)
        return auth(authorization) or market.bars(limit)

    def _store(store: dict, key: str, payload: dict):
        receipt = {"receipt_id": hashlib.md5(key.encode()).hexdigest(),
                   "accepted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "status": "ACCEPTED"}
        if key in store:
            if store[key]["payload"] == payload:
                return JSONResponse(store[key]["receipt"], 200)
            return JSONResponse({"error_code": "CONFLICT", "message": "different payload"}, 409)
        store[key] = {"payload": payload, "receipt": receipt}
        return JSONResponse(receipt, 201)

    @app.post("/v1/predictions")
    async def predictions(request: Request, authorization: str | None = Header(None)):
        if (a := auth(authorization)):
            return a
        if request.headers.get("content-type") != "application/json":
            return JSONResponse({"error_code": "INVALID", "message": "content-type"}, 422)
        p = json.loads(await request.body())
        required = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                    "target_date", "status", "direction", "probability_up", "model_version",
                    "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"}
        if set(p) != required:
            return JSONResponse({"error_code": "INVALID", "message": f"keys {sorted(set(p) ^ required)}"}, 422)
        if p["roll_no"] != market.roll_no or p["session_id"] != market.session_id:
            return JSONResponse({"error_code": "FORBIDDEN", "message": "identity"}, 403)
        key = p["event_id"]
        if key not in market.predictions and (market.phase != "OPEN" or key != market.event_id):
            return JSONResponse({"error_code": "STALE", "message": "event closed"}, 409)
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not isinstance(pu, (int, float)) or not 0 <= pu <= 1 or \
                    p["direction"] != ("UP" if pu > 0.5 else "DOWN"):
                return JSONResponse({"error_code": "INVALID", "message": "probability/direction"}, 422)
            if p["trained_through"] and p["trained_through"] > p["as_of"]:
                return JSONResponse({"error_code": "INVALID", "message": "trained_through"}, 422)
        return _store(market.predictions, key, p)

    @app.post("/v1/agent-events")
    async def agent_events(request: Request, authorization: str | None = Header(None)):
        if (a := auth(authorization)):
            return a
        raw = await request.body()
        if len(raw) > 64 * 1024:
            return JSONResponse({"error_code": "TOO_LARGE", "message": "body"}, 413)
        p = json.loads(raw)
        keys = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                "action", "outcome", "model_version", "details"}
        if set(p) != keys or not isinstance(p["details"], dict):
            return JSONResponse({"error_code": "INVALID", "message": "schema"}, 422)
        return _store(market.evidence, p["evidence_id"], p)

    @app.post("/mock/advance")
    def adv():
        market.advance()
        return market.session()

    @app.post("/mock/close")
    def cls():
        market.close()
        return market.session()

    @app.post("/mock/fault/{kind}")
    def fault(kind: str):
        market.faults[market.event_no + 1] = kind
        return {"next_event_fault": kind}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--token", default="test-token")
    ap.add_argument("--session", default="mock-01")
    ap.add_argument("--roll", default="22I-1157")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--auto-advance", type=float, default=0, help="seconds between events (0=manual)")
    ap.add_argument("--faults", default="", help="e.g. '4:null_close,7:old_row_bad' (event_no:kind)")
    a = ap.parse_args()
    import uvicorn
    market = MockMarket(D.load_csv(a.csv), a.warmup, a.token, a.session, a.roll)
    for item in filter(None, a.faults.split(",")):
        n, kind = item.split(":")
        market.faults[int(n)] = kind
    if a.auto_advance:
        def loop():
            import time
            time.sleep(a.auto_advance)          # warm-up window (WAITING)
            while market.phase != "FINISHED":
                market.advance()
                time.sleep(a.auto_advance * 0.75)
                market.close()                   # event window closes, then next release
                time.sleep(a.auto_advance * 0.25)
        threading.Thread(target=loop, daemon=True).start()
    uvicorn.run(create_mock_app(market), host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
