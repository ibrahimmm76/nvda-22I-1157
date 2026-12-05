"""Student-facing REST API (host port 8000). The agent starts automatically with the process."""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from pydantic import BaseModel
from pathlib import Path

from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics as MX
from .agent import Agent
from .config import ConfigError, load_settings
from .evidence import _clean

log = logging.getLogger("nvda")


class ScoreRequest(BaseModel):
    url: str
    token: str | None = None


def create_app(agent: Agent | None = None, start_agent: bool = True) -> FastAPI:
    holder: dict = {"agent": agent, "error": None}

    def boot():
        try:
            if holder["agent"] is None:
                holder["agent"] = Agent(load_settings())
            a = holder["agent"]
            log.info("agent starting in %s mode: %s", a.s.data_mode, a.s.redacted())
            if a.s.replay:
                a.run_replay()
            else:
                a.run_offline()
        except ConfigError as exc:
            holder["error"] = str(exc)
            log.error("configuration error: %s", exc)
        except Exception as exc:
            holder["error"] = f"{type(exc).__name__}: {exc}"
            log.exception("agent crashed")

    @asynccontextmanager
    async def lifespan(_app):
        if start_agent:
            threading.Thread(target=boot, daemon=True, name="agent").start()
        yield
        if holder["agent"]:
            holder["agent"].stop()

    app = FastAPI(title="NVDA Market Intelligence", version="1.0.0", lifespan=lifespan)

    def roll() -> str | None:
        a = holder["agent"]
        if a:
            return a.s.roll_no
        try:
            return load_settings().roll_no
        except ConfigError:
            return None

    page = Path(__file__).with_name("static") / "index.html"

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.post("/api/score-url")
    def score(req: ScoreRequest):
        """Score a pasted dataset URL. Sandboxed: never touches the agent, registry or submissions."""
        from .scoring import ScoreError, score_url
        a = holder["agent"]
        if not a:
            return JSONResponse({"error": "service starting"}, status_code=503)
        try:
            res = score_url(req.url, a.registry, req.token or None)
        except ScoreError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except Exception as exc:  # network etc.
            return JSONResponse({"error": f"could not fetch or score: {type(exc).__name__}"}, status_code=502)
        return JSONResponse(_clean(json.loads(json.dumps(res, default=str))))

    @app.get("/dashboard/config")
    def dashboard_config():
        """Public, non-secret UI settings (where to load the embedded Grafana dashboard from)."""
        import os
        url = os.environ.get("GRAFANA_PUBLIC_URL", "").strip().rstrip("/")
        return {"grafana_url": url or None,
                "grafana_dashboard": f"{url}/d/nvda-ops/nvda?orgId=1&kiosk&refresh=10s&theme=light"
                if url else None}

    @app.get("/dashboard/data")
    def dashboard_data():
        a = holder["agent"]
        if not a:
            return JSONResponse({"error": holder["error"] or "starting"}, status_code=503)
        return JSONResponse(_clean(json.loads(json.dumps(a.dashboard(), default=str))))

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": roll()}

    @app.get("/ready")
    def ready():
        a = holder["agent"]
        entry = a.registry.serving_entry() if a else None
        ok = bool(a and entry and a.ready() and not holder["error"])
        body = {"ready": ok, "model_version": entry["version"] if entry else None}
        if holder["error"]:
            body["error"] = holder["error"]
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        a = holder["agent"]
        if not a or not a.latest_payload:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"},
                                status_code=404)
        return a.latest_payload

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(MX.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def status():
        a = holder["agent"]
        if not a:
            return {"roll_no": roll(), "last_event_id": None, "state": "ERROR" if holder["error"] else "STARTING",
                    "last_action": None, "model_version": None, "drift_detected": None,
                    "last_receipt_id": None}
        return dict(a.status)

    app.state.holder = holder
    return app


app = create_app()
