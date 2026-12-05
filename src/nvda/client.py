"""Authenticated client for the instructor market API (contract v1/v2)."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)
TRANSIENT = {429, 500, 502, 503, 504}


@dataclass
class Response:
    status: int | None          # None = transport error
    body: Any
    error: str | None = None
    retry_after: float | None = None


class MarketClient:
    def __init__(self, base_url: str, token: str, http: httpx.Client | None = None,
                 timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        self.http = http or httpx.Client(timeout=timeout)

    def _req(self, method: str, path: str, payload: dict | None = None,
             params: dict | None = None) -> Response:
        headers = dict(self._headers)
        content = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            # exact bytes: same payload object -> same serialisation on every retry
            content = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        try:
            r = self.http.request(method, f"{self.base}{path}", headers=headers, content=content,
                                  params=params)
        except httpx.HTTPError as exc:
            return Response(None, None, f"transport: {type(exc).__name__}: {exc}")
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        ra = r.headers.get("Retry-After")
        try:
            ra_f = float(ra) if ra is not None else None
        except ValueError:
            ra_f = None
        err = None if r.status_code < 400 else (
            f"{body.get('error_code')}: {body.get('message')}" if isinstance(body, dict) else str(body))
        return Response(r.status_code, body, err, ra_f)

    def session(self) -> Response:
        return self._req("GET", "/v1/session")

    def bars(self, limit: int) -> Response:
        return self._req("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload: dict) -> Response:
        return self._req("POST", "/v1/predictions", payload)

    def post_agent_event(self, payload: dict) -> Response:
        return self._req("POST", "/v1/agent-events", payload)


def retry_post(fn, payload: dict, deadline_epoch: float | None, on_attempt, max_attempts: int = 8,
               sleep=time.sleep) -> Response:
    """Send the SAME payload until accepted, a non-retryable error, or the deadline.
    401/403 = config error, 422 = contract error, 409 = closed/conflict: logged, not blindly retried."""
    attempt, resp = 0, Response(None, None, "not attempted")
    while attempt < max_attempts:
        attempt += 1
        resp = fn(payload)
        on_attempt(attempt, resp)
        if resp.status in (200, 201):
            return resp
        if resp.status is not None and resp.status not in TRANSIENT:
            return resp
        wait = resp.retry_after if resp.retry_after is not None else min(2 ** (attempt - 1), 8)
        if deadline_epoch is not None and time.time() + wait >= deadline_epoch:
            return resp
        sleep(wait)
    return resp
