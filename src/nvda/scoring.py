"""On-demand scoring of a user-supplied dataset URL (dashboard "Score any dataset").

Fetches a CSV (date,open,high,low,close,volume[,Name]) or JSON (a list of bars, or the
instructor's {"bars": [...]} shape), validates it with the same contract as the agent,
checks drift and predicts the next session with the serving model.

Sandboxed by design: it never changes the agent, its history, the model registry or any
submission, and the optional token is used for this one request only (never stored or
logged). SSRF guard: http(s) only, public addresses only, no redirects, 2 MB, 10 s.
"""
from __future__ import annotations

import csv
import io
import ipaddress
import json
import socket
from urllib.parse import urlparse

import httpx

from . import data as D
from . import model as M
from . import policy
from .drift import data_drift
from .features import build_features, latest_row

MAX_BYTES = 2 * 1024 * 1024
TIMEOUT = 10.0


class ScoreError(ValueError):
    pass


def _check_public_url(url: str) -> None:
    u = urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ScoreError("URL must start with http:// or https://")
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ScoreError(f"cannot resolve host {u.hostname}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ScoreError("only public internet addresses are allowed")


def fetch(url: str, token: str | None = None) -> tuple[str, str]:
    """Return (content_type, text). Patched in tests."""
    _check_public_url(url)
    headers = {"Accept": "application/json, text/csv, text/plain"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(timeout=TIMEOUT, follow_redirects=False) as c:
        with c.stream("GET", url, headers=headers) as r:
            if r.status_code >= 400:
                raise ScoreError(f"source returned HTTP {r.status_code}")
            if 300 <= r.status_code < 400:
                raise ScoreError("redirects are not followed; paste the final URL")
            buf = b""
            for chunk in r.iter_bytes():
                buf += chunk
                if len(buf) > MAX_BYTES:
                    raise ScoreError("source larger than 2 MB")
            return r.headers.get("content-type", ""), buf.decode("utf-8", errors="replace")


def parse_bars(content_type: str, text: str) -> list[dict]:
    t = text.lstrip()
    if "json" in content_type or t.startswith("{") or t.startswith("["):
        try:
            obj = json.loads(t)
        except json.JSONDecodeError as exc:
            raise ScoreError(f"invalid JSON: {exc}") from exc
        bars = obj.get("bars") if isinstance(obj, dict) else obj
        if not isinstance(bars, list):
            raise ScoreError("JSON must be a list of bars or an object with a 'bars' list")
        return bars
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ScoreError("empty CSV")
    cols = {c.strip().lower(): c for c in reader.fieldnames}
    missing = [f for f in D.FIELDS if f not in cols]
    if missing:
        raise ScoreError(f"CSV missing columns: {', '.join(missing)}")
    rows = list(reader)
    name_col = cols.get("name")
    if name_col and any(r.get(name_col) == "NVDA" for r in rows):
        rows = [r for r in rows if r.get(name_col) == "NVDA"]   # multi-ticker file
    return [{f: r[cols[f]] for f in D.FIELDS} for r in rows]


def score_bars(bars: list[dict], registry) -> dict:
    rep = D.validate_bars(bars)
    out = {"rows_received": len(bars), "validation": rep.summary(),
           "data_sha256": D.canonical_sha256(bars)}
    if len(rep.valid) < policy.MIN_HISTORY_FOR_FEATURES:
        raise ScoreError(f"need at least {policy.MIN_HISTORY_FOR_FEATURES} valid rows, "
                         f"got {len(rep.valid)}")
    df = D.to_frame(rep.valid)
    last = rep.valid[-1]
    out["as_of"] = last["date"]
    out["last_close"] = last["close"]
    out["prices"] = [{"date": r["date"], "close": r["close"]} for r in rep.valid[-180:]]
    out["drift"] = data_drift(df)
    loaded = registry.load_serving()
    if not loaded:
        raise ScoreError("no serving model available")
    entry, mdl = loaded
    row = latest_row(build_features(df))
    if row is None:
        raise ScoreError("features unavailable for the last row")
    p = float(mdl.predict_proba(row)[0])
    if not M.valid_probability(p):
        raise ScoreError("model produced a non-finite probability")
    out.update(probability_up=round(p, 6), direction="UP" if p > 0.5 else "DOWN",
               model_version=entry["version"], model_trained_through=entry["trained_through"],
               in_sample_warning=entry["trained_through"] >= last["date"])
    return out


def score_url(url: str, registry, token: str | None = None) -> dict:
    ctype, text = fetch(url, token)
    result = score_bars(parse_bars(ctype, text), registry)
    result["source"] = urlparse(url).netloc
    return result
