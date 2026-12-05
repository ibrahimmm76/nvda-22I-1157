"""Score-any-dataset: parsing, validation, prediction, SSRF guard, and isolation from the agent."""
import json

import pytest
from fastapi.testclient import TestClient

from nvda import scoring
from nvda.agent import Agent
from nvda.api import create_app
from tests.conftest import make_rows


def _csv(rows, extra_name=False):
    head = "date,open,high,low,close,volume" + (",Name" if extra_name else "")
    lines = [head] + [",".join(str(r[k]) for k in ("date", "open", "high", "low", "close", "volume"))
                      + (",NVDA" if extra_name else "") for r in rows]
    return "\n".join(lines)


@pytest.fixture
def client(settings_factory):
    agent = Agent(settings_factory("offline"))
    agent.run_offline()
    return agent, TestClient(create_app(agent, start_agent=False))


def test_score_csv_url(client, monkeypatch):
    agent, c = client
    rows = make_rows(400, seed=3)
    monkeypatch.setattr(scoring, "fetch", lambda url, token=None: ("text/csv", _csv(rows, extra_name=True)))
    before = json.loads((agent.s.state_path / "registry.json").read_text())
    r = c.post("/api/score-url", json={"url": "https://example.com/nvda.csv"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["as_of"] == rows[-1]["date"] and 0 <= d["probability_up"] <= 1
    assert d["direction"] == ("UP" if d["probability_up"] > 0.5 else "DOWN")
    assert d["validation"]["valid"] == 400 and len(d["prices"]) == 180
    # sandboxed: registry and submissions untouched
    assert json.loads((agent.s.state_path / "registry.json").read_text()) == before
    assert not (agent.s.evidence_path / "predictions.jsonl").exists()


def test_score_instructor_json_shape_with_bad_rows(client, monkeypatch):
    agent, c = client
    rows = make_rows(120, seed=4)
    rows[50] = {**rows[50], "close": None}
    monkeypatch.setattr(scoring, "fetch", lambda url, token=None: (
        "application/json", json.dumps({"session_id": "x", "bars": rows})))
    d = c.post("/api/score-url", json={"url": "https://example.com/v1/bars", "token": "t"}).json()
    assert d["validation"]["rejected"] == 1 and "non_finite_close" in d["validation"]["reasons"]


def test_score_rejects_short_or_malformed(client, monkeypatch):
    agent, c = client
    monkeypatch.setattr(scoring, "fetch", lambda url, token=None: ("text/csv", _csv(make_rows(10))))
    assert c.post("/api/score-url", json={"url": "https://e.com/a.csv"}).status_code == 422
    monkeypatch.setattr(scoring, "fetch", lambda url, token=None: ("text/csv", "a,b\n1,2"))
    r = c.post("/api/score-url", json={"url": "https://e.com/a.csv"})
    assert r.status_code == 422 and "missing columns" in r.json()["error"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/metrics", "http://localhost/", "file:///etc/passwd",
                                 "http://10.0.0.5/x", "ftp://example.com/a"])
def test_ssrf_guard_blocks_non_public(url):
    with pytest.raises(scoring.ScoreError):
        scoring._check_public_url(url)
