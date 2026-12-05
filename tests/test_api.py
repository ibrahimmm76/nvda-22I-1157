"""Student-facing API: required endpoints, dashboard page and data, no secrets exposed."""
from fastapi.testclient import TestClient

from nvda.agent import Agent
from nvda.api import create_app


def test_endpoints_and_dashboard(settings_factory):
    s = settings_factory("offline", MARKET_API_TOKEN="super-secret-token")
    agent = Agent(s)
    agent.run_offline()
    c = TestClient(create_app(agent, start_agent=False))
    assert c.get("/health").json() == {"status": "ok", "roll_no": "22I-1157"}
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True
    assert c.get("/prediction/latest").json()["status"] == "PREDICTED"
    st = c.get("/agent/status").json()
    assert set(st) == {"roll_no", "last_event_id", "state", "last_action", "model_version",
                       "drift_detected", "last_receipt_id"}
    assert "nvda_predictions_total" in c.get("/metrics").text
    page = c.get("/")
    assert page.status_code == 200 and "Market Intelligence" in page.text and "Score any dataset" in page.text
    d = c.get("/dashboard/data")
    assert d.status_code == 200
    body = d.json()
    assert body["model"]["version"] and body["latest"]["probability_up"] is not None
    assert body["drift"]["data"]["features"]
    assert "super-secret-token" not in d.text and "hooks.slack.com" not in d.text


def test_prediction_latest_404_before_first_attempt(settings_factory):
    agent = Agent(settings_factory("offline"))
    c = TestClient(create_app(agent, start_agent=False))
    assert c.get("/prediction/latest").status_code == 404


def test_dashboard_config_exposes_only_grafana_url(settings_factory, monkeypatch):
    monkeypatch.setenv("GRAFANA_PUBLIC_URL", "https://grafana.example.com/")
    agent = Agent(settings_factory("offline"))
    c = TestClient(create_app(agent, start_agent=False))
    cfg = c.get("/dashboard/config").json()
    assert cfg["grafana_url"] == "https://grafana.example.com"
    assert cfg["grafana_dashboard"].startswith("https://grafana.example.com/d/nvda-ops/")
    monkeypatch.delenv("GRAFANA_PUBLIC_URL")
    assert c.get("/dashboard/config").json()["grafana_dashboard"] is None
