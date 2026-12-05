"""End-to-end agent behaviour against the local mock of the instructor API:
prediction contract, idempotent submissions/duplicates, restarts, invalid data, drift -> retrain."""
import json

import pytest
from fastapi.testclient import TestClient

from nvda.agent import Agent
from nvda.client import MarketClient
from nvda.config import ConfigError, load_settings
from nvda.evidence import read_jsonl
from nvda.mock_server import MockMarket, create_mock_app
from tests.conftest import make_rows

PAYLOAD_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                "target_date", "status", "direction", "probability_up", "model_version",
                "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"}


def build(settings_factory, rows, warmup, **kw):
    s = settings_factory("replay", rows_=rows[:warmup])
    market = MockMarket(rows, warmup, **kw)
    http = TestClient(create_mock_app(market))
    agent = Agent(s, MarketClient("http://testserver", "test-token", http=http), sleep=lambda _: None)
    agent.ensure_model()
    return s, market, http, agent


def new_agent(s, http):
    return Agent(s, MarketClient("http://testserver", "test-token", http=http), sleep=lambda _: None)


@pytest.fixture
def env(settings_factory):
    rows = make_rows(700)
    return build(settings_factory, rows, 650)


def test_replay_requires_credentials():
    with pytest.raises(ConfigError, match="MARKET_API_TOKEN"):
        load_settings({"ROLL_NO": "22I-1157", "DATA_MODE": "replay", "MARKET_API_URL": "http://x",
                       "SESSION_ID": "s"})


def test_offline_mode_never_needs_credentials(settings_factory):
    s = settings_factory("offline")
    a = Agent(s)
    assert a.client is None
    p = a.run_offline()
    assert p["status"] == "PREDICTED" and 0 <= p["probability_up"] <= 1
    assert a.ready()


def test_open_event_predicted_submitted_and_contract(env):
    s, market, http, agent = env
    agent.step()                   # WAITING -> warm-up
    market.advance()
    agent.step()                   # OPEN -> process
    eid = market.event_id
    assert eid in market.predictions
    p = market.predictions[eid]["payload"]
    assert set(p) == PAYLOAD_KEYS
    assert p["status"] == "PREDICTED"
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert p["trained_through"] <= p["as_of"] and p["target_date"] > p["as_of"]
    assert len(p["model_sha256"]) == 64 and len(p["data_sha256"]) == 64
    log = read_jsonl(s.evidence_path / "predictions.jsonl")
    assert log[-1]["http_status"] == 201 and log[-1]["receipt"]["receipt_id"]
    assert "Bearer" not in (s.evidence_path / "predictions.jsonl").read_text()


def test_repeated_poll_and_restart_do_not_resubmit(env):
    s, market, http, agent = env
    market.advance()
    agent.step()
    agent.step()
    agent.step()
    eid = market.event_id
    attempts = [r for r in read_jsonl(s.evidence_path / "predictions.jsonl") if r["event_id"] == eid]
    assert len(attempts) == 1
    restarted = new_agent(s, http)
    restarted.ensure_model()
    restarted.step()
    attempts = [r for r in read_jsonl(s.evidence_path / "predictions.jsonl") if r["event_id"] == eid]
    assert len(attempts) == 1                       # accepted decision not changed


def test_crash_between_persist_and_send_resends_identical_payload(env):
    s, market, http, agent = env
    market.advance()
    real = agent.client.post_prediction
    agent.client.post_prediction = lambda payload: (_ for _ in ()).throw(SystemExit("crash"))
    with pytest.raises(SystemExit):
        agent.step()
    pending = json.loads((s.state_path / "agent_state.json").read_text())["pending"]
    eid = market.event_id
    pending = {k.split("|", 1)[1]: v for k, v in pending.items()}
    assert eid in pending and eid not in market.predictions
    restarted = new_agent(s, http)
    restarted.ensure_model()
    restarted.step()
    assert market.predictions[eid]["payload"] == pending[eid]   # exact same payload
    # an identical retry gets 200 + the original receipt, a different one 409
    r1 = real(pending[eid])
    assert r1.status == 200
    r2 = real({**pending[eid], "probability_up": 0.123, "direction": "DOWN"})
    assert r2.status == 409


def test_invalid_as_of_bar_abstains(env):
    s, market, http, agent = env
    market.faults[1] = "null_close"
    market.advance()
    agent.step()
    p = market.predictions[market.event_id]["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert p["probability_up"] is None and p["direction"] is None
    assert isinstance(p["drift_detected"], bool)


@pytest.mark.parametrize("fault", ["negative_volume", "bad_ohlc", "duplicate"])
def test_other_malformed_last_bars_abstain(env, fault):
    s, market, http, agent = env
    market.faults[1] = fault
    market.advance()
    agent.step()
    assert market.predictions[market.event_id]["payload"]["reason_code"] == "INVALID_DATA"


def test_bad_older_row_dropped_but_still_predicts(env):
    s, market, http, agent = env
    market.faults[1] = "old_row_bad"
    market.advance()
    agent.step()
    assert market.predictions[market.event_id]["payload"]["status"] == "PREDICTED"
    ev = [e for e in read_jsonl(s.evidence_path / "agent_events.jsonl") if e["action"] == "VALIDATE"]
    assert ev[-1]["outcome"] == "FAILED" and ev[-1]["details"]["rejected"] == 1


def test_identity_mismatch_discarded(env):
    s, market, http, agent = env
    market.advance()
    orig = market.bars
    market.bars = lambda limit: {**orig(limit), "event_id": "evt-9999"}
    agent.step()
    assert market.event_id not in market.predictions
    market.bars = orig
    agent.step()
    assert market.event_id in market.predictions


def test_closed_event_not_submitted(env):
    s, market, http, agent = env
    market.advance()
    market.close()
    agent.step()
    assert not market.predictions


def test_evidence_delivered_to_central(env):
    s, market, http, agent = env
    market.advance()
    agent.step()
    sent = agent.flush_evidence()
    assert sent > 0 and market.evidence
    actions = {v["payload"]["action"] for v in market.evidence.values()}
    assert "DRIFT_CHECK" in actions
    receipts = read_jsonl(s.evidence_path / "agent_receipts.jsonl")
    assert all({"payload", "http_status", "receipt", "timestamp_utc", "error"} <= set(r) for r in receipts)
    assert agent.flush_evidence() == 0          # nothing resent


def test_volatility_shift_triggers_drift_and_automatic_retrain(settings_factory):
    calm = make_rows(650, seed=1, vol=0.01)
    wild = make_rows(60, seed=2, vol=0.08, start="2017-08-01", start_price=calm[-1]["close"])
    rows = calm + wild
    s, market, http, agent = build(settings_factory, rows, 650)
    for _ in range(30):
        market.advance()
        agent.step()
        if agent._retrain_thread:
            agent._retrain_thread.join(timeout=60)
    events = read_jsonl(s.evidence_path / "agent_events.jsonl")
    drift = [e for e in events if e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED"]
    assert drift, "volatility shift should be detected"
    acts = [e["action"] for e in events]
    assert "RETRAIN_REQUESTED" in acts and "QUALITY_CHECK" in acts
    assert ("PROMOTE" in acts) or ("REJECT" in acts)
    # every event still got exactly one decision
    assert len(market.predictions) == 30


def test_finished_stops_forecasting(settings_factory):
    rows = make_rows(655)
    s, market, http, agent = build(settings_factory, rows, 652)
    for _ in range(5):
        market.advance()
        agent.step()
    assert market.phase == "FINISHED" and agent.finished
    assert agent.status["state"] == "FINISHED"


def test_model_trained_past_visible_data_is_realigned_during_warmup(settings_factory):
    """Dev CSV overlapping the replay window must not leak: the agent retrains on visible data."""
    rows = make_rows(700)
    s = settings_factory("replay", rows_=rows)          # bootstrap sees ALL 700 rows
    market = MockMarket(rows, 620)
    http = TestClient(create_mock_app(market))
    agent = Agent(s, MarketClient("http://testserver", "test-token", http=http), sleep=lambda _: None)
    agent.ensure_model()
    assert agent.registry.serving_entry()["trained_through"] > rows[619]["date"]
    agent.step()                                        # WAITING warm-up
    assert agent.registry.serving_entry()["trained_through"] <= rows[619]["date"]
    market.advance()
    agent.step()
    assert market.predictions[market.event_id]["payload"]["status"] == "PREDICTED"


def test_missed_warmup_realigns_before_first_decision(settings_factory):
    rows = make_rows(700)
    s = settings_factory("replay", rows_=rows)
    market = MockMarket(rows, 620)
    http = TestClient(create_mock_app(market))
    agent = Agent(s, MarketClient("http://testserver", "test-token", http=http), sleep=lambda _: None)
    agent.ensure_model()
    market.advance()                                    # agent never saw WAITING
    agent.step()
    p = market.predictions[market.event_id]["payload"]
    assert p["status"] == "PREDICTED" and p["trained_through"] <= p["as_of"]


def test_same_event_id_in_a_new_session_is_a_new_decision(settings_factory):
    """A rehearsal's evt-0001 must not block the real replay's evt-0001 (different session)."""
    rows = make_rows(700)
    s, market, http, agent = build(settings_factory, rows, 650)
    market.advance()
    agent.step()
    assert "evt-0001" in market.predictions
    market2 = MockMarket(rows, 650, session_id="real-01")
    http2 = TestClient(create_mock_app(market2))
    s2 = s.__class__(**{**s.__dict__, "session_id": "real-01"})
    agent2 = Agent(s2, MarketClient("http://testserver", "test-token", http=http2), sleep=lambda _: None)
    agent2.ensure_model()
    market2.advance()
    agent2.step()
    assert "evt-0001" in market2.predictions
