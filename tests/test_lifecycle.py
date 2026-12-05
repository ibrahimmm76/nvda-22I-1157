"""Model promotion, rejection, blocked retraining and fallback."""
import numpy as np
import pytest

from nvda import data as D
from nvda import model as M
from nvda.lifecycle import quality_gate, train_and_gate
from nvda.registry import Registry
from tests.conftest import make_rows


def _train(reg, rows, **kw):
    events = []
    res = train_and_gate(D.to_frame(rows), "sha-x", reg, tracking_uri="",
                         trigger={"reason": "test"},
                         emit=lambda a, o, d, mv: events.append((a, o)), **kw)
    return res, events


class ConstantEstimator:
    """A broken candidate estimator: always predicts 0.99 (degenerate, badly calibrated)."""
    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 0.01), np.full(len(X), 0.99)])


def test_first_model_promoted_and_serving(tmp_path, rows):
    reg = Registry(tmp_path)
    res, events = _train(reg, rows)
    assert res.outcome == "promoted"
    assert reg.serving_entry()["version"] == res.version
    assert ("PROMOTE", "SERVING") in events
    entry, m = reg.load_serving()
    assert entry["sha256"] and m.trained_through <= rows[-1]["date"]


def test_bad_candidate_rejected_incumbent_kept(tmp_path, rows):
    reg = Registry(tmp_path)
    first, _ = _train(reg, rows)

    def sabotage(cand):
        return M.TrainedModel(ConstantEstimator(), cand.family, cand.params, cand.trained_through,
                              cand.data_sha256, cand.n_train)

    res, events = _train(reg, rows, force_candidate=sabotage)
    assert res.outcome == "rejected"
    assert ("QUALITY_CHECK", "FAIL") in events and ("REJECT", "INCUMBENT_KEPT") in events
    assert reg.serving_entry()["version"] == first.version            # incumbent still serving
    assert reg.snapshot()["models"][res.version]["status"] == "rejected"


def test_good_candidate_replaces_incumbent(tmp_path, rows):
    reg = Registry(tmp_path)
    first, _ = _train(reg, rows[:500])
    second, events = _train(reg, rows)
    assert second.outcome == "promoted", second.details["gate"]["checks"]
    assert reg.serving_entry()["version"] == second.version
    hist = reg.snapshot()["history"]
    assert hist[-1] == {**hist[-1], "action": "PROMOTE", "from": first.version, "to": second.version}


def test_insufficient_data_blocks_retrain(tmp_path):
    reg = Registry(tmp_path)
    res, events = _train(reg, make_rows(200))
    assert res.outcome == "blocked" and ("TRAIN", "BLOCKED") in events
    assert reg.serving_entry() is None


def test_corrupt_serving_model_falls_back(tmp_path, rows):
    reg = Registry(tmp_path)
    first, _ = _train(reg, rows[:500])
    second, _ = _train(reg, rows)
    assert reg.serving_entry()["version"] == second.version
    # corrupt the serving artifact on disk
    path = reg.serving_entry()["path"]
    with open(path, "ab") as f:
        f.write(b"garbage")
    reg._loaded = None
    entry, _m = reg.load_serving()
    assert entry["version"] == first.version
    assert reg.snapshot()["history"][-1]["action"] == "ROLLBACK"


def test_gate_rejects_nan_and_constant():
    y = np.array([0, 1] * 30)
    base = np.full(60, 0.5)
    assert not quality_gate(np.full(60, np.nan), y, base, base)["passed"]
    assert not quality_gate(np.full(60, 0.5), y, base, base)["checks"]["not_degenerate"]
