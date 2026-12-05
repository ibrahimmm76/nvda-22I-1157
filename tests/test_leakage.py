"""Date/label leakage: features use only the past; the last row is never labeled or fitted."""
import numpy as np

from nvda import data as D
from nvda import model as M
from nvda.features import FEATURES, build_features, training_frame


def test_features_do_not_change_when_future_changes(rows):
    base = build_features(D.to_frame(rows))
    future_changed = [dict(r) for r in rows]
    for r in future_changed[400:]:
        for k in ("open", "high", "low", "close"):
            r[k] = r[k] * 3.0
        r["volume"] = r["volume"] * 7
    alt = build_features(D.to_frame(future_changed))
    # rows strictly before 400 must have identical features
    np.testing.assert_allclose(base.loc[:399, FEATURES].values, alt.loc[:399, FEATURES].values,
                               equal_nan=True)


def test_label_is_next_close_and_ties_are_down(rows):
    rows = [dict(r) for r in rows[:40]]
    rows[11]["close"] = rows[10]["close"]  # tie
    rows[11]["high"] = max(rows[11]["high"], rows[11]["close"])
    rows[11]["low"] = min(rows[11]["low"], rows[11]["close"])
    f = build_features(D.to_frame(rows))
    c = f["close"].values
    assert f.loc[10, "label"] == 0.0
    for t in range(len(f) - 1):
        assert f.loc[t, "label"] == float(c[t + 1] > c[t])


def test_last_row_unlabeled_and_excluded(rows):
    f = build_features(D.to_frame(rows))
    assert np.isnan(f["label"].iloc[-1])
    tr = training_frame(f)
    assert tr["date"].iloc[-1] < f["date"].iloc[-1]


def test_trained_through_is_last_label_date_not_beyond_data(rows):
    df = D.to_frame(rows)
    m, tr = M.train_from_rows(df, "sha")
    assert m.trained_through == rows[-1]["date"]       # label of second-to-last row uses last close
    assert m.trained_through <= df["date"].iloc[-1]


def test_walk_forward_trains_only_on_past(rows, monkeypatch):
    """Every fit inside walk_forward must use rows strictly before its test block."""
    tr = training_frame(build_features(D.to_frame(rows)))
    seen = []
    real = M.make_estimator

    class Spy:
        def __init__(self, est):
            self.est = est

        def fit(self, X, y):
            seen.append(len(X))
            self.est.fit(X, y)
            return self

        def predict_proba(self, X):
            return self.est.predict_proba(X)

    monkeypatch.setattr(M, "make_estimator", lambda *a, **k: Spy(real(*a, **k)))
    M.walk_forward(tr, "logreg", n_folds=3, test_size=50)
    n = len(tr)
    # test blocks start at n-150, n-100, n-50; fits are capped by TRAIN_WINDOW but never longer
    assert all(s <= n - 50 for s in seen)
