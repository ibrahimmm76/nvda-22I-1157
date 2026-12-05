"""Model definition, chronological evaluation, training and serialisation."""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import policy
from .features import FEATURES, build_features, training_frame


def make_estimator(family: str = policy.MODEL_FAMILY, **params) -> Pipeline:
    if family == "logreg":
        clf = LogisticRegression(C=params.get("C", policy.LOGREG_C), max_iter=2000)
    elif family == "hgb":
        clf = HistGradientBoostingClassifier(max_depth=params.get("max_depth", 2),
                                             learning_rate=params.get("learning_rate", 0.03),
                                             max_iter=params.get("max_iter", 150),
                                             l2_regularization=1.0, random_state=0)
    else:
        raise ValueError(f"unknown model family {family}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def baseline_prob(labels: np.ndarray | pd.Series) -> float:
    """Instructor baseline: UP fraction over the last 60 labels, clipped to [0.05, 0.95]."""
    y = np.asarray(labels, dtype=float)[-policy.BASELINE_WINDOW:]
    if len(y) == 0:
        return 0.5
    lo, hi = policy.BASELINE_CLIP
    return float(np.clip(y.mean(), lo, hi))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p > 0.5).astype(int)
    out = {"n": int(len(y)), "brier": float(brier_score_loss(y, p)),
           "log_loss": float(log_loss(y, p, labels=[0, 1])),
           "accuracy": float(accuracy_score(y, pred)),
           "up_rate": float(y.mean()) if len(y) else float("nan")}
    if len(set(y)) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
        out["auc"] = float(roc_auc_score(y, p))
    return out


def rolling_baseline(y: np.ndarray, y_hist: np.ndarray) -> np.ndarray:
    """Causal baseline probability for each evaluation point (uses only earlier labels)."""
    allv = np.concatenate([y_hist, y]).astype(float)
    k = len(y_hist)
    return np.array([baseline_prob(allv[: k + i]) for i in range(len(y))])


def walk_forward(train_df: pd.DataFrame, family: str, n_folds: int = 5, test_size: int = 60,
                 **params) -> dict:
    """Expanding-window evaluation: each fold fits on rows strictly before its test block."""
    X, y = train_df[FEATURES].values, train_df["label"].values.astype(int)
    n = len(y)
    probs, truth, base = [], [], []
    for k in range(n_folds, 0, -1):
        end = n - (k - 1) * test_size
        start = end - test_size
        if start < policy.MIN_TRAIN_ROWS // 2:
            continue
        lo = max(0, start - policy.TRAIN_WINDOW)
        est = make_estimator(family, **params).fit(X[lo:start], y[lo:start])
        probs.append(est.predict_proba(X[start:end])[:, 1])
        truth.append(y[start:end])
        base.append(rolling_baseline(y[start:end], y[:start]))
    p, t, b = np.concatenate(probs), np.concatenate(truth), np.concatenate(base)
    m = metrics(t, p)
    mb = metrics(t, b)
    m["baseline_brier"] = mb["brier"]
    m["brier_skill"] = 1 - m["brier"] / mb["brier"] if mb["brier"] > 0 else 0.0
    return m


@dataclass
class TrainedModel:
    estimator: Pipeline
    family: str
    params: dict
    trained_through: str            # latest date of any observation used in fitting (incl. labels)
    data_sha256: str
    n_train: int
    holdout_metrics: dict = field(default_factory=dict)
    cv_metrics: dict = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X[FEATURES].values)[:, 1]


def fit(train_df: pd.DataFrame, label_dates: pd.Series | None, family: str = policy.MODEL_FAMILY,
        data_sha256: str = "", **params) -> TrainedModel:
    """Fit on the most recent TRAIN_WINDOW labeled rows.

    trained_through = date of the session whose close supplied the last label,
    i.e. the session after the last feature row used.
    """
    df = train_df.iloc[-policy.TRAIN_WINDOW:]
    est = make_estimator(family, **params).fit(df[FEATURES].values, df["label"].astype(int).values)
    through = str(label_dates.iloc[-1]) if label_dates is not None else str(df["date"].iloc[-1])
    return TrainedModel(est, family, params or {"C": policy.LOGREG_C}, through, data_sha256, len(df))


def label_date_map(feat: pd.DataFrame) -> pd.Series:
    """For each feature row, the date whose close determines its label (next session)."""
    return feat["date"].shift(-1)


def train_from_rows(rows_df: pd.DataFrame, data_sha256: str, family: str = policy.MODEL_FAMILY,
                    **params) -> tuple[TrainedModel, pd.DataFrame]:
    feat = build_features(rows_df)
    feat["label_date"] = label_date_map(feat)
    tr = training_frame(feat)
    if len(tr) < policy.MIN_TRAIN_ROWS:
        raise InsufficientData(f"need {policy.MIN_TRAIN_ROWS} labeled rows, have {len(tr)}")
    model = fit(tr, tr["label_date"], family, data_sha256, **params)
    return model, tr


class InsufficientData(RuntimeError):
    pass


def serialize(model: TrainedModel) -> bytes:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


def save(model: TrainedModel, path: Path) -> str:
    """Write the model file and return the SHA-256 of the exact bytes on disk."""
    blob = serialize(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return hashlib.sha256(blob).hexdigest()


def load(path: Path, expected_sha256: str | None = None) -> TrainedModel:
    blob = Path(path).read_bytes()
    if expected_sha256 and hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise ValueError(f"model hash mismatch for {path}")
    m = joblib.load(io.BytesIO(blob))
    if not isinstance(m, TrainedModel):
        raise ValueError("not a TrainedModel artifact")
    return m


def valid_probability(p: float) -> bool:
    return p is not None and math.isfinite(p) and 0.0 <= p <= 1.0
