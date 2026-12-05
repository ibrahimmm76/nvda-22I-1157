"""Data-distribution drift (KS tests) and performance drift on matured labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import policy


def _series(df: pd.DataFrame) -> dict[str, np.ndarray]:
    r = np.log(df["close"].astype(float)).diff()
    return {"return": r.values, "abs_return": r.abs().values,
            "log_volume": np.log1p(df["volume"].astype(float)).values}


def data_drift(df: pd.DataFrame) -> dict:
    """Compare the most recent DRIFT_RECENT_WINDOW bars with the DRIFT_REFERENCE_WINDOW bars
    before them. A feature drifts when KS >= threshold AND p < p_threshold."""
    rw, fw = policy.DRIFT_RECENT_WINDOW, policy.DRIFT_REFERENCE_WINDOW
    out = {"window": {"recent": rw, "reference": fw}, "threshold": policy.DRIFT_KS_THRESHOLD,
           "p_threshold": policy.DRIFT_P_THRESHOLD, "features": {}, "detected": False,
           "sufficient": len(df) >= rw + 60}
    if not out["sufficient"]:
        return out
    for name, s in _series(df).items():
        recent = s[-rw:]
        ref = s[max(1, len(s) - rw - fw): len(s) - rw]
        recent, ref = recent[np.isfinite(recent)], ref[np.isfinite(ref)]
        if len(recent) < rw // 2 or len(ref) < 40:
            continue
        res = ks_2samp(recent, ref)
        hit = bool(res.statistic >= policy.DRIFT_KS_THRESHOLD and res.pvalue < policy.DRIFT_P_THRESHOLD)
        out["features"][name] = {"statistic": float(res.statistic), "p_value": float(res.pvalue),
                                 "drift": hit}
    out["statistic"] = max((f["statistic"] for f in out["features"].values()), default=0.0)
    out["detected"] = any(f["drift"] for f in out["features"].values())
    return out


def performance_drift(matured: list[dict]) -> dict:
    """matured: [{probability_up, truth, baseline_p}] for forecasts whose label is now known.
    Drift when rolling model Brier exceeds rolling baseline Brier by PERF_BRIER_MARGIN."""
    m = [x for x in matured if x.get("probability_up") is not None][-policy.PERF_WINDOW:]
    out = {"n": len(m), "min_required": policy.PERF_MIN_MATURED, "margin": policy.PERF_BRIER_MARGIN,
           "detected": False}
    if len(m) < policy.PERF_MIN_MATURED:
        return out
    p = np.array([x["probability_up"] for x in m], dtype=float)
    y = np.array([x["truth"] for x in m], dtype=float)
    b = np.array([x["baseline_p"] for x in m], dtype=float)
    out["model_brier"] = float(np.mean((p - y) ** 2))
    out["baseline_brier"] = float(np.mean((b - y) ** 2))
    out["accuracy"] = float(np.mean((p > 0.5) == (y == 1)))
    out["detected"] = out["model_brier"] > out["baseline_brier"] + policy.PERF_BRIER_MARGIN
    return out
