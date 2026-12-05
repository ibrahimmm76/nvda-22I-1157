"""Causal feature engineering and label construction.

Every feature for row t uses only rows <= t (rolling windows end at t, no
centred windows, no back-fill). The label for row t needs close[t+1], so the
last row has label NaN and is never used for fitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_2", "ret_5", "ret_10",
    "vol_5", "vol_20",
    "range", "body", "gap",
    "vlm_z20",
    "ma10_dist", "ma20_dist",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: sorted OHLCV frame. Returns a frame with date, FEATURES, close, and label."""
    out = pd.DataFrame({"date": df["date"].values})
    c = df["close"].astype(float)
    logc = np.log(c)
    r1 = logc.diff()
    out["ret_1"] = r1
    out["ret_2"] = logc.diff(2)
    out["ret_5"] = logc.diff(5)
    out["ret_10"] = logc.diff(10)
    out["vol_5"] = r1.rolling(5).std()
    out["vol_20"] = r1.rolling(20).std()
    out["range"] = (df["high"] - df["low"]) / c
    out["body"] = (df["close"] - df["open"]) / df["open"]
    out["gap"] = np.log(df["open"] / c.shift(1))
    lv = np.log1p(df["volume"].astype(float))
    out["vlm_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0, np.nan)
    out["ma10_dist"] = c / c.rolling(10).mean() - 1
    out["ma20_dist"] = c / c.rolling(20).mean() - 1
    out["close"] = c.values
    nxt = c.shift(-1)
    out["label"] = np.where(nxt.isna(), np.nan, (nxt > c).astype(float))
    return out


def training_frame(feat: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for fitting: all features present AND a known label."""
    return feat.dropna(subset=FEATURES + ["label"]).reset_index(drop=True)


def latest_row(feat: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row of the last visible session (the one we forecast from)."""
    last = feat.iloc[[-1]]
    if last[FEATURES].isna().any(axis=None):
        return None
    return last
