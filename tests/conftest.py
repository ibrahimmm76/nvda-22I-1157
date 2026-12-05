"""Shared fixtures: synthetic NVDA-like OHLCV (so tests never depend on the DVC data or network)."""
from __future__ import annotations

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.config import load_settings  # noqa: E402


def make_rows(n: int = 700, seed: int = 0, start: str = "2015-01-02", vol: float = 0.02,
              start_price: float = 20.0) -> list[dict]:
    rng = np.random.default_rng(seed)
    d = date.fromisoformat(start)
    price, rows = start_price, []
    while len(rows) < n:
        if d.weekday() < 5:
            o = price * (1 + rng.normal(0, vol / 3))
            c = o * (1 + rng.normal(0.0005, vol))
            h = max(o, c) * (1 + abs(rng.normal(0, vol / 2)))
            lo = min(o, c) * (1 - abs(rng.normal(0, vol / 2)))
            rows.append({"date": d.isoformat(), "open": round(o, 4), "high": round(h, 4),
                         "low": round(lo, 4), "close": round(c, 4),
                         "volume": int(rng.integers(5_000_000, 20_000_000))})
            price = c
        d += timedelta(days=1)
    return rows


def write_csv(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "open", "high", "low", "close", "volume"])
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture
def rows():
    return make_rows()


@pytest.fixture
def settings_factory(tmp_path):
    def make(mode="offline", rows_=None, **extra):
        csv_path = write_csv(tmp_path / "nvda.csv", rows_ or make_rows())
        env = {"ROLL_NO": "22I-1157", "DATA_MODE": mode, "DATASET_PATH": str(csv_path),
               "STATE_PATH": str(tmp_path / "state"), "EVIDENCE_PATH": str(tmp_path / "evidence"),
               "MLFLOW_TRACKING_URI": "", "POLL_SECONDS": "1", "BARS_LIMIT": "750"}
        if mode == "replay":
            env.update(MARKET_API_URL="http://mock", MARKET_API_TOKEN="test-token",
                       SESSION_ID="mock-01")
        env.update(extra)
        return load_settings(env)
    return make
