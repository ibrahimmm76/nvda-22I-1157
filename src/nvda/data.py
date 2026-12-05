"""Ingestion, normalisation, validation, canonical hashing and history merge."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

FIELDS = ("date", "open", "high", "low", "close", "volume")
PRICE_FIELDS = ("open", "high", "low", "close")


@dataclass
class ValidationReport:
    valid: list[dict]
    rejected: list[dict] = field(default_factory=list)   # {"row":..., "reasons":[...]}
    duplicates: list[str] = field(default_factory=list)
    out_of_order: bool = False

    @property
    def n_failures(self) -> int:
        return len(self.rejected)

    def summary(self) -> dict:
        reasons: dict[str, int] = {}
        for r in self.rejected:
            for reason in r["reasons"]:
                reasons[reason] = reasons.get(reason, 0) + 1
        return {"valid": len(self.valid), "rejected": len(self.rejected),
                "duplicates": sorted(set(self.duplicates)), "out_of_order": self.out_of_order,
                "reasons": reasons}


def _finite_number(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def validate_row(row: dict) -> tuple[dict | None, list[str]]:
    """Validate one bar against the data contract. Returns (normalised_row, reasons)."""
    reasons: list[str] = []
    if not isinstance(row, dict):
        return None, ["not_an_object"]
    missing = [f for f in FIELDS if f not in row]
    if missing:
        return None, [f"missing_{f}" for f in missing]

    d = row["date"]
    try:
        if not isinstance(d, str) or len(d) != 10:
            raise ValueError
        date.fromisoformat(d)
    except ValueError:
        reasons.append("bad_date")

    prices = {}
    for f in PRICE_FIELDS:
        v = _finite_number(row[f])
        if v is None:
            reasons.append(f"non_finite_{f}")
        elif v <= 0:
            reasons.append(f"non_positive_{f}")
        prices[f] = v

    vol_raw = row["volume"]
    vol = _finite_number(vol_raw)
    if vol is None:
        reasons.append("non_finite_volume")
    elif vol < 0:
        reasons.append("negative_volume")
    elif vol != int(vol):
        reasons.append("fractional_volume")

    if all(prices[f] is not None and prices[f] > 0 for f in PRICE_FIELDS):
        o, h, l, c = (prices[f] for f in PRICE_FIELDS)
        if h < l:
            reasons.append("high_below_low")
        if not (l <= o <= h):
            reasons.append("open_outside_range")
        if not (l <= c <= h):
            reasons.append("close_outside_range")

    if reasons:
        return None, reasons
    return {"date": d, "open": prices["open"], "high": prices["high"], "low": prices["low"],
            "close": prices["close"], "volume": int(vol)}, []


def validate_bars(bars: list[dict]) -> ValidationReport:
    """Validate a snapshot. Duplicate dates are all rejected: we cannot tell which is right."""
    report = ValidationReport(valid=[])
    seen: dict[str, int] = {}
    for b in bars:
        d = b.get("date") if isinstance(b, dict) else None
        if isinstance(d, str):
            seen[d] = seen.get(d, 0) + 1
    dup_dates = {d for d, n in seen.items() if n > 1}
    report.duplicates = sorted(dup_dates)

    prev = None
    for b in bars:
        norm, reasons = validate_row(b)
        if norm is not None and norm["date"] in dup_dates:
            norm, reasons = None, ["duplicate_date"]
        if norm is None:
            report.rejected.append({"row": b, "reasons": reasons})
            continue
        if prev is not None and norm["date"] <= prev:
            report.out_of_order = True
        prev = norm["date"]
        report.valid.append(norm)
    report.valid.sort(key=lambda r: r["date"])
    return report


def canonical_sha256(bars: list[dict]) -> str | None:
    """SHA-256 of the canonical serialisation required by the contract (None if not serialisable)."""
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date", "")) if isinstance(b, dict) else "")
        payload = json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: str | Path) -> list[dict]:
    """Read the development CSV as raw dicts (strings), keeping only the contract columns."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in FIELDS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"dataset missing columns: {missing}")
        return [{k: r[k] for k in FIELDS} for r in reader]


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(FIELDS))
    df = df.sort_values("date").reset_index(drop=True)
    for c in PRICE_FIELDS:
        df[c] = df[c].astype(float)
    df["volume"] = df["volume"].astype("int64")
    return df


def merge_history(history: list[dict], snapshot_valid: list[dict]) -> list[dict]:
    """The latest snapshot is authoritative for the dates it covers (repairs earlier rows);
    older dates are kept from history. No row is invented."""
    by_date = {r["date"]: r for r in history}
    for r in snapshot_valid:
        by_date[r["date"]] = r
    return [by_date[d] for d in sorted(by_date)]
