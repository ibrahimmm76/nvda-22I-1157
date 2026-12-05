import json
import hashlib

import pytest

from nvda import data as D

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0,
        "volume": 210000000}


def test_good_row_passes():
    norm, reasons = D.validate_row(GOOD)
    assert reasons == [] and norm["volume"] == 210000000


@pytest.mark.parametrize("patch,reason", [
    ({"close": None}, "non_finite_close"),
    ({"close": float("nan")}, "non_finite_close"),
    ({"open": -1.0}, "non_positive_open"),
    ({"volume": -5}, "negative_volume"),
    ({"volume": 10.5}, "fractional_volume"),
    ({"high": 100.0}, "high_below_low"),
    ({"close": 130.0}, "close_outside_range"),
    ({"open": 118.0}, "open_outside_range"),
    ({"date": "2025-02-30"}, "bad_date"),
    ({"date": "06/03/2025"}, "bad_date"),
    ({"low": "abc"}, "non_finite_low"),
])
def test_invalid_rows_rejected(patch, reason):
    norm, reasons = D.validate_row({**GOOD, **patch})
    assert norm is None and reason in reasons


def test_missing_field_rejected():
    row = dict(GOOD)
    row.pop("volume")
    assert D.validate_row(row)[1] == ["missing_volume"]


def test_zero_volume_allowed():
    assert D.validate_row({**GOOD, "volume": 0})[1] == []


def test_duplicate_dates_all_rejected(rows):
    bars = rows[:50] + [dict(rows[49])]
    rep = D.validate_bars(bars)
    assert rows[49]["date"] in rep.duplicates
    assert all(r["date"] != rows[49]["date"] for r in rep.valid)
    assert len(rep.valid) == 49


def test_out_of_order_detected_and_sorted(rows):
    bars = list(reversed(rows[:20]))
    rep = D.validate_bars(bars)
    assert rep.out_of_order
    assert [r["date"] for r in rep.valid] == sorted(r["date"] for r in rows[:20])


def test_canonical_hash_matches_reference(rows):
    bars = rows[:10]
    ref = hashlib.sha256(json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()
    assert D.canonical_sha256(list(reversed(bars))) == ref


def test_canonical_hash_none_on_nan():
    assert D.canonical_sha256([{**GOOD, "close": float("nan")}]) is None


def test_merge_history_repairs_and_never_invents(rows):
    hist = rows[:30]
    repaired = {**rows[29], "close": rows[29]["close"]}  # same date, corrected value
    repaired["close"] = repaired["low"]
    merged = D.merge_history(hist, [repaired])
    assert len(merged) == 30 and merged[-1]["close"] == repaired["low"]
    assert [m["date"] for m in merged] == [r["date"] for r in hist]


def test_dataset_csv_columns(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,high,low,close\n2020-01-02,1,1,1,1\n")
    with pytest.raises(ValueError):
        D.load_csv(p)
