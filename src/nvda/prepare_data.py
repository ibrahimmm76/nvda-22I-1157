"""Ingestion + normalisation: build data/nvda.csv from the course's multi-ticker CSV.

    python -m nvda.prepare_data --source all_stocks_5yr.csv --out data/nvda.csv [--until 2017-08-31]

Keeps only NVDA rows, keeps exactly the contract columns (date,open,high,low,close,volume),
sorts by date, validates every row, refuses to write if anything is invalid, and records
the resulting hashes in evidence/data_versions.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import data as D


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="data/nvda.csv")
    ap.add_argument("--symbol", default="NVDA")
    ap.add_argument("--until", default=None, help="last date to include (snapshot cut)")
    ap.add_argument("--version", default=None, help="label recorded in data_versions.json")
    ap.add_argument("--manifest", default="evidence/data_versions.json")
    a = ap.parse_args(argv)

    with open(a.source, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        name_col = "Name" if "Name" in (reader.fieldnames or []) else None
        rows = [{k: r[k] for k in D.FIELDS} for r in reader
                if name_col is None or r[name_col] == a.symbol]
    if a.until:
        rows = [r for r in rows if r["date"] <= a.until]
    rep = D.validate_bars(rows)
    if rep.rejected or rep.duplicates:
        print(json.dumps(rep.summary(), indent=2), file=sys.stderr)
        return 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(D.FIELDS)
        for r in sorted(rows, key=lambda r: r["date"]):
            w.writerow([r[k] for k in D.FIELDS])
    info = {"version": a.version, "path": str(out), "rows": len(rows),
            "first_date": rep.valid[0]["date"], "last_date": rep.valid[-1]["date"],
            "file_sha256": D.file_sha256(out), "canonical_sha256": D.canonical_sha256(rep.valid),
            "source": Path(a.source).name, "symbol": a.symbol}
    mp = Path(a.manifest)
    man = json.loads(mp.read_text()) if mp.exists() else {"snapshots": []}
    man["snapshots"] = [s for s in man["snapshots"] if s.get("version") != a.version] + [info]
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(man, indent=2))
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
