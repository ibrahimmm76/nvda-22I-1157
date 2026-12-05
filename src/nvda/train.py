"""`make train`: validate the currently visible dataset, train, gate and (maybe) promote.

Uses DATASET_PATH (development CSV) or, in replay, the merged validated history
kept in the state volume (the data currently visible from the API).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import data as D
from .config import load_settings
from .evidence import Evidence
from .lifecycle import train_and_gate
from .registry import Registry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", help="override dataset CSV path")
    ap.add_argument("--reason", default="manual_train")
    ap.add_argument("--data-version", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = load_settings()
    history = s.state_path / "history.json"
    if args.dataset:
        raw, src = D.load_csv(args.dataset), args.dataset
    elif s.replay and history.exists():
        raw, src = json.loads(history.read_text()), str(history)
    else:
        raw, src = D.load_csv(s.dataset_path), str(s.dataset_path)
    rep = D.validate_bars(raw)
    if not rep.valid:
        print("no valid rows", file=sys.stderr)
        return 2
    sha = D.canonical_sha256(rep.valid)
    ev = Evidence(s.evidence_path, s.roll_no, s.session_id or None)
    ev.agent_event(None, "VALIDATE", "OK" if not rep.rejected else "PARTIAL",
                   {"source": src, **rep.summary(), "data_sha256": sha}, None)
    reg = Registry(s.state_path)

    def emit(action, outcome, details, mv):
        ev.agent_event(None, action, outcome, details, mv)

    res = train_and_gate(D.to_frame(rep.valid), sha, reg, tracking_uri=s.mlflow_tracking_uri,
                         trigger={"reason": args.reason, "source": src}, emit=emit,
                         data_version=args.data_version)
    serving = reg.serving_entry()
    print(json.dumps({"outcome": res.outcome, "version": res.version,
                      "serving": serving and {k: serving[k] for k in
                                              ("version", "sha256", "trained_through", "mlflow_run_id")}},
                     indent=2))
    return 0 if res.outcome in ("promoted", "rejected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
