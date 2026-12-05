"""Reproducible model selection: walk-forward comparison of candidate families on one snapshot.

    python -m nvda.select_model [--dataset data/nvda.csv] [--folds 8]

Every candidate (and the instructor baseline) is evaluated with the same expanding-window
folds (each fold fitted only on rows before its 60-session test block). Each candidate is
logged to MLflow (experiment `nvda-model-selection`) and the comparison table is written to
evidence/model_selection.json. The winner by out-of-sample Brier is the configuration frozen
in policy.py. This script does not change the serving model.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import data as D
from . import model as M
from . import policy
from .features import build_features, training_frame

CANDIDATES = [
    ("logreg C=0.003 w500 (frozen)", "logreg", {"C": 0.003}, 500),
    ("logreg C=0.01 w500", "logreg", {"C": 0.01}, 500),
    ("logreg C=0.05 w750", "logreg", {"C": 0.05}, 750),
    ("logreg C=0.5 w750", "logreg", {"C": 0.5}, 750),
    ("logreg C=0.003 w250", "logreg", {"C": 0.003}, 250),
    ("hist-gradient-boosting d2", "hgb", {}, 750),
]


def baseline_walk_forward(tr, n_folds: int, test_size: int = 60) -> dict:
    y = tr["label"].values.astype(int)
    n = len(y)
    probs, truth = [], []
    for k in range(n_folds, 0, -1):
        end = n - (k - 1) * test_size
        start = end - test_size
        if start < policy.MIN_TRAIN_ROWS // 2:
            continue
        probs.append(M.rolling_baseline(y[start:end], y[:start]))
        truth.append(y[start:end])
    m = M.metrics(np.concatenate(truth), np.concatenate(probs))
    m["baseline_brier"], m["brier_skill"] = m["brier"], 0.0
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/nvda.csv")
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--out", default="evidence/model_selection.json")
    ap.add_argument("--tracking-uri", default="")
    a = ap.parse_args(argv)

    rep = D.validate_bars(D.load_csv(a.dataset))
    sha = D.canonical_sha256(rep.valid)
    tr = training_frame(build_features(D.to_frame(rep.valid)))
    rows = [{"name": "instructor baseline (60-label UP rate)", "family": "baseline", "params": {},
             "train_window": 60, **baseline_walk_forward(tr, a.folds)}]
    saved_window = policy.TRAIN_WINDOW
    try:
        for name, fam, params, window in CANDIDATES:
            policy.TRAIN_WINDOW = window
            m = M.walk_forward(tr, fam, n_folds=a.folds, **params)
            rows.append({"name": name, "family": fam, "params": params, "train_window": window, **m})
    finally:
        policy.TRAIN_WINDOW = saved_window
    rows.sort(key=lambda r: r["brier"])
    winner = next(r for r in rows if r["family"] != "baseline")

    try:
        import mlflow
        uri = a.tracking_uri or str(Path("mlruns").resolve().as_uri())
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("nvda-model-selection")
        for r in rows:
            with mlflow.start_run(run_name=r["name"]):
                mlflow.log_params({"family": r["family"], "train_window": r["train_window"],
                                   "folds": a.folds, **{k: str(v) for k, v in r["params"].items()}})
                mlflow.log_metrics({k: float(v) for k, v in r.items()
                                    if k in ("brier", "log_loss", "accuracy", "balanced_accuracy",
                                             "auc", "brier_skill", "baseline_brier")})
                mlflow.set_tags({"data_sha256": sha, "selected": str(r is winner)})
    except Exception as exc:  # selection evidence must not depend on MLflow being up
        print(f"MLflow logging skipped: {exc}", file=sys.stderr)

    out = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "dataset": a.dataset, "data_sha256": sha, "labeled_rows": len(tr), "folds": a.folds,
           "test_block": 60, "method": "expanding-window walk-forward, fit strictly before each block",
           "selected": winner["name"], "results": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"{'candidate':42s} {'brier':>7s} {'skill':>7s} {'acc':>6s} {'bal':>6s} {'auc':>6s}")
    for r in rows:
        print(f"{r['name']:42s} {r['brier']:7.4f} {r['brier_skill']:+7.2%} {r['accuracy']:6.1%} "
              f"{r.get('balanced_accuracy', float('nan')):6.1%} {r.get('auc', float('nan')):6.3f}")
    print(f"selected: {winner['name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
