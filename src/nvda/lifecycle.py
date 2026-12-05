"""Training + quality gate + promotion/rejection. Used by `make train` and by the agent."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import model as M
from . import policy, tracking
from .features import build_features, training_frame
from .registry import Registry

log = logging.getLogger(__name__)
EventFn = Callable[[str, str, dict, str | None], None]   # (action, outcome, details, model_version)


@dataclass
class TrainResult:
    outcome: str            # promoted | rejected | failed | blocked
    version: str | None
    details: dict


def _noop(*_a, **_k):
    return None


def quality_gate(cand_p: np.ndarray, y: np.ndarray, base_p: np.ndarray,
                 inc_p: np.ndarray | None, inc_mask: np.ndarray | None = None) -> dict:
    """Frozen promotion criteria. All must hold for a PASS."""
    cand_p = np.asarray(cand_p, dtype=float)
    checks = {}
    checks["finite_in_range"] = bool(np.all(np.isfinite(cand_p)) and np.all((cand_p >= 0) & (cand_p <= 1)))
    checks["not_degenerate"] = bool(np.std(cand_p) >= policy.GATE_MIN_PROB_STD)
    cm = M.metrics(y, cand_p) if checks["finite_in_range"] else {"brier": float("inf")}
    bm = M.metrics(y, base_p)
    checks["beats_baseline"] = bool(cm["brier"] <= bm["brier"] + policy.GATE_BASELINE_TOLERANCE)
    im = None
    if inc_p is not None:
        m = np.ones(len(y), bool) if inc_mask is None else np.asarray(inc_mask, bool)
        im = M.metrics(y[m], np.asarray(inc_p)[m])
        cm_oos = M.metrics(y[m], cand_p[m]) if checks["finite_in_range"] else {"brier": float("inf")}
        im["candidate_brier_same_rows"] = cm_oos["brier"]
        checks["beats_incumbent"] = bool(cm_oos["brier"] <= im["brier"] + policy.GATE_INCUMBENT_TOLERANCE)
    # Bootstrap: with no incumbent the service would otherwise have NO model and abstain on every
    # event (Brier loss 1). The baseline comparison is then advisory, but the safety checks still apply.
    bootstrap = inc_mask is None
    required = {k: v for k, v in checks.items() if not (bootstrap and k == "beats_baseline")}
    return {"passed": all(required.values()), "checks": checks, "bootstrap": bootstrap,
            "candidate": cm, "baseline": bm, "incumbent": im,
            "criteria": {"baseline_tolerance": policy.GATE_BASELINE_TOLERANCE,
                         "incumbent_tolerance": policy.GATE_INCUMBENT_TOLERANCE,
                         "min_prob_std": policy.GATE_MIN_PROB_STD,
                         "holdout_rows": policy.HOLDOUT_ROWS}}


def train_and_gate(rows_df: pd.DataFrame, data_sha256: str, registry: Registry, *,
                   tracking_uri: str, trigger: dict, emit: EventFn = _noop,
                   force_candidate: Callable[[M.TrainedModel], M.TrainedModel] | None = None,
                   data_version: str = "") -> TrainResult:
    """Train a candidate on all valid labeled data available now, gate it, then promote or reject.

    `force_candidate` lets tests inject a deliberately bad candidate to prove rejection works.
    """
    fallback = registry.root / "mlruns"
    feat = build_features(rows_df)
    feat["label_date"] = M.label_date_map(feat)
    tr = training_frame(feat)
    if len(tr) < policy.MIN_TRAIN_ROWS + policy.HOLDOUT_ROWS:
        details = {"reason": "insufficient_labeled_data", "labeled_rows": len(tr),
                   "required": policy.MIN_TRAIN_ROWS + policy.HOLDOUT_ROWS, "trigger": trigger}
        emit("TRAIN", "BLOCKED", details, None)
        return TrainResult("blocked", None, details)

    try:
        dev, hold = tr.iloc[:-policy.HOLDOUT_ROWS], tr.iloc[-policy.HOLDOUT_ROWS:]
        cand = M.fit(dev, dev["label_date"], data_sha256=data_sha256)
        if force_candidate:
            cand = force_candidate(cand)
        y = hold["label"].astype(int).values
        cand_p = cand.predict_proba(hold)
        base_p = M.rolling_baseline(y, dev["label"].values)
        inc = registry.load_serving()
        inc_p, inc_mask = None, None
        if inc:
            # compare against the incumbent only on rows it has NOT been trained on; otherwise the
            # incumbent is scored in-sample and no retrain could ever win (found in testing)
            inc_mask = (hold["label_date"] > inc[1].trained_through).values
            if inc_mask.sum() >= policy.GATE_MIN_INCUMBENT_OOS:
                inc_p = inc[1].predict_proba(hold)
        cv = M.walk_forward(tr, cand.family, n_folds=5, **cand.params)
    except Exception as exc:
        details = {"reason": f"training_error: {exc}", "trigger": trigger}
        emit("TRAIN", "FAILED", details, None)
        return TrainResult("failed", None, details)

    emit("TRAIN", "COMPLETED", {"labeled_rows": len(tr), "label_cutoff": str(tr["label_date"].iloc[-1]),
                                "data_sha256": data_sha256, "data_version": data_version,
                                "trigger": trigger, "cv": cv}, None)
    gate = quality_gate(cand_p, y, base_p, inc_p, inc_mask)
    gate["incumbent_oos_rows"] = int(inc_mask.sum()) if inc_mask is not None else 0
    inc_version = inc[0]["version"] if inc else None
    emit("QUALITY_CHECK", "PASS" if gate["passed"] else "FAIL",
         {**gate, "incumbent_version": inc_version}, inc_version)

    if gate["passed"]:
        # refit on everything (including the holdout) so the served model uses all labels
        final = M.fit(tr, tr["label_date"], data_sha256=data_sha256)
    else:
        final = cand
    final.holdout_metrics, final.cv_metrics = gate["candidate"], cv
    version = registry.next_version()
    tmp_path = registry.models_dir / f"{version}.joblib"
    run_metrics = {f"holdout_{k}": v for k, v in gate["candidate"].items()}
    run_metrics.update({f"cv_{k}": v for k, v in cv.items()})
    run_metrics["holdout_baseline_brier"] = gate["baseline"]["brier"]
    params = {"family": final.family, **final.params, "train_window": policy.TRAIN_WINDOW,
              "holdout_rows": policy.HOLDOUT_ROWS, "n_train": final.n_train}
    status = "candidate_passed" if gate["passed"] else "rejected"
    # save first so MLflow gets the exact artifact; registry.register re-saves identical bytes
    sha_tmp = M.save(final, tmp_path)
    run_id = tracking.log_training_run(
        tracking_uri=tracking_uri, fallback_dir=fallback, run_name=version, params=params,
        metrics=run_metrics,
        tags={"model_version": version, "data_sha256": data_sha256, "data_version": data_version,
              "trained_through": final.trained_through, "gate": "PASS" if gate["passed"] else "FAIL",
              "trigger": trigger.get("reason", ""), "model_sha256": sha_tmp},
        model_path=tmp_path, extra_artifacts={"gate.json": json.dumps(gate, indent=2, default=str)})
    entry = registry.register(final, run_id=run_id, metrics={"gate": gate, "cv": cv}, status=status)
    assert entry["version"] == version and entry["sha256"] == sha_tmp

    if gate["passed"]:
        rec = registry.promote(version, reason=trigger.get("reason", "train"))
        loaded = registry.load_serving()
        serving_ok = bool(loaded and loaded[0]["version"] == version)
        tracking.tag_run(tracking_uri, fallback, run_id, {"stage": "serving"})
        emit("PROMOTE", "SERVING" if serving_ok else "FAILED",
             {"old_version": rec["from"], "new_version": version, "new_sha256": entry["sha256"],
              "old_sha256": (registry.snapshot()["models"].get(rec["from"]) or {}).get("sha256"),
              "serving_verified": serving_ok, "mlflow_run_id": run_id}, version)
        return TrainResult("promoted", version, {"gate": gate, "entry": entry})

    rec = registry.reject(version, reason="quality gate failed")
    tracking.tag_run(tracking_uri, fallback, run_id, {"stage": "rejected"})
    emit("REJECT", "INCUMBENT_KEPT", {"candidate_version": version, "candidate_sha256": entry["sha256"],
                                      "serving_version": rec["serving"], "failed_checks":
                                      [k for k, v in gate["checks"].items() if not v],
                                      "mlflow_run_id": run_id}, rec["serving"])
    return TrainResult("rejected", version, {"gate": gate, "entry": entry})
