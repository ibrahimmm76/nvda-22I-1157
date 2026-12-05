"""Write the model manifest + MLflow run export into the evidence directory.

    python -m nvda.manifest            (inside the app container; `make export-evidence` copies it out)
"""
from __future__ import annotations

import json
import sys

from .config import load_settings
from .registry import Registry


def mlflow_runs(uri: str) -> list[dict]:
    try:
        import requests
        exp = requests.get(f"{uri}/api/2.0/mlflow/experiments/get-by-name",
                           params={"experiment_name": "nvda-direction"}, timeout=5).json()
        eid = exp["experiment"]["experiment_id"]
        runs = requests.post(f"{uri}/api/2.0/mlflow/runs/search", timeout=5,
                             json={"experiment_ids": [eid], "max_results": 200}).json().get("runs", [])
    except Exception as exc:  # pragma: no cover
        print(f"MLflow export failed: {exc}", file=sys.stderr)
        return []
    out = []
    for r in runs:
        out.append({"run_id": r["info"]["run_id"], "run_name": r["info"].get("run_name"),
                    "status": r["info"]["status"], "start_time": r["info"]["start_time"],
                    "artifact_uri": r["info"]["artifact_uri"],
                    "params": {p["key"]: p["value"] for p in r["data"].get("params", [])},
                    "metrics": {m["key"]: m["value"] for m in r["data"].get("metrics", [])},
                    "tags": {t["key"]: t["value"] for t in r["data"].get("tags", [])
                             if not t["key"].startswith("mlflow.")}})
    return sorted(out, key=lambda r: r["start_time"])


def main() -> int:
    s = load_settings()
    reg = Registry(s.state_path).snapshot()
    serving = reg["models"].get(reg["serving"]) if reg["serving"] else None
    manifest = {"roll_no": s.roll_no, "serving_version": reg["serving"], "serving": None,
                "models": [], "promotion_history": reg["history"]}
    for v, e in reg["models"].items():
        gate = (e.get("metrics") or {}).get("gate", {})
        manifest["models"].append({
            "version": v, "status": e["status"], "path": e["path"], "sha256": e["sha256"],
            "trained_through": e["trained_through"], "data_sha256": e["data_sha256"],
            "mlflow_run_id": e["mlflow_run_id"], "family": e["family"], "params": e["params"],
            "validation": {"holdout": gate.get("candidate"), "baseline": gate.get("baseline"),
                           "incumbent": gate.get("incumbent"), "checks": gate.get("checks"),
                           "walk_forward": (e.get("metrics") or {}).get("cv")}})
    if serving:
        manifest["serving"] = next(m for m in manifest["models"] if m["version"] == reg["serving"])
    (s.evidence_path / "model_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    runs = mlflow_runs(s.mlflow_tracking_uri) if s.mlflow_tracking_uri else []
    (s.evidence_path / "mlflow_runs.json").write_text(json.dumps(runs, indent=2))
    print(json.dumps({"serving": reg["serving"], "models": len(manifest["models"]),
                      "mlflow_runs": len(runs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
