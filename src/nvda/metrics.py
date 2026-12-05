"""Prometheus metrics (required names plus operational extras)."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Info

REGISTRY = CollectorRegistry()

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records by status",
                      ["status"], registry=REGISTRY)
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total",
                              "Rows or snapshots failing data validation", registry=REGISTRY)
DRIFT = Gauge("nvda_drift_detected", "1 if the latest drift check detected drift", registry=REGISTRY)
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"], registry=REGISTRY)
LATENCY = Histogram("nvda_prediction_latency_seconds",
                    "Event processing duration (fetch to submission), excluding polling",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 90), registry=REGISTRY)
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed submission attempts",
                              registry=REGISTRY)

# extras
DRIFT_STAT = Gauge("nvda_drift_statistic", "Max KS statistic of the latest drift check",
                   registry=REGISTRY)
PROB_UP = Gauge("nvda_last_probability_up", "Last predicted probability of UP", registry=REGISTRY)
MODEL_INFO = Info("nvda_model", "Serving model identity", registry=REGISTRY)
MODEL_READY = Gauge("nvda_model_ready", "1 when a verified model is loaded", registry=REGISTRY)
EVENTS = Counter("nvda_events_processed_total", "Events processed by outcome", ["outcome"],
                 registry=REGISTRY)
POLL_ERRORS = Counter("nvda_poll_errors_total", "Failed session/bars polls", registry=REGISTRY)
EVIDENCE_PENDING = Gauge("nvda_evidence_outbox_pending", "Agent events awaiting central delivery",
                         registry=REGISTRY)
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier score on matured forecasts", ["who"],
                      registry=REGISTRY)
LAST_EVENT_TS = Gauge("nvda_last_event_timestamp_seconds", "Unix time of last processed event",
                      registry=REGISTRY)

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=o)
DRIFT.set(0)
MODEL_READY.set(0)
