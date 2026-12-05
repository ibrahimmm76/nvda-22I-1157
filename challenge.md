# Individual engineering exercise

## Status at submission
No individualized engineering exercise had been issued by **13:16 PKT on 2026-12-05**, the
time of the final commit. Google Classroom (MLOps Fall 2026) and the course Slack were
checked. The only lab announcement was the venue/time notice (open lab 10am–2pm,
LRC D block).

If the exercise is issued after the source freeze, the response will be delivered through
the instructor's designated channel. Source code and thresholds stay unchanged, as the spec
requires.

## Diagnosis and verification work done during the lab
The spec describes the exercise as testing "diagnosis and verification against your own
work". The issues below were found and verified during the lab by executing the system,
not only by reading code. Each one has a fix commit and, where applicable, a regression
test.

| # | Symptom observed | Root cause | Verification of the fix | Commit |
|---|---|---|---|---|
| 1 | `make train` on unchanged data rejected every candidate | quality gate scored the incumbent on rows it was trained on (in-sample) | gate compares the incumbent only on rows after its `trained_through`; rehearsal promoted gated retrains | `fix(ml): quality gate compared incumbent in-sample…` |
| 2 | first replay event abstained `MODEL_UNAVAILABLE` | bootstrap model fitted on dev data overlapping the replay window, so the leakage guard (correctly) refused it | realignment retrain at warm-up and before the first decision; tests `test_model_trained_past_visible_data…`, `test_missed_warmup…` | `feat(ops)…`, `fix(agent): realign model…` |
| 3 | (found by review) a rehearsal `evt-0001` would block the real `evt-0001` | decisions keyed by `event_id` only | keyed by `(session_id, event_id)`; test `test_same_event_id_in_a_new_session…` | `fix(agent): … key decisions by (session_id, event_id)` |
| 4 | `docker compose up` failed with `bind: address already in use` on :5000 | macOS AirPlay Receiver owns port 5000 | MLflow host port `${MLFLOW_HOST_PORT:-5050}`; stack boots on macOS | `fix(ops): MLflow host port 5000 clashes…` |
| 5 | Slack showed "max KS statistic 1" and "1.157 rows" | `$value` was the 0/1 flag; Prometheus extrapolates `increase()` | annotation queries `nvda_drift_statistic` and rounds the count; `promtool check rules` passes | `fix(monitoring): drift alert showed 0/1 flag…` |
| 6 | dashboard: walk-forward AUC 0.50, balanced accuracy 50% | features carry essentially no ranking signal; skill comes from base-rate calibration | documented in DECISIONS D4; `nvda.select_model` confirms that more flexible models lose on out-of-sample Brier | `feat(ui)…`, `feat(ml): reproducible model-selection run…` |

Supporting evidence: `evidence/replay_rehearsal_mac/` (58/58 events accepted: 55 predictions
and 3 `INVALID_DATA` abstentions on injected faults, 0 failed submissions; drift-triggered
retrains promoted; live Brier 0.238 vs. baseline 0.244 on 31 matured forecasts at the time of
the dashboard screenshot. The "35/35" in that commit message was the count at screenshot
time, and the exported log holds 58),
`evidence/slack/` (Prometheus-fired alerts delivered, webhook redacted),
`evidence/model_selection.json`, `DECISIONS.md` D11.
