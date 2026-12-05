# DECISIONS — alternatives, risks, debugging and policy rationale

Every threshold mentioned here is frozen in `src/nvda/policy.py`. Runtime
environment variables cannot change them.

## D1. Dataset and versioning
- **Source**: the course CSV `all_stocks_5yr.csv`, filtered to `Name == NVDA` by
  `python -m nvda.prepare_data`. It keeps the six contract columns, sorts by
  date, validates every row and writes the hashes to
  `evidence/data_versions.json`. The script reproduces the snapshot byte for
  byte (checked with `cmp` during development).
- **DVC snapshots**: **v1** = history through 2017-08-31 (1,150 sessions, md5
  `d06174d9…`), the initial training snapshot. **v2** = full history through
  2018-02-07 (1,259 sessions, md5 `17eca3c1…`), the changed snapshot. Both live
  in the git history of `data/nvda.csv.dvc`.
- **Remote**: a local DVC remote packaged in the repo (`dvc_store/`, under
  60 KB per version). *Rejected alternative*: a cloud bucket, because it needs
  credentials, and a public reviewer could not run `dvc pull`. The `data-init`
  compose service runs `dvc pull` so `docker compose up` works on a fresh
  clone; CI also runs `dvc pull` and re-validates the data.
- **Adjustment basis**: the supplied close is used as is, with no second
  adjustment.

## D2. Validation policy
- **Row level**: valid ISO date; finite, positive prices; `low ≤ open, close ≤
  high`; `high ≥ low`; volume a finite, nonnegative integer (zero allowed).
  Missing fields are rejected.
- **Snapshot level**: duplicate dates. *All* copies are rejected, because we
  cannot tell which copy is correct, and picking one would mean making data
  up. Ordering problems are detected and the rows sorted.
- **Decision**: an invalid or missing `as_of` bar → `ABSTAINED/INVALID_DATA`.
  Invalid *older* rows are dropped and counted, and the agent still predicts
  from the remaining valid history. More than `MAX_REJECTED_FRACTION = 20%`
  invalid rows → abstain, because the snapshot as a whole is not trustworthy.
- **Repairs**: the latest snapshot is authoritative for the dates it covers
  (`merge_history`). The *original* raw snapshot of each event is archived
  in `evidence/snapshots/<event_id>.json` and never overwritten.
- Malformed data counts as a data-quality issue (validation metric and
  alert), **not** as drift. Drift statistics are computed only on validated
  rows.

## D3. Features and label (leakage safety)
- 12 causal features: log returns over 1/2/5/10 days, 5- and 20-day realised
  volatility, intraday range, candle body, overnight gap, 20-day volume
  z-score, and distance to the 10- and 20-day moving averages. Every rolling
  window ends at t.
- Label `y_t = 1[close_{t+1} > close_t]`; ties count as DOWN. The last
  visible row has label NaN and is never fitted.
- `trained_through` = the date of the close that supplied the last label used.
  A guard in the agent abstains if `trained_through > as_of`.
- These properties are tested in `tests/test_leakage.py`. Changing future rows
  must leave past features unchanged, and every walk-forward fit must end
  before its test block.

## D4. Model selection and evaluation
Method: expanding-window walk-forward. Each test block holds 60 sessions, and
the model is fitted only on rows before the block. The comparison baseline is
the instructor's: the historical UP fraction over the last 60 labels, clipped
to [0.05, 0.95]. Scoring is by **Brier score**, because the replay is graded on
Brier skill. Accuracy and balanced accuracy are reported too.

| Candidate (8 folds, snapshot v1) | Brier | Baseline Brier | Brier skill | Accuracy |
|---|---|---|---|---|
| LogReg C=0.5, window 750 | 0.2538 | 0.2502 | −1.4% | 53.3% |
| LogReg C=0.05, window 750 | 0.2526 | 0.2502 | −0.9% | 52.7% |
| HistGradientBoosting (depth 2) | 0.2567 | 0.2502 | −2.6% | 51.9% |
| **LogReg C=0.003, window 500** | **0.2485** | 0.2502 | **+0.7%** | 54.2% |

The comparison can be reproduced on any snapshot with `python -m nvda.select_model`. It logs
every candidate, plus the baseline, as its own MLflow run (experiment `nvda-model-selection`)
and writes `evidence/model_selection.json`. On v2, ranked by out-of-sample Brier:
frozen logreg C=0.003/w500 0.2460 < C=0.003/w250 0.2463 < C=0.01/w500 0.2467 < C=0.05/w750
0.2479 < baseline 0.2490 < C=0.5/w750 0.2492 < gradient boosting 0.2554.

On snapshot v2 the same configuration scores 0.2460 against a baseline of
0.2490 (+1.2% skill). Promoted model nvda-v2: holdout Brier 0.2425 against
baseline 0.2498, and walk-forward skill +2.5% (`evidence/model_manifest.json`).

**Choice**: L2 logistic regression with very strong shrinkage (C=0.003) over
the last 500 labeled sessions. **Honest interpretation**: daily NVDA direction
is close to unpredictable. The edge comes mostly from a well-calibrated base
rate estimated over a longer window than the 60-day baseline, plus a small
contribution from the features. The dashboard makes this visible: on v2 the
walk-forward **AUC is 0.50 and balanced accuracy 50%**, so the ranking signal from
the features is essentially nil. The **+2.5% Brier skill** comes from calibration:
estimating P(UP) over 500 sessions instead of 60 gives a less noisy base rate.
We keep this model deliberately. It is the honest best under the scoring rule,
and more flexible models that showed AUC above 0.5 in-sample lost on
out-of-sample Brier (table above). Weakly regularised and non-linear models
overfit noise and *lose* to the baseline. We did not tune further on v2, to
avoid overfitting the selection to the test blocks.

## D5. Experiment and model lifecycle
- Every training run, whether bootstrap, manual `make train` or
  drift-triggered, logs params, metrics (holdout + walk-forward), tags
  (`data_sha256`, `data_version`, `trained_through`, `model_sha256`, gate
  result, trigger) and the model artifact to MLflow (`mlflow` service, SQLite
  backend, served artifacts on a named volume). If MLflow is down, the run is
  logged to a local file store under `/state/mlruns` and tagged
  `tracking_fallback`. Monitoring must never block serving.
- **Registry** (`/state/registry.json`): every candidate gets a version
  `nvda-vN`, the SHA-256 of the exact bytes on disk, and its MLflow run ID.
  The serving pointer and the full promotion/rejection/rollback history are
  kept there. Rejected candidates are also stored, for auditing.
- **Fallback**: when loaded, the serving artifact's hash is checked. If it is
  missing or corrupt, the registry rolls back to the most recent previous
  model that still verifies and records a `ROLLBACK` (tested).

## D6. Quality gate (promotion criteria)
A candidate is evaluated on a chronological holdout of the last
`HOLDOUT_ROWS = 60` labels, after being fitted only on earlier rows. It must
pass all of these checks:
1. All probabilities finite and within [0,1].
2. Not degenerate: std(p) ≥ 1e-4.
3. Brier ≤ baseline Brier + 0.005. The tolerance allows for noise: with
   probabilities near 0.5, a 60-sample Brier has a standard error of about
   0.004 (simulated), so the tolerance is about 1.3 standard errors.
4. Brier ≤ incumbent Brier + 0.002, **measured only on holdout rows the
   incumbent was not trained on**, and only when there are at least 20 such
   rows; otherwise this check is skipped.

If the gate passes, the model is refitted on all labels (holdout included) and
promoted; the agent then verifies the new version is the one serving. If it
fails, the candidate is registered as `rejected` and the incumbent keeps
serving. **Bootstrap**: with no incumbent at all, check 3 is advisory, because
having no model means abstaining on every event (Brier loss 1). The safety
checks (1, 2) still apply.

## D7. Agent policy (orchestration)
A deterministic policy with explicit tool calls was chosen over an LLM. No
paid keys are needed, decisions can be reproduced, and decision latency is
bounded well inside the 90 s window. The tools are FETCH, VALIDATE,
DRIFT_CHECK, PREDICT, ABSTAIN, SUBMIT, RETRAIN_REQUESTED, TRAIN,
QUALITY_CHECK, PROMOTE and REJECT. Each call is written to
`agent_events.jsonl` with its measured inputs, and forwarded to
`/v1/agent-events` through a durable outbox.
- Phases: WAITING → warm up history; if the model was fitted past the visible
  data, retrain synchronously. OPEN → one decision per event. CLOSED →
  identical retry only. FINISHED → settle labels and keep delivering evidence
  until the evidence deadline.
- **Idempotence**: the payload is persisted to `/state/agent_state.json`
  *before* the POST. Retries resend the exact same bytes. A receipt is stored
  only after a 200/201. After a restart, accepted events are skipped and
  pending payloads are resent unchanged. If the state file is lost, accepted
  receipts are rebuilt from `predictions.jsonl`. A 409 is never retried with a
  different payload.
- **Errors**: 401/403 are configuration errors (state `AUTH_ERROR`, logged,
  slow re-poll). 422 is a contract error, not retried. 429/503/transport
  errors are retried with backoff, honouring Retry-After, until the deadline.
- `/agent/status` states: `STARTING, OFFLINE_PROCESSING, IDLE_OFFLINE,
  LISTENING, WAITING, PROCESSING, SUBMITTED, SUBMIT_FAILED, CLOSED,
  RETRAINING, AUTH_ERROR, SESSION_MISMATCH, FINISHED, STOPPED`. `last_action`
  is the most recent tool name.

## D8. Drift and bias detection, and the retraining trigger
- **Data drift**: two-sample Kolmogorov–Smirnov tests comparing the last 20
  valid bars against the 250 bars before them, on daily log return, absolute
  return (a volatility proxy) and log volume. A feature drifts when KS ≥ 0.35
  **and** p < 0.01. Using both conditions avoids alerts that are significant
  but tiny, and alerts on large but noisy differences. With n=20 against 250,
  KS 0.35 alone gives an asymptotic p ≈ 0.02, so in practice the p-value
  condition binds first, at KS ≈ 0.38 (checked with
  `scipy.stats.kstwobign`). On clean v1 history the statistic stays near 0.2.
  An 8× volatility shift in `test_volatility_shift_triggers_drift…` is
  detected within the 30 test events. Observation from the replay rehearsal:
  NVDA's volume trend alone pushes log-volume KS to about 0.38–0.45 in late
  2017. This is a genuine distribution change, and it triggers one retrain;
  the transition rule stops it from retraining every day.
- **Performance drift (bias)**: on matured forecasts only, i.e. the label
  becomes known when the next bar arrives. Drift is flagged when the rolling
  Brier over the last 20 forecasts exceeds the baseline's by more than 0.05.
  This needs at least 10 matured forecasts.
- **Trigger**: only a *new* actionable alert, meaning a transition from no
  drift to drift with a cooldown of 5 events, starts retraining. A persistent
  drift state does not retrain on every event. Retraining runs in a
  background thread, so polling and submitting continue. If there are fewer
  than `MIN_TRAIN_ROWS + HOLDOUT_ROWS = 360` labeled rows, the attempt is
  recorded as `TRAIN/BLOCKED` and retried automatically after each later
  event.
- Drift does **not** cause abstention (`DRIFT_UNSAFE` is reserved). The spec
  forbids abstaining for ordinary uncertainty, and the incumbent keeps serving
  until a gated candidate replaces it.

## D9. Deployment, configuration and secrets
- One `compose.yaml` for both modes; `DATA_MODE` in `.env` is the only switch.
  Named volumes (`app_state`, `app_evidence`, `mlflow_data`,
  `prometheus_data`, `grafana_data`, `alertmanager_data`) survive
  `docker compose down`.
- Offline mode starts without central credentials. Replay mode refuses to
  start the agent if `MARKET_API_URL`, `MARKET_API_TOKEN` or `SESSION_ID` is
  missing: `/ready` returns 503 with a clear error. The roll number is never
  hard-coded in the source; it comes from `ROLL_NO`.
- Alertmanager runs with `--log.level=debug` so that every Slack delivery
  logs `Notify success`; `scripts/collect_alert_evidence.sh` saves those lines
  with the webhook masked and refuses to save output if an unmasked URL
  appears.
- The Slack webhook is written to a tmp file inside the Alertmanager
  container at start (`api_url_file`), so it never appears in git, config or
  logs. The bearer token is never logged (`Settings.redacted()`), and a test
  checks that `predictions.jsonl` contains no `Bearer`.
- The app runs as a non-root user (uid 10001) with a container healthcheck.
  The one-shot `data-init` runs as root only to write the DVC checkout into
  the bind mount.
- CI publishes to GHCR with the workflow's own `GITHUB_TOKEN`; no registry
  secret exists anywhere.

- **Hosting**: neither the laptop nor the reviewer is co-located for the 8-day
  window, so the stack runs on an Azure VM (Standard_B2s, 2 vCPU / 4 GiB).
  Measured steady-state memory (`docker stats`): about 0.72 GiB in total
  (MLflow 480 MiB, app 140 MiB, Grafana 63 MiB, Prometheus 22 MiB,
  Alertmanager 15 MiB). The headroom covers the image build, the OS and
  retraining spikes. A 1 GiB VM would be marginal; B1ms (2 GiB) is the
  cheapest workable size. *Rejected*: PaaS (Render, Railway, Fly), because they run
  single containers, put free tiers to sleep (a sleeping agent misses events),
  and do not support compose volumes. `compose.cloud.yaml` exposes only the
  read-only API and an anonymous Grafana viewer; unauthenticated services stay
  on loopback.

- **Render fallback (with Grafana)**: while Azure verification was pending, a no-card
  free host was needed and Grafana had to appear on the public page. Render runs single
  containers, so the stack is split into 3 free web services (app, Prometheus, Grafana)
  with configs baked into images. Grafana is embedded through an iframe
  (`GF_SECURITY_ALLOW_EMBEDDING`, anonymous Viewer, `SameSite=None; Secure` cookies,
  because the services are different `onrender.com` subdomains). Known trade-offs: sleep
  after 15 min idle (mitigated by Prometheus scraping the app every 15 s plus an uptime
  monitor), an ephemeral disk, and no MLflow or Alertmanager in this variant.

## D10. Risks and mitigations
| Risk | Mitigation |
|---|---|
| No predictive edge | Strong shrinkage plus the baseline in the gate; reported honestly in D4 |
| Dev CSV overlaps the replay window → future labels in the model | Leakage guard + automatic realignment retrain (D7, tested) |
| A retrain blocks submissions | Background thread; prediction path never waits on training |
| Malformed or duplicate bars | Validation + abstention policy (D2); raw snapshots archived |
| Duplicate or conflicting submission after a crash | Persist-before-send + exact-payload retry + receipt rebuild (tested) |
| MLflow or Prometheus outage | Training falls back to local tracking; the app does not depend on monitoring |
| Laptop unavailable during the replay/review window | Always-on Azure VM via cloud-init (deploy/AZURE.md) |

## D11. Debugging log (issues found and fixed)
1. **DVC remote path**: `dvc remote add -d packaged ../dvc_store` was stored
   as `../../dvc_store`, because DVC rewrites relative paths against `.dvc/`,
   so `dvc push` failed. Fixed by setting `url = ../dvc_store` and verified
   with `dvc pull` in a fresh clone.
2. **DVC import error** with `pathspec 0.12` (`_DIR_MARK`). Pinned
   `pathspec<0.12` in `requirements-dev.txt`.
3. **Quality gate bias**: after the first `make train` on the same data, every
   candidate was *rejected*, because the incumbent was scored on rows it had
   been trained on (in-sample). Fixed by comparing with the incumbent only on
   rows after its `trained_through`, with a minimum of 20 rows.
4. **Leakage in a replay rehearsal**: the bootstrap model had been fitted on
   the full dev CSV, which overlapped the mock replay window, so the guard
   (correctly) abstained `MODEL_UNAVAILABLE` on the first event. Fixed with a
   realignment retrain at warm-up, and again before the first decision if
   warm-up was missed. Regression tests were added.
5. A test injected a lambda as a "bad candidate", and joblib could not pickle
   it. Replaced with a module-level `ConstantEstimator`.
6. **Event-ID collision across sessions** (found while planning the Slack
   rehearsal): accepted and pending decisions were keyed by `event_id` only.
   A mock rehearsal's `evt-0001` on the same volume would have made the agent
   skip the real replay's `evt-0001`, which the instructor would record as
   MISSED. Decisions are now keyed by `(session_id, event_id)`, rehearsals run
   in a separate compose project with separate volumes, and a regression test
   was added.
7. **Port clash on macOS**: `docker compose up` failed with "bind: address
   already in use" on port 5000, which the macOS AirPlay Receiver uses. The
   MLflow host port is now `${MLFLOW_HOST_PORT:-5050}`; containers still use
   `mlflow:5000` internally.
8. **Alert text bugs** (seen in the real Slack messages): `NvdaDriftDetected` printed
   "max KS statistic 1", because `$value` is the 0/1 flag of `nvda_drift_detected == 1`,
   and the validation alert showed "1.157 rows", because Prometheus extrapolates
   `increase()`. Fixed by querying `nvda_drift_statistic` in the annotation template and
   rounding the count.
9. In the sandbox Docker build, pip failed TLS behind a corporate proxy. This
   was a development-environment issue only, worked around with a local build
   file that is not committed; the repo `Dockerfile` is unchanged.

## D12. Commercial limitations
This service is a research signal, not investment advice and not an
execution system. Its probabilities sit near 0.5 by design (strong
shrinkage), and its measured skill against a naive base rate is about 1–2%
in Brier score, which can disappear under a regime change. Forecasts depend
on the instructor feed being timely and correct. Invalid data causes
abstentions, not guesses. There is no guarantee of returns.
