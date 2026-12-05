# PLAN — NVDA Market Intelligence (roll 22I-1157)

This file holds the initial plan, committed before any implementation, and is
updated as the work progresses. The "Evolution" section at the bottom records
every change to the plan and why.

## 1. Goal

Build a self-operating service that, at the close of each NVDA trading session
t, publishes `probability_up = P(close[t+1] > close[t])`. In replay mode it
submits each forecast to the instructor API automatically, and it detects
drift and retrains or rolls back without manual steps.

Success criteria:
- one accepted decision (prediction or justified abstention) for every OPEN
  event, submitted before the deadline, and unchanged across restarts;
- probabilities that beat the instructor baseline (historical UP fraction over
  the last 60 labels) on Brier score, or at least do not lose badly to it;
- a full audit trail: data hash → model hash → MLflow run → prediction →
  receipt.

## 2. Time budget (240 min)

| Slot (min) | Work | Commit |
|---|---|---|
| 0–20 | Read the spec, plan, set up the repo, `.env.example`, `.gitignore` | `docs: initial plan` |
| 20–50 | Data ingestion, validation rules, DVC snapshot v1, data tests | `feat(data): ...` |
| 50–90 | Features, label, walk-forward evaluation, model training, MLflow, model registry | `feat(ml): ...` |
| 90–140 | FastAPI service, replay client, agent loop, mock server, idempotent submissions | `feat(agent): ...` |
| 140–170 | Dockerfile, Compose (app, MLflow, Prometheus, Grafana, Alertmanager) | `feat(ops): ...` |
| 170–190 | GitHub Actions: tests, image build, GHCR publish | `ci: ...` |
| 190–215 | DVC snapshot v2, retrain run, Slack alert evidence, individual exercise | `feat: ...` |
| 215–240 | DECISIONS, README, manifest, submission.json, final check | `docs: ...` |

Buffer: whatever is not finished by minute 225 is cut, in this order:
Kubernetes bonus → extra dashboard panels → extra features.

## 3. Architecture

```
                 ┌────────────── docker compose ───────────────────────────┐
 instructor API  │  app (FastAPI :8000 + agent thread)                     │
 /v1/session  ◄──┼── poll ── MarketClient ── Agent policy ── tools:        │
 /v1/bars     ◄──┤                        fetch/validate/drift/predict/    │
 /v1/predictions◄┤                        submit/retrain/promote           │
 /v1/agent-events◄┤                                                        │
                 │      │ state volume: registry.json, models/, receipts   │
                 │      │ evidence volume: *.jsonl, snapshots/             │
                 │      ├──► mlflow (tracking server + artifacts volume)   │
                 │      └──► /metrics ◄── prometheus ──► grafana           │
                 │                           └──► alertmanager ──► Slack   │
                 │  data-init (dvc pull from packaged remote, one-shot)    │
                 └─────────────────────────────────────────────────────────┘
```

## 4. Components and initial decisions (justified in DECISIONS.md)

- **Data**: the course CSV filtered to NVDA (`date,open,high,low,close,volume`).
  DVC tracks `data/nvda.csv` with a local remote packaged in the repo
  (`dvc_store/`), so a fresh clone can reproduce it without credentials.
  Snapshot v1 is the initial training cut; v2 is the complete history (the
  "changed" snapshot).
- **Validation**: row-level contract checks (schema, finite positive prices,
  OHLC consistency, nonnegative integer volume, valid ISO dates) plus
  snapshot-level checks (duplicates, ordering, `as_of` identity). Invalid
  older rows are dropped and counted. An invalid or missing `as_of` row means
  abstaining with `INVALID_DATA`. Observations are never filled in or made up.
- **Features** (causal, computed only from rows ≤ t): 1/2/5/10-day log returns,
  5- and 20-day realised volatility, intraday range, body, gap, volume z-score,
  distance to the 10- and 20-day moving averages.
- **Label**: `y_t = 1 if close[t+1] > close[t] else 0`. The last visible row is
  unlabeled and never used for fitting.
- **Model**: candidates are a regularised logistic regression and a gradient
  boosting classifier, compared with walk-forward (expanding window) CV on
  Brier score, log loss, accuracy, balanced accuracy and AUC against the
  instructor baseline. Daily direction is close to a coin flip, so
  calibration (Brier) matters more than accuracy.
- **Lifecycle**: every training run is logged to MLflow (params, metrics, data
  hash, model artifact). A file-based registry (`registry.json`) records the
  serving version, its hash and the promotion history, and keeps the previous
  model for fallback.
- **Agent**: a deterministic decision policy with explicit tool calls
  (FETCH, VALIDATE, DRIFT_CHECK, PREDICT, SUBMIT, ABSTAIN, RETRAIN_REQUESTED,
  TRAIN, QUALITY_CHECK, PROMOTE, REJECT). Every step is written to
  `agent_events.jsonl` and, in replay mode, sent to `/v1/agent-events`.
  Retraining runs in a background thread so polling never stops.
- **Idempotence**: the payload is written to a durable pending store *before*
  it is sent; retries resend the exact same bytes; a receipt is attached only
  on 200/201. After a restart the stored payload is reused, never a new
  forecast.
- **Drift**: two-sample Kolmogorov–Smirnov tests on daily returns, absolute
  returns (volatility) and log volume (recent window vs. training
  reference), plus performance drift on matured labels (rolling Brier vs.
  baseline). Only a *new* actionable alert starts a retrain; if there are not
  enough labels the retrain is recorded as BLOCKED and retried later.
- **Quality gate**: a candidate is promoted only if, on a held-out
  chronological tail, its Brier score is no worse than the baseline's plus a
  small tolerance and no worse than the incumbent's, and all its outputs are
  finite and within [0,1]. Otherwise it is rejected and the incumbent keeps
  serving.
- **Ops**: one Compose file and two modes (`DATA_MODE=offline|replay`),
  configured only through the environment. Prometheus, Grafana and
  Alertmanager configs live in `monitoring/`. CI runs the tests, builds the
  image and pushes it to GHCR using `GITHUB_TOKEN`, so no secret is stored.
- **Testing**: pytest covering data quality, leakage, the prediction contract,
  duplicates/idempotence and promotion/fallback, plus a mock of the
  instructor API for end-to-end replay tests.

## 5. Risks

| Risk | Mitigation |
|---|---|
| Model has no edge (efficient market) | Shrink toward the base rate; the gate compares against the baseline; abstain only when unsafe, never just because of uncertainty |
| Malformed replay rows | Validate before use, keep the raw snapshot, merge repaired rows by date |
| Missing a deadline because retraining blocks | Retrain in a background thread; predicting and submitting always come first |
| Duplicate or conflicting submissions | Durable pending store, exact-payload retry, 409 handled without blind retry |
| Secret leakage | `.env` ignored by git; webhook written to a tmpfs file at Alertmanager start; tokens never logged |
| Running out of time | Plan order above; cut list at minute 225 |

## 6. Evolution

- v1 (initial): this plan.
- v2 (≈ minute 25): model choice changed from "logreg vs. gradient boosting, pick the better one"
  to strongly shrunk logistic regression (C=0.003, 500-row window) after walk-forward showed
  every weakly regularised model, and boosting, losing to the base-rate baseline (DECISIONS D4).
- v3 (≈ minute 60): Docker rehearsal against the mock API found two defects (quality gate scoring
  the incumbent in-sample; leakage when the bootstrap model was fitted past visible replay
  data). Added "fix" commits and regression tests before continuing (DECISIONS D11).
- v4 (≈ minute 75): added an explicit replay rehearsal (mock with injected faults) as evidence,
  and a model manifest/MLflow export step (`nvda.manifest`) to tie data → model → run → receipt.
- Cut list status: Kubernetes bonus deferred (only if time remains after Slack evidence and
  the individual exercise).
