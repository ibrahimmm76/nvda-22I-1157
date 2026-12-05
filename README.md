# nvda-22I-1157 — NVDA Market Intelligence Service

A self-operating MLOps service. At each NVDA session close it estimates
**`probability_up` = P(next session's close > today's close)** and publishes an
auditable decision. In **replay** mode it polls the instructor market API,
validates the snapshot, checks for drift, predicts or abstains, submits
exactly once per event, and retrains, gates and promotes or rejects models
with no manual steps.

> **Live deployment:** **https://nvda-22i-1157.onrender.com** (dashboard + API: `/health`, `/ready`,
> `/prediction/latest`, `/metrics`, `/agent/status`), with the **Grafana operations dashboard embedded**
> (Grafana: https://nvda-22i-1157-grafana.onrender.com · Prometheus scraping the app:
> https://nvda-22i-1157-prometheus.onrender.com). Three free Render services built from `deploy/render/`. The first request after an idle period can take about 50 s while
> the instance wakes up.

| Document | Contents |
|---|---|
| [PLAN.md](PLAN.md) | Initial plan and how it evolved |
| [DECISIONS.md](DECISIONS.md) | Alternatives, thresholds and their rationale, risks, debugging log |
| [challenge.md](challenge.md) | Individual engineering exercise and evidence |
| [evidence/](evidence/) | Data/model manifests, MLflow export, replay rehearsal traces, Slack alert evidence |
| [prompts.jsonl](prompts.jsonl) | AI-assistance log with verification notes |
| [submission.json](submission.json) | Identity and artifact locations |

---

## 1. Quick start

Requirements: Docker with the Compose plugin and Git. Nothing else is
installed on the host.

```bash
git clone https://github.com/ibrahimmm76/nvda-22I-1157.git && cd nvda-22I-1157
cp .env.example .env              # offline mode by default; fill SLACK_WEBHOOK_URL for alerts
docker compose up --build -d      # data-init (dvc pull) -> mlflow, app, prometheus, alertmanager, grafana
curl localhost:8000/ready         # {"ready":true,"model_version":"nvda-v1"} after ~1 min
```

| Service | URL |
|---|---|
| **Web dashboard** | http://localhost:8000/ : latest forecast, model quality vs. baseline, drift statistics, recent decisions, model lifecycle, plus the **embedded Grafana operations dashboard** (refreshes every 10 s; Grafana location from `GRAFANA_PUBLIC_URL`) |
| Student API | http://localhost:8000 (`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`, `/dashboard/data`, `POST /api/score-url`) |

**Score any dataset (on the dashboard).** Paste a public URL of a CSV
(`date,open,high,low,close,volume`, multi-ticker files filtered to NVDA) or a JSON list of
bars, or the instructor's `/v1/bars` shape (an optional bearer token is used once and never
stored). The service fetches it, validates every row with the data contract, runs the drift
test and forecasts the next session with the serving model. It is **sandboxed**: it never
changes the live agent, its history, the model registry or any submission. SSRF guard:
http(s) only, public addresses only, no redirects, ≤ 2 MB, 10 s timeout.
| MLflow | http://localhost:5050 (experiment `nvda-direction`; host port set by `MLFLOW_HOST_PORT`, because macOS uses 5000 for AirPlay) |
| Prometheus | http://localhost:9090 (alert rules under *Alerts*) |
| Grafana | http://localhost:3000 (admin / `GRAFANA_ADMIN_PASSWORD`, dashboard *NVDA → Operations*) |
| Alertmanager | http://localhost:9093 |

**Replay (live session)**: put the instructor-supplied values in `.env`, then
restart. Nothing else changes.
```bash
DATA_MODE=replay
MARKET_API_URL=<base url, no /v1>
MARKET_API_TOKEN=<token>
SESSION_ID=<session id>
```
```bash
docker compose up -d              # the listener starts automatically
docker compose logs -f app        # watch events; `docker compose ps` for health
```
Replay mode refuses to start the agent without those three values (`/ready`
→ 503 with the reason). Offline mode never contacts the instructor API.

**Run the published image without cloning** (GHCR):
```bash
docker pull ghcr.io/ibrahimmm76/nvda-22i-1157:latest
```
The full stack, with monitoring, needs the repo's `compose.yaml` and
`monitoring/` configs.

### Commands
| Command | What it does |
|---|---|
| `make test` | pytest suite inside the deployment image (48 tests) |
| `docker compose exec app python -m nvda.select_model` | reproducible model selection: walk-forward comparison of every candidate against the baseline, logged to MLflow (`nvda-model-selection`) and to `evidence/model_selection.json` |
| `make train` | validate currently visible data (dev CSV offline, API history in replay) → train → gate → promote/reject, logged to MLflow |
| `make export-evidence` | copy runtime evidence + registry out of the named volumes into `evidence/runtime/` |
| `docker compose -p nvda-rehearsal --env-file .env.mock --profile mock up --build -d` | local replay rehearsal against the mock instructor API, in a **separate project with its own volumes** (`.env.mock`: `DATA_MODE=replay`, `MARKET_API_URL=http://mock:9000`, token `test-token`, session `mock-01`, `MOCK_FAULTS=3:null_close,...`). Stop the main stack first because the ports are shared |
| `docker compose down` | stop; named volumes (state, evidence, MLflow, Prometheus, Grafana) are kept |

---

## 2. Architecture

```
                    ┌──────────────────────── docker compose ─────────────────────────────┐
 instructor API     │ app :8000  (FastAPI + agent thread)                                  │
 GET  /v1/session ◄─┼─ poll ─ MarketClient ─ Agent policy ─┬─ FETCH ─ VALIDATE ─ DRIFT_CHECK │
 GET  /v1/bars    ◄─┤                                       ├─ PREDICT / ABSTAIN ─ SUBMIT     │
 POST /v1/predictions◄┤                                     └─ RETRAIN_REQUESTED → TRAIN →    │
 POST /v1/agent-events◄┤  (durable outbox)                     QUALITY_CHECK → PROMOTE/REJECT │
                    │    │ app_state: registry.json, models/, agent_state.json, history.json │
                    │    │ app_evidence: predictions / agent_events / agent_receipts .jsonl, │
                    │    │               snapshots/<event_id>.json                          │
                    │    ├──► mlflow :5000 (sqlite + served artifacts, mlflow_data volume)   │
                    │    └──► /metrics ◄── prometheus :9090 ──► grafana :3000               │
                    │                         └── alert rules ──► alertmanager ──► Slack    │
                    │ data-init: one-shot `dvc pull` from the packaged remote (dvc_store/)  │
                    └──────────────────────────────────────────────────────────────────────┘
```

### Source layout (`src/nvda/`)
| Module | Role |
|---|---|
| `config.py` | Environment-only runtime settings; replay credential check; redaction |
| `policy.py` | **Frozen** thresholds: validation, model, drift, quality gate |
| `prepare_data.py` | Ingestion/normalisation of the course CSV → `data/nvda.csv` + hashes |
| `data.py` | Contract validation, canonical SHA-256, authoritative snapshot merge |
| `features.py` | 12 causal features + next-session label |
| `model.py` | Logistic regression, walk-forward evaluation, baseline, serialisation |
| `lifecycle.py` | Train → quality gate → promote / reject (+ MLflow) |
| `registry.py` | Versioned artifacts, serving pointer, history, hash-verified fallback |
| `drift.py` | KS data drift + matured-label performance drift |
| `agent.py` | Event loop, tool policy, idempotent submissions, background retraining |
| `client.py` | Authenticated instructor API client with retry/Retry-After |
| `evidence.py` | JSONL logs + central evidence outbox |
| `api.py` | Student-facing endpoints |
| `metrics.py` | Prometheus metrics |
| `mock_server.py` | Mock of the instructor API (faults, closes, 200/201/409 semantics) |
| `train.py`, `manifest.py` | `make train`, model manifest + MLflow export |

---

## 3. Data, model and lifecycle (summary; details in DECISIONS.md)

- **Data**: NVDA rows of the course CSV; DVC snapshot **v1** (through
  2017-08-31) and **v2** (through 2018-02-07). Hashes are in
  `evidence/data_versions.json`. To reproduce a version: `git checkout <commit>
  && dvc pull data/nvda.csv.dvc`.
- **Validation**: schema, finite positive prices, OHLC consistency,
  nonnegative integer volume, duplicate dates (all copies rejected). An
  invalid `as_of` bar → `ABSTAINED / INVALID_DATA`. Invalid older rows are
  dropped and counted.
- **Model**: L2 logistic regression (C=0.003) on the last 500 labeled
  sessions, chosen by walk-forward Brier against the instructor's 60-label
  base-rate baseline. Serving model nvda-v2: holdout Brier **0.2425** vs.
  baseline **0.2498**, walk-forward Brier skill **+2.5%**.
- **Lifecycle**: every run is in MLflow with data hash, data version,
  `trained_through`, model hash and gate result. A file registry records
  promotions, rejections and rollbacks. The current model and promotion
  history are in `evidence/model_manifest.json`.
- **Drift → retrain**: KS tests on returns, absolute returns and log volume
  (20 vs. 250 bars), plus rolling Brier on matured forecasts. A new alert
  starts background retraining. A candidate is promoted only if it passes the
  gate (finite, non-degenerate, ≤ baseline + 0.005, ≤ incumbent + 0.002 out of
  sample). Otherwise it is rejected and the incumbent keeps serving. With too
  few labels, the attempt is recorded as BLOCKED and retried automatically.

### Prediction envelope
Exactly the contract fields (`schema_version … reason_code`).
`direction = UP if probability_up > 0.5 else DOWN`. `data_sha256` is the
canonical SHA-256 of the received bars, and `model_sha256` the hash of the
serving artifact's bytes. The payload is persisted *before* sending, and
retries resend identical bytes.

### Metrics (`/metrics`)
Required: `nvda_predictions_total{status}`,
`nvda_data_validation_failures_total`, `nvda_drift_detected`,
`nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`,
`nvda_submission_failures_total`. Extras: `nvda_drift_statistic`,
`nvda_model_ready`, `nvda_model_info`, `nvda_rolling_brier{who}`,
`nvda_evidence_outbox_pending`, `nvda_poll_errors_total`,
`nvda_last_probability_up`, `nvda_events_processed_total`.

### Alerts (Prometheus → Alertmanager → Slack)
Rules: `NvdaDriftDetected`, `NvdaDataValidationFailures`,
`NvdaSubmissionFailures`, `NvdaRetrainRejectedOrFailed`, `NvdaModelNotReady`,
`NvdaServiceDown` (`monitoring/prometheus/alerts.yml`). Alertmanager sends them
to the course Slack channel through an **incoming webhook**.

**Configuring Slack.** The webhook URL is a secret. It goes only in `.env`,
which is git-ignored, and never in this repo. Slack revokes webhooks that leak
to public GitHub.
```bash
# .env
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/<T…>/<B…>/<secret>
```
At start, the Alertmanager container writes it to `/tmp/slack_url`, which
`alertmanager.yml` reads through `api_url_file`. To check the webhook itself:
```bash
curl -X POST -H 'Content-type: application/json' \
  --data '{"text":"Hello from nvda-22I-1157"}' "$SLACK_WEBHOOK_URL"
```
End-to-end checks through the real alert route:
```bash
sh scripts/slack_test.sh                  # pushes one test alert through Alertmanager
sh scripts/collect_alert_evidence.sh      # saves REDACTED delivery logs to evidence/slack/
```
A Prometheus-fired alert (`NvdaDataValidationFailures`) is demonstrated by the
mock rehearsal with injected malformed bars (`.env.mock`, section 1).
Redacted delivery evidence and a screenshot are in `evidence/slack/`.

---

## 4. Testing
`make test` (inside the image) or `make test-local`. The suite covers:
- **Data quality**: every contract violation, duplicates, ordering, canonical
  hash, repair merge.
- **Leakage**: features invariant to future changes, label definition and
  ties, last row unlabeled, walk-forward fits strictly in the past,
  `trained_through ≤ as_of`.
- **Prediction contract**: exact keys, direction rule, hashes, receipt
  logging, no token in logs.
- **Duplicates and idempotence**: repeated polls, restarts, a crash between
  persisting and sending (identical resend → 200, conflicting → 409), closed
  events, identity mismatch.
- **Promotion and fallback**: first model promoted, bad candidate rejected
  with the incumbent kept, better candidate promoted, blocked retrain, corrupt
  artifact → rollback, drift → automatic retrain.

CI (`.github/workflows/ci.yml`) runs `dvc pull` and data validation, then the
tests and the image build on every push. On `main` it publishes
`ghcr.io/ibrahimmm76/nvda-22i-1157:{sha-…, 1.0.<run>, latest}` using
`GITHUB_TOKEN`.

---

## 5. Hosting and availability (8+ days, reachable remotely)

The stack runs on an always-on **Azure VM** (Ubuntu 24.04, Standard_B2s). It is
created from [`deploy/cloud-init.yaml`](deploy/cloud-init.yaml), which installs
Docker, clones this repo and starts
`docker compose -f compose.yaml -f compose.cloud.yaml up --build -d`. The full
guide is in [deploy/AZURE.md](deploy/AZURE.md).

| Public endpoint | |
|---|---|
| `http://<VM-IP>:8000/health` · `/ready` · `/prediction/latest` · `/metrics` · `/agent/status` | Student API |
| `http://<VM-IP>:3000` | Grafana dashboard (anonymous read-only) |

`compose.cloud.yaml` keeps MLflow, Prometheus and Alertmanager on the VM's
loopback, because they have no authentication; they are reached through an SSH
tunnel. The agent only makes **outbound** calls to the instructor API. Restart
policies and Docker-at-boot keep it running across reboots, and state persists
in named volumes. Switching to replay is a `.env` change on the VM
(`deploy/AZURE.md` §3). The same image is also published at
`ghcr.io/ibrahimmm76/nvda-22i-1157`.

### Alternative host: Render.com (free, no card), with Grafana
`render.yaml` is a Render Blueprint (render.com → **New → Blueprint** → this repo). It
creates three free web services from `deploy/render/`:

| Service | Image | Role |
|---|---|---|
| `nvda-22i-1157` | `deploy/render/app.Dockerfile` | dashboard + API + agent; dataset materialised from the DVC store at build time (md5 verified) |
| `nvda-22i-1157-prometheus` | `deploy/render/prometheus.Dockerfile` | scrapes the app's public `/metrics` every 15 s (which also keeps the app awake); same alert rules |
| `nvda-22i-1157-grafana` | `deploy/render/grafana.Dockerfile` | provisioned datasource + NVDA dashboard, anonymous viewer, embeddable in the app page |

Limits: free services sleep after 15 min without inbound traffic (add a free uptime
monitor for the Prometheus and Grafana URLs) and have no persistent disk. A restart
re-bootstraps the model, and an identical payload resend returns the original receipt.
MLflow and Alertmanager are not part of this variant: Slack delivery is evidenced from
the compose stack in `evidence/slack/`. The Azure VM above runs the complete stack.

## 6. Limitations
A research signal, not investment advice or execution. Daily direction is
close to unpredictable: probabilities cluster near 0.5 because of strong
shrinkage, and skill against the base rate is about 1–2% Brier, which may
vanish under regime change. Forecasts depend on the timeliness and quality
of the feed; unsafe data produces abstentions, not guesses. The single-symbol,
single-process design means no horizontal scaling of the agent (only one
decision-maker per event is correct by design). No guarantee of returns.
