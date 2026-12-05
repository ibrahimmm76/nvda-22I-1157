#!/usr/bin/env sh
# Save REDACTED Alertmanager -> Slack delivery evidence into evidence/slack/.
# The webhook URL is never written: any hooks.slack.com URL is masked.
# Usage: sh scripts/collect_alert_evidence.sh [project-name]
set -eu
P=${1:-nvda-22i-1157}
OUT=evidence/slack
mkdir -p "$OUT"
TS=$(date -u +%Y%m%dT%H%M%SZ)
REDACT='s#https://hooks\.slack\.com/[A-Za-z0-9/_-]*#https://hooks.slack.com/services/***REDACTED***#g'
docker compose -p "$P" logs --no-color alertmanager 2>&1 \
  | grep -Ei 'notify|slack|flush|alert' | sed -E "$REDACT" > "$OUT/alertmanager_delivery_$TS.log" || true
curl -s http://localhost:9093/api/v2/alerts | sed -E "$REDACT" > "$OUT/alertmanager_alerts_$TS.json" || true
curl -s 'http://localhost:9090/api/v1/alerts' | sed -E "$REDACT" > "$OUT/prometheus_alerts_$TS.json" || true
if grep -rq 'hooks.slack.com/services/T' "$OUT"; then echo "SECRET FOUND - aborting" >&2; exit 1; fi
echo "saved to $OUT (*_$TS.*):"; grep -ci 'notify success' "$OUT/alertmanager_delivery_$TS.log" | sed 's/^/  successful Slack notifications: /'
