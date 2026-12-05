#!/usr/bin/env sh
# Push one test alert through the running Alertmanager (same route/receiver as real alerts).
# Usage: sh scripts/slack_test.sh [project-name]
set -eu
P=${1:-nvda-22i-1157}
docker compose -p "$P" exec -T alertmanager amtool alert add NvdaAlertPathTest \
  severity=info roll_no=22I-1157 \
  --annotation=summary="Alertmanager -> Slack delivery test (roll 22I-1157)" \
  --annotation=description="Manual end-to-end check of the alert route; real rules live in monitoring/prometheus/alerts.yml" \
  --alertmanager.url=http://localhost:9093
echo "test alert submitted; Alertmanager groups for ~10s before sending to Slack"
