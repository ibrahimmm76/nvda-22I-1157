# Prometheus for Render: scrapes the public app URL (APP_HOST) over HTTPS, same alert rules.
FROM prom/prometheus:v2.55.1
COPY deploy/render/prometheus.yml.tmpl /etc/prometheus/prometheus.yml.tmpl
COPY monitoring/prometheus/alerts.yml /etc/prometheus/alerts.yml
ENTRYPOINT ["/bin/sh", "-c", "sed \"s#__APP_HOST__#${APP_HOST}#\" /etc/prometheus/prometheus.yml.tmpl > /tmp/prometheus.yml && exec /bin/prometheus --config.file=/tmp/prometheus.yml --storage.tsdb.path=/tmp/prometheus --storage.tsdb.retention.time=15d --web.listen-address=:${PORT:-9090}"]
