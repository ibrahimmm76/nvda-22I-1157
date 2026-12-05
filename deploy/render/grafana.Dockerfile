# Grafana for Render: provisioned Prometheus datasource (PROMETHEUS_URL) + the NVDA dashboard,
# anonymous read-only viewer, embeddable in the app's page (served over HTTPS).
FROM grafana/grafana:11.3.0
COPY deploy/render/grafana-datasource.yml /etc/grafana/provisioning/datasources/prometheus.yml
COPY monitoring/grafana/provisioning/dashboards/dashboards.yml /etc/grafana/provisioning/dashboards/dashboards.yml
COPY monitoring/grafana/dashboards/ /var/lib/grafana/dashboards/
ENV GF_AUTH_ANONYMOUS_ENABLED=true GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer GF_SECURITY_ALLOW_EMBEDDING=true \
    GF_USERS_ALLOW_SIGN_UP=false GF_SECURITY_COOKIE_SAMESITE=none GF_SECURITY_COOKIE_SECURE=true \
    GF_SERVER_HTTP_PORT=3000
