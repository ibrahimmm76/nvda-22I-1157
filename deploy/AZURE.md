# Hosting on Azure (always-on, reachable from anywhere)

The service polls the instructor API **outbound**, so nothing has to accept connections
for the replay itself. A public server is used so the stack keeps running for the whole replay and review
period (8+ days) without a laptop, and so the reviewer can inspect it remotely.

## 1. Create the VM (Azure portal → Virtual machines → Create)
| Setting | Value |
|---|---|
| Image | Ubuntu Server 24.04 LTS (x64) |
| Size | **Standard_B2s** (2 vCPU, 4 GiB) recommended; B1ms (2 GiB) is the minimum. The stack measured about 0.72 GiB steady-state, plus build/OS headroom |
| Authentication | SSH public key, username `azureuser` (download the .pem) |
| Inbound ports | SSH (22), plus after creation: **8000** and **3000** (Networking → Add inbound rule) |
| Disk | 30 GiB Standard SSD (default) |
| Advanced → Custom data | contents of `deploy/cloud-init.yaml` with the `<...>` values filled |

The VM installs Docker, clones this repo, writes `.env` and starts
`docker compose -f compose.yaml -f compose.cloud.yaml up --build -d`. The first boot
takes about 10 minutes. Containers use `restart: unless-stopped` and Docker starts at boot,
so the stack survives VM reboots. State lives in named volumes.

## 2. What is public
| URL | Purpose |
|---|---|
| `http://<VM-IP>:8000/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status` | student API (read-only) |
| `http://<VM-IP>:3000` | Grafana operations dashboard (anonymous Viewer; admin login protected) |

MLflow, Prometheus and Alertmanager have no authentication, so they bind to the VM's
loopback only. To view them:
```bash
ssh -i key.pem -L 5050:localhost:5050 -L 9090:localhost:9090 -L 9093:localhost:9093 azureuser@<VM-IP>
# then open http://localhost:5050 (MLflow), :9090 (Prometheus), :9093 (Alertmanager)
```

## 3. Switching to replay (when the instructor sends URL/token/session)
```bash
ssh -i key.pem azureuser@<VM-IP>
cd /opt/nvda-22I-1157
sudo nano .env        # DATA_MODE=replay, MARKET_API_URL=..., MARKET_API_TOKEN=..., SESSION_ID=...
sudo docker compose -f compose.yaml -f compose.cloud.yaml up -d
sudo docker compose logs -f app
```
This changes configuration only, not source code, as the spec requires.

## 4. Checks and evidence
```bash
curl http://<VM-IP>:8000/ready
sudo docker compose -f compose.yaml -f compose.cloud.yaml ps
sudo sh scripts/slack_test.sh && sudo sh scripts/collect_alert_evidence.sh
sudo make export-evidence     # copy runtime evidence out of the volumes
```
Cost: B2s is about $1 per day, so 8–10 days use roughly $10 of the $100 student credit.
**Stop or delete the VM after grading.**
