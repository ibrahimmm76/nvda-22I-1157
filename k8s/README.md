# Kubernetes (Minikube): bonus

```bash
minikube start --cpus=2 --memory=4096
minikube addons enable metrics-server
docker build -f deploy/render/app.Dockerfile -t nvda-app:k8s .
minikube image load nvda-app:k8s
kubectl apply -f k8s/nvda.yaml
kubectl -n nvda rollout status deploy/nvda-app
kubectl -n nvda get pods,svc,hpa
curl "$(minikube service -n nvda nvda-app --url)/ready"
# scaling demonstration
kubectl -n nvda scale deploy/nvda-app --replicas=3
kubectl -n nvda get pods -o wide
```

- **Probes**: a startup probe (gives bootstrap training time), liveness on `/health`, and readiness
  on `/ready` (503 until a verified model is loaded, so traffic only reaches ready pods).
- **Scaling**: the HPA scales the read-only API/dashboard from 1 to 3 replicas on CPU (60%).
- **Replay mode runs with 1 replica**: the agent is the single decision-maker per event. Its
  submissions are idempotent (duplicates get 200 or 409), but one poller is the correct design.
- Status: manifests validated for structure; the cluster run is still to be recorded in `evidence/`.
