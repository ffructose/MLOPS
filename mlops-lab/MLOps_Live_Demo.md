# MLOps live demo — 10 minutes

## Before the demo

Use the prepared `mlops-fresh` instance. Do not retrain models or recreate datasets during the demo.

Open PowerShell in `mlops-lab`:

```powershell
$env:COMPOSE_PROJECT_NAME = "mlops-fresh"
function job { docker compose run --rm app python -m @args }
```

The current production model is already v1. To demonstrate promotion from v0, first verify the supported rollback command:

```powershell
job pipeline.promote --help
```

**Confirm the rollback procedure before the demo.** Do not manually edit the production pointer or delete volumes. The promotion step below assumes production has been safely returned to v0.

## 0–1 min — Start Docker

```powershell
docker compose up -d minio kafka kafka-init kafka-exporter prometheus grafana matcher
```

**Say:** Docker starts the storage, messaging, inference and monitoring services.

## 1–2 min — Open Grafana

- URL: http://localhost:3000
- Username: `admin`
- Password: `admin` (unless changed)
- Dashboard: **MLOps lab → Robust image matching - production monitoring**
- Time range: **Last 30 minutes**
- Refresh: **5 seconds**

Optional: http://localhost:9090/targets — show that Kafka and matcher are UP.

## 2–4 min — Normal traffic

```powershell
job online.producer --dataset v1 --camera day --rate 1 --rounds 1
```

**Show:** normal inlier ratio (around 85%), low hard-pair share, throughput and latency.

**Say:** the production matcher is processing image pairs from the day camera.

## 4–6 min — Inject night-camera drift

```powershell
job online.producer --dataset v1 --camera night --rate 1 --rounds 1
```

**Show:** night-camera inlier ratio drops and hard-pair share increases.

**Say:** the simulated low-light camera creates a distribution shift; hard pairs were mined into dataset v2.

## 6–9 min — Promote the improved model

Use the candidate already evaluated in the fresh instance, assuming v0 is currently in production.

```powershell
job pipeline.promote --candidate "runs/20261216-140440-v2-lowlight" --dataset v2
job online.producer --dataset v2 --camera night --rate 1 --rounds 1
docker compose logs --tail 20 matcher
```

**Show:** gate PASS, automatic model reload without restart, new model-version series in Grafana and the latency/quality trade-off. Do not claim a change until the dashboard or logs confirm it.

## 9–10 min — Checker and conclusions

```powershell
job pipeline.check
```

Expected final result: **18 PASS, 0 FAIL**.

- Retraining alone did not improve homography accuracy.
- Low-light preprocessing improved overall acc@3px from **45.9% to 50.7%**.
- Night accuracy improved from **4.4% to 14.1%**; clean accuracy stayed at **87.4%**.
- The improved model is more robust but slower.
- The workflow was reproduced in a separate Compose project with empty volumes.

Submit `checker_output_fresh.txt` as the fresh-run checker evidence. A terminal screenshot is optional.
