# MLOps Project — Robust Image Matching

An end-to-end MLOps pipeline for image matching on HPatches, including versioned datasets, model training, automated release gates, production monitoring, drift detection and retraining.

## 1. Prerequisites and setup

Run all commands in **PowerShell** from the `mlops-lab` directory. Docker Desktop must be running.

- Obtain the HPatches sequences release and extract it to `data/hpatches-sequences-release/`. The dataset is not included in the repository.
- If necessary, create a local environment file from the example. Do not commit `.env`.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Use a separate Compose project for reproducibility. Stop the original instance first to avoid port conflicts.

```powershell
docker compose -p mlops-project stop
$env:COMPOSE_PROJECT_NAME = "mlops-fresh"
function job { docker compose run --rm app python -m @args }
docker volume ls --filter name=mlops-fresh
```

**Expected:** No existing volumes for a genuinely fresh run. If volumes already exist, use a new project name instead. Do not delete the original project volumes.

Keep the same PowerShell session for the run IDs. In every additional terminal, set the same Compose project name and define the `job` function.

Build the application image if it has not already been built from the final source code:

```powershell
docker compose build
```

## 2. Start the infrastructure

```powershell
docker compose up -d minio kafka kafka-init kafka-exporter prometheus grafana
job pipeline.init_lake
```

**Purpose:** Start the storage, messaging and monitoring services; initialize the versioned buckets and baseline model.

**Expected:** Kafka healthy; four versioned buckets (`raw`, `datasets`, `runs`, `models`); production model `v0`. The one-shot `kafka-init` container exits normally.

### Local interfaces

| Interface | URL | When to open |
|---|---|---|
| MinIO Console | http://localhost:9011 | Optional: inspect dataset manifests, runs, evaluations and model lineage. |
| Grafana | http://localhost:3000 | Required for the monitoring demonstration in Sections 6–7 and 11. |
| Prometheus | http://localhost:9090/targets | Check that the Kafka and matcher targets are UP after starting the matcher. |

Use the local credentials configured for your environment. The default Grafana login is `admin / admin` unless changed.

## 3. Ingest and prepare dataset v1

```powershell
job pipeline.ingest
job pipeline.prepare --version v1
docker compose run --rm app python -c "from common import storage; print(storage.get_json('datasets', 'pairs/v1/manifest.json'))"
```

**Purpose:** Load HPatches into MinIO and prepare group-disjoint train, test and stream splits using Spark.

**Expected:** 116 sequences ingested; v1 contains 580 pairs (335 train, 135 test, 110 stream). The manifest is stored in the `datasets` bucket. Dataset versions are immutable, so do not recreate an existing version.

## 4. Evaluate the baseline and train two models

The release metric is **accuracy @3px (acc@3px)**: the fraction of pairs with mean homography corner error of at most 3 pixels.

### Baseline — SIFT (v0)

```powershell
job pipeline.evaluate --model models/matcher/v0 --dataset v1 --partitions 2
```

**Expected:** Overall acc@3px = 87.4%.

### Experiment A — PatchNet

```powershell
job pipeline.train --dataset v1 --architecture patchnet --hard-loss-weight 0 --epochs 3 --batch 64 --max-steps 100 --max-clean-pairs 160 --threads 2
$RUN_A = Read-Host "Enter Experiment A run ID (without runs/)"
job pipeline.evaluate --model "runs/$RUN_A" --dataset v1 --partitions 2
```

**Purpose:** Train the original CNN descriptor as a control experiment.

**Expected:** Training loss decreases; the model and metrics are saved under a new run ID. Observed acc@3px = 85.2%.

### Experiment B — ResidualPatchNet hybrid

```powershell
job pipeline.train --dataset v1 --architecture residual --hard-loss-weight 0.5 --robust-augment --hybrid --epochs 3 --batch 64 --max-steps 100 --max-clean-pairs 160 --threads 2
$RUN_B = Read-Host "Enter Experiment B run ID (without runs/)"
job pipeline.evaluate --model "runs/$RUN_B" --dataset v1 --partitions 2
```

**Purpose:** Test a residual CNN, hard-negative loss, robust augmentation and hybrid CNN/SIFT matching.

**Expected:** A second tracked run with different settings. Observed acc@3px = 87.4%.

Use the IDs printed by the training jobs, not IDs from a previous installation.

## 5. Test the release gate

```powershell
job pipeline.promote --candidate "runs/$RUN_A" --dataset v1
job pipeline.promote --candidate "runs/$RUN_B" --dataset v1
```

**Purpose:** Promote only if overall acc@3px improves by at least 0.01 and no test slice regresses.

**Expected:** Both gates FAIL because neither candidate beats SIFT by the required margin. This is correct: production remains `v0`, and the decisions are recorded.

## 6. Start the matcher and monitor normal traffic

```powershell
docker compose up -d matcher
docker compose logs --tail 20 matcher
```

**Expected:** The matcher starts serving model `v0`.

**Open Grafana:** http://localhost:3000

- Dashboard: **MLOps lab → Robust image matching - production monitoring**.
- Time range: **Last 30 minutes**; refresh: **5 seconds**.
- Open Prometheus targets at http://localhost:9090/targets and confirm Kafka and matcher are UP.

Start the screen recording here if a recording is required. Keep Grafana visible alongside the terminal; do not show `.env`.

```powershell
job online.producer --dataset v1 --camera day --rate 1 --rounds 2
```

**Purpose:** Establish normal day-camera production behaviour.

**Expected:** Grafana shows model v0, throughput, latency, median inlier ratio and hard-pair share. The day-camera median inlier ratio was approximately 85%.

## 7. Inject night-camera drift

Run the following producers concurrently.

**Terminal 1 — Normal day traffic**

```powershell
job online.producer --dataset v1 --camera day --rate 1 --rounds 5
```

**Terminal 2 — Night traffic** (open in the same `mlops-lab` directory)

```powershell
$env:COMPOSE_PROJECT_NAME = "mlops-fresh"
function job { docker compose run --rm app python -m @args }
job online.producer --dataset v1 --camera night --rate 1 --rounds 2
```

If you selected a different fresh project name in Section 1, use that same name here.

**Purpose:** Simulate low-light, noisy and blurred camera images.

**Watch Grafana:** The night-camera inlier ratio drops and the share of hard pairs rises. Kafka consumer lag may increase temporarily.

Wait until both producers finish and the consumer lag returns to zero.

## 8. Mine hard cases and create dataset v2

```powershell
job pipeline.mine_hard --base v1 --version v2
docker compose run --rm app python -c "from common import storage; print(storage.get_json('datasets', 'pairs/v2/manifest.json'))"
```

**Purpose:** Use Spark to mine hard cases from Kafka, build a versioned dataset and add a night test slice.

**Expected:** v2 has parent v1, 166 mined hard pairs and 881 total pairs. Its test split contains 135 clean and 135 night pairs. The counts may vary with production traffic.

**Optional:** Open MinIO and inspect `datasets/pairs/v2/manifest.json`.

## 9. Evaluate drift and retrain — Experiment C

```powershell
job pipeline.evaluate --model models/matcher/v0 --dataset v2 --partitions 2
job pipeline.train --dataset v2 --architecture residual --hard-loss-weight 0.5 --robust-augment --hybrid --hard-weight 8 --epochs 3 --batch 64 --max-steps 100 --max-clean-pairs 160 --max-hard-pairs 100 --threads 2
$RUN_C = Read-Host "Enter Experiment C run ID (without runs/)"
job pipeline.evaluate --model "runs/$RUN_C" --dataset v2 --partitions 2
job pipeline.promote --candidate "runs/$RUN_C" --dataset v2
```

**Purpose:** Measure drift on the new test set, train with mined examples and validate the retrained model.

**Expected:** SIFT drops to 45.9% overall acc@3px and 4.4% on night images. Experiment C matches these release metrics, so its gate FAILS and v0 remains in production.

## 10. Create and evaluate the low-light candidate — Experiment D

Experiment D reuses Experiment C's CNN weights and enables the low-light preprocessing and geometric selection path implemented in `src/common/features.py`. No additional training is needed.

```powershell
$RUN_D = "${RUN_C}-lowlight"
docker compose run --rm app python -c "from common import storage; src='$RUN_C'; dst='$RUN_D'; spec=storage.get_json('runs',src+'/model.json'); spec['lowlight_preprocess']=True; storage.put_json('runs',dst+'/model.json',spec); storage.put_bytes('runs',dst+'/weights.pt',storage.get_bytes('runs',src+'/weights.pt')); cfg=storage.get_json('runs',src+'/config.json'); cfg.update({'derived_from':src,'lowlight_preprocess':True,'training_reused':True}); storage.put_json('runs',dst+'/config.json',cfg); metrics=storage.get_json('runs',src+'/metrics.json'); metrics['training_reused']=True; storage.put_json('runs',dst+'/metrics.json',metrics); print('Created candidate:',dst)"
job pipeline.evaluate --model "runs/$RUN_D" --dataset v2 --partitions 2
job pipeline.promote --candidate "runs/$RUN_D" --dataset v2
```

**Purpose:** Improve keypoint matching on low-light images using denoising and contrast enhancement, while preserving the original matching path for clean images.

**Observed release results** (reproduced in both local runs):

| Accuracy @3px | SIFT v0 | Experiment D |
|---|---:|---:|
| Overall | 45.9% | 50.7% |
| Night | 4.4% | 14.1% |
| Clean | 87.4% | 87.4% |

**Expected:** Gate PASS; production changes from v0 to v1. If results differ, inspect the gate decision rather than overriding it.

## 11. Demonstrate automatic production reload

Do not restart the matcher after promotion.

```powershell
job online.producer --dataset v2 --camera night --rate 1 --rounds 3
docker compose logs --tail 50 matcher
```

**Purpose:** Verify that the running service automatically loads the promoted model.

**Watch Grafana:** Look for v1 production traffic, changes in the inlier ratio and hard-pair share, and the latency/throughput trade-off. The matcher logs should show requests served with `model=v1`.

Wait until consumer lag reaches zero. Capture the dashboard and gate decision if recording the demonstration.

## 12. Run the final checker

```powershell
job pipeline.check 2>&1 | Tee-Object -FilePath checker_output_fresh.txt
$LASTEXITCODE
```

**Purpose:** Verify dataset integrity, training runs, evaluations, gate decisions, model lineage, Kafka results and monitoring health.

**Expected:** `18 PASS, 0 FAIL` and exit code 0. PowerShell may display a `NativeCommandError` for Docker progress messages written to stderr; check the actual checker summary and exit code.

The entire workflow was reproduced in a separate Compose project with empty MinIO and Ivy-cache volumes on the same laptop. The primary metrics and successful promotion matched the original run; secondary metrics may differ slightly.

## 13. Stop the project safely

```powershell
docker compose stop
```

This stops containers without deleting the dataset, runs or models. Do not use `docker compose down -v` unless you deliberately want to remove the selected instance's volumes.
