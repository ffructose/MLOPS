"""The production service: a Kafka consumer group that matches pairs with the current production model.

reads   pairs.requested
writes  matches.results  (every pair)
 pairs.hard       (pairs that look like failures: candidates for labelling and retraining)
exposes Prometheus metrics on :8000/metrics
Every 30 s it re-reads models/matcher/production.json, so a promotion goes live without a redeploy.
"""
import json
import os
import time

from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import NoBrokersAvailable
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from common import storage
from common.features import Matcher

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
HARD_INLIER_RATIO = float(os.environ.get("HARD_INLIER_RATIO", "0.3"))
HARD_MIN_INLIERS = int(os.environ.get("HARD_MIN_INLIERS", "25"))
RELOAD_SECONDS = 30

PAIRS = Counter("matcher_pairs_total", "Pairs processed", ["model_version", "camera", "status"])
INLIER_RATIO = Histogram("matcher_inlier_ratio", "RANSAC inliers / tentative matches", ["model_version", "camera"],
    buckets=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
INLIERS = Histogram("matcher_inliers", "RANSAC inlier count", ["model_version", "camera"],
    buckets=[5, 10, 25, 50, 100, 200, 400, 800])
LATENCY = Histogram("matcher_latency_seconds", "Time per pair", ["stage", "camera", "model_version"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10])
MODEL_INFO = Gauge("matcher_model_info", "Model version currently served (value is always 1)", ["model_version"])


class ModelHolder:
    """Keeps the production model in memory and swaps it when production.json changes."""

    def __init__(self):
        self.version, self.matcher, self.checked_at = None, None, 0.0

    def refresh(self):
        if time.time() - self.checked_at < RELOAD_SECONDS and self.matcher is not None:
            return
        self.checked_at = time.time()
        version = storage.get_json("models", "matcher/production.json")["version"]
        if version != self.version:
            self.matcher = Matcher.load(f"models/matcher/{version}")
            MODEL_INFO.clear()
            MODEL_INFO.labels(version).set(1)
            print(f"serving model {version} (was {self.version})", flush=True)
            self.version = version


def handle(msg, holder, producer):
    t0 = time.perf_counter()
    img_a = storage.get_image("raw", msg["key_a"])
    img_b = storage.get_image("raw", msg["key_b"])
    t1 = time.perf_counter()
    res = holder.matcher.match_pair(img_a, img_b)

    ok = res["H"] is not None and res["inlier_ratio"] >= HARD_INLIER_RATIO and res["n_inliers"] >= HARD_MIN_INLIERS
    status = "ok" if ok else "hard"
    labels = dict(model_version=holder.version, camera=msg["camera"])
    PAIRS.labels(status=status, **labels).inc()
    INLIER_RATIO.labels(**labels).observe(res["inlier_ratio"])
    INLIERS.labels(**labels).observe(res["n_inliers"])
    LATENCY.labels(stage="load", **labels).observe(t1 - t0)
    LATENCY.labels(stage="describe", **labels).observe(res["describe_s"])
    LATENCY.labels(stage="match_ransac", **labels).observe(res["match_s"])
    LATENCY.labels(stage="total", **labels).observe(time.perf_counter() - t0)

    result = {**msg, "model_version": holder.version, "status": status, "n_matches": res["n_matches"],
              "n_inliers": res["n_inliers"], "inlier_ratio": round(res["inlier_ratio"], 4),
              "H": res["H"].flatten().tolist() if res["H"] is not None else None,
              "processed_at": time.time()}
    producer.send("matches.results", key=msg["pair_id"], value=result)
    if status == "hard":
        producer.send("pairs.hard", key=msg["pair_id"], value=result)
    return result


def connect():
    for _ in range(30):
        try:
            consumer = KafkaConsumer(
                "pairs.requested", bootstrap_servers=BOOTSTRAP, group_id="matcher",
                auto_offset_reset="earliest", enable_auto_commit=True,
                max_poll_records=5, max_poll_interval_ms=600_000,
                value_deserializer=lambda b: json.loads(b.decode()))
            producer = KafkaProducer(bootstrap_servers=BOOTSTRAP, key_serializer=str.encode,
                                     value_serializer=lambda v: json.dumps(v).encode())
            return consumer, producer
        except NoBrokersAvailable:
            print("waiting for Kafka ...", flush=True)
            time.sleep(2)
    raise SystemExit("Kafka not reachable")


def main():
    start_http_server(8000)
    holder = ModelHolder()
    holder.refresh()
    consumer, producer = connect()
    print(f"matcher up: hard if inlier_ratio < {HARD_INLIER_RATIO} or inliers < {HARD_MIN_INLIERS}", flush=True)
    for record in consumer:
        holder.refresh()
        try:
            r = handle(record.value, holder, producer)
            print(f"{r['pair_id']} {r['camera']} {r['status']:4s} inliers={r['n_inliers']} "
                  f"ratio={r['inlier_ratio']:.2f} model={r['model_version']}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad message must not stop the service
            PAIRS.labels(model_version=holder.version, camera=record.value.get("camera", "?"), status="error").inc()
            print(f"error on {record.value}: {exc}", flush=True)


if __name__ == "__main__":
    main()