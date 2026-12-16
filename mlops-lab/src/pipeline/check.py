"""Project acceptance checks; exit nonzero if any check fails."""
import argparse
import json
import os
import time
from urllib.request import urlopen

from common import storage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-sequences", type=int, default=116)
    args = ap.parse_args()
    outcomes = []

    def check(name, fn):
        try:
            result = bool(fn())
            print(f"{'PASS' if result else 'FAIL'} {name}")
        except Exception as exc:
            result = False
            print(f"FAIL {name}: {exc}")
        outcomes.append(result)

    storage.wait_for_minio()
    s3 = storage.client()
    check("four versioned buckets", lambda: all(s3.get_bucket_versioning(Bucket=b).get("Status") == "Enabled" for b in ("raw", "datasets", "runs", "models")))
    raw = set(storage.list_keys("raw", "hpatches/"))
    metas = [k for k in raw if k.endswith("/meta.json")]
    def raw_complete():
        return len(metas) == args.raw_sequences and all(
            all(k.rsplit("/", 1)[0] + f"/{i}.png" in raw for i in range(1, 7))
            and len(storage.get_json("raw", k)["H_1_to"]) == 5 for k in metas)
    check("source images and labels complete", raw_complete)

    def dataset_ok(v):
        manifest = storage.get_json("datasets", f"pairs/{v}/manifest.json")
        pairs = storage.read_table("datasets", f"pairs/{v}/pairs")
        counts = {"/".join(key): int(n) for key, n in pairs.groupby(["split", "kind", "slice"]).size().items()}
        return (manifest["version"] == v and manifest["n_pairs"] == len(pairs)
                and manifest["counts"] == counts and pairs.pair_id.is_unique
                and set(pairs.split) == {"train", "test", "stream"}
                and pairs.groupby("seq").split.nunique().max() == 1)
    for v in ("v1", "v2"):
        check(f"{v} manifest and group-disjoint splits", lambda v=v: dataset_ok(v))
    def drift_ok():
        m = storage.get_json("datasets", "pairs/v2/manifest.json")
        return m["parent"] == "v1" and m["n_hard_mined"] > 0 and any(k.startswith("test/") and k.endswith("/night") and n > 0 for k, n in m["counts"].items())
    check("v2 lineage and drift slice", drift_ok)

    keys = storage.list_keys("runs", "")
    configs = [k for k in keys if k.endswith("/config.json")]
    def complete_run(k):
        prefix = k.rsplit("/", 1)[0]
        return all(storage.exists("runs", f"{prefix}/{item}") for item in ("model.json", "weights.pt", "metrics.json"))
    complete = [k for k in configs if complete_run(k)]
    def settings(k):
        c = storage.get_json("runs", k)
        return json.dumps({x: c.get(x) for x in ("architecture", "lr", "epochs", "hard_loss_weight", "robust_augment", "hybrid", "max_steps")}, sort_keys=True)
    check("two complete runs with different settings", lambda: len({settings(k) for k in complete if storage.get_json("runs", k).get("dataset") == "v1"}) >= 2)
    check("retraining on v2", lambda: any(storage.get_json("runs", k).get("dataset") == "v2" for k in complete))
    def runtime_ok():
        return bool(complete) and all(0 < storage.get_json("runs", k.rsplit("/", 1)[0] + "/metrics.json").get("total_seconds", 99999) < 1800 for k in complete)
    check("training under 30 minutes", runtime_ok)
    def eval_ok(bucket, prefix, v):
        e = storage.get_json(bucket, f"{prefix}/eval/{v}.json")
        return e["split"] == "test" and e["dataset"] == v and "acc@3px" in e["overall"] and bool(e["by_slice"]) and all("acc@3px" in x for x in e["by_slice"].values())
    for v in ("v1", "v2"):
        check(f"baseline evaluated on {v}", lambda v=v: eval_ok("models", "matcher/v0", v))
        def candidate_eval(v=v):
            for k in complete:
                prefix = k.rsplit("/", 1)[0]
                if storage.exists("runs", f"{prefix}/eval/{v}.json") and eval_ok("runs", prefix, v):
                    return True
            return False
        check(f"trained candidate evaluated on {v}", candidate_eval)

    decision_keys = storage.list_keys("models", "matcher/gate-decisions/")
    decisions = [storage.get_json("models", k) for k in decision_keys if k.endswith(".json")]
    check("recorded real gate PASS", lambda: any(d["decision"] == "PASS" and all(c["passed"] for c in d["checks"]) and d.get("reason") and storage.exists("models", f"matcher/{d['promoted_version']}/lineage.json") for d in decisions))
    check("recorded real gate FAIL", lambda: any(d["decision"] == "FAIL" and any(not c["passed"] for c in d["checks"]) and d.get("reason") for d in decisions))
    check("gate decision on v2", lambda: any(d["dataset"] == "v2" for d in decisions))
    def production_ok():
        p = storage.get_json("models", "matcher/production.json")
        prefix = f"matcher/{p['version']}"
        from common.features import Matcher
        Matcher.load("models/" + prefix)
        return storage.exists("models", prefix + "/lineage.json")
    check("loadable production model and lineage", production_ok)

    def result_messages():
        from kafka import KafkaConsumer
        consumer = KafkaConsumer("matches.results", bootstrap_servers=os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"), group_id=None, auto_offset_reset="earliest", enable_auto_commit=False, value_deserializer=lambda b: json.loads(b.decode()))
        cameras, versions = set(), set()
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                records = consumer.poll(timeout_ms=1000, max_records=1000)
                for batch in records.values():
                    for record in batch:
                        msg = record.value
                        if msg.get("status") in ("ok", "hard"):
                            cameras.add(msg.get("camera"))
                            versions.add(msg.get("model_version"))
                if {"cam-day", "cam-night"} <= cameras and len(versions) >= 2:
                    return True
            return False
        finally:
            consumer.close()
    check("Kafka results for both sources and >=2 served model versions", result_messages)
    def monitoring_ok():
        with urlopen("http://prometheus:9090/api/v1/targets", timeout=5) as r:
            targets = json.load(r)["data"]["activeTargets"]
        jobs = {t["labels"].get("job") for t in targets if t["health"] == "up"}
        with urlopen("http://grafana:3000/api/health", timeout=5) as r:
            healthy = json.load(r).get("database") == "ok"
        return {"matcher", "kafka"} <= jobs and healthy
    check("Prometheus targets and Grafana health", monitoring_ok)
    failed = outcomes.count(False)
    print(f"{outcomes.count(True)} PASS, {failed} FAIL")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
