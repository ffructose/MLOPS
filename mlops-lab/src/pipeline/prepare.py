"""Step 2 (Spark): build an immutable, versioned pairs dataset from raw/hpatches.

Output: datasets/pairs/<version>/pairs (Parquet) + datasets/pairs/<version>/manifest.json
Each HPatches sequence goes entirely into ONE split, so no scene leaks between train and test:
 train  ~60%   used for training
 test   ~20%   the fixed benchmark for the release gate
 stream ~20%   "production traffic", only ever seen through Kafka
"""
import argparse
from datetime import datetime, timezone

from pyspark.sql import functions as F

from common import storage
from common.sparkutil import lake, spark_session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="e.g. v1")
    args = ap.parse_args()

    if storage.list_keys("datasets", f"pairs/{args.version}/"):
        raise SystemExit(f"datasets/pairs/{args.version} already exists. Datasets are immutable: pick a new version.")

    # the list of sequences is small: build it on the driver, let Spark do the table work
    rows = []
    for key in storage.list_keys("raw", "hpatches/"):
        if not key.endswith("meta.json"):
            continue
        meta = storage.get_json("raw", key)
        seq = meta["seq"]
        for i, h in meta["H_1_to"].items():
            rows.append((f"{seq}_1_{i}", seq, seq[0], f"hpatches/{seq}/1.png", f"hpatches/{seq}/{i}.png", h))

    spark = spark_session("prepare")
    df = spark.createDataFrame(rows, "pair_id string, seq string, kind string, key_a string, key_b string, h array<double>")
    bucket = F.pmod(F.xxhash64("seq"), F.lit(10))            # deterministic split by sequence
    df = (df.withColumn("split", F.when(bucket < 6, "train").when(bucket < 8, "test").otherwise("stream"))
        .withColumn("slice", F.lit("clean")))

    out = lake("datasets", f"pairs/{args.version}/pairs")
    df.write.mode("errorifexists").parquet(out)

    counts = {f"{r['split']}/{r['kind']}/{r['slice']}": r["count"]
              for r in spark.read.parquet(out).groupBy("split", "kind", "slice").count().collect()}
    manifest = {
        "version": args.version, "parent": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "raw/hpatches", "n_pairs": sum(counts.values()), "counts": dict(sorted(counts.items())),
    }
    storage.put_json("datasets", f"pairs/{args.version}/manifest.json", manifest)
    print(manifest)
    spark.stop()


if __name__ == "__main__":
    main()