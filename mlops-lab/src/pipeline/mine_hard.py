"""Step 6 (Spark + Kafka): turn the pairs.hard topic into a new dataset version.

new dataset = base dataset
            + hard pairs from production, labelled and added to the TRAIN split
            + a 'night' regression slice in the TEST split (test pairs re-shot with the night camera),
              so the release gate measures the new condition from now on

Labelling is simulated: a hard pair comes from a stream pair whose true homography we know,
and the night camera only changes pixel values, not geometry. In a real system this join
would be replaced by human annotation or an offline reconstruction.
"""
import argparse
import os
import zlib
from datetime import datetime, timezone

import pandas as pd
from pyspark.sql import functions as F

from common import storage
from common.sparkutil import lake, spark_session

HARD_SCHEMA = ("pair_id string, source_pair_id string, camera string, key_a string, key_b string, "
               "n_inliers int, inlier_ratio double, model_version string")
COLUMNS = ["pair_id", "seq", "kind", "key_a", "key_b", "h", "split", "slice"]


def night_test_slice(batches):
    """Re-shoot test pairs with the night camera (deterministic per pair)."""
    from common.geometry import corrupt_night
    for pdf in batches:
        rows = []
        for row in pdf.itertuples():
            pair_id = f"{row.pair_id}_night"
            key_b = f"derived/night/{pair_id}_b.png"
            img = corrupt_night(storage.get_image("raw", row.key_b), seed=zlib.crc32(pair_id.encode()))
            storage.put_image("raw", key_b, img)
            rows.append({"pair_id": pair_id, "seq": row.seq, "kind": row.kind, "key_a": row.key_a, "key_b": key_b,
                         "h": list(row.h), "split": "test", "slice": "night"})
        yield pd.DataFrame(rows, columns=COLUMNS)


def build_dataset(spark, hard, base_version, version):
    base = spark.read.parquet(lake("datasets", f"pairs/{base_version}/pairs")).select(*COLUMNS)
    # Reserve half the stream scenes for future traffic. Move mined scenes
    # out of stream completely, keeping train/test/stream group-disjoint.
    stream_scenes = sorted(r.seq for r in base.filter(F.col("split") == "stream").select("seq").distinct().collect())
    if len(stream_scenes) < 2:
        raise RuntimeError("Need at least two stream scenes")
    mineable = stream_scenes[::2]
    labels = (base.filter((F.col("split") == "stream") & F.col("seq").isin(mineable))
                  .select(F.col("pair_id").alias("source_pair_id"), "seq", "kind", "h"))
    hard_train = (hard.dropDuplicates(["pair_id"])
                      .join(labels, "source_pair_id")                         # simulated labelling
                      .select(F.concat(F.lit("hard_"), F.col("pair_id")).alias("pair_id"), "seq", "kind",
                              "key_a", "key_b", "h", F.lit("train").alias("split"),
                              F.when(F.col("camera") == "cam-night", "night").otherwise("hard_day").alias("slice")))
    night_test = (base.filter((F.col("split") == "test") & (F.col("slice") == "clean"))
                      .mapInPandas(night_test_slice, base.schema))

    out = lake("datasets", f"pairs/{version}/pairs")
    hard_train = hard_train.cache()
    n_hard = hard_train.count()
    if n_hard == 0:
        raise RuntimeError("No eligible hard cases. Send more night traffic before mining.")
    moved = hard_train.select("seq").distinct()
    retained = base.join(moved, "seq", "left_anti")
    # Keep original clean pairs from mined scenes, now assigned to train.
    moved_clean = base.join(moved, "seq", "inner").withColumn("split", F.lit("train")).select(*COLUMNS)
    retained.select(*COLUMNS).unionByName(moved_clean).unionByName(hard_train).unionByName(night_test).write.mode("errorifexists").parquet(out)

    written = spark.read.parquet(out)
    counts = {f"{r['split']}/{r['kind']}/{r['slice']}": r["count"]
              for r in written.groupBy("split", "kind", "slice").count().collect()}
    manifest = {
        "version": version, "parent": base_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "base + Kafka pairs.hard + night test slice",
        "n_hard_mined": n_hard, "n_pairs": sum(counts.values()), "counts": dict(sorted(counts.items())),
    }
    storage.put_json("datasets", f"pairs/{version}/manifest.json", manifest)
    print(manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dataset version to extend, e.g. v1")
    ap.add_argument("--version", required=True, help="new dataset version, e.g. v2")
    args = ap.parse_args()
    if storage.list_keys("datasets", f"pairs/{args.version}/"):
        raise SystemExit(f"datasets/pairs/{args.version} already exists. Datasets are immutable: pick a new version.")

    spark = spark_session("mine_hard", kafka=True)
    hard = (spark.read.format("kafka")
                 .option("kafka.bootstrap.servers", os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"))
                 .option("subscribe", "pairs.hard")
                 .option("startingOffsets", "earliest")
                 .option("endingOffsets", "latest")
                 .load()
                 .select(F.from_json(F.col("value").cast("string"), HARD_SCHEMA).alias("m"))
                 .select("m.*"))
    print(f"{hard.count()} messages in pairs.hard; by camera:")
    hard.groupBy("camera", "model_version").count().show()
    build_dataset(spark, hard, args.base, args.version)
    spark.stop()


if __name__ == "__main__":
    main()