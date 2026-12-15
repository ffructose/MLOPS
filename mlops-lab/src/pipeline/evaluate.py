"""Step 4 (Spark): run a model package on the test split of a dataset and compute the release metric.

 --model runs/<run_id>  or  models/matcher/v0
Output: <model>/eval/<dataset>.json         summary used by the release gate
 <model>/eval/<dataset>_pairs/       per-pair results (Parquet) for error analysis
"""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from common import storage
from common.sparkutil import lake, spark_session

THRESHOLDS = (1, 3, 5)
RESULT_SCHEMA = ("pair_id string, kind string, slice string, n_kps int, n_matches int, n_inliers int, "
                 "inlier_ratio double, corner_err double")


def evaluate_partition(model_uri):
    """Returns the function Spark runs on each partition. The model is loaded once per partition."""

    def run(batches):
        import torch
        torch.set_num_threads(1)
        from common.features import Matcher
        from common.geometry import corner_error

        matcher = Matcher.load(model_uri)
        for pdf in batches:
            out = []
            for row in pdf.itertuples():
                img_a = storage.get_image("raw", row.key_a)
                img_b = storage.get_image("raw", row.key_b)
                res = matcher.match_pair(img_a, img_b)
                err = corner_error(res["H"], np.array(row.h, dtype=np.float64).reshape(3, 3), img_a.shape)
                out.append({"pair_id": row.pair_id, "kind": row.kind, "slice": row.slice,
                            "n_kps": res["n_kps"], "n_matches": res["n_matches"], "n_inliers": res["n_inliers"],
                            "inlier_ratio": res["inlier_ratio"], "corner_err": min(err, 1e6)})
            yield pd.DataFrame(out)

    return run


def summarise(df):
    aggs = [F.count("*").alias("n_pairs"),
            F.round(F.avg("n_inliers"), 1).alias("mean_inliers"),
            F.round(F.avg("inlier_ratio"), 3).alias("mean_inlier_ratio")]
    aggs += [F.round(F.avg((F.col("corner_err") <= t).cast("double")), 3).alias(f"acc@{t}px") for t in THRESHOLDS]
    overall = df.agg(*aggs).collect()[0].asDict()
    slices = {r["slice"]: {k: v for k, v in r.asDict().items() if k != "slice"}
              for r in df.groupBy("slice").agg(*aggs).collect()}
    kinds = {r["kind"]: {k: v for k, v in r.asDict().items() if k != "kind"}
             for r in df.groupBy("kind").agg(*aggs).collect()}
    return overall, slices, kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="runs/<run_id> or models/matcher/vN")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--partitions", type=int, default=8)
    args = ap.parse_args()

    bucket, prefix = storage.split_uri(args.model)
    spark = spark_session("evaluate")
    pairs = spark.read.parquet(lake("datasets", f"pairs/{args.dataset}/pairs")).filter(F.col("split") == args.split)
    results = pairs.repartition(args.partitions).mapInPandas(evaluate_partition(args.model), RESULT_SCHEMA).cache()

    results.write.mode("overwrite").parquet(lake(bucket, f"{prefix}/eval/{args.dataset}_pairs"))
    overall, slices, kinds = summarise(results)
    summary = {"model": args.model, "dataset": args.dataset, "split": args.split,
               "evaluated_at": datetime.now(timezone.utc).isoformat(),
               "overall": overall, "by_slice": slices, "by_kind": kinds}
    storage.put_json(bucket, f"{prefix}/eval/{args.dataset}.json", summary)

    print(f"\n{args.model} on {args.dataset}/{args.split}")
    print(pd.DataFrame({"overall": overall, **{f"slice={k}": v for k, v in slices.items()},
                        **{f"kind={k}": v for k, v in kinds.items()}}).to_string())
    spark.stop()


if __name__ == "__main__":
    main()