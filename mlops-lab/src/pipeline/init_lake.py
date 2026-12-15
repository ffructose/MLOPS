"""Step 0: create buckets, turn on versioning, register the SIFT baseline as model v0 in production."""
from datetime import datetime, timezone

from common import storage


def main():
    storage.wait_for_minio()
    s3 = storage.client()
    existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
    for bucket in storage.BUCKETS:
        if bucket not in existing:
            s3.create_bucket(Bucket=bucket)
        # versioning keeps every overwritten or deleted object recoverable
        s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
        print(f"bucket {bucket}: ok, versioning on")

    if not storage.exists("models", "matcher/v0/model.json"):
        storage.put_json("models", "matcher/v0/model.json", {"type": "sift", "ratio": 0.8})
        storage.put_json("models", "matcher/v0/lineage.json", {
            "from_run": None, "note": "OpenCV SIFT baseline",
            "promoted_at": datetime.now(timezone.utc).isoformat(),
        })
    if not storage.exists("models", "matcher/production.json"):
        storage.put_json("models", "matcher/production.json", {"version": "v0", "previous": None})
    print("production model:", storage.get_json("models", "matcher/production.json"))


if __name__ == "__main__":
    main()