"""Thin helpers around MinIO (S3 API). Every step of the lab reads and writes through here."""
import io
import json
import os
import time
from functools import lru_cache

import boto3
import cv2
import numpy as np
import pandas as pd
from botocore.config import Config

BUCKETS = ["raw", "datasets", "runs", "models"]


@lru_cache(maxsize=1)
def client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT", "http://minio:9000"),
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY", "minioadmin"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY", "minioadmin"),
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}),
    )


def split_uri(uri):
    """'models/matcher/v1' -> ('models', 'matcher/v1'). The first path segment is the bucket."""
    bucket, _, prefix = uri.strip("/").partition("/")
    return bucket, prefix


def wait_for_minio(timeout=60):
    start = time.time()
    while True:
        try:
            client().list_buckets()
            return
        except Exception as exc:  # noqa: BLE001
            if time.time() - start > timeout:
                raise RuntimeError("MinIO not reachable") from exc
            print("waiting for MinIO ...")
            time.sleep(2)


def put_bytes(bucket, key, data):
    client().put_object(Bucket=bucket, Key=key, Body=data)


def get_bytes(bucket, key):
    return client().get_object(Bucket=bucket, Key=key)["Body"].read()


def exists(bucket, key):
    try:
        client().head_object(Bucket=bucket, Key=key)
        return True
    except client().exceptions.ClientError:
        return False


def list_keys(bucket, prefix):
    keys = []
    for page in client().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [obj["Key"] for obj in page.get("Contents", [])]
    return keys


def put_json(bucket, key, obj):
    put_bytes(bucket, key, json.dumps(obj, indent=2).encode())


def get_json(bucket, key):
    return json.loads(get_bytes(bucket, key))


def put_image(bucket, key, img):
    ok, buf = cv2.imencode(".png", img)
    assert ok, "PNG encoding failed"
    put_bytes(bucket, key, buf.tobytes())


def get_image(bucket, key):
    """Returns a grayscale uint8 image."""
    data = np.frombuffer(get_bytes(bucket, key), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def read_table(bucket, prefix):
    """Reads a Parquet folder written by Spark into one pandas DataFrame."""
    keys = list_keys(bucket, prefix.rstrip("/") + "/")
    if not any(k.endswith("/_SUCCESS") for k in keys):
        raise FileNotFoundError(f"{bucket}/{prefix}: no _SUCCESS marker, the Spark write is missing or unfinished")
    parts = [k for k in keys if k.endswith(".parquet") and "/_temporary/" not in k]
    return pd.concat([pd.read_parquet(io.BytesIO(get_bytes(bucket, k))) for k in parts], ignore_index=True)


def copy_prefix(src_bucket, src_prefix, dst_bucket, dst_prefix):
    for key in list_keys(src_bucket, src_prefix):
        rel = key[len(src_prefix):].lstrip("/")
        client().copy_object(
            Bucket=dst_bucket,
            Key=f"{dst_prefix.rstrip('/')}/{rel}",
            CopySource={"Bucket": src_bucket, "Key": key},
        )