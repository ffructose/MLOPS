"""Simulated camera: streams image pairs from the 'stream' split into Kafka topic pairs.requested.

--camera day    sends the images as they are
--camera night  writes a corrupted copy of image B to raw/stream/night/ first (the new, worse camera)
Messages carry MinIO keys, never image bytes, and no ground truth: production has no labels.
"""
import argparse
import json
import os
import time
import uuid
import zlib

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

from common import storage
from common.geometry import corrupt_night

TOPIC = "pairs.requested"


def connect():
    for _ in range(30):
        try:
            return KafkaProducer(bootstrap_servers=os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"),
                                 key_serializer=str.encode,
                                 value_serializer=lambda v: json.dumps(v).encode())
        except NoBrokersAvailable:
            print("waiting for Kafka ...")
            time.sleep(2)
    raise SystemExit("Kafka not reachable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="v1")
    ap.add_argument("--camera", choices=["day", "night"], default="day")
    ap.add_argument("--rate", type=float, default=2.0, help="pairs per second")
    ap.add_argument("--rounds", type=int, default=1, help="how many times to replay the stream split")
    args = ap.parse_args()

    pairs = storage.read_table("datasets", f"pairs/{args.dataset}/pairs")
    pairs = pairs[pairs["split"] == "stream"]
    producer = connect()
    camera = f"cam-{args.camera}"
    sent = 0
    for rnd in range(args.rounds):
        for row in pairs.sample(frac=1.0, random_state=rnd).itertuples():
            pair_id = uuid.uuid4().hex[:12]
            key_b = row.key_b
            if args.camera == "night":
                img_b = corrupt_night(storage.get_image("raw", row.key_b), seed=zlib.crc32(pair_id.encode()))
                key_b = f"stream/night/{pair_id}_b.png"
                storage.put_image("raw", key_b, img_b)
            producer.send(TOPIC, key=pair_id, value={
                "pair_id": pair_id, "source_pair_id": row.pair_id, "camera": camera,
                "key_a": row.key_a, "key_b": key_b, "sent_at": time.time(),
            })
            sent += 1
            if sent % 20 == 0:
                print(f"sent {sent} pairs from {camera}")
            time.sleep(1.0 / args.rate)
    producer.flush()
    print(f"done: {sent} pairs from {camera}")


if __name__ == "__main__":
    main()