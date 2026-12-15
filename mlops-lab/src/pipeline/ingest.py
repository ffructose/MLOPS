"""Step 1: upload HPatches sequences to raw/hpatches/<seq>/ as resized PNGs plus meta.json with the homographies."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import storage
from common.geometry import rescale_homography, resize_max


def ingest_sequence(src_dir, seq):
    scales, shapes = {}, {}
    for i in range(1, 7):
        img = cv2.imread(os.path.join(src_dir, seq, f"{i}.ppm"), cv2.IMREAD_GRAYSCALE)
        img, s = resize_max(img)
        scales[i], shapes[i] = s, img.shape
        storage.put_image("raw", f"hpatches/{seq}/{i}.png", img)
    homographies = {}
    for i in range(2, 7):
        H = np.loadtxt(os.path.join(src_dir, seq, f"H_1_{i}"))
        homographies[str(i)] = rescale_homography(H, scales[1], scales[i]).flatten().tolist()
    storage.put_json("raw", f"hpatches/{seq}/meta.json", {"seq": seq, "H_1_to": homographies})
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/data/hpatches-sequences-release")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    seqs = sorted(d for d in os.listdir(args.src) if d[:2] in ("i_", "v_"))
    print(f"ingesting {len(seqs)} sequences from {args.src}")
    with ThreadPoolExecutor(args.workers) as pool:
        for n, seq in enumerate(pool.map(lambda s: ingest_sequence(args.src, s), seqs), 1):
            if n % 10 == 0 or n == len(seqs):
                print(f"  {n}/{len(seqs)} done ({seq})")


if __name__ == "__main__":
    main()