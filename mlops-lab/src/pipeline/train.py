"""Step 3: train PatchNet on ground-truth correspondences from the train split of a dataset version.

Output: runs/<run_id>/{config.json, metrics.json, model.json, weights.pt}
"""
import argparse
import io
import random
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import storage
from common.features import build_model, detect, extract_patches, patches_to_tensor

GT_PX = 2.0           # a keypoint pair is a true correspondence if H maps one within 2 px of the other
MAX_PER_PAIR = 300    # cap so that no single pair dominates


def correspondences(img_a, img_b, H):
    """Patches of keypoints detected in BOTH images that H says are the same physical point."""
    kps_a, kps_b = detect(img_a), detect(img_b)
    if len(kps_a) == 0 or len(kps_b) == 0:
        return None
    p_a = cv2.perspectiveTransform(np.float32([k.pt for k in kps_a]).reshape(-1, 1, 2), H).reshape(-1, 2)
    p_b = np.float32([k.pt for k in kps_b])
    dist = np.linalg.norm(p_a[:, None] - p_b[None], axis=2)
    nn_ab, nn_ba = dist.argmin(1), dist.argmin(0)
    idx = [(i, j) for i, j in enumerate(nn_ab) if dist[i, j] < GT_PX and nn_ba[j] == i]
    random.shuffle(idx)
    idx = idx[:MAX_PER_PAIR]
    if not idx:
        return None
    pa = extract_patches(img_a, [kps_a[i] for i, _ in idx])
    pb = extract_patches(img_b, [kps_b[j] for _, j in idx])
    return pa, pb


def build_training_set(pairs):
    """Returns patches of image A, patches of image B, and a flag per patch: True if it comes from a mined pair."""
    all_a, all_b, all_hard = [], [], []
    for n, row in enumerate(pairs.itertuples(), 1):
        img_a = storage.get_image("raw", row.key_a)
        img_b = storage.get_image("raw", row.key_b)
        res = correspondences(img_a, img_b, np.array(row.h, dtype=np.float64).reshape(3, 3))
        if res is not None:
            all_a.append(res[0])
            all_b.append(res[1])
            all_hard.append(np.full(len(res[0]), row.slice != "clean"))
        if n % 50 == 0 or n == len(pairs):
            print(f"  correspondences from {n}/{len(pairs)} pairs")
    return np.concatenate(all_a), np.concatenate(all_b), np.concatenate(all_hard)


def augment(x, robust=False):
    """Light photometric jitter so the network does not overfit to exact pixel values."""
    gain = torch.empty(x.shape[0], 1, 1, 1).uniform_(0.7, 1.3)
    bias = torch.empty(x.shape[0], 1, 1, 1).uniform_(-0.1, 0.1)
    x = (x * gain + bias).clamp(0, 1)
    if robust:
        if random.random() < 0.35:
            x = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        sigma = torch.empty(x.shape[0], 1, 1, 1).uniform_(0.0, 0.06)
        x = x + torch.randn_like(x) * sigma
    return x.clamp(0, 1)


def info_nce(d_a, d_b, temperature):
    """Each anchor must pick its own positive among all patches in the batch (both directions)."""
    logits = d_a @ d_b.T / temperature
    target = torch.arange(len(d_a))
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def hard_negative_loss(d_a, d_b, margin=0.2):
    similarity = d_a @ d_b.T
    positive = similarity.diag()
    mask = torch.eye(len(d_a), dtype=torch.bool, device=d_a.device)
    negatives = similarity.masked_fill(mask, float("-inf"))
    a = F.relu(margin + negatives.max(dim=1).values - positive)
    b = F.relu(margin + negatives.max(dim=0).values - positive)
    return 0.5 * (a.mean() + b.mean())


def main():
    started = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="dataset version, e.g. v1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--ratio", type=float, default=0.9, help="ratio-test threshold stored with the model")
    ap.add_argument("--hard-weight", type=int, default=8,
                    help="each epoch shows every patch from a mined (non-clean) pair this many times")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--architecture", choices=["patchnet", "residual"], default="residual")
    ap.add_argument("--hard-loss-weight", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--robust-augment", action="store_true")
    ap.add_argument("--hybrid", action="store_true", help="quality-aware CNN/SIFT selection")
    ap.add_argument("--max-clean-pairs", type=int, default=160)
    ap.add_argument("--max-hard-pairs", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=100, help="maximum batches per epoch")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if min(args.epochs, args.max_steps, args.threads, args.max_clean_pairs, args.max_hard_pairs) < 1 or args.batch < 2:
        ap.error("positive limits and batch >= 2 required")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-{args.dataset}"
    print(f"run {run_id}")

    pairs = storage.read_table("datasets", f"pairs/{args.dataset}/pairs")
    pairs = pairs[pairs["split"] == "train"].reset_index(drop=True)
    clean = pairs[pairs["slice"] == "clean"].sort_values("pair_id")
    mined = pairs[pairs["slice"] != "clean"].sort_values("pair_id")
    clean = clean.sample(n=min(len(clean), args.max_clean_pairs), random_state=args.seed)
    mined = mined.sample(n=min(len(mined), args.max_hard_pairs), random_state=args.seed)
    import pandas as pd
    pairs = pd.concat([clean, mined], ignore_index=True)
    print(f"{len(pairs)} training pairs; slices: {pairs['slice'].value_counts().to_dict()}")
    pa, pb, hard = build_training_set(pairs)
    print(f"{len(pa)} patch correspondences, {int(hard.sum())} of them from mined pairs")
    # mined pairs give few correspondences (that is why they are hard): oversample them
    epoch_index = np.concatenate([np.flatnonzero(~hard)] + [np.flatnonzero(hard)] * args.hard_weight)

    net = build_model(args.architecture)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, losses, accs = time.time(), [], []
        order = np.random.permutation(epoch_index)[:args.max_steps * args.batch]
        if len(order) < args.batch:
            raise RuntimeError("Not enough correspondences for one full batch; reduce --batch")
        for start in range(0, len(order) - args.batch + 1, args.batch):
            idx = order[start:start + args.batch]
            x_a = augment(patches_to_tensor(pa[idx]), args.robust_augment)
            x_b = augment(patches_to_tensor(pb[idx]), args.robust_augment)
            if random.random() < 0.5:   # make the roles of A and B symmetric
                x_a, x_b = x_b, x_a
            d_a, d_b = net(x_a), net(x_b)
            loss = info_nce(d_a, d_b, args.temperature)
            if args.hard_loss_weight:
                loss = loss + args.hard_loss_weight * hard_negative_loss(d_a, d_b, args.margin)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            accs.append((d_a @ d_b.T).argmax(1).eq(torch.arange(len(idx))).float().mean().item())
        sched.step()
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "batch_top1": float(np.mean(accs)),
                        "seconds": round(time.time() - t0, 1)})
        print(history[-1])

    prefix = f"{run_id}"
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    storage.put_bytes("runs", f"{prefix}/weights.pt", buf.getvalue())
    storage.put_json("runs", f"{prefix}/model.json", {"type": "cnn", "ratio": args.ratio, "weights": "weights.pt", "architecture": args.architecture, "hybrid": args.hybrid})
    storage.put_json("runs", f"{prefix}/config.json", {**vars(args), "run_id": run_id, "n_pairs": len(pairs),
                                                       "n_patches": int(len(pa)),
                                                       "n_hard_patches": int(hard.sum())})
    storage.put_json("runs", f"{prefix}/metrics.json", {"train": history, "total_seconds": round(time.monotonic() - started, 1)})
    print(f"saved runs/{prefix}  ->  next: evaluate --model runs/{prefix} --dataset {args.dataset}")


if __name__ == "__main__":
    main()