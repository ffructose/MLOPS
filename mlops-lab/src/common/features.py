"""Keypoints, descriptors (SIFT baseline or the learned PatchNet), matching and RANSAC.

The same code runs in training, in Spark evaluation and in the online matcher,
so offline and online results are comparable.
"""
import io
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import storage

N_KEYPOINTS = 1000
PATCH = 32          # patch side in pixels fed to the network
PATCH_MAG = 6.0     # patch side = 6x keypoint diameter: enough context to survive noise
RANSAC_PX = 3.0     # inlier threshold for the homography


def detect(img):
    """SIFT keypoints (location, scale, orientation). Both models share the same detector."""
    sift = cv2.SIFT_create(nfeatures=N_KEYPOINTS)
    return sift.detect(img, None)


def extract_patches(img, kps):
    """Scale- and rotation-normalised PATCH x PATCH crops around keypoints -> uint8 [N, 32, 32]."""
    out = np.empty((len(kps), PATCH, PATCH), np.uint8)
    for i, kp in enumerate(kps):
        x, y = kp.pt
        scale = PATCH / max(kp.size * PATCH_MAG, 1.0)
        M = cv2.getRotationMatrix2D((x, y), kp.angle, scale)  # rotate the patch to the keypoint orientation
        M[0, 2] += PATCH / 2 - x
        M[1, 2] += PATCH / 2 - y
        out[i] = cv2.warpAffine(img, M, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    return out


class PatchNet(nn.Module):
    """A small HardNet-style CNN: 32x32 grayscale patch -> 128-d unit vector."""

    def __init__(self, dim=128):
        super().__init__()

        def block(c_in, c_out, stride=1):
            return [nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]

        self.net = nn.Sequential(
            *block(1, 32), *block(32, 32),
            *block(32, 64, 2), *block(64, 64),
            *block(64, 128, 2), *block(128, 128),
            nn.Dropout(0.1),
            nn.Conv2d(128, dim, 8, bias=False), nn.BatchNorm2d(dim, affine=False),
        )

    def forward(self, x):  # x: [N, 1, 32, 32] float in [0, 1]
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True) + 1e-6
        x = (x - mean) / std                       # per-patch normalisation: brightness/contrast invariance
        return F.normalize(self.net(x).flatten(1), dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.relu(x + self.branch(x))


class ResidualPatchNet(PatchNet):
    """PatchNet with a low-cost bottleneck residual block before dropout."""
    def __init__(self, dim=128):
        super().__init__(dim)
        layers = list(self.net.children())
        insert_at = next(i for i, layer in enumerate(layers)
                         if isinstance(layer, nn.Dropout))
        layers.insert(insert_at, ResidualBlock())
        self.net = nn.Sequential(*layers)


def build_model(architecture):
    if architecture == "patchnet":
        return PatchNet()
    if architecture == "residual":
        return ResidualPatchNet()
    raise ValueError(f"Unknown architecture: {architecture}")


def patches_to_tensor(patches):
    return torch.from_numpy(patches).float().unsqueeze(1) / 255.0


def enhance_low_light(img):
    """Denoise and restore contrast in dark, low-contrast images."""
    low, high = np.percentile(img, [5, 95])

    # Apply enhancement only to dark, low-contrast images.
    if img.mean() > 65 or high > 100 or high - low > 85:
        return img, False

    denoised = cv2.fastNlMeansDenoising(
        img, None, 12, 7, 21
    )

    low, high = np.percentile(denoised, [1, 99])

    if high - low < 3:
        return img, False

    enhanced = (
        (denoised.astype(np.float32) - low)
        * 255.0 / (high - low)
    )

    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

    return enhanced, True


class Matcher:
    """Loads a model package from MinIO and matches image pairs.

    A model package is a folder with model.json:
      {"type": "sift", "ratio": 0.8}                          -> OpenCV SIFT descriptors
      {"type": "cnn", "ratio": 0.9, "weights": "weights.pt"}  -> PatchNet descriptors
    """

    def __init__(self, spec, net=None):
        self.spec = spec
        self.net = net

    @classmethod
    def load(cls, uri):
        bucket, prefix = storage.split_uri(uri)
        spec = storage.get_json(bucket, f"{prefix}/model.json")
        net = None
        if spec["type"] == "cnn":
            net = build_model(spec.get("architecture", "patchnet"))
            state = torch.load(io.BytesIO(storage.get_bytes(bucket, f"{prefix}/{spec['weights']}")), map_location="cpu")
            net.load_state_dict(state)
            net.eval()
        return cls(spec, net)

    def describe(self, img):
        kps = detect(img)
        if len(kps) == 0:
            return [], np.zeros((0, 128), np.float32)
        if self.spec["type"] == "sift":
            kps, desc = cv2.SIFT_create().compute(img, kps)
            if desc is None:
                return [], np.zeros((0, 128), np.float32)
            desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8)
            return kps, desc.astype(np.float32)
        with torch.no_grad():
            desc = self.net(patches_to_tensor(extract_patches(img, kps))).numpy()
        return kps, desc

    def match_pair(self, img_a, img_b):
        candidate = self._match_pair(img_a, img_b)
        result = dict(candidate)

        if self.spec.get("hybrid", False) and self.spec["type"] == "cnn":
            baseline = Matcher({
                "type": "sift",
                "ratio": 0.8
            })._match_pair(img_a, img_b)

            use_cnn = (
                candidate["H"] is not None
                and (
                    baseline["H"] is None
                    or (
                        candidate["n_inliers"] >= baseline["n_inliers"] + 5
                        and candidate["inlier_ratio"] >= baseline["inlier_ratio"]
                    )
                )
            )

            result = dict(candidate if use_cnn else baseline)

            for key in ("describe_s", "match_s"):
                result[key] = candidate[key] + baseline[key]

        if not self.spec.get("lowlight_preprocess", False):
            return result

        t0 = time.perf_counter()

        enhanced_a, changed_a = enhance_low_light(img_a)
        enhanced_b, changed_b = enhance_low_light(img_b)

        result["describe_s"] += time.perf_counter() - t0

        if not (changed_a or changed_b):
            return result

        enhanced = Matcher({
            "type": "sift",
            "ratio": 0.8
        })._match_pair(enhanced_a, enhanced_b)

        use_enhanced = (
            enhanced["H"] is not None
            and np.isfinite(enhanced["H"]).all()
            and enhanced["n_inliers"] >= 8
            and enhanced["inlier_ratio"] >= 0.35
            and (
                result["H"] is None
                or enhanced["n_inliers"] >= result["n_inliers"] + 3
            )
        )

        selected = dict(enhanced if use_enhanced else result)

        for key in ("describe_s", "match_s"):
            selected[key] = result[key] + enhanced[key]

        return selected

    def _match_pair(self, img_a, img_b):
        t0 = time.perf_counter()
        kps_a, d_a = self.describe(img_a)
        kps_b, d_b = self.describe(img_b)
        t1 = time.perf_counter()
        matches = mutual_ratio_match(d_a, d_b, self.spec["ratio"])
        H, n_inliers = None, 0
        if len(matches) >= 4:
            p_a = np.float32([kps_a[i].pt for i, _ in matches])
            p_b = np.float32([kps_b[j].pt for _, j in matches])
            H, mask = cv2.findHomography(p_a, p_b, cv2.USAC_MAGSAC, RANSAC_PX, confidence=0.999, maxIters=10000)
            n_inliers = int(mask.sum()) if mask is not None else 0
        t2 = time.perf_counter()
        return {
            "H": H,
            "n_kps": min(len(kps_a), len(kps_b)),
            "n_matches": len(matches),
            "n_inliers": n_inliers,
            "inlier_ratio": n_inliers / len(matches) if matches else 0.0,
            "describe_s": t1 - t0,
            "match_s": t2 - t1,
        }


def mutual_ratio_match(d_a, d_b, ratio):
    """Mutual nearest neighbours that also pass Lowe's ratio test. Returns [(i_a, i_b), ...]."""
    if len(d_a) < 2 or len(d_b) < 2:
        return []
    dist = np.sqrt(np.clip(2.0 - 2.0 * d_a @ d_b.T, 0.0, None))
    nn_ab = dist.argmin(axis=1)
    nn_ba = dist.argmin(axis=0)
    two = np.partition(dist, 1, axis=1)[:, :2]
    good = two[:, 0] < ratio * two[:, 1]
    return [(i, int(j)) for i, j in enumerate(nn_ab) if good[i] and nn_ba[j] == i]