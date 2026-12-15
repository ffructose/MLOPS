"""Image resizing, homography bookkeeping, the evaluation metric and the 'night camera' corruption."""
import cv2
import numpy as np

MAX_SIDE = 640  # every image in the lake is stored with its long side <= 640 px


def resize_max(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def rescale_homography(H, s_a, s_b):
    """H maps original image A to original image B; return the map between the resized images."""
    S_a = np.diag([s_a, s_a, 1.0])
    S_b = np.diag([s_b, s_b, 1.0])
    return S_b @ H @ np.linalg.inv(S_a)


def corner_error(H_est, H_gt, shape_a):
    """Mean distance (px) between the 4 corners of image A mapped by the estimated and true H."""
    if H_est is None:
        return float("inf")
    h, w = shape_a[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64).reshape(-1, 1, 2)
    p_est = cv2.perspectiveTransform(corners, H_est)
    p_gt = cv2.perspectiveTransform(corners, H_gt)
    return float(np.linalg.norm(p_est - p_gt, axis=2).mean())


def corrupt_night(img, seed):
    """Simulates a cheap camera at night: dark, low contrast, sensor noise, slight motion blur."""
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255.0
    x = 0.06 + 0.18 * np.power(x, 1.6)                      # dark, compressed range
    k = np.zeros((7, 7), np.float32)
    k[3, :] = 1.0 / 7.0                                      # horizontal motion blur
    x = cv2.filter2D(x, -1, k)
    x = x + rng.normal(0.0, 0.06, size=x.shape).astype(np.float32)  # sensor noise
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)