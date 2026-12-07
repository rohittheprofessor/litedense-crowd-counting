"""Ground-truth density-map generation.

Each annotated head is replaced by a 2D Gaussian whose mass is exactly 1 inside the image
(truncated at `truncate` sigma, then renormalised), so the map always sums to the head count.

Kernel choice follows common practice for ShanghaiTech (CSRNet, CVPR 2018):
  Part A (dense, strong perspective): geometry-adaptive sigma = beta * mean distance to k nearest heads
                                      (MCNN, CVPR 2016), beta=0.3, k=3.
  Part B (sparse, street scenes):     fixed sigma = 15 px.
These maps are the training target only for the pixel-wise L2 models. DM-Count trains on the
head points directly, so the kernel choice does not affect DM-Count models.
"""
import numpy as np
from scipy.spatial import cKDTree

KERNEL_CONFIG = {
    "version": "v2",
    # Points at most this far outside the image are clipped to the edge (boundary heads);
    # points further out are treated as annotation errors and dropped from TRAINING targets.
    # Evaluation always uses the official annotated count (all points), for comparability with published work.
    "oob_tolerance_px": 10.0,
    "A": {"mode": "adaptive", "k": 3, "beta": 0.3, "min_sigma": 1.0, "single_point_sigma": 15.0, "truncate": 3.0},
    "B": {"mode": "fixed", "sigma": 15.0, "truncate": 3.0},
}


def oob_distance(points, h, w):
    """Distance in px of each point outside the valid pixel range [0, w-1] x [0, h-1] (0 if inside)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    dx = np.maximum(0.0, np.maximum(-pts[:, 0], pts[:, 0] - (w - 1)))
    dy = np.maximum(0.0, np.maximum(-pts[:, 1], pts[:, 1] - (h - 1)))
    return np.hypot(dx, dy)


def clean_points(points, h, w, tol):
    """Clip points within `tol` px outside the image, drop points further out.

    Returns (kept points clipped into the image, stats dict).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    d = oob_distance(pts, h, w)
    keep = d <= tol
    out = pts[keep].copy()
    if len(out):
        out[:, 0] = np.clip(out[:, 0], 0, w - 1)
        out[:, 1] = np.clip(out[:, 1], 0, h - 1)
    stats = {"clipped": int(((d > 0) & keep).sum()), "dropped": int((~keep).sum()),
             "max_clip_px": float(d[keep].max()) if keep.any() else 0.0,
             "dropped_dist_px": [round(float(x), 1) for x in d[~keep]]}
    return out, stats


def clip_points(points, h, w):
    """Clip points into the image. Returns (clipped points, number moved, max distance moved in px)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts, 0, 0.0
    dx = np.maximum(0.0, np.maximum(-pts[:, 0], pts[:, 0] - (w - 1)))
    dy = np.maximum(0.0, np.maximum(-pts[:, 1], pts[:, 1] - (h - 1)))
    dist = np.hypot(dx, dy)
    out = pts.copy()
    out[:, 0] = np.clip(out[:, 0], 0, w - 1)
    out[:, 1] = np.clip(out[:, 1], 0, h - 1)
    return out, int((dist > 0).sum()), float(dist.max())


def adaptive_sigmas(points, k=3, beta=0.3, min_sigma=1.0, single_point_sigma=15.0):
    n = len(points)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.array([float(single_point_sigma)])
    kk = min(k, n - 1)
    d, _ = cKDTree(points).query(points, k=kk + 1)  # column 0 is the point itself
    d = np.asarray(d).reshape(n, kk + 1)[:, 1:]
    return np.maximum(beta * d.mean(axis=1), min_sigma)


def sigmas_for(part, points, cfg=KERNEL_CONFIG):
    c = cfg[part]
    if c["mode"] == "adaptive":
        return adaptive_sigmas(points, c["k"], c["beta"], c["min_sigma"], c["single_point_sigma"])
    if c["mode"] == "fixed":
        return np.full(len(points), float(c["sigma"]))
    raise ValueError(c["mode"])


def render_density(h, w, points, sigmas, truncate=3.0):
    """Sum of per-head Gaussians, each normalised to mass 1 within the image. Returns float32 [h, w]."""
    D = np.zeros((h, w), dtype=np.float64)
    for (x, y), s in zip(points, sigmas):
        r = int(np.ceil(truncate * s))
        cx, cy = int(round(x)), int(round(y))
        cx, cy = min(max(cx, 0), w - 1), min(max(cy, 0), h - 1)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
        y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
        gx = np.exp(-0.5 * ((np.arange(x0, x1) - x) / s) ** 2)
        gy = np.exp(-0.5 * ((np.arange(y0, y1) - y) / s) ** 2)
        k = np.outer(gy, gx)
        tot = k.sum()
        if tot > 0:
            D[y0:y1, x0:x1] += k / tot
        else:
            D[cy, cx] += 1.0
    return D.astype(np.float32)


def sum_pool(D, f=8):
    """Downsample by summing f x f blocks (zero-padded), which preserves the total count exactly."""
    h, w = D.shape
    H, W = -(-h // f) * f, -(-w // f) * f
    P = np.zeros((H, W), dtype=np.float64)
    P[:h, :w] = D
    return P.reshape(H // f, f, W // f, f).sum(axis=(1, 3)).astype(np.float32)
