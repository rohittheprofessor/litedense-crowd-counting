"""Stage 3 preprocessing: cleaned head points + per-head sigmas (saved on Drive) and
full-resolution density maps (cached on local disk, rebuilt each Colab session).

Only official TRAINING images (our train + val subsets) are processed. Test images are never
rendered: final evaluation only needs their annotated head counts.
"""
import json
import pathlib
import time

import numpy as np
from PIL import Image

from .common import EXTRACT_ROOT, LOCAL_DATA, PROCESSED, load_points, subset
from .density import KERNEL_CONFIG, clean_points, render_density, sigmas_for


def points_file(part, cfg=KERNEL_CONFIG, processed=PROCESSED):
    return pathlib.Path(processed) / f"points_sigmas_{cfg['version']}_part{part}.npz"


def build_points(manifest, split_def, part, cfg=KERNEL_CONFIG, extract_root=EXTRACT_ROOT,
                 processed=PROCESSED, force=False):
    """Clip points into the image, compute sigmas, save one .npz per part on Drive. Returns stats."""
    out = points_file(part, cfg, processed)
    if out.exists() and not force:
        return {"file": str(out), "status": "exists (not rebuilt)"}
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(subset(manifest, split_def, part, "train").itertuples()) + \
        list(subset(manifest, split_def, part, "val").itertuples())
    tol = cfg["oob_tolerance_px"]
    arrays, clipped, dropped, max_clip, n_raw, n_kept, dropped_log = {}, 0, 0, 0.0, 0, 0, {}
    for r in rows:
        raw, _ = load_points(pathlib.Path(extract_root) / r.gt_path)
        if len(raw) != r.count:
            raise RuntimeError(f"{r.image}: {len(raw)} points but manifest count {r.count}")
        pts, st = clean_points(raw, r.height, r.width, tol)
        sig = sigmas_for(part, pts, cfg)
        arrays[f"{r.image}__pts"] = pts.astype(np.float32)
        arrays[f"{r.image}__sig"] = sig.astype(np.float32)
        clipped, dropped = clipped + st["clipped"], dropped + st["dropped"]
        max_clip, n_raw, n_kept = max(max_clip, st["max_clip_px"]), n_raw + len(raw), n_kept + len(pts)
        if st["dropped"]:
            dropped_log[r.image] = st["dropped_dist_px"]
    np.savez_compressed(out, **arrays)
    stats = {"file": str(out), "status": "built", "images": len(rows), "points_raw": n_raw,
             "points_kept": n_kept, "points_clipped": clipped, "points_dropped": dropped,
             "max_clip_distance_px": round(max_clip, 2), "oob_tolerance_px": tol,
             "dropped_by_image": dropped_log, "kernel_config": cfg[part], "version": cfg["version"]}
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    return stats


def load_points_cache(part, cfg=KERNEL_CONFIG, processed=PROCESSED):
    """dict image_name -> (points[N,2] float32, sigmas[N] float32)."""
    z = np.load(points_file(part, cfg, processed))
    names = sorted({k.rsplit("__", 1)[0] for k in z.files})
    return {n: (z[f"{n}__pts"], z[f"{n}__sig"]) for n in names}


def density_dir(part, cfg=KERNEL_CONFIG, local=LOCAL_DATA):
    return pathlib.Path(local) / f"density_{cfg['version']}" / f"part{part}"


def ensure_density_cache(manifest, split_def, part, cfg=KERNEL_CONFIG, processed=PROCESSED,
                         local=LOCAL_DATA, force=False, verbose=True):
    """Render one float32 .npy density map per train/val image to local disk. Returns stats with sum checks."""
    out_dir = density_dir(part, cfg, local)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = load_points_cache(part, cfg, processed)
    rows = list(subset(manifest, split_def, part, "train").itertuples()) + \
        list(subset(manifest, split_def, part, "val").itertuples())
    t0, built, max_err = time.time(), 0, 0.0
    for r in rows:
        f = out_dir / (pathlib.Path(r.image).stem + ".npy")
        pts, sig = cache[r.image]
        if f.exists() and not force:
            D = np.load(f, mmap_mode="r")
        else:
            D = render_density(r.height, r.width, pts, sig, cfg[part]["truncate"])
            np.save(f, D)
            built += 1
        if D.shape != (r.height, r.width):
            raise RuntimeError(f"{f.name}: shape {D.shape} != image {(r.height, r.width)}")
        # maps must sum to the number of KEPT points (dropped annotation errors are excluded)
        max_err = max(max_err, abs(float(np.asarray(D, dtype=np.float64).sum()) - len(pts)))
    stats = {"dir": str(out_dir), "images": len(rows), "newly_rendered": built,
             "seconds": round(time.time() - t0, 1), "max_abs_sum_error": max_err}
    if verbose:
        print(f"Part {part}: {stats}")
    return stats


def oob_report(manifest, extract_root=EXTRACT_ROOT):
    """Annotation quality check: how far outside the image do annotated points fall?

    Reads annotation coordinates for all images (test included). Only coordinates are read, never
    test pixels, and the result is used for data-quality reporting, not model selection.
    Returns (per-image DataFrame of out-of-bounds points, distance-bucket summary).
    """
    import pandas as pd
    from .density import oob_distance
    rows = []
    for r in manifest.itertuples():
        pts, _ = load_points(pathlib.Path(extract_root) / r.gt_path)
        d = oob_distance(pts, r.height, r.width)
        for i in np.nonzero(d > 0)[0]:
            rows.append(dict(part=r.part, split=r.split, image=r.image, width=r.width, height=r.height,
                             x=round(float(pts[i, 0]), 1), y=round(float(pts[i, 1]), 1), dist_px=round(float(d[i]), 2)))
    df = pd.DataFrame(rows, columns=["part", "split", "image", "width", "height", "x", "y", "dist_px"])
    if len(df) == 0:
        return df, pd.DataFrame()
    bins = [0, 1, 5, 10, 50, np.inf]
    labels = ["(0,1]", "(1,5]", "(5,10]", "(10,50]", ">50"]
    df["bucket"] = pd.cut(df.dist_px, bins=bins, labels=labels)
    summary = df.pivot_table(index=["part", "split"], columns="bucket", values="dist_px",
                             aggfunc="count", fill_value=0, observed=False)
    return df, summary


def load_image_rgb(rel_path, extract_root=EXTRACT_ROOT):
    """Images are read as RGB; ShanghaiTech Part A contains some greyscale JPEGs."""
    with Image.open(pathlib.Path(extract_root) / rel_path) as im:
        return np.asarray(im.convert("RGB"))
