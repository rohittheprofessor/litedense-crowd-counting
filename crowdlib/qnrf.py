"""UCF-QNRF preparation (revision): resize so that the longer side is at most 2048 px, scale the head points with the
image, and write a manifest + a count-stratified validation split in the same format as ShanghaiTech.

Raw layout (official UCF-QNRF_ECCV18 release): Train/img_XXXX.jpg + Train/img_XXXX_ann.mat (key 'annPoints', N x 2,
x then y in pixels), Test/... the same. 1201 training and 334 test images.
Output (under out_root): qnrf2048/{Train,Test}/img_XXXX.jpg (JPEG quality 95) and img_XXXX_ann.npy (float32 N x 2),
plus dataset_manifest_qnrf.csv and val_split_qnrf_seed2026.json.

Counts are never changed by resizing: the manifest 'count' is the number of annotated points (official count).
The test images are resized and listed so they can be evaluated at the end, but nothing here reads their content
beyond what is needed to resize them.
"""
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import loadmat

MAX_SIDE = 2048
VAL_SIZE = 120          # ~10% of 1201 training images
SEED = 2026
EXPECTED = {"Train": 1201, "Test": 334}


def find_raw(root):
    """Directory that contains Train/ and Test/ with QNRF annotation files."""
    for d in [pathlib.Path(root)] + [p for p in pathlib.Path(root).rglob("*") if p.is_dir()]:
        if (d / "Train").is_dir() and (d / "Test").is_dir() and any((d / "Train").glob("*_ann.mat")):
            return d
    raise FileNotFoundError(f"UCF-QNRF Train/ and Test/ folders not found under {root}")


def _resize(src, dst, max_side):
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = min(1.0, max_side / max(w, h))
        nw, nh = (round(w * s), round(h * s)) if s < 1 else (w, h)
        if s < 1:
            im = im.resize((nw, nh), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=95)
    return w, h, nw, nh


def prepare(raw_root, out_root, max_side=MAX_SIDE, printer=print):
    raw = find_raw(raw_root)
    out_root = pathlib.Path(out_root)
    rows = []
    for split in ("Train", "Test"):
        imgs = sorted(raw.glob(f"{split}/*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
        if len(imgs) != EXPECTED[split]:
            raise RuntimeError(f"{split}: {len(imgs)} images, expected {EXPECTED[split]}")
        for k, src in enumerate(imgs, 1):
            pts = np.asarray(loadmat(str(src.with_name(src.stem + "_ann.mat")))["annPoints"], dtype=np.float64).reshape(-1, 2)
            dst = out_root / "qnrf2048" / split / src.name
            w, h, nw, nh = _resize(src, dst, max_side)
            pts_s = pts * np.array([nw / w, nh / h])
            np.save(dst.with_name(src.stem + "_ann.npy"), pts_s.astype(np.float32))
            oob = int(((pts_s[:, 0] < 0) | (pts_s[:, 0] > nw - 1) | (pts_s[:, 1] < 0) | (pts_s[:, 1] > nh - 1)).sum())
            rows.append(dict(part="Q", split="train" if split == "Train" else "test", image=src.name, width=nw, height=nh,
                             mode="RGB", count=len(pts), stored_count=len(pts), out_of_bounds=oob,
                             img_path=f"qnrf2048/{split}/{src.name}", gt_path=f"qnrf2048/{split}/{src.stem}_ann.npy",
                             orig_width=w, orig_height=h))
            if k % 200 == 0:
                printer(f"  {split}: {k}/{len(imgs)}")
    man = pd.DataFrame(rows)
    man.to_csv(out_root / "dataset_manifest_qnrf.csv", index=False)
    # count-stratified validation split, same method as ShanghaiTech (sort by count, equal chunks, 1 per chunk)
    rng = np.random.default_rng(SEED)
    tr = man[man.split == "train"].sort_values(["count", "image"])
    chunks = np.array_split(tr["image"].to_numpy(), VAL_SIZE)
    key = lambda s: int(s.split("_")[1].split(".")[0])
    val = sorted((str(rng.choice(c)) for c in chunks), key=key)
    trn = sorted(set(tr["image"]) - set(val), key=key)
    split_def = {"seed": SEED, "method": "count-stratified: sort train by count, equal chunks, 1 random image per chunk",
                 "Q": {"train": trn, "val": val}}
    (out_root / "val_split_qnrf_seed2026.json").write_text(json.dumps(split_def, indent=1))
    digest = hashlib.sha256(pd.util.hash_pandas_object(man[["image", "split", "count", "width", "height"]]).values.tobytes()).hexdigest()
    summary = {"raw_dir": str(raw), "max_side": max_side, "train": int((man.split == "train").sum()),
               "test": int((man.split == "test").sum()), "train_people": int(man[man.split == "train"]["count"].sum()),
               "test_people": int(man[man.split == "test"]["count"].sum()),
               "resized_images": int(((man.width != man.orig_width) | (man.height != man.orig_height)).sum()),
               "points_outside_after_resize": int(man.out_of_bounds.sum()), "val": len(val), "manifest_sha256": digest}
    (out_root / "qnrf_prep_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
