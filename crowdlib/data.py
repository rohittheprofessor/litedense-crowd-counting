"""PyTorch datasets for ShanghaiTech.

Training samples ('train'):
  * image read as RGB (Part A has greyscale JPEGs),
  * zero-padded on the bottom/right if smaller than the crop (padding has zero density, so targets stay exact;
    no resampling of images or density maps is needed),
  * random crop (default 512 x 512) and random horizontal flip,
  * targets: density crop sum-pooled to the model's output stride (default 8),
             head points inside the crop (for point-supervised losses such as DM-Count).
Evaluation samples ('val' / 'test'):
  * whole image, zero-padded to a multiple of the stride, batch size 1,
  * target: the OFFICIAL annotated count (all points), for comparability with published results.
The test split is only available with allow_test=True (see common.subset).
"""
import pathlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import EXTRACT_ROOT, LOCAL_DATA, PROCESSED, subset
from .density import KERNEL_CONFIG
from .prep import density_dir, load_image_rgb, load_points_cache

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor_normalized(img_uint8):
    x = (img_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def pad_to(img, D, min_h, min_w, multiple=1):
    """Zero-pad image (H,W,3) and optional density (H,W) at bottom/right to >= (min_h, min_w) and a multiple."""
    h, w = img.shape[:2]
    H = max(h, min_h); W = max(w, min_w)
    H = -(-H // multiple) * multiple; W = -(-W // multiple) * multiple
    if (H, W) == (h, w):
        return img, D
    img2 = np.zeros((H, W, 3), dtype=img.dtype); img2[:h, :w] = img
    D2 = None
    if D is not None:
        D2 = np.zeros((H, W), dtype=D.dtype); D2[:h, :w] = D
    return img2, D2


def sum_pool_t(D, f):
    """Torch sum-pooling for (H, W) with H, W divisible by f."""
    H, W = D.shape
    return D.reshape(H // f, f, W // f, f).sum(dim=(1, 3))


class CrowdDataset(Dataset):
    def __init__(self, manifest, split_def, part, which, crop=512, stride=8, allow_test=False,
                 cfg=KERNEL_CONFIG, extract_root=EXTRACT_ROOT, processed=PROCESSED, local=LOCAL_DATA,
                 seed=None):
        self.rows = subset(manifest, split_def, part, which, allow_test=allow_test)
        self.part, self.which, self.crop, self.stride = part, which, crop, stride
        self.extract_root = extract_root
        self.train = which == "train"
        if crop % stride:
            raise ValueError("crop must be a multiple of stride")
        if self.train:
            self.points = load_points_cache(part, cfg, processed)
            self.ddir = density_dir(part, cfg, local)
            missing = [r.image for r in self.rows.itertuples()
                       if not (self.ddir / (pathlib.Path(r.image).stem + ".npy")).exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} density maps missing in {self.ddir}; "
                                        "run prep.ensure_density_cache for this part first.")
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        img = load_image_rgb(r.img_path, self.extract_root)
        if not self.train:
            img, _ = pad_to(img, None, 0, 0, self.stride)
            return {"image": to_tensor_normalized(img), "count": float(r["count"]), "name": r.image,
                    "orig_hw": (int(r.height), int(r.width))}
        D = np.load(self.ddir / (pathlib.Path(r.image).stem + ".npy"))
        pts = self.points[r.image][0].astype(np.float32)
        img, D = pad_to(img, D, self.crop, self.crop, 1)
        H, W = D.shape
        y0 = int(self.rng.integers(0, H - self.crop + 1)); x0 = int(self.rng.integers(0, W - self.crop + 1))
        img = img[y0:y0 + self.crop, x0:x0 + self.crop]
        D = D[y0:y0 + self.crop, x0:x0 + self.crop]
        p = pts - np.array([x0, y0], dtype=np.float32)
        # pixel convention [0, crop-1], same as clean_points; keeps flipped coordinates inside the crop
        inside = (p[:, 0] >= 0) & (p[:, 0] <= self.crop - 1) & (p[:, 1] >= 0) & (p[:, 1] <= self.crop - 1)
        p = p[inside]
        if self.rng.random() < 0.5:
            img = img[:, ::-1]; D = D[:, ::-1]
            p = p.copy(); p[:, 0] = self.crop - 1 - p[:, 0]
        target = sum_pool_t(torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)), self.stride)
        return {"image": to_tensor_normalized(img), "density": target.unsqueeze(0),
                "points": torch.from_numpy(np.ascontiguousarray(p, dtype=np.float32)),
                "count": float(len(p)), "name": r.image}


def train_collate(batch):
    return {"image": torch.stack([b["image"] for b in batch]),
            "density": torch.stack([b["density"] for b in batch]),
            "points": [b["points"] for b in batch],
            "count": torch.tensor([b["count"] for b in batch]),
            "name": [b["name"] for b in batch]}


def worker_init_fn(worker_id):
    """Give each DataLoader worker its own reproducible crop/flip stream (derived from torch's per-worker seed)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.reseed(int(info.seed % (2 ** 32)))
