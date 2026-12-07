"""Shared paths, dataset access and the test-set guard for the crowd-density project."""
import json
import os
import pathlib
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat

# Defaults are the Colab + Google Drive layout. Other platforms (e.g. Kaggle) set these environment variables
# BEFORE importing crowdlib: CROWD_PROJECT, CROWD_LOCAL, CROWD_EXTRACT_ROOT, CROWD_ZIP.
PROJECT = pathlib.Path(os.environ.get("CROWD_PROJECT", "/content/drive/MyDrive/crowd_density_project"))
LOCAL_DATA = pathlib.Path(os.environ.get("CROWD_LOCAL", "/content/data"))
EXTRACT_ROOT = pathlib.Path(os.environ.get("CROWD_EXTRACT_ROOT", str(LOCAL_DATA / "shanghaitech_raw")))
ZIP_PATH = pathlib.Path(os.environ.get("CROWD_ZIP", str(PROJECT / "data_raw" / "ShanghaiTech_Crowd_Counting_Dataset.zip")))
PROCESSED = PROJECT / "processed"


def load_points(mat_path):
    """Return (points[N,2] float64 as x,y ; stored count or None) from a ShanghaiTech GT .mat file."""
    m = loadmat(str(mat_path))
    rec = m["image_info"][0, 0][0, 0]
    try:
        loc, num = rec["location"], rec["number"]
    except (ValueError, IndexError, KeyError):
        loc, num = rec[0], rec[1]
    pts = np.asarray(loc, dtype=np.float64).reshape(-1, 2)
    try:
        num = int(round(float(np.squeeze(num))))
    except Exception:
        num = None
    return pts, num


def ensure_extracted(zip_path=ZIP_PATH, extract_root=EXTRACT_ROOT):
    """Extract the Drive copy of the dataset to fast local disk if this session has not done so."""
    extract_root = pathlib.Path(extract_root)
    if not any(extract_root.rglob("*.mat")):
        if not pathlib.Path(zip_path).exists():
            raise FileNotFoundError(f"{zip_path} not found. Run Stage 2.1 first.")
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_root)
    return extract_root


def load_manifest(project=PROJECT):
    return pd.read_csv(pathlib.Path(project) / "results" / "dataset_manifest.csv")


def load_split(project=PROJECT):
    return json.loads((pathlib.Path(project) / "splits" / "val_split_seed2026.json").read_text())


def subset(manifest, split_def, part, which, allow_test=False):
    """Rows of the manifest for part 'A'/'B' and which in {'train','val','test'}.

    The test set is locked: it can only be requested with allow_test=True, which only the
    final-evaluation stage is allowed to pass.
    """
    m = manifest[manifest.part == part]
    if which == "test":
        if not allow_test:
            raise PermissionError("Test set is locked. Only final evaluation may pass allow_test=True.")
        return m[m.split == "test"].reset_index(drop=True)
    if which not in ("train", "val"):
        raise ValueError(f"unknown subset {which!r}")
    names = set(split_def[part][which])
    out = m[(m.split == "train") & m.image.isin(names)].reset_index(drop=True)
    if len(out) != len(names):
        raise RuntimeError(f"Split file lists {len(names)} images for {part}/{which}, manifest has {len(out)}")
    return out
