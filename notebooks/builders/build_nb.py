import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Crowd Density Estimation — Stage 1 (Environment) and Stage 2 (Dataset)

**Runtime:** Colab → *Runtime → Change runtime type → T4 GPU* before running anything.

**Every new Colab session:** re-run cells 1.1, 1.2 and 2.2 (the dataset zip lives on Drive; it is re-extracted to fast local disk each session).

Run cells **in order**. After the last cell, copy its printed report back to the chat.
""")

md("## Stage 1.1 — Confirm a GPU is attached")
code(r'''
import subprocess, sys, platform
print("Python  :", sys.version.split()[0])
print("Platform:", platform.platform())
try:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.strip()
    print("GPU     :", gpu)
except Exception as e:
    print("NO GPU DETECTED. Go to Runtime > Change runtime type > T4 GPU, then re-run this cell.")
    print("Details:", e)
''')

md("## Stage 1.2 — Mount Google Drive and create the project folders\nEverything that must survive a disconnect (dataset zip, splits, checkpoints, logs, results) lives on Drive.")
code(r'''
from google.colab import drive
drive.mount("/content/drive")

import pathlib
PROJECT = pathlib.Path("/content/drive/MyDrive/crowd_density_project")
for sub in ["data_raw", "splits", "checkpoints", "logs", "results", "figures", "env"]:
    (PROJECT / sub).mkdir(parents=True, exist_ok=True)

LOCAL_DATA = pathlib.Path("/content/data")      # fast local disk, rebuilt every session
LOCAL_DATA.mkdir(exist_ok=True)

print("Project folder:", PROJECT)
print("Sub-folders   :", sorted(p.name for p in PROJECT.iterdir()))
''')

md("## Stage 1.3 — Install extras and record the exact software environment\nColab's preinstalled PyTorch is used as-is; its versions are recorded so the paper can report them.")
code(r'''
import subprocess, sys, json, datetime
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fvcore"], check=True)

import torch, torchvision, numpy as np, scipy, matplotlib, PIL, pandas as pd
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
info = {
    "timestamp": stamp,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda_runtime": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "pandas": pd.__version__,
    "matplotlib": matplotlib.__version__,
    "pillow": PIL.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
try:
    import fvcore
    info["fvcore"] = getattr(fvcore, "__version__", "installed")
except ImportError:
    info["fvcore"] = "NOT INSTALLED"
print(json.dumps(info, indent=2))

assert torch.cuda.is_available(), "CUDA not available: switch the runtime to T4 GPU and restart."
a = torch.randn(2048, 2048, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("CUDA matmul OK:", tuple(b.shape), "| all finite:", bool(torch.isfinite(b).all()))

(PROJECT / "env" / f"env_{stamp}.json").write_text(json.dumps(info, indent=2))
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
(PROJECT / "env" / f"pip_freeze_{stamp}.txt").write_text(freeze)
print("Environment snapshot saved to", PROJECT / "env")
''')

md("""
## Stage 2.1 — Download ShanghaiTech (one time) and fingerprint it

**Source:** official repository `github.com/desenzhou/ShanghaiTechDataset` (MCNN, CVPR 2016), Dropbox link updated 2024.
The zip is downloaded to local disk, validated, then copied to Drive so you never download it again.

**If the automatic download fails:** open the Dropbox link in a browser, download `ShanghaiTech_Crowd_Counting_Dataset.zip`, upload it to
`MyDrive/crowd_density_project/data_raw/` with exactly that name, and re-run this cell.
""")
code(r'''
import hashlib, zipfile, shutil, subprocess

DATA_URL = ("https://www.dropbox.com/scl/fi/dkj5kulc9zj0rzesslck8/"
            "ShanghaiTech_Crowd_Counting_Dataset.zip?rlkey=ymbcj50ac04uvqn8p49j9af5f&dl=1")
ZIP_PATH = PROJECT / "data_raw" / "ShanghaiTech_Crowd_Counting_Dataset.zip"

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

if ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH):
    print("Zip already on Drive, skipping download.")
else:
    tmp = pathlib.Path("/content/shtech_download.zip")
    print("Downloading (about 330 MB)...")
    r = subprocess.run(["wget", "-q", "-O", str(tmp), DATA_URL])
    if r.returncode != 0 or not tmp.exists() or not zipfile.is_zipfile(tmp):
        size = tmp.stat().st_size if tmp.exists() else 0
        raise RuntimeError(
            f"Download failed or the file is not a zip (got {size/1e6:.2f} MB; Dropbox may have returned a web page). "
            "Use the manual fallback described above this cell.")
    shutil.copy(tmp, ZIP_PATH)
    print("Copied to Drive:", ZIP_PATH)

size_mb = ZIP_PATH.stat().st_size / 1e6
digest = sha256(ZIP_PATH)
print(f"Zip size: {size_mb:.1f} MB")
print("SHA-256 :", digest)

hash_file = PROJECT / "data_raw" / "sha256.txt"
if hash_file.exists():
    ref = hash_file.read_text().split()[0]
    print("Matches the recorded hash:" , ref == digest)
    if ref != digest:
        print("WARNING: the zip changed since it was first recorded. Do not mix results from different copies.")
else:
    hash_file.write_text(f"{digest}  {ZIP_PATH.name}\n")
    print("First download: hash recorded in", hash_file)
''')

md("## Stage 2.2 — Extract to local disk and locate Part A / Part B\nThe code searches for the folders instead of assuming a layout, because mirrors of this dataset use slightly different folder names.")
code(r'''
import zipfile
EXTRACT_ROOT = LOCAL_DATA / "shanghaitech_raw"
if not any(EXTRACT_ROOT.rglob("*.mat")):
    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(EXTRACT_ROOT)
else:
    print("Already extracted in this session.")

def locate_part(tag):
    cands = sorted(
        p for p in EXTRACT_ROOT.rglob(f"part_{tag}*")
        if p.is_dir() and "__MACOSX" not in p.parts
        and (p / "train_data").is_dir() and (p / "test_data").is_dir())
    if len(cands) != 1:
        top = sorted(str(p.relative_to(EXTRACT_ROOT)) for p in EXTRACT_ROOT.iterdir())
        raise RuntimeError(f"Expected exactly one part_{tag} folder with train_data/test_data, found {cands}. "
                           f"Top-level entries: {top}")
    return cands[0]

def locate_split(part_dir, split):
    sd = part_dir / f"{split}_data"
    img_dir = sd / "images"
    gt_dirs = [d for d in sd.iterdir() if d.is_dir() and d.name.lower().replace("_", "-") == "ground-truth"]
    if not img_dir.is_dir() or len(gt_dirs) != 1:
        raise RuntimeError(f"Unexpected layout in {sd}: {[d.name for d in sd.iterdir()]}")
    return img_dir, gt_dirs[0]

PARTS = {tag: locate_part(tag) for tag in "AB"}
for tag, pdir in PARTS.items():
    for split in ("train", "test"):
        img_dir, gt_dir = locate_split(pdir, split)
        print(f"Part {tag} {split:5s}: {len(list(img_dir.glob('*.jpg'))):4d} jpg | "
              f"{len(list(gt_dir.glob('*.mat'))):4d} mat | {img_dir.relative_to(EXTRACT_ROOT)}")
''')

md("""
## Stage 2.3 — Parse annotations and run integrity checks

Each `GT_IMG_k.mat` stores head points as an N×2 array of (x, y) pixel coordinates in `image_info → location`, plus a stored count in `number`.
Checks: expected image counts, every image has a GT file, every image decodes, the stored count equals the number of points,
all coordinates are finite, and how many points fall outside the image (a few slightly out-of-bounds points are known to occur and are clipped later; we only count them here).
""")
code(r'''
import numpy as np, pandas as pd
from scipy.io import loadmat
from PIL import Image

def load_points(mat_path):
    """Return (points[N,2] as float64 x,y ; stored count or None) from a ShanghaiTech GT .mat file."""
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

EXPECTED = {("A", "train"): 300, ("A", "test"): 182, ("B", "train"): 400, ("B", "test"): 316}
rows, problems = [], []
for tag, pdir in PARTS.items():
    for split in ("train", "test"):
        img_dir, gt_dir = locate_split(pdir, split)
        imgs = sorted(img_dir.glob("IMG_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
        if len(imgs) != EXPECTED[(tag, split)]:
            problems.append(f"Part {tag} {split}: {len(imgs)} images, expected {EXPECTED[(tag, split)]}")
        for ip in imgs:
            gp = gt_dir / f"GT_{ip.stem}.mat"
            if not gp.exists():
                problems.append(f"Missing GT for {ip.name} (Part {tag} {split})")
                continue
            try:
                with Image.open(ip) as im:
                    w, h, mode = im.width, im.height, im.mode
                    im.load()
            except Exception as e:
                problems.append(f"Unreadable image {ip}: {e}")
                continue
            pts, num = load_points(gp)
            n = len(pts)
            if not np.isfinite(pts).all():
                problems.append(f"Non-finite coordinates in {gp.name}")
            if num is not None and num != n:
                problems.append(f"{gp.name}: stored count {num} != {n} points")
            oob = int(((pts[:, 0] < 0) | (pts[:, 0] >= w) | (pts[:, 1] < 0) | (pts[:, 1] >= h)).sum()) if n else 0
            rows.append(dict(part=tag, split=split, image=ip.name, width=w, height=h, mode=mode,
                             count=n, stored_count=num, out_of_bounds=oob,
                             img_path=str(ip.relative_to(EXTRACT_ROOT)), gt_path=str(gp.relative_to(EXTRACT_ROOT))))

manifest = pd.DataFrame(rows)
summary = manifest.groupby(["part", "split"]).agg(
    images=("image", "count"), people=("count", "sum"),
    min_count=("count", "min"), mean_count=("count", "mean"), max_count=("count", "max"),
    mean_w=("width", "mean"), mean_h=("height", "mean"),
    non_rgb=("mode", lambda s: int((s != "RGB").sum())), oob_points=("out_of_bounds", "sum")).round(1)
per_part = manifest.groupby("part").agg(images=("image", "count"), people=("count", "sum"),
                                        min_count=("count", "min"), mean_count=("count", "mean"),
                                        max_count=("count", "max")).round(1)
pd.set_option("display.width", 200)
print(summary, "\n")
print(per_part, "\n")
print("Published reference (whole part): A = 482 images, 241,677 people, min 33, max 3,139, mean ~501;"
      " B = 716 images, 88,488 people, min 9, max 578, mean ~123")
print("\nPROBLEMS:", problems if problems else "none")

manifest.to_csv(PROJECT / "results" / "dataset_manifest.csv", index=False)
summary.to_csv(PROJECT / "results" / "dataset_summary_by_split.csv")
per_part.to_csv(PROJECT / "results" / "dataset_summary_by_part.csv")
print("Saved manifest and summaries to", PROJECT / "results")
''')

md("""
## Stage 2.4 — Create the fixed validation split (created once, never regenerated)

ShanghaiTech has no official validation set. We hold out 30 of 300 Part A and 40 of 400 Part B **training** images.
Stratified by crowd count: training images are sorted by count, cut into equal-size chunks, and one image is drawn per chunk (seed 2026),
so validation covers sparse to dense scenes. The test set is never touched here.
If the split file already exists on Drive it is loaded and verified, not recreated.
""")
code(r'''
import json
SPLIT_FILE = PROJECT / "splits" / "val_split_seed2026.json"
VAL_SIZE = {"A": 30, "B": 40}
SEED = 2026

if SPLIT_FILE.exists():
    split_def = json.loads(SPLIT_FILE.read_text())
    print("Loaded EXISTING split file (not regenerated):", SPLIT_FILE)
else:
    rng = np.random.default_rng(SEED)
    split_def = {"seed": SEED, "method": "count-stratified: sort train by count, equal chunks, 1 random image per chunk"}
    for tag, k in VAL_SIZE.items():
        tr = manifest[(manifest.part == tag) & (manifest.split == "train")].sort_values(["count", "image"])
        chunks = np.array_split(tr["image"].to_numpy(), k)
        val = sorted((str(rng.choice(c)) for c in chunks), key=lambda s: int(s.split("_")[1].split(".")[0]))
        trn = sorted(set(tr["image"]) - set(val), key=lambda s: int(s.split("_")[1].split(".")[0]))
        split_def[tag] = {"train": trn, "val": val}
    SPLIT_FILE.write_text(json.dumps(split_def, indent=1))
    print("Created NEW split file:", SPLIT_FILE)

for tag in "AB":
    trn, val = split_def[tag]["train"], split_def[tag]["val"]
    official_train = set(manifest[(manifest.part == tag) & (manifest.split == "train")]["image"])
    official_test = set(manifest[(manifest.part == tag) & (manifest.split == "test")]["image"])
    assert not set(trn) & set(val), "train/val overlap"
    assert set(trn) | set(val) == official_train, "split does not cover the official training set exactly"
    c = manifest[(manifest.part == tag) & (manifest.split == "train")].set_index("image")["count"]
    print(f"Part {tag}: train {len(trn)} | val {len(val)} | "
          f"mean count train {c[trn].mean():.1f} vs val {c[val].mean():.1f} | "
          f"median train {c[trn].median():.0f} vs val {c[val].median():.0f}")
print("No test images in train/val: by construction (only official training images are used).")
''')

md("## Stage 2.5 — Visual check of annotations\nRed dots should sit on people's heads. If they are shifted or scattered, the coordinate parsing is wrong; stop and report it.")
code(r'''
import matplotlib.pyplot as plt
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for row, tag in enumerate("AB"):
    sub = manifest[(manifest.part == tag) & (manifest.split == "train")]
    for col, idx in enumerate(rng.choice(len(sub), 2, replace=False)):
        r = sub.iloc[idx]
        img = Image.open(EXTRACT_ROOT / r.img_path).convert("RGB")
        pts, _ = load_points(EXTRACT_ROOT / r.gt_path)
        ax = axes[row, col]
        ax.imshow(img)
        ax.scatter(pts[:, 0], pts[:, 1], s=4, c="red")
        ax.set_title(f"Part {tag} train {r.image}: {r['count']} people")
        ax.axis("off")
plt.tight_layout()
out = PROJECT / "figures" / "stage2_annotation_overlay.png"
plt.savefig(out, dpi=110)
plt.show()
print("Saved", out)
''')

md("## Report back\nCopy everything this cell prints into the chat.")
code(r'''
print("=== STAGE 1-2 REPORT ===")
print("GPU:", info.get("gpu"), "| torch", info["torch"], "| torchvision", info["torchvision"], "| CUDA", info["cuda_runtime"])
print("Zip MB:", round(size_mb, 1), "| sha256:", digest[:16], "...")
print(summary.to_string())
print("Problems:", problems if problems else "none")
for tag in "AB":
    print(f"Split {tag}: train {len(split_def[tag]['train'])} / val {len(split_def[tag]['val'])}")
print("Overlay figure looked correct? -> tell me yes/no")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage1_2_Environment_and_Dataset.ipynb"))
print("cells:", len(cells))
