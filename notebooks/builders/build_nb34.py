import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 3 — Density-map generation · Stage 4 — Visual verification

**Runtime:** T4 GPU is not required for this notebook (CPU is fine), but using the GPU runtime is harmless.

**What this notebook does**
1. Saves the project code (`crowdlib`) to your Drive, so every later notebook imports the same tested code.
2. Runs unit tests on the density-map functions.
3. Cleans the head points (clips the few out-of-bounds points), computes Gaussian widths (sigmas), saves them to Drive.
4. Renders full-resolution density maps for **train + val only** (test images are never rendered) to local disk and checks every map sums to its head count.
5. Shows density maps over images so you can confirm they look right.

Run cells in order. Copy the final report back to the chat.
""")

md("## 3.0 — Mount Drive and create the code folder")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
print("Code folder ready:", "{CODE_DIR}")
''')

md("## 3.0b — Write the `crowdlib` package to Drive\nThese cells only save files; nothing runs yet. Re-running them is harmless (same content is written again).")
for name in ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py"]:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 3.0c — Import the package, re-extract the dataset if needed, load manifest and split, run unit tests")
code(r'''
import sys, importlib
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
import crowdlib.common, crowdlib.density, crowdlib.prep, crowdlib.selftest
for m in (crowdlib.common, crowdlib.density, crowdlib.prep, crowdlib.selftest):
    importlib.reload(m)
from crowdlib.common import ensure_extracted, load_manifest, load_split, subset, PROJECT
from crowdlib.density import KERNEL_CONFIG, sum_pool
from crowdlib import prep, selftest

ensure_extracted()
manifest, split_def = load_manifest(), load_split()
print("Manifest rows:", len(manifest))
for p in "AB":
    print(f"Part {p}: train {len(subset(manifest, split_def, p, 'train'))} | val {len(subset(manifest, split_def, p, 'val'))}")
try:
    subset(manifest, split_def, "A", "test")
    print("WARNING: test guard did not trigger")
except PermissionError:
    print("Test-set guard active (test images cannot be loaded without allow_test=True)")
selftest.run()
''')

md("""
## 3.1 — Clean points and compute sigmas (saved to Drive, built once)

**Kernel choice (documented for the paper):**
- Part A: geometry-adaptive sigma = 0.3 × mean distance to the 3 nearest heads (MCNN, CVPR 2016), floor 1 px.
- Part B: fixed sigma = 15 px.

This follows CSRNet's protocol. These maps are only the target for the pixel-wise L2 models; DM-Count uses the points directly.

Out-of-bounds points are clipped to the image edge, so the head count is unchanged.
""")
code(r'''
import json
for p in "AB":
    stats = prep.build_points(manifest, split_def, p)
    print(json.dumps(stats, indent=1))
''')

md("## 3.2 — Render density maps to local disk and verify mass conservation\nFirst run in a session renders the maps (expect roughly 1–5 minutes in total). Later runs in the same session only re-check them.")
code(r'''
cache_stats = {}
for p in "AB":
    cache_stats[p] = prep.ensure_density_cache(manifest, split_def, p)
    assert cache_stats[p]["max_abs_sum_error"] < 1e-2, "A density map does not sum to its head count; stop and report."
print("All train/val density maps sum to their head counts.")
''')

md("""
## 4.1 — Visual verification of ground-truth density maps

For each part, two training images: **left** the photo with head points, **middle** the density map over the photo, **right** the map summed into 8×8 blocks (the resolution the models will predict).

Check that blobs sit on heads, that Part A blobs get smaller in dense, distant regions, and that the three counts in each title agree.
""")
code(r'''
import numpy as np, matplotlib.pyplot as plt
rng = np.random.default_rng(1)
fig, axes = plt.subplots(4, 3, figsize=(16, 18))
row = 0
for p in "AB":
    tr = subset(manifest, split_def, p, "train")
    pcache = prep.load_points_cache(p)
    for idx in rng.choice(len(tr), 2, replace=False):
        r = tr.iloc[idx]
        img = prep.load_image_rgb(r.img_path)
        D = np.load(prep.density_dir(p) / (pathlib.Path(r.image).stem + ".npy"))
        P = sum_pool(D, 8)
        pts, sig = pcache[r.image]
        ax = axes[row]
        ax[0].imshow(img); ax[0].scatter(pts[:, 0], pts[:, 1], s=3, c="red")
        ax[0].set_title(f"Part {p} {r.image}: annotated {r['count']}")
        ax[1].imshow(img); ax[1].imshow(D, cmap="jet", alpha=0.55)
        ax[1].set_title(f"density map, sum = {D.sum():.2f}")
        ax[2].imshow(P, cmap="jet")
        ax[2].set_title(f"8x8 sum-pooled {P.shape}, sum = {P.sum():.2f}")
        for a in ax: a.axis("off")
        row += 1
plt.tight_layout()
out = PROJECT / "figures" / "stage4_density_maps.png"
plt.savefig(out, dpi=100); plt.show()
print("Saved", out)
''')

md("## 4.2 — Sigma distribution (Part A, adaptive kernels)\nVery small sigmas should occur in dense crowds; large ones in sparse regions. A huge spike at exactly 1.0 px (the floor) would mean duplicated annotations and is worth reporting.")
code(r'''
cA = prep.load_points_cache("A")
allsig = np.concatenate([s for _, s in cA.values()])
pct = np.percentile(allsig, [1, 5, 25, 50, 75, 95, 99]).round(2)
at_floor = float((allsig <= 1.0 + 1e-6).mean() * 100)
print("Part A sigma percentiles [1,5,25,50,75,95,99]:", pct)
print(f"Share of heads at the 1-px floor: {at_floor:.2f}%")
plt.figure(figsize=(7, 3.5))
plt.hist(allsig, bins=100, range=(0, np.percentile(allsig, 99.5)))
plt.xlabel("sigma (px)"); plt.ylabel("heads"); plt.title("Part A adaptive sigma (train + val)")
plt.tight_layout()
out = PROJECT / "figures" / "stage4_sigma_hist_partA.png"
plt.savefig(out, dpi=110); plt.show()
print("Saved", out)
''')

md("## Report back\nCopy everything this cell prints into the chat, and say whether the 4.1 figure looked right.")
code(r'''
print("=== STAGE 3-4 REPORT ===")
for p in "AB":
    meta = json.loads(prep.points_file(p).with_suffix(".json").read_text())
    print(f"Part {p}: images {meta.get('images')} | points {meta.get('points')} | clipped {meta.get('points_clipped')} "
          f"| max clip {meta.get('max_clip_distance_px')} px")
    print(f"         density cache: {cache_stats[p]['images']} maps, max |sum-count| = {cache_stats[p]['max_abs_sum_error']:.2e}, "
          f"{cache_stats[p]['seconds']} s")
print("Part A sigma percentiles:", pct, "| at floor:", f"{at_floor:.2f}%")
print("Density figure looked correct? -> tell me yes/no")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage3_4_Density_Maps.ipynb"))
print("cells:", len(cells))
