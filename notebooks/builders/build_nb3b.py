import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 3b — Out-of-bounds annotation fix (density maps v2)

**Why this notebook exists:** the Stage 3 report showed annotated points up to **3,646 px** (Part A) and **367 px** (Part B) outside their images.
Those are annotation errors, not boundary heads. The v1 maps clipped them to the image edge, creating false heads.

**New policy (v2):**
- Points at most **10 px** outside the image → clipped to the edge (people at the border).
- Points further out → **dropped from training targets** and logged by image.
- **Evaluation keeps the official annotated count** (all points), so our MAE/RMSE stay comparable with published numbers.

Steps: update the code on Drive → diagnose out-of-bounds points across the whole dataset → rebuild points and maps as v2 → re-check visually.
The v1 files stay on Drive but are no longer used (v2 files have different names).
""")

md("## 0 — Mount Drive")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
''')

md("## 0b — Write the updated `crowdlib` package to Drive (replaces the Stage 3 version)")
for name in ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py"]:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 0c — Import, extract if needed, run the unit tests (expect 8 passed)")
code(r'''
import sys, importlib, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
import crowdlib.common, crowdlib.density, crowdlib.prep, crowdlib.selftest
for m in (crowdlib.common, crowdlib.density, crowdlib.prep, crowdlib.selftest):
    importlib.reload(m)
from crowdlib.common import ensure_extracted, load_manifest, load_split, subset, load_points, PROJECT, EXTRACT_ROOT
from crowdlib.density import KERNEL_CONFIG, sum_pool
from crowdlib import prep, selftest
ensure_extracted()
manifest, split_def = load_manifest(), load_split()
print("Kernel config version:", KERNEL_CONFIG["version"], "| OOB tolerance:", KERNEL_CONFIG["oob_tolerance_px"], "px")
selftest.run()
''')

md("""
## 1 — Diagnose out-of-bounds points (all splits)

Reads annotation **coordinates only** for every image, test included. Test pixels are never loaded, and this is data-quality reporting, not model selection.
The bucket table tells us whether the 10 px tolerance separates boundary heads from errors: we expect many points in the 0–10 px buckets and only a handful far away.
""")
code(r'''
import pandas as pd
pd.set_option("display.width", 200)
oob_df, oob_summary = prep.oob_report(manifest)
print("Out-of-bounds points by distance bucket (px):")
print(oob_summary, "\n")
far = oob_df[oob_df.dist_px > KERNEL_CONFIG["oob_tolerance_px"]].sort_values("dist_px", ascending=False)
print(f"Points beyond the {KERNEL_CONFIG['oob_tolerance_px']} px tolerance: {len(far)}")
print(far[["part", "split", "image", "width", "height", "x", "y", "dist_px"]].to_string(index=False))
oob_df.to_csv(PROJECT / "results" / "annotation_out_of_bounds_points.csv", index=False)
print("\nSaved full list to", PROJECT / "results" / "annotation_out_of_bounds_points.csv")
''')

md("## 2 — Look at the worst training-set cases\nThe green box is the image boundary. If the far point is clearly not a head inside the photo, dropping it is correct.")
code(r'''
import numpy as np, matplotlib.pyplot as plt
far_train = far[far.split == "train"].drop_duplicates("image").head(2)
if len(far_train) == 0:
    print("No far out-of-bounds points in the training set.")
else:
    fig, axes = plt.subplots(1, len(far_train), figsize=(8 * len(far_train), 6), squeeze=False)
    for ax, r in zip(axes[0], far_train.itertuples()):
        m = manifest[(manifest.part == r.part) & (manifest.split == "train") & (manifest.image == r.image)].iloc[0]
        img = prep.load_image_rgb(m.img_path)
        pts, _ = load_points(EXTRACT_ROOT / m.gt_path)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((0, 0), m.width, m.height, fill=False, ec="lime", lw=2))
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c="red")
        ax.scatter([r.x], [r.y], s=120, facecolors="none", edgecolors="yellow", lw=2)
        ax.set_xlim(min(-20, pts[:, 0].min() - 20), max(m.width + 20, pts[:, 0].max() + 20))
        ax.set_ylim(max(m.height + 20, pts[:, 1].max() + 20), min(-20, pts[:, 1].min() - 20))
        ax.set_title(f"Part {r.part} {r.image}: point ({r.x}, {r.y}) is {r.dist_px} px outside")
    plt.tight_layout()
    out = PROJECT / "figures" / "stage3b_far_oob_examples.png"
    plt.savefig(out, dpi=100); plt.show()
    print("Saved", out)
''')

md("## 3 — Rebuild points + sigmas (v2) and density maps (v2), then verify sums")
code(r'''
build_stats, cache_stats = {}, {}
for p in "AB":
    build_stats[p] = prep.build_points(manifest, split_def, p)
    s = build_stats[p]
    print(f"Part {p}: raw {s.get('points_raw')} | kept {s.get('points_kept')} | clipped {s.get('points_clipped')} "
          f"| dropped {s.get('points_dropped')} | max clip {s.get('max_clip_distance_px')} px")
    print("   dropped by image:", s.get("dropped_by_image"))
for p in "AB":
    cache_stats[p] = prep.ensure_density_cache(manifest, split_def, p)
    assert cache_stats[p]["max_abs_sum_error"] < 1e-2, "A density map does not sum to its kept head count; stop and report."
print("All v2 maps sum to their kept head counts.")
''')

md("## 4 — Visual re-check of v2 density maps\nSame layout as Stage 4.1. Blobs should sit on heads; the counts in each title should agree.")
code(r'''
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
        pts, _ = pcache[r.image]
        ax = axes[row]
        ax[0].imshow(img); ax[0].scatter(pts[:, 0], pts[:, 1], s=3, c="red")
        ax[0].set_title(f"Part {p} {r.image}: kept points {len(pts)} (annotated {r['count']})")
        ax[1].imshow(img); ax[1].imshow(D, cmap="jet", alpha=0.55)
        ax[1].set_title(f"density map, sum = {D.sum():.2f}")
        ax[2].imshow(P, cmap="jet")
        ax[2].set_title(f"8x8 sum-pooled {P.shape}, sum = {P.sum():.2f}")
        for a in ax: a.axis("off")
        row += 1
plt.tight_layout()
out = PROJECT / "figures" / "stage4_density_maps_v2.png"
plt.savefig(out, dpi=100); plt.show()
print("Saved", out)
''')

md("## Report back\nCopy everything this cell prints, and answer the two yes/no questions in the chat.")
code(r'''
print("=== STAGE 3b REPORT ===")
print("OOB buckets (part, split) x distance:")
print(oob_summary.to_string())
print(f"Far points (> {KERNEL_CONFIG['oob_tolerance_px']} px): {len(far)} total | in train: {int((far.split == 'train').sum())} | in test: {int((far.split == 'test').sum())}")
print("Largest 5 distances:", far.dist_px.head(5).tolist())
for p in "AB":
    s = build_stats[p]
    print(f"Part {p} v2: raw {s.get('points_raw')} | kept {s.get('points_kept')} | clipped {s.get('points_clipped')} "
          f"| dropped {s.get('points_dropped')} | max clip {s.get('max_clip_distance_px')} px | "
          f"max |sum-kept| {cache_stats[p]['max_abs_sum_error']:.1e}")
print("Q1: Did the far points in figure 2 look like annotation errors (not real heads)? yes/no")
print("Q2: Did the v2 density maps in figure 4 sit on heads? yes/no")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage3b_OOB_Fix_v2.ipynb"))
print("cells:", len(cells))
