import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 5 — Data pipeline and CSRNet baseline (pipeline checks + overfit smoke test)

**Runtime: T4 GPU required** (Runtime → Change runtime type → T4 GPU).

**Goal:** prove the full training path works *before* spending GPU hours:
1. PyTorch datasets return correct crops, targets and head points; the test set stays locked.
2. The data loader is fast enough for training on Colab.
3. CSRNet is built exactly as published (parameter count) with documented ImageNet weights.
4. **Overfit smoke test:** CSRNet must be able to memorise 8 fixed training crops. If it cannot, something in the data, targets, loss or model is broken.

Nothing in this notebook is a result for the paper. No validation or test numbers are produced here.
""")

md("## 0 — Mount Drive and write the full `crowdlib` package (adds `data.py` and `models.py`)")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
''')
for name in ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py"]:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 5.1 — Import, restore this session's data (extract + v2 density cache), unit tests")
code(r'''
import sys, importlib, time, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
import crowdlib
mods = ["common", "density", "prep", "selftest", "data", "models"]
for n in mods:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib.common import ensure_extracted, load_manifest, load_split, PROJECT
from crowdlib.density import KERNEL_CONFIG
from crowdlib import prep, selftest
from crowdlib.data import CrowdDataset, train_collate, worker_init_fn, IMAGENET_MEAN, IMAGENET_STD
from crowdlib.models import CSRNet, count_params
import numpy as np, torch, matplotlib.pyplot as plt

ensure_extracted()
manifest, split_def = load_manifest(), load_split()
print("Kernel config:", KERNEL_CONFIG["version"])
for p in "AB":
    prep.ensure_density_cache(manifest, split_def, p)   # renders only if this is a new Colab session
selftest.run()
assert torch.cuda.is_available(), "Switch the runtime to T4 GPU."
DEVICE = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
''')

md("""
## 5.2 — Dataset checks

- Sizes must be 270 / 30 (Part A train / val) and 360 / 40 (Part B).
- Each training sample: image 3×512×512, density target 1×64×64 (512 / 8), head points inside the crop.
- The density-target sum and the number of points in a crop should be close but **not identical**: Gaussian mass spills across the crop border. Large gaps (more than a few heads) would indicate a misalignment.
- Validation images come whole, padded to a multiple of 8, with the official annotated count.
- Creating a test dataset without `allow_test=True` must fail.
""")
code(r'''
ds = {(p, w): CrowdDataset(manifest, split_def, p, w, crop=512, stride=8, seed=0) for p in "AB" for w in ("train", "val")}
for (p, w), d in ds.items():
    print(f"Part {p} {w:5s}: {len(d)} images")

gaps = []
for p in "AB":
    d = ds[(p, "train")]
    for i in range(0, len(d), max(1, len(d) // 40)):
        s = d[i]
        assert s["image"].shape == (3, 512, 512) and s["density"].shape == (1, 64, 64), (s["image"].shape, s["density"].shape)
        if len(s["points"]):
            assert (s["points"] >= 0).all() and (s["points"] < 512).all()
        gaps.append((p, s["name"], float(s["density"].sum()), len(s["points"])))
g = np.array([abs(a - b) for _, _, a, b in gaps])
print(f"\n{len(gaps)} training crops checked | |density sum - points in crop|: median {np.median(g):.2f}, max {g.max():.2f}")

v = ds[("A", "val")][0]
print("Val sample:", tuple(v["image"].shape), "| official count", v["count"], "| original size", v["orig_hw"])
assert v["image"].shape[1] % 8 == 0 and v["image"].shape[2] % 8 == 0
try:
    CrowdDataset(manifest, split_def, "A", "test")
    print("WARNING: test guard did NOT trigger")
except PermissionError:
    print("Test guard OK: test set cannot be loaded without allow_test=True")

small = manifest[(manifest.part == "A") & (manifest.split == "train")].sort_values("height").iloc[0]
print(f"Smallest Part A training image: {small.image} {small.height}x{small.width} (padded with zeros to >= 512 for cropping)")
''')

md("### 5.2b — Visual check of training crops\nRed dots = head points in the crop; right = 64×64 density target. Both should line up with the people.")
code(r'''
def denorm(x):
    return np.clip(x.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN, 0, 1)

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for col, (p, i) in enumerate([("A", 3), ("A", 50), ("B", 7), ("B", 120)]):
    s = ds[(p, "train")][i]
    axes[0, col].imshow(denorm(s["image"]))
    if len(s["points"]):
        axes[0, col].scatter(s["points"][:, 0], s["points"][:, 1], s=4, c="red")
    axes[0, col].set_title(f"Part {p} {s['name']} crop: {len(s['points'])} pts")
    axes[1, col].imshow(s["density"][0], cmap="jet")
    axes[1, col].set_title(f"target 64x64, sum {float(s['density'].sum()):.1f}")
    for a in axes[:, col]: a.axis("off")
plt.tight_layout()
out = PROJECT / "figures" / "stage5_training_crops.png"
plt.savefig(out, dpi=90); plt.show(); print("Saved", out)
''')

md("## 5.3 — Data-loader speed (one pass over Part A training images)\nThis sets how long an epoch takes before any model computation.")
code(r'''
dl = torch.utils.data.DataLoader(ds[("A", "train")], batch_size=8, shuffle=True, num_workers=2,
                                 collate_fn=train_collate, worker_init_fn=worker_init_fn, drop_last=True)
t0 = time.time(); nb = 0
for b in dl:
    nb += 1
loader_sec = time.time() - t0
print(f"Part A train: {nb} batches of 8 in {loader_sec:.1f} s  ({loader_sec / nb:.2f} s/batch, data loading only)")
''')

md("""
## 5.4 — CSRNet: architecture check, pretrained weights, GPU memory

Expected parameter count: **16,263,489** (CSRNet paper reports 16.26M).
Front-end weights: torchvision `VGG16_Weights.IMAGENET1K_V1` (downloaded automatically).
""")
code(r'''
model = CSRNet(pretrained=True).to(DEVICE)
n_params = count_params(model)
print(f"CSRNet parameters: {n_params:,}  (expected 16,263,489)")
print("Pretrained source:", model.pretrained_source)
assert n_params == 16_263_489, "Parameter count differs from the published CSRNet; stop and report."

x = torch.randn(1, 3, 512, 512, device=DEVICE)
with torch.no_grad():
    print("Output shape for 1x3x512x512:", tuple(model(x).shape), "(expected (1, 1, 64, 64))")

torch.cuda.reset_peak_memory_stats()
model.train()
xb = torch.randn(4, 3, 512, 512, device=DEVICE)
loss = model(xb).sum(); loss.backward()
torch.cuda.synchronize()
peak_gb = torch.cuda.max_memory_allocated() / 1e9
print(f"Peak GPU memory, training step batch 4 @512x512 (FP32): {peak_gb:.2f} GB of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
model.zero_grad(set_to_none=True); del xb, loss; torch.cuda.empty_cache()
''')

md("""
## 5.5 — Overfit smoke test (pipeline check, NOT a result)

Train CSRNet with the pixel-wise L2 loss on **8 fixed training crops** from Part A for 300 iterations.
A working pipeline drives the training loss down sharply and the count error on these same 8 crops toward zero.
**Pass criteria:** loss falls by more than 80% and the mean count error on the 8 crops falls by more than 70%.
Takes about 2–4 minutes on a T4.
""")
code(r'''
torch.manual_seed(0)
fixed = CrowdDataset(manifest, split_def, "A", "train", crop=512, stride=8, seed=123)
batch = train_collate([fixed[i] for i in range(8)])
X, Y = batch["image"].to(DEVICE), batch["density"].to(DEVICE)
true_counts = Y.sum(dim=(1, 2, 3))

model = CSRNet(pretrained=True).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-5)

def count_err():
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(X[i:i + 4]) for i in range(0, 8, 4)]).sum(dim=(1, 2, 3))
    model.train()
    return (pred - true_counts).abs().mean().item(), pred

err0, pred0 = count_err()
losses, t0 = [], time.time()
for it in range(300):
    for j in range(0, 8, 4):                       # two micro-batches of 4 to stay within T4 memory
        out = model(X[j:j + 4])
        loss = ((out - Y[j:j + 4]) ** 2).sum() / 8
        loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        full = sum(((model(X[j:j + 4]) - Y[j:j + 4]) ** 2).sum().item() for j in range(0, 8, 4)) / 8 if it % 25 == 0 else None
    if full is not None:
        losses.append((it, full))
err1, pred1 = count_err()
smoke_sec = time.time() - t0
loss_drop = 1 - losses[-1][1] / losses[0][1]
err_drop = 1 - err1 / err0
print("True counts in the 8 crops :", [round(c, 1) for c in true_counts.tolist()])
print("Predicted before training  :", [round(c, 1) for c in pred0.tolist()])
print("Predicted after 300 iters  :", [round(c, 1) for c in pred1.tolist()])
print(f"Mean count error: {err0:.1f} -> {err1:.1f}  ({err_drop * 100:.0f}% lower)")
print(f"Loss: {losses[0][1]:.3f} -> {losses[-1][1]:.3f}  ({loss_drop * 100:.0f}% lower) | {smoke_sec:.0f} s")
print("SMOKE TEST:", "PASS" if (loss_drop > 0.8 and err_drop > 0.7) else "FAIL - stop and report")

plt.figure(figsize=(6, 3.5))
plt.plot([a for a, _ in losses], [b for _, b in losses], marker="o")
plt.yscale("log"); plt.xlabel("iteration"); plt.ylabel("L2 loss (8 crops)"); plt.title("Overfit smoke test")
plt.tight_layout()
out = PROJECT / "figures" / "stage5_overfit_smoke_test.png"
plt.savefig(out, dpi=110); plt.show(); print("Saved", out)
''')

md("## Report back\nCopy everything this cell prints. For the crop figure in 5.2b, tell me whether the dots and the density targets lined up with the people.")
code(r'''
print("=== STAGE 5 REPORT ===")
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
print("Sizes:", {f"{p}-{w}": len(d) for (p, w), d in ds.items()})
print(f"Crop check: {len(gaps)} crops, |density sum - points| median {np.median(g):.2f}, max {g.max():.2f}")
print(f"Loader: {loader_sec / nb:.2f} s per batch of 8 (Part A, 2 workers)")
print(f"CSRNet params: {n_params:,} | peak GPU mem (train, bs4, 512^2): {peak_gb:.2f} GB")
print(f"Smoke test: loss -{loss_drop * 100:.0f}% | count error {err0:.1f} -> {err1:.1f} (-{err_drop * 100:.0f}%) | {smoke_sec:.0f} s |",
      "PASS" if (loss_drop > 0.8 and err_drop > 0.7) else "FAIL")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage5_Data_Pipeline_and_CSRNet.ipynb"))
print("cells:", len(cells))
