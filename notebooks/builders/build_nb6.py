import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py", "train.py"]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 6 — Proposed model (LiteDense), DM-Count loss, training engine, speed and budget pilot

**Runtime: T4 GPU required.** Expected total time: about 15–20 minutes.

**What this notebook does**
1. Writes the full `crowdlib` package to Drive: adds `losses.py` (L2 and DM-Count), the LiteDense model, and `train.py` (resumable trainer).
2. Unit tests: density maps, DM-Count behaviour on a toy problem, model shapes, ablation parameter parity.
3. Model complexity table (parameters, GMACs) for CSRNet and all LiteDense ablation variants. **This table is a real result** (deterministic) and is saved to `results/`.
4. Training-step speed on the T4, FP32 vs mixed precision (AMP), plus the DM-Count loss overhead.
5. LiteDense + DM-Count overfit smoke test (pipeline check, not a result).
6. Short pilot runs through the real trainer (LiteDense and CSRNet, Part A, a few epochs), including a forced pause and resume. These give the **measured epoch times** that set our compute budget. Pilot numbers are not results.

The DM-Count loss is a port of the official MIT-licensed implementation (github.com/cvlab-stonybrook/DM-Count, commit cc5f213). Before sending this notebook, I verified the port against the official code: identical loss value, gradients, discrete map and total objective.
""")

md("## 0 — Mount Drive and write the `crowdlib` package")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib, subprocess, sys
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fvcore"], check=True)
print("fvcore installed")
''')
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 6.1 — Import, restore session data, run all unit tests\nExpect: `all 8 checks passed` and `all 7 checks passed` (the second takes about a minute on CPU-side code).")
code(r'''
import sys, importlib, time, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
for n in ["common", "density", "prep", "selftest", "data", "models", "losses", "train"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib.common import ensure_extracted, load_manifest, load_split, PROJECT
from crowdlib import prep, selftest, train as T
from crowdlib.data import CrowdDataset, train_collate
from crowdlib.models import CSRNet, LiteDense, count_params, complexity
from crowdlib.losses import DMCountLoss, L2Loss
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt

ensure_extracted()
manifest, split_def = load_manifest(), load_split()
for p in "AB":
    prep.ensure_density_cache(manifest, split_def, p)
selftest.run()
selftest.run_loss_model_tests()
assert torch.cuda.is_available(), "Switch the runtime to T4 GPU."
DEVICE = torch.device("cuda")
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__)
''')

md("""
## 6.2 — Model complexity table (saved as a result)

GMACs are counted with fvcore (one fused multiply-add = one MAC) at the listed input size, batch 1.
Pretrained weights are downloaded here: CSRNet front-end = torchvision VGG16 IMAGENET1K_V1, LiteDense encoder = torchvision MobileNet_V3_Large IMAGENET1K_V1.
""")
code(r'''
variants = {
    "CSRNet":                         lambda: CSRNet(pretrained=True),
    "LiteDense (no context)  [A1/A3]": lambda: LiteDense(pretrained=True, context=False),
    "LiteDense (context 1,2,3) [A2/A4]": lambda: LiteDense(pretrained=True),
    "LiteDense (+ECA) [A5]":          lambda: LiteDense(pretrained=True, eca=True),
    "LiteDense (context 1,1,1) [A6]": lambda: LiteDense(pretrained=True, dilations=(1, 1, 1)),
}
rows = []
for name, fn in variants.items():
    m = fn()
    r = {"model": name, "params": count_params(m), "pretrained_source": m.pretrained_source}
    for (h, w) in [(512, 512), (360, 640), (720, 1280), (1080, 1920)]:
        r[f"GMACs_{w}x{h}"] = round(complexity(m, h, w)[1], 3)
    rows.append(r)
    del m
cx = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
print(cx.drop(columns=["pretrained_source"]).to_string(index=False))
print("\nPretrained sources:"); [print(" -", r["model"], "->", r["pretrained_source"]) for r in rows]
cx.to_csv(PROJECT / "results" / "model_complexity.csv", index=False)
print("Saved", PROJECT / "results" / "model_complexity.csv")
''')

md("""
## 6.3 — Training-step speed on this GPU: FP32 vs mixed precision (AMP)

Synthetic input, batch 8, 512×512, pixel-wise loss, so this isolates model cost. 5 warm-up + 20 timed steps.
Then: the extra cost of the DM-Count loss on real Part A crops (it runs in float32 regardless of AMP), and an AMP accuracy check (predicted counts with and without AMP on the same real images).
""")
code(r'''
def bench_train_step(model, amp, bs=8, size=512, warm=5, iters=20):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x = torch.randn(bs, 3, size, size, device=DEVICE)
    y = torch.rand(bs, 1, size // 8, size // 8, device=DEVICE)
    torch.cuda.reset_peak_memory_stats()
    for i in range(warm + iters):
        if i == warm:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        loss = ((out.float() - y) ** 2).sum()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters, torch.cuda.max_memory_allocated() / 1e9

torch.backends.cudnn.benchmark = True
speed = []
for name, fn in [("CSRNet", lambda: CSRNet(pretrained=True)), ("LiteDense A4", lambda: LiteDense(pretrained=True))]:
    for amp in (False, True):
        m = fn().to(DEVICE)
        sec, mem = bench_train_step(m, amp)
        speed.append({"model": name, "amp": amp, "sec_per_step_bs8": round(sec, 4), "crops_per_sec": round(8 / sec, 1), "peak_GB": round(mem, 2)})
        del m; torch.cuda.empty_cache()
speed = pd.DataFrame(speed)
print(speed.to_string(index=False))

# DM-Count loss overhead on real Part A crops (batch 8)
ds_tr = CrowdDataset(manifest, split_def, "A", "train", crop=512, seed=5)
batch = train_collate([ds_tr[i] for i in range(8)])
crit = DMCountLoss(512, 8).to(DEVICE)
pred = (torch.rand(8, 1, 64, 64, device=DEVICE) * 0.1).requires_grad_()
for i in range(3 + 10):
    if i == 3:
        torch.cuda.synchronize(); t0 = time.perf_counter()
    loss, _ = crit(pred, batch); loss.backward()
torch.cuda.synchronize()
dm_sec = (time.perf_counter() - t0) / 10
print(f"\nDM-Count loss fwd+bwd, batch 8 real crops ({int(batch['count'].sum())} heads): {dm_sec * 1000:.1f} ms per step")

# AMP accuracy check on 10 real validation images
ds_val = CrowdDataset(manifest, split_def, "A", "val")
amp_diff = []
for name, fn in [("CSRNet", lambda: CSRNet(pretrained=True)), ("LiteDense A4", lambda: LiteDense(pretrained=True))]:
    m = fn().to(DEVICE).eval()
    rel = []
    with torch.no_grad():
        for i in range(10):
            x = ds_val[i]["image"].unsqueeze(0).to(DEVICE)
            c32 = float(m(x).sum())
            with torch.autocast("cuda", dtype=torch.float16):
                c16 = float(m(x).float().sum())
            rel.append(abs(c16 - c32) / max(abs(c32), 1e-6))
    amp_diff.append((name, max(rel)))
    print(f"AMP vs FP32 predicted count (untrained {name}), max relative difference over 10 images: {max(rel) * 100:.3f}%")
    del m; torch.cuda.empty_cache()
''')

md("""
## 6.4 — LiteDense + DM-Count overfit smoke test (pipeline check, NOT a result)

8 fixed Part A crops, 300 iterations, Adam lr 1e-3, mixed precision (exercises the AMP path the trainer uses).
**Pass:** mean count error on these 8 crops falls by more than 70%. About 2–4 minutes.
""")
code(r'''
torch.manual_seed(0)
fixed = CrowdDataset(manifest, split_def, "A", "train", crop=512, seed=123)
sb = train_collate([fixed[i] for i in range(8)])
X = sb["image"].to(DEVICE)
true_counts = sb["count"].to(DEVICE)
model = LiteDense(pretrained=True).to(DEVICE)
crit = DMCountLoss(512, 8).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")

def count_err():
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        pc = model(X).float().sum(dim=(1, 2, 3))
    model.train()
    return float((pc - true_counts).abs().mean()), pc

e0, p0 = count_err()
t0 = time.time(); curve = []
for it in range(300):
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(X)
    loss, parts = crit(out.float(), sb)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    if it % 20 == 0 or it == 299:
        curve.append((it, float((out.detach().float().sum(dim=(1, 2, 3)) - true_counts).abs().mean())))
e1, p1 = count_err()
smoke_sec = time.time() - t0
smoke_pass = e1 < 0.3 * e0
print("True counts (8 crops):", [round(c) for c in true_counts.tolist()])
print("Before:", [round(c, 1) for c in p0.tolist()])
print("After :", [round(c, 1) for c in p1.tolist()])
print(f"Mean count error {e0:.1f} -> {e1:.1f} ({(1 - e1 / e0) * 100:.0f}% lower) | {smoke_sec:.0f} s | SMOKE TEST:", "PASS" if smoke_pass else "FAIL")
plt.figure(figsize=(6, 3.5)); plt.plot(*zip(*curve), marker="o"); plt.yscale("log")
plt.xlabel("iteration"); plt.ylabel("train-mode count error (8 crops)"); plt.title("LiteDense + DM-Count smoke test")
plt.tight_layout(); out = PROJECT / "figures" / "stage6_litedense_smoke_test.png"; plt.savefig(out, dpi=110); plt.show()
del model; torch.cuda.empty_cache()
''')

md("""
## 6.5 — Pilot runs through the real trainer (timing + pause/resume check; NOT results)

- **LiteDense A4 + DM-Count**, Part A, 6 epochs, validation every 2 epochs, lr 1e-4. The first call is forced to pause after 1 epoch (`max_minutes=0`); the second call must resume at epoch 1 and finish.
- **CSRNet + DM-Count**, Part A, 2 epochs, validation at epoch 2, lr 1e-5 (the official DM-Count default).

Pilot runs live in `runs/pilot_*`. Delete them later if you like; they are never used as results.
If a pilot folder already exists from an earlier attempt, the trainer resumes it (that is fine).
""")
code(r'''
pilot_lite = T.make_config("pilot_litedense_dm_A", part="A", model="litedense", loss="dmcount", lr=1e-4,
                           epochs=6, val_every=2, ckpt_every=2, seed=0)
r = T.train(pilot_lite, max_minutes=0)          # forced pause after the first epoch
print("first call status:", r["status"], "at epoch", r["epoch"])
r = T.train(pilot_lite)                          # must resume and finish
resume_ok = r["status"] == "finished" and [l["epoch"] for l in T.read_log("pilot_litedense_dm_A")][-6:] == [1, 2, 3, 4, 5, 6]
print("Pause/resume check:", "PASS" if resume_ok else "CHECK LOG")

pilot_csr = T.make_config("pilot_csrnet_dm_A", part="A", model="csrnet", loss="dmcount", lr=1e-5,
                          epochs=2, val_every=2, ckpt_every=2, seed=0)
T.train(pilot_csr)
''')

md("""
## 6.6 — Measured epoch times and compute budget

Epoch time = mean training time per epoch (first epoch excluded: it includes cuDNN autotuning) + validation time spread over the validation interval (every 5 epochs in real runs).
**Tier 1** (must-have, Part A, 3 seeds each): LiteDense A1, A3, A4 and CSRNet + L2, CSRNet + DM-Count = 15 runs.
""")
code(r'''
def epoch_cost(name, val_every=5):
    log = T.read_log(name)
    tr = [l["train_sec"] for l in log if l["epoch"] > 1]
    va = [l["val_sec"] for l in log if "val_sec" in l]
    return float(np.mean(tr)), float(np.mean(va)), float(np.mean(tr)) + float(np.mean(va)) / val_every

lite_tr, lite_va, lite_ep = epoch_cost("pilot_litedense_dm_A")
csr_tr, csr_va, csr_ep = epoch_cost("pilot_csrnet_dm_A")
budget = []
for E in (200, 300, 400):
    lite_h, csr_h = lite_ep * E / 3600, csr_ep * E / 3600
    budget.append({"epochs": E, "LiteDense h/run": round(lite_h, 2), "CSRNet h/run": round(csr_h, 2),
                   "Tier1 total GPU-h (9 LiteDense + 6 CSRNet runs)": round(9 * lite_h + 6 * csr_h, 1)})
budget = pd.DataFrame(budget)
print(f"LiteDense: train {lite_tr:.1f} s/epoch, val {lite_va:.1f} s -> {lite_ep:.1f} s/epoch incl. val every 5")
print(f"CSRNet   : train {csr_tr:.1f} s/epoch, val {csr_va:.1f} s -> {csr_ep:.1f} s/epoch incl. val every 5")
print(budget.to_string(index=False))
budget.to_csv(PROJECT / "results" / "pilot_compute_budget.csv", index=False)
''')

md("## Report back\nCopy everything this cell prints (and the smoke-test plot if anything looks odd).")
code(r'''
print("=== STAGE 6 REPORT ===")
print("GPU:", GPU, "| torch", torch.__version__)
print(cx.drop(columns=["pretrained_source"]).to_string(index=False))
print(speed.to_string(index=False))
print(f"DM-Count loss overhead: {dm_sec * 1000:.1f} ms/step (bs 8) | AMP count diff:", [(n, f"{d * 100:.3f}%") for n, d in amp_diff])
print(f"Smoke test: error {e0:.1f} -> {e1:.1f} | {'PASS' if smoke_pass else 'FAIL'}")
print("Pause/resume:", "PASS" if resume_ok else "CHECK")
print("Pilot LiteDense log:", [(l["epoch"], l["train_sec"], l.get("val_mae")) for l in T.read_log("pilot_litedense_dm_A")])
print("Pilot CSRNet log   :", [(l["epoch"], l["train_sec"], l.get("val_mae")) for l in T.read_log("pilot_csrnet_dm_A")])
print(budget.to_string(index=False))
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage6_LiteDense_DMCount_Trainer.ipynb"))
print("cells:", len(cells))
