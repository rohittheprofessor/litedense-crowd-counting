import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py", "train.py"]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 7 — Fast DM-Count solver check, re-measured budget, learning-rate selection (validation only)

**Runtime: T4 GPU.** Keep this browser tab open while it runs (free Colab disconnects idle sessions).

**Part 1 (about 5 minutes):** update the code to the fast, exact DM-Count solver; verify it on the GPU against the reference port of the official code; re-measure epoch times.

**Part 2 (about 2 hours of GPU, can span several sessions):** learning-rate selection on the **validation split only**.
Each model family gets the same tuning budget: two learning rates, 200 epochs, seed 0, Part A, DM-Count.
- LiteDense (proposed, A4): lr 1e-4 and 5e-4
- CSRNet: lr 1e-5 (the official DM-Count default) and 5e-5

The best epoch in these runs also tells us how many epochs the main experiments need.
**These runs are model-selection runs.** Their validation numbers guide choices; they are not test results.

**If Colab disconnects:** reconnect, run cells 0 → 7.1, then re-run the 7.4 queue cell. Every run resumes from its last checkpoint (saved every 5 epochs).
""")

md("## 0 — Mount Drive and write the updated `crowdlib` package")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib, subprocess, sys
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fvcore"], check=True)
''')
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 7.1 — Import, restore session data, unit tests (expect `all 8 checks passed` twice)")
code(r'''
import sys, importlib, time, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
for n in ["common", "density", "prep", "selftest", "data", "models", "losses", "train"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib.common import ensure_extracted, load_manifest, load_split, PROJECT
from crowdlib import prep, selftest, train as T
from crowdlib.data import CrowdDataset, train_collate
from crowdlib.losses import DMCountLoss, OTLoss, OTLossLocal
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt

ensure_extracted()
manifest, split_def = load_manifest(), load_split()
for p in "AB":
    prep.ensure_density_cache(manifest, split_def, p)
selftest.run()
selftest.run_loss_model_tests()
assert torch.cuda.is_available(), "Switch the runtime to T4 GPU."
DEVICE = torch.device("cuda"); GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__)
''')

md("""
## 7.2 — Fast solver vs reference on the GPU (real Part A crops)

The reference is the line-by-line port of the official DM-Count code (verified identical in Stage 6). The fast solver keeps only the transport-kernel entries that are non-zero in float32 and runs all images together without GPU–CPU synchronisation.
**Pass:** transport cost, OT objective and gradients agree to better than 1e-4 relative, and the fast solver is faster.
""")
code(r'''
ds_tr = CrowdDataset(manifest, split_def, "A", "train", crop=512, seed=11)
batches = [train_collate([ds_tr[i] for i in range(k, k + 8)]) for k in (0, 40, 80)]
rows = []
for bi, batch in enumerate(batches):
    pts = [p.to(DEVICE) for p in batch["points"]]
    pred = (torch.rand(8, 1, 64, 64, device=DEVICE) * 0.1)
    out = {}
    for name, cls in (("reference", OTLoss), ("fast", OTLossLocal)):
        ot = cls(512, 8, 10.0, 100).to(DEVICE)
        times = []
        for rep in range(4):
            p_ = pred.clone().requires_grad_()
            nd = p_ / (p_.view(8, -1).sum(1).view(8, 1, 1, 1) + 1e-6)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            l_, wd_, obj_ = ot(nd, p_, [q.clone() for q in pts]); l_.backward()
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        out[name] = (p_.grad.clone(), wd_, float(obj_), float(np.median(times[1:])))
    g_rel = float((out["reference"][0] - out["fast"][0]).abs().max() / out["reference"][0].abs().max())
    rows.append({"batch": bi, "heads": int(batch["count"].sum()), "max_heads_in_crop": int(batch["count"].max()),
                 "wd_ref": round(out["reference"][1], 3), "wd_fast": round(out["fast"][1], 3),
                 "obj_rel_diff": abs(out["reference"][2] - out["fast"][2]) / abs(out["reference"][2]),
                 "grad_rel_diff": g_rel, "ms_ref": round(out["reference"][3] * 1000, 1), "ms_fast": round(out["fast"][3] * 1000, 1)})
solver_check = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(solver_check.to_string(index=False))
solver_pass = bool((solver_check.grad_rel_diff < 1e-4).all() and (solver_check.obj_rel_diff < 1e-4).all()
                   and ((solver_check.wd_ref - solver_check.wd_fast).abs() <= 1e-4 * solver_check.wd_ref.abs().clip(lower=1)).all())
print("SOLVER CHECK:", "PASS" if solver_pass else "FAIL - stop and report",
      f"| speed-up x{solver_check.ms_ref.sum() / solver_check.ms_fast.sum():.1f}")
''')

md("## 7.3 — Re-measured epoch times with the fast solver (2-epoch pilots, not results)")
code(r'''
for nm, model, lr in (("pilot2_litedense_dm_A", "litedense", 1e-4), ("pilot2_csrnet_dm_A", "csrnet", 1e-5)):
    T.train(T.make_config(nm, part="A", model=model, loss="dmcount", lr=lr, epochs=3, val_every=3, ckpt_every=3, seed=0))

def epoch_cost(name, val_every=5):
    log = T.read_log(name)
    tr = [l["train_sec"] for l in log if l["epoch"] > 1]
    va = [l["val_sec"] for l in log if "val_sec" in l]
    return float(np.mean(tr)), float(np.mean(va)), float(np.mean(tr)) + float(np.mean(va)) / val_every

lite = epoch_cost("pilot2_litedense_dm_A"); csr = epoch_cost("pilot2_csrnet_dm_A")
print(f"LiteDense: train {lite[0]:.1f} s/epoch, val {lite[1]:.1f} s -> {lite[2]:.1f} s/epoch (was ~14.4 before the fast solver)")
print(f"CSRNet   : train {csr[0]:.1f} s/epoch, val {csr[1]:.1f} s -> {csr[2]:.1f} s/epoch (was ~21.7 before)")
budget = pd.DataFrame([{"epochs": E, "LiteDense h/run": round(lite[2] * E / 3600, 2), "CSRNet h/run": round(csr[2] * E / 3600, 2),
                        "Tier1 GPU-h (9 LiteDense + 6 CSRNet)": round((9 * lite[2] + 6 * csr[2]) * E / 3600, 1)}
                       for E in (200, 300, 400)])
print(budget.to_string(index=False))
budget.to_csv(PROJECT / "results" / "compute_budget_fast_solver.csv", index=False)
''')

md("""
## 7.4 — Learning-rate selection queue (validation only)

Runs one after another; each saves a checkpoint every 5 epochs. `SESSION_MINUTES` stops the queue cleanly before free-Colab limits (default 150 minutes). **Re-run this cell** (after cells 0 and 7.1 in a new session) until it prints `QUEUE COMPLETE`.
""")
code(r'''
SESSION_MINUTES = 150
LR_RUNS = [
    T.make_config("lrsel_litedense_dm_A_lr1e-4", part="A", model="litedense", loss="dmcount", lr=1e-4, epochs=200, val_every=5, seed=0),
    T.make_config("lrsel_litedense_dm_A_lr5e-4", part="A", model="litedense", loss="dmcount", lr=5e-4, epochs=200, val_every=5, seed=0),
    T.make_config("lrsel_csrnet_dm_A_lr1e-5",    part="A", model="csrnet",    loss="dmcount", lr=1e-5, epochs=200, val_every=5, seed=0),
    T.make_config("lrsel_csrnet_dm_A_lr5e-5",    part="A", model="csrnet",    loss="dmcount", lr=5e-5, epochs=200, val_every=5, seed=0),
]
t_start = time.time()
for cfg in LR_RUNS:
    summary = T.run_dir(cfg["name"]) / "summary.json"
    if summary.exists() and json.loads(summary.read_text()).get("epochs") == cfg["epochs"]:
        print(f"[done] {cfg['name']}"); continue
    left = SESSION_MINUTES - (time.time() - t_start) / 60
    if left < 5:
        print("Session budget used. Re-run this cell (after cells 0 and 7.1) to continue."); break
    r = T.train(cfg, max_minutes=left, verbose=False)
    log = T.read_log(cfg["name"])
    print(f"[{r['status']}] {cfg['name']}: epoch {r['epoch']}/{cfg['epochs']} | best val MAE {r['best']['mae']:.2f} "
          f"(RMSE {r['best']['rmse']:.2f}) at epoch {r['best']['epoch']}")
    if r["status"] != "finished":
        print("Paused. Re-run this cell (after cells 0 and 7.1) to continue."); break
else:
    print("QUEUE COMPLETE")
''')

md("## 7.5 — Learning-rate selection summary (validation curves)\nRun any time; it reads the logs on Drive. Unfinished runs are marked.")
code(r'''
rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=False)
for cfg in LR_RUNS:
    log = T.read_log(cfg["name"])
    vals = [(l["epoch"], l["val_mae"]) for l in log if "val_mae" in l]
    if not vals:
        continue
    ep, mae = zip(*vals)
    best_i = int(np.argmin(mae))
    last10 = [m for e, m in vals if e > max(ep) - 50]
    rows.append({"run": cfg["name"], "model": cfg["model"], "lr": cfg["lr"], "epochs_done": max(l["epoch"] for l in log),
                 "best_val_MAE": round(mae[best_i], 2),
                 "best_val_RMSE": round([l["val_rmse"] for l in log if "val_mae" in l][best_i], 2),
                 "best_epoch": ep[best_i], "mean_val_MAE_last_50_epochs": round(float(np.mean(last10)), 2),
                 "finished": (T.run_dir(cfg["name"]) / "summary.json").exists()})
    ax = axes[0 if cfg["model"] == "litedense" else 1]
    ax.plot(ep, mae, marker=".", label=f"lr {cfg['lr']:g}")
for ax, t in zip(axes, ("LiteDense A4 + DM-Count", "CSRNet + DM-Count")):
    ax.set_title(f"{t} (Part A, seed 0)"); ax.set_xlabel("epoch"); ax.set_ylabel("validation MAE (30 images)")
    ax.set_yscale("log"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
out = PROJECT / "figures" / "stage7_lr_selection_val_curves.png"
plt.savefig(out, dpi=110); plt.show()
lrsel = pd.DataFrame(rows)
print(lrsel.to_string(index=False))
lrsel.to_csv(PROJECT / "results" / "lr_selection_validation.csv", index=False)
print("Saved", out, "and results/lr_selection_validation.csv")
''')

md("## Report back\nPaste what this prints, plus the validation-curve figure from 7.5.")
code(r'''
print("=== STAGE 7 REPORT ===")
print("GPU:", GPU, "| torch", torch.__version__)
print(solver_check.to_string(index=False) if "solver_check" in globals() else "solver check not run in this session")
if "solver_check" in globals():
    print("SOLVER CHECK:", "PASS" if solver_pass else "FAIL")
if "budget" in globals():
    print(budget.to_string(index=False))
print(lrsel.to_string(index=False) if "lrsel" in globals() and len(lrsel) else "no LR-selection results yet")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage7_FastSolver_LR_Selection.ipynb"))
print("cells:", len(cells))
