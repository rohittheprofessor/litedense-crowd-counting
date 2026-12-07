import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py"]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 7b — Validation noise and learning-rate schedule (validation only)

**Why this stage:** in Stage 7, LiteDense peaked at epoch 35–45 and then got worse (best validation MAE 84.8, mean over the last 50 epochs 100.0). CSRNet at lr 5e-5 was still improving at epoch 165. Two questions must be settled before the main experiments:
1. **How noisy is the 30-image validation set?** Section 7b.2 reloads each best checkpoint and gives a bootstrap 95% confidence interval for its validation MAE, plus paired comparisons. This tells us how much the learning-rate choice can be trusted.
2. **Does a cosine learning-rate decay remove the late-training degradation?** Section 7b.3 runs the same equal-budget design: 2 runs per model family, 200 epochs, seed 0, Part A, DM-Count, now with cosine decay:
   - LiteDense: peak lr 1e-4 and 2e-4
   - CSRNet: peak lr 5e-5 and 1e-4

The final protocol (schedule and learning rate per model family) is then fixed by a rule stated in advance: **lowest best validation MAE among that family's 4 runs.** The test set is not touched.

**Runtime:** T4 GPU. About 2.5–3 GPU-hours (about 3 compute units). Resumable, as in Stage 7: if disconnected, run cell 0 and 7b.1, then re-run the queue cell.
""")

md("## 0 — Mount Drive and write the `crowdlib` package (adds the cosine schedule and `analysis.py`)")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib, subprocess, sys
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fvcore"], check=True)
''')
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 7b.1 — Import, restore session data, unit tests")
code(r'''
import sys, importlib, time, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
for n in ["common", "density", "prep", "selftest", "data", "models", "losses", "train", "analysis"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib.common import ensure_extracted, load_manifest, load_split, PROJECT
from crowdlib import prep, selftest, train as T, analysis as A
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
pd.set_option("display.width", 240)

ensure_extracted()
manifest, split_def = load_manifest(), load_split()
for p in "AB":
    prep.ensure_density_cache(manifest, split_def, p)
selftest.run(); selftest.run_loss_model_tests()
assert torch.cuda.is_available(), "Switch the runtime to T4 GPU."
DEVICE = torch.device("cuda"); GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__)

STAGE7 = ["lrsel_litedense_dm_A_lr1e-4", "lrsel_litedense_dm_A_lr5e-4", "lrsel_csrnet_dm_A_lr1e-5", "lrsel_csrnet_dm_A_lr5e-5"]
COSINE = [
    T.make_config("lrsel_litedense_dm_A_cos_lr1e-4", part="A", model="litedense", loss="dmcount", lr=1e-4, epochs=200, val_every=5, seed=0, lr_schedule="cosine"),
    T.make_config("lrsel_litedense_dm_A_cos_lr2e-4", part="A", model="litedense", loss="dmcount", lr=2e-4, epochs=200, val_every=5, seed=0, lr_schedule="cosine"),
    T.make_config("lrsel_csrnet_dm_A_cos_lr5e-5",    part="A", model="csrnet",    loss="dmcount", lr=5e-5, epochs=200, val_every=5, seed=0, lr_schedule="cosine"),
    T.make_config("lrsel_csrnet_dm_A_cos_lr1e-4",    part="A", model="csrnet",    loss="dmcount", lr=1e-4, epochs=200, val_every=5, seed=0, lr_schedule="cosine"),
]
''')

md("""
## 7b.2 — How noisy is validation? (Stage 7 runs, best checkpoints re-evaluated on the 30 validation images)

- **95% CI:** bootstrap over validation images (10,000 resamples).
- **Paired comparison:** within each model family, the difference in MAE between its two runs on the same images, with a 95% CI. If the CI includes 0, the validation set cannot tell the two learning rates apart.
""")
code(r'''
def val_table(names):
    preds, rows = {}, []
    for nm in names:
        if not (T.run_dir(nm) / "best.pt").exists():
            continue
        df = A.predictions(nm, manifest, split_def, device=DEVICE)
        preds[nm] = df
        lo, hi = A.bootstrap_ci(df.abs_err)
        log = T.read_log(nm)
        vals = [l["val_mae"] for l in log if "val_mae" in l]
        cfg = json.loads((T.run_dir(nm) / "config.json").read_text())
        rows.append({"run": nm, "model": cfg["model"], "schedule": cfg.get("lr_schedule", "constant"), "lr": cfg["lr"],
                     "best_epoch": df.attrs["best_epoch"], "val_MAE": round(df.attrs["mae"], 2),
                     "CI95": f"[{lo:.1f}, {hi:.1f}]", "val_RMSE": round(df.attrs["rmse"], 2),
                     "mean_val_MAE_last_50_ep": round(float(np.mean(vals[-10:])), 2), "epochs_done": log[-1]["epoch"]})
    return pd.DataFrame(rows), preds

def paired(preds, a, b):
    r = A.paired_bootstrap(preds[a].abs_err.values, preds[b].abs_err.values)
    return f"MAE({a}) - MAE({b}) = {r['diff']:+.2f}, 95% CI [{r['lo']:+.2f}, {r['hi']:+.2f}]"

s7, p7 = val_table(STAGE7)
print(s7.to_string(index=False))
print()
print(paired(p7, "lrsel_litedense_dm_A_lr1e-4", "lrsel_litedense_dm_A_lr5e-4"))
print(paired(p7, "lrsel_csrnet_dm_A_lr5e-5", "lrsel_csrnet_dm_A_lr1e-5"))
worst = p7["lrsel_litedense_dm_A_lr1e-4"].sort_values("abs_err", ascending=False).head(5)
print("\nLargest validation errors (LiteDense lr 1e-4):")
print(worst[["name", "gt", "pred", "abs_err"]].round(1).to_string(index=False))
share = worst.abs_err.sum() / p7["lrsel_litedense_dm_A_lr1e-4"].abs_err.sum()
print(f"These 5 of 30 images account for {share * 100:.0f}% of the total absolute error.")
''')

md("""
## 7b.3 — Cosine-schedule queue (validation only)

Re-run this cell until it prints `QUEUE COMPLETE` (after cells 0 and 7b.1 in a new session). `SESSION_MINUTES` stops it cleanly.
""")
code(r'''
SESSION_MINUTES = 170
t_start = time.time()
for cfg in COSINE:
    summ = T.run_dir(cfg["name"]) / "summary.json"
    if summ.exists():
        print(f"[done] {cfg['name']}"); continue
    left = SESSION_MINUTES - (time.time() - t_start) / 60
    if left < 5:
        print("Session budget used. Re-run this cell (after cells 0 and 7b.1) to continue."); break
    r = T.train(cfg, max_minutes=left, verbose=False)
    print(f"[{r['status']}] {cfg['name']}: epoch {r['epoch']}/{cfg['epochs']} | best val MAE {r['best']['mae']:.2f} "
          f"(RMSE {r['best']['rmse']:.2f}) at epoch {r['best']['epoch']}")
    if r["status"] != "finished":
        print("Paused. Re-run this cell (after cells 0 and 7b.1) to continue."); break
else:
    print("QUEUE COMPLETE")
''')

md("## 7b.4 — All 8 runs: curves, confidence intervals, selected protocol")
code(r'''
ALL = STAGE7 + [c["name"] for c in COSINE]
summary_all, preds_all = val_table(ALL)
print(summary_all.to_string(index=False))
summary_all.to_csv(PROJECT / "results" / "protocol_selection_validation.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
for nm in ALL:
    log = T.read_log(nm)
    if not log:
        continue
    cfg = json.loads((T.run_dir(nm) / "config.json").read_text())
    ep = [l["epoch"] for l in log if "val_mae" in l]; mae = [l["val_mae"] for l in log if "val_mae" in l]
    ax = axes[0 if cfg["model"] == "litedense" else 1]
    ls = "-" if cfg.get("lr_schedule", "constant") == "cosine" else ":"
    ax.plot(ep, mae, ls, label=f"{cfg.get('lr_schedule', 'constant')} lr {cfg['lr']:g}")
for ax, t in zip(axes, ("LiteDense A4 + DM-Count", "CSRNet + DM-Count")):
    ax.set_title(f"{t} (Part A, seed 0, validation)"); ax.set_xlabel("epoch"); ax.set_ylabel("validation MAE")
    ax.set_ylim(top=250); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
out = PROJECT / "figures" / "stage7b_protocol_selection_curves.png"; plt.savefig(out, dpi=110); plt.show()

selected = {}
for fam in ("litedense", "csrnet"):
    sub = summary_all[(summary_all.model == fam) & (summary_all.epochs_done == 200)]
    if len(sub) < 4:
        print(f"{fam}: only {len(sub)} of 4 runs finished; selection waits for all 4.")
        continue
    best = sub.sort_values("val_MAE").iloc[0]
    selected[fam] = {"run": best.run, "lr_schedule": best.schedule, "lr": float(best.lr)}
    others = sub[sub.run != best.run].sort_values("val_MAE")
    print(f"\nSELECTED for {fam}: {best.schedule} schedule, lr {best.lr:g} (val MAE {best.val_MAE}, CI {best.CI95})")
    print("   ", paired(preds_all, others.iloc[0].run, best.run), "<- runner-up minus selected")
(PROJECT / "results" / "selected_protocol.json").write_text(json.dumps(selected, indent=1))
print("\nSaved results/selected_protocol.json:", selected)
''')

md("## Report back\nPaste what this prints, plus the curve figure from 7b.4.")
code(r'''
print("=== STAGE 7b REPORT ===")
print("Validation noise (Stage 7 runs):"); print(s7.to_string(index=False))
print(paired(p7, "lrsel_litedense_dm_A_lr1e-4", "lrsel_litedense_dm_A_lr5e-4"))
print(paired(p7, "lrsel_csrnet_dm_A_lr5e-5", "lrsel_csrnet_dm_A_lr1e-5"))
print(f"Top-5 validation images = {share * 100:.0f}% of LiteDense lr1e-4 total absolute error")
if "summary_all" in globals():
    print("\nAll runs:"); print(summary_all.to_string(index=False))
    print("Selected:", selected)
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage7b_Validation_Noise_and_Schedule.ipynb"))
print("cells:", len(cells))
