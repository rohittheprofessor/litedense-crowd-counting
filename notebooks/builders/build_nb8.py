import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py", "experiments.py"]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 8 — Main experiments (training queue)

**Runtime: T4 GPU.** Keep the tab open. This notebook is meant to be **re-run over several sessions** until the queue completes.

**Fixed protocol (from Stage 7b, `results/selected_protocol.json`):** each model family uses its selected schedule and learning rate. Everything else is identical across models: 200 epochs, Adam (weight decay 1e-4), batch 8, 512×512 crops, mixed precision, best checkpoint by validation MAE. LiteDense L2 variants reuse the LiteDense setting, and CSRNet + L2 reuses the CSRNet setting.

**Configurations:** A1–A6 (LiteDense ablations) and C-L2 / C-DM (CSRNet baselines). **Seeds 1–5** are used for reported results. Seed 0 was used only for protocol selection and is never reported.

| Tier | Part | Seeds | Runs | Approx. GPU-h |
|---|---|---|---|---|
| 1 | A | 1–3 | 24 | ~13 |
| 2 | B | 1–3 | 24 | ~18 |
| 3 | A | 4–5 | 16 | ~9 |
| 4 | B | 4–5 | 16 | ~12 |

At about 1.07 compute units per GPU-hour, everything costs roughly 55 units of your ~350.

**The test set stays locked throughout this stage.** Test evaluation is Stage 9, run once, after training is complete.

**Each session:** run cells 0 and 8.1, then 8.3 (the queue). Cell 8.4 shows progress at any time.
""")

md("## 0 — Mount Drive and write the `crowdlib` package")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib, subprocess, sys
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fvcore"], check=True)
''')
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())

md("## 8.1 — Import, restore session data, unit tests, GPU check")
code(r'''
import sys, importlib, time, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
for n in ["common", "density", "prep", "selftest", "data", "models", "losses", "train", "analysis", "experiments"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib.common import ensure_extracted, load_manifest, load_split, PROJECT
from crowdlib import prep, selftest, train as T, experiments as E
import numpy as np, pandas as pd, torch
pd.set_option("display.width", 240); pd.set_option("display.max_rows", 200)

ensure_extracted()
manifest, split_def = load_manifest(), load_split()
for p in "AB":
    prep.ensure_density_cache(manifest, split_def, p)
selftest.run(); selftest.run_loss_model_tests()
assert torch.cuda.is_available(), "Switch the runtime to T4 GPU."
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__)
if "T4" not in GPU:
    print("WARNING: not a T4. Training results are still valid, but switch back to T4 (Runtime > Change runtime type) "
          "so that all runs and timings use the same hardware.")
''')

md("## 8.2 — Load (or create once) the experiment plan")
code(r'''
plan, created = E.load_or_create_plan()
print("Plan", "CREATED and saved to" if created else "loaded from", E.plan_file())
protocol = json.loads((PROJECT / "results" / "selected_protocol.json").read_text())
print("Protocol:", protocol)
rows = []
for cid, (desc, model, mkw, loss) in E.CONFIGS.items():
    ex = next(it["cfg"] for it in plan if it["config_id"] == cid)
    rows.append({"id": cid, "description": desc, "loss": loss, "lr": ex["lr"], "schedule": ex["lr_schedule"], "epochs": ex["epochs"]})
print(pd.DataFrame(rows).to_string(index=False))
print("\nRuns per tier:", pd.Series([it["tier"] for it in plan]).value_counts().sort_index().to_dict(), "| total", len(plan))
''')

md("""
## 8.3 — Training queue (re-run every session until `QUEUE COMPLETE`)

`MAX_TIER` limits how far the queue goes (4 = everything). `SESSION_MINUTES` stops it cleanly before you need to step away; checkpoints are saved every 5 epochs regardless.
""")
code(r'''
SESSION_MINUTES = 170
MAX_TIER = 4
state = E.run_queue(plan, SESSION_MINUTES, max_tier=MAX_TIER)
''')

md("## 8.4 — Progress, ETA and validation summary (validation only; not results)\nRun any time, including in a separate short session.")
code(r'''
st = E.status(plan)
st.to_csv(PROJECT / "results" / "main_runs_status.csv", index=False)
prog = st.groupby("tier").agg(runs=("run", "count"), done=("done", "sum"))
print(prog.to_string()); print(f"Total: {int(st.done.sum())}/{len(st)} runs done | remaining ~{E.eta_hours(st):.1f} GPU-hours")
running = st[(~st.done) & (st.epochs_done > 0)]
if len(running):
    print("In progress:", running[["run", "epochs_done"]].to_string(index=False))
vs = E.validation_summary(st)
if len(vs):
    print("\nBest validation MAE across finished seeds (model-selection signal only; final numbers come from Stage 9):")
    print(vs.to_string(index=False))
''')

md("## Report back\nPaste what this prints whenever you check in (at least after each tier completes).")
code(r'''
print("=== STAGE 8 PROGRESS REPORT ===")
print("GPU:", GPU)
print(prog.to_string())
print(f"Done {int(st.done.sum())}/{len(st)} | remaining ~{E.eta_hours(st):.1f} GPU-h")
if len(vs):
    print(vs.to_string(index=False))
odd = st[st.done & (st.best_epoch <= 10)]
if len(odd):
    print("Check: runs whose best epoch is <= 10 (possible training failure):", odd.run.tolist())
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage8_Main_Experiments.ipynb"))
print("cells:", len(cells))
