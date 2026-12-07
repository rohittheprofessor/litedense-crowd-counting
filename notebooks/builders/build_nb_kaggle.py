import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py", "experiments.py"]


def write_nb(cells, path, accel=True):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
    if accel:
        nb["metadata"]["accelerator"] = "GPU"
    nbf.write(nb, path)


# ------------------------------------------------------------------ Colab: build the package
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
md("""
# Stage 8K-prep (Colab) — package the project for unattended Kaggle runs

**Runtime:** CPU is enough. Takes about 2 minutes.

1. Splits the **remaining** main-experiment runs into fixed chunks of about 9 GPU-hours. Each chunk is one unattended Kaggle job, under Kaggle's 12-hour limit.
2. Writes `kaggle/kaggle_state.zip` on your Drive. It holds the plan, chunks, splits, cleaned annotations, protocol and the **finished** runs. No images, nothing from the test set.

Partially trained runs are not carried over; they re-run from scratch on Kaggle (at most one run is lost).

**After this, do not run the Stage 8 queue on Colab.** Otherwise Colab and Kaggle could train the same runs.
""")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib
pathlib.Path("{CODE_DIR}").mkdir(parents=True, exist_ok=True)
''')
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())
code(r'''
import sys, importlib, json
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
for n in ["common", "density", "prep", "selftest", "data", "models", "losses", "train", "analysis", "experiments"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib.common import PROJECT
from crowdlib import experiments as E
import pandas as pd
pd.set_option("display.width", 240); pd.set_option("display.max_colwidth", 400)

FORCE_NEW_CHUNKS = False      # keep False once any Kaggle chunk has started
plan, _ = E.load_or_create_plan()
st = E.status(plan)
print(f"Finished runs: {int(st.done.sum())}/{len(st)}")
partial = st[(~st.done) & (st.epochs_done > 0)]
if len(partial):
    print("Partial (will restart from scratch on Kaggle):", partial[["run", "epochs_done"]].to_string(index=False))
cfile = PROJECT / "plans" / "chunks.json"
if cfile.exists() and not FORCE_NEW_CHUNKS:
    chunks = json.loads(cfile.read_text()); print("Loaded existing chunks.json (not regenerated)")
else:
    chunks = E.make_chunks(plan, st, budget_h=9.0); print("Created new chunks")
out, n, mb = E.package_state(plan, chunks)
print(f"\nPackage: {out}  ({n} files, {mb:.1f} MB)")
print(pd.DataFrame([{"chunk": c["chunk"], "runs": len(c["runs"]), "est_GPU_h": c["est_h"],
                     "first": c["runs"][0], "last": c["runs"][-1]} for c in chunks]).to_string(index=False))
print(f"\nTotal: {sum(len(c['runs']) for c in chunks)} runs, ~{sum(c['est_h'] for c in chunks):.1f} GPU-h "
      f"in {len(chunks)} Kaggle jobs")
print("\nDownload these two files from Google Drive to your PC:")
print("  1.", out)
print("  2.", PROJECT / "data_raw" / "ShanghaiTech_Crowd_Counting_Dataset.zip")
''')
write_nb(cells, str(pathlib.Path(__file__).resolve().parents[1] / "Stage8K_Prepare_Kaggle_Package.ipynb"), accel=False)

# ------------------------------------------------------------------ Kaggle: run one chunk unattended
cells = []
md("""
# Kaggle chunk runner — main experiments, unattended

## One-time setup
1. **Phone-verify your Kaggle account:** kaggle.com → your profile → Settings → Phone verification. This is needed for GPU and Internet.
2. **Create a private dataset:** kaggle.com → Datasets → **New Dataset**. Upload the two files from your Drive: `kaggle_state.zip` and `ShanghaiTech_Crowd_Counting_Dataset.zip`. Title it, for example, `crowd-density-inputs`, keep it **Private**, and click **Create**. Kaggle may unzip the files; this notebook handles both cases.
3. **Import this notebook:** kaggle.com → Code → **New Notebook** → File → **Import Notebook** → choose this `.ipynb`.
4. **In the notebook's right-hand panel:**
   - **Session options → Accelerator: GPU T4 x2.** Only one GPU is used, and it's the same GPU model as on Colab.
   - **Internet: On** (needed to download the ImageNet weights).
   - **Input → Add Input → Your Datasets →** `crowd-density-inputs`.

## For each chunk (1, 2, 3, …)
1. Set `CHUNK` in the first code cell.
2. Click **Save Version** → **Save & Run All (Commit)** → **Save**. You can close the browser; it runs on Kaggle's servers for up to about 11 hours.
3. Afterwards, open the version's **Output** tab and download `runs_chunk<N>.zip`. Keep these zips; Stage 9 uses them. Copy the `CHUNK REPORT` block from the log into the chat.

Kaggle's free quota is about 30 GPU-hours per week, so expect about 3 chunks per week. Run one chunk at a time.
""")
code(r'''
CHUNK = 1             # <-- change before each "Save & Run All"
HARD_LIMIT_H = 11.0   # stop starting new runs so the job ends before Kaggle's 12-hour limit
''')
md("## 1 — Locate inputs, verify the dataset, set paths")
code(r'''
import os, pathlib, zipfile, shutil, hashlib, json, subprocess, sys, time
INPUT, WORK = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working")
PROJECT_DIR, LOCAL = WORK / "project", pathlib.Path("/tmp/crowd_data")
LOCAL.mkdir(parents=True, exist_ok=True)

# project state (zip, or a folder if Kaggle unzipped it)
zips = [p for p in INPUT.rglob("kaggle_state.zip")]
if zips:
    tmp = pathlib.Path("/tmp/state"); shutil.rmtree(tmp, ignore_errors=True)
    zipfile.ZipFile(zips[0]).extractall(tmp); state_root = tmp
else:
    hits = [p for p in INPUT.rglob("main_plan.json") if p.parent.name == "plans"]
    assert hits, "kaggle_state not found: add your dataset as an Input (right panel > Input > Add Input)."
    state_root = hits[0].parent.parent
shutil.copytree(state_root, PROJECT_DIR, dirs_exist_ok=True)
print("Project state copied from", state_root)

# ShanghaiTech: zip (verify SHA-256 against the hash recorded in Stage 2) or an unzipped folder
import pandas as pd
manifest = pd.read_csv(PROJECT_DIR / "results" / "dataset_manifest.csv")
sh = [p for p in INPUT.rglob("*.zip") if "shanghaitech" in p.name.lower()]
if sh:
    h = hashlib.sha256()
    with open(sh[0], "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    ref = (PROJECT_DIR / "data_raw" / "sha256.txt").read_text().split()[0]
    assert h.hexdigest() == ref, f"ShanghaiTech zip differs from the recorded copy ({h.hexdigest()[:16]} != {ref[:16]})"
    print("ShanghaiTech zip SHA-256 matches the recorded copy")
    os.environ["CROWD_ZIP"] = str(sh[0]); extract_root = LOCAL / "shanghaitech_raw"
else:
    first = manifest.img_path.iloc[0]
    roots = [d for d in INPUT.rglob("*") if d.is_dir() and (d / first).exists()]
    assert roots, f"ShanghaiTech images not found under /kaggle/input (looked for */{first})"
    extract_root = roots[0]; print("Using unzipped ShanghaiTech folder", extract_root)
os.environ.update(CROWD_PROJECT=str(PROJECT_DIR), CROWD_LOCAL=str(LOCAL), CROWD_EXTRACT_ROOT=str(extract_root))
''')
md("## 2 — Write the `crowdlib` package")
CODE_K = "/kaggle/working/code/crowdlib"
code(f'import pathlib; pathlib.Path("{CODE_K}").mkdir(parents=True, exist_ok=True)')
for name in FILES:
    code(f"%%writefile {CODE_K}/{name}\n" + (SRC / name).read_text())
md("## 3 — Import, unit tests, data integrity, density maps, GPU")
code(r'''
sys.path.insert(0, "/kaggle/working/code")
from crowdlib.common import ensure_extracted, load_manifest, load_split, PROJECT, EXTRACT_ROOT
from crowdlib import prep, selftest, experiments as E
from PIL import Image
import torch
assert str(PROJECT) == str(PROJECT_DIR), (PROJECT, PROJECT_DIR)
ensure_extracted()
manifest, split_def = load_manifest(), load_split()
bad = []
for r in manifest.itertuples():
    p = EXTRACT_ROOT / r.img_path
    if not p.exists():
        bad.append(f"missing {r.img_path}"); continue
    with Image.open(p) as im:
        if (im.height, im.width) != (r.height, r.width):
            bad.append(f"size mismatch {r.img_path}")
assert not bad, bad[:5]
print(f"Integrity: all {len(manifest)} images present with the recorded sizes")
for p in "AB":
    prep.ensure_density_cache(manifest, split_def, p)
selftest.run(); selftest.run_loss_model_tests()
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2 in the right panel."
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__, "| CPUs", os.cpu_count())
''')
md("## 4 — Run this chunk")
code(r'''
plan = json.loads((PROJECT / "plans" / "main_plan.json").read_text())
chunks = json.loads((PROJECT / "plans" / "chunks.json").read_text())
chunk = next(c for c in chunks if c["chunk"] == CHUNK)
print(f"Chunk {CHUNK}/{len(chunks)}: {len(chunk['runs'])} runs, estimated {chunk['est_h']} GPU-h")
report = E.run_chunk(plan, chunk["runs"], hard_limit_h=HARD_LIMIT_H)
freed = E.trim_finished(plan)
''')
md("## 5 — Package this chunk's runs and print the report")
code(r'''
names = report["finished"] + report["already_done"]
zpath = WORK / f"runs_chunk{CHUNK}.zip"
with zipfile.ZipFile(zpath, "w") as z:
    for nm in names:
        for f in sorted((PROJECT / "runs" / nm).glob("*")):
            if f.name != "last.pt":
                z.write(f, f"runs/{nm}/{f.name}")
    for nm in report["paused"]:     # unfinished: include resume state so it can continue elsewhere
        for f in sorted((PROJECT / "runs" / nm).glob("*")):
            z.write(f, f"runs_paused/{nm}/{f.name}")
st = E.status([it for it in plan if it["cfg"]["name"] in chunk["runs"]])
rep = {"chunk": CHUNK, "gpu": GPU, "torch": torch.__version__, **report}
(PROJECT / f"chunk{CHUNK}_report.json").write_text(json.dumps(rep, indent=1))
print("=== CHUNK REPORT ===")
print(json.dumps(rep, indent=1))
print(st[["run", "epochs_done", "done", "best_val_MAE", "best_epoch", "sec_per_epoch"]].to_string(index=False))
print(f"Saved {zpath.name} ({zpath.stat().st_size / 1e6:.1f} MB). Download it from this version's Output tab.")
''')
write_nb(cells, str(pathlib.Path(__file__).resolve().parents[1] / "Kaggle_Chunk_Runner.ipynb"), accel=True)
print("notebooks written")
