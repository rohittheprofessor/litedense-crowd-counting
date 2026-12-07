"""Builds the Kaggle notebooks for the revision: QNRF preparation and the revision queue runner."""
import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py", "experiments.py", "evaluate.py", "qnrf.py", "revision.py"]
CODE_K = "/kaggle/working/code/crowdlib"


def write_nb(cells, path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"}
    nbf.write(nb, path)


def lib_cells(code):
    code(f'import pathlib, shutil; pathlib.Path("{CODE_K}").mkdir(parents=True, exist_ok=True); '
         f'shutil.rmtree("{CODE_K}/__pycache__", ignore_errors=True)')
    for name in FILES:
        code(f"%%writefile {CODE_K}/{name}\n" + (SRC / name).read_text())


# =============================================================== QNRF preparation (Kaggle, run once)
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md("""
# Revision — UCF-QNRF preparation (Kaggle, run once)

Prepares UCF-QNRF for training: every image is resized so its longer side is at most 2048 pixels, the head positions are scaled the same way, and a validation split (120 of the 1201 training images, count-stratified) is fixed. Counts are not changed. Test images are resized and listed only, and nothing here trains or evaluates on them.

**Settings (right panel):** Internet **On**. Accelerator: **None** (CPU is enough). Takes about 20–40 minutes.

**Source of the data, in this order:**
1. If you added a UCF-QNRF copy as an Input (a folder with `Train/` and `Test/` holding `img_XXXX.jpg` and `img_XXXX_ann.mat`), that copy is used.
2. Otherwise the notebook tries the official download from the authors' site (`crcv.ucf.edu`).

**When it finishes:** this version's Output holds `qnrf_prepared/`. In the revision runner notebook, add **this notebook's output** as an Input.
""")
code(r'''
import os, sys, pathlib, subprocess, hashlib, json, zipfile, shutil
WORK = pathlib.Path("/kaggle/working"); IN = pathlib.Path("/kaggle/input")
RAW = pathlib.Path("/tmp/qnrf_raw"); RAW.mkdir(exist_ok=True)
OFFICIAL_URL = "https://www.crcv.ucf.edu/data/ucf-qnrf/UCF-QNRF_ECCV18.zip"

def has_qnrf(root):
    return any(p.name == "Train" and any(p.glob("*_ann.mat")) for p in pathlib.Path(root).rglob("Train"))

source = {}
if IN.exists() and has_qnrf(IN):
    src_root = IN; source = {"kind": "kaggle input", "path": str(IN)}
    print("Using the UCF-QNRF copy found in the notebook inputs")
else:
    zp = RAW / "UCF-QNRF_ECCV18.zip"
    print("Downloading the official archive (about 1.5 GB)...")
    r = subprocess.run(["wget", "-q", "-O", str(zp), OFFICIAL_URL])
    assert r.returncode == 0 and zp.stat().st_size > 10**9, (
        "Download failed. Add a UCF-QNRF copy as an Input instead (right panel > Add Input > search 'UCF-QNRF'), "
        "then run again.")
    h = hashlib.sha256()
    with open(zp, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    zipfile.ZipFile(zp).extractall(RAW); zp.unlink()
    src_root = RAW; source = {"kind": "official download", "url": OFFICIAL_URL, "sha256": h.hexdigest()}
    print("SHA-256 of the archive:", h.hexdigest())
''')
lib_cells(code)
code(r'''
sys.path.insert(0, "/kaggle/working/code")
from crowdlib import qnrf
OUT = WORK / "qnrf_prepared"
summary = qnrf.prepare(src_root, OUT)
summary["source"] = source
(OUT / "qnrf_prep_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
assert summary["train"] == 1201 and summary["test"] == 334
print("QNRF PREPARATION COMPLETE")
''')
write_nb(cells, str(pathlib.Path(__file__).resolve().parents[1] / "Revision_QNRF_Prepare_Kaggle.ipynb"))

# =============================================================== revision queue runner (Kaggle, repeated)
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md("""
# Revision runner — unattended Kaggle jobs

Runs the revision experiments in a fixed priority order, stopping before Kaggle's 12-hour limit:

1. **L2 collapse study:** Part B, A2 with GT×100, softplus, both; 5 seeds each (15 runs). Learning-rate choice for the two new baselines (4 seed-0 runs).
2. **New baselines:** MobileCount and 1/4-CSRNet, Parts A and B, 5 seeds (20 runs).
3. **Corrected L2 rows:** A1, A2 and C-L2 with the fix chosen in step 1, by a rule fixed in advance on validation data only (25 runs).
4. **CSRNet DM-Count, 400 epochs:** Parts A and B, 5 seeds (10 runs).
5. **UCF-QNRF:** A4, C-DM, corrected C-L2, MobileCount; 5 seeds (20 runs). These start once the prepared QNRF data is added as an input.

The test set is never used here. Each job saves **all** finished revision runs in `rev_state_<JOB>.zip`, and the next job continues from it.

## Inputs (right panel → Add Input)
- Your dataset **`shanghai`** (the project state) and your **ShanghaiTech** images dataset, the same as for the main runs.
- From the **second job on:** this notebook's own **Output** from the previous version (Add Input → Your Work → Notebooks → this notebook).
- When ready: the **output of the QNRF preparation notebook**.

**Settings:** Accelerator **GPU T4 x2**, Internet **On**.

## Each job
Set `JOB_NO` (1, 2, 3, …) → **Save Version → Save & Run All (Commit)**. When it ends, paste the `JOB REPORT` into the chat.
""")
code(r'''
JOB_NO = 1            # <-- 1 for the first job, then 2, 3, ...
HARD_LIMIT_H = 11.0
''')
md("## 1 — Inputs: project state, images, earlier revision state, QNRF")
code(r'''
import os, pathlib, shutil, json, sys, time, zipfile
IN, WORK = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working")
PROJECT_DIR, LOCAL, ROOTS = WORK / "project", pathlib.Path("/tmp/crowd_data"), pathlib.Path("/tmp/roots")
for d in (LOCAL, ROOTS): d.mkdir(parents=True, exist_ok=True)

zips = list(IN.rglob("kaggle_state.zip"))
if zips:
    tmp = pathlib.Path("/tmp/state"); shutil.rmtree(tmp, ignore_errors=True); zipfile.ZipFile(zips[0]).extractall(tmp); st_root = tmp
else:
    hits = [p for p in IN.rglob("main_plan.json") if p.parent.name == "plans"]
    assert hits, "Project state not found: add your 'shanghai' dataset as an Input."
    st_root = hits[0].parent.parent
shutil.copytree(st_root, PROJECT_DIR, dirs_exist_ok=True)
import pandas as pd
manifest_sh = pd.read_csv(PROJECT_DIR / "results" / "dataset_manifest.csv")
first = manifest_sh.img_path.iloc[0]
sh_roots = [d for d in IN.rglob("*") if d.is_dir() and (d / first).exists()]
assert sh_roots, f"ShanghaiTech images not found (looked for */{first}). Add the images dataset as an Input."
for top in sorted({p.split("/")[0] for p in manifest_sh.img_path}):
    if not (ROOTS / top).exists(): os.symlink(sh_roots[0] / top, ROOTS / top)
print("ShanghaiTech:", sh_roots[0])

qman = [p for p in IN.rglob("dataset_manifest_qnrf.csv")]
QNRF_READY = bool(qman)
if QNRF_READY:
    qdir = qman[0].parent
    shutil.copy(qdir / "dataset_manifest_qnrf.csv", PROJECT_DIR / "results")
    shutil.copy(qdir / "val_split_qnrf_seed2026.json", PROJECT_DIR / "splits")
    if not (ROOTS / "qnrf2048").exists(): os.symlink(qdir / "qnrf2048", ROOTS / "qnrf2048")
    print("UCF-QNRF prepared data found:", qdir)
else:
    print("UCF-QNRF not added yet: QNRF runs wait for a later job.")
os.environ.update(CROWD_PROJECT=str(PROJECT_DIR), CROWD_LOCAL=str(LOCAL), CROWD_EXTRACT_ROOT=str(ROOTS))
REV_ZIPS = sorted(IN.rglob("rev_state_*.zip"))
print("earlier revision states found:", [z.name for z in REV_ZIPS])
''')
md("## 2 — Write the `crowdlib` package")
lib_cells(code)
md("## 3 — Restore, check data, caches, self-tests")
code(r'''
sys.path.insert(0, "/kaggle/working/code")
from crowdlib.common import load_manifest, load_split, PROJECT, EXTRACT_ROOT
from crowdlib import prep, selftest, revision as R
from PIL import Image
import torch
assert str(PROJECT) == str(PROJECT_DIR)
print("Revision protocol SHA-256:", R.PROTOCOL_SHA)
R.restore(REV_ZIPS, PROJECT)
manifest, split_def = load_manifest(), load_split()
parts = ["A", "B"] + (["Q"] if QNRF_READY else [])
bad = []
for r in manifest[manifest.part.isin(parts)].itertuples():
    p = EXTRACT_ROOT / r.img_path
    if not p.exists(): bad.append(f"missing {r.img_path}"); continue
    with Image.open(p) as im:
        if (im.height, im.width) != (r.height, r.width): bad.append(f"size {r.img_path}")
assert not bad, bad[:5]
print(f"Integrity: {int(manifest.part.isin(parts).sum())} images present with recorded sizes ({', '.join(parts)})")
for p in parts:
    if p == "Q": print("Q points:", {k: v for k, v in prep.build_points(manifest, split_def, "Q").items() if k != "dropped_by_image"})
    t = time.time(); prep.ensure_density_cache(manifest, split_def, p, verbose=False); print(f"density cache {p}: {time.time() - t:.0f} s")
selftest.run(); selftest.run_loss_model_tests()
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2."
GPU = torch.cuda.get_device_name(0); print("GPU:", GPU, "| torch", torch.__version__)
protocol_lr = json.loads((PROJECT / "results" / "selected_protocol.json").read_text())
''')
md("## 4 — (first job only) Windowed DM-Count solver vs reference: accuracy and step time on real batches")
code(r'''
if JOB_NO == 1:
    from crowdlib.data import CrowdDataset, train_collate
    from crowdlib.losses import DMCountLoss
    from crowdlib.models import build_model
    dev = torch.device("cuda")
    ds = CrowdDataset(manifest, split_def, "A", "train", crop=512, stride=8, seed=0)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, collate_fn=train_collate,
                                         generator=torch.Generator().manual_seed(0))
    model = build_model("litedense").to(dev)
    losses = {s: DMCountLoss(512, 8, solver=s).to(dev) for s in ("reference", "local")}
    rows = []
    for bi, batch in enumerate(loader):
        if bi == 12: break
        x = batch["image"].to(dev)
        res = {}
        for s, crit in losses.items():
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(x)
            loss, parts_ = crit(pred.float(), batch)
            loss.backward(); torch.cuda.synchronize()
            g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            res[s] = (time.perf_counter() - t0, float(loss), parts_["wd"], g.clone())
        r, w = res["reference"], res["local"]
        rows.append({"batch": bi, "heads": int(sum(len(p) for p in batch["points"])), "step_s_reference": r[0], "step_s_windowed": w[0],
                     "abs_loss_diff": abs(r[1] - w[1]), "rel_loss_diff": abs(r[1] - w[1]) / max(abs(r[1]), 1e-12),
                     "rel_wd_diff": abs(r[2] - w[2]) / max(abs(r[2]), 1e-12),
                     "max_abs_grad_diff": float((r[3] - w[3]).abs().max()), "rel_grad_diff": float((r[3] - w[3]).abs().max() / r[3].abs().max())})
    bench = pd.DataFrame(rows).iloc[2:]          # first two batches include cuDNN autotuning
    bench.to_csv(WORK / "solver_benchmark.csv", index=False)
    print("=== WINDOWED SOLVER (LiteDense, batch 8, 512 crops, T4) ===")
    print(bench.round(6).to_string(index=False))
    print(f"median step: reference {bench.step_s_reference.median()*1e3:.0f} ms, windowed {bench.step_s_windowed.median()*1e3:.0f} ms "
          f"(x{bench.step_s_reference.median()/bench.step_s_windowed.median():.1f}); max rel loss diff {bench.rel_loss_diff.max():.2e}; "
          f"max rel grad diff {bench.rel_grad_diff.max():.2e}")
''')
md("## 5 — Run the queue")
code(r'''
report = R.run_queue(PROJECT, device=torch.device("cuda"), protocol_lr=protocol_lr,
                     hard_limit_h=globals().get("HARD_LIMIT_H", 11.0) - 0.3, qnrf_ready=QNRF_READY)
''')
md("## 6 — Save the state and print the report")
code(r'''
out, n = R.package(PROJECT, WORK / f"rev_state_{JOB_NO:02d}.zip", JOB_NO)
dec_f = PROJECT / "plans" / "revision_decisions.json"
rep = {"job": JOB_NO, "gpu": GPU, "torch": torch.__version__, "protocol_sha256": R.PROTOCOL_SHA, "qnrf_ready": QNRF_READY,
       "finished_this_job": report["finished"], "skipped_for_time": report["skipped_time"], "hours": report["hours"],
       "finished_revision_runs_total": n, "decisions": json.loads(dec_f.read_text()) if dec_f.exists() else {}}
for k in ("l2_fix_table", "baseline_lr_table"):
    rep["decisions"].pop(k, None)
print("=== JOB REPORT ===")
print(json.dumps(rep, indent=1))
print(R.progress(PROJECT, protocol_lr).to_string(index=False))
print(f"Saved {out.name} ({out.stat().st_size / 1e6:.0f} MB).")
''')
write_nb(cells, str(pathlib.Path(__file__).resolve().parents[1] / "Revision_Runner_Kaggle.ipynb"))
print("notebooks written")
